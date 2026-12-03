"""Two-stage training: reconstruct states, freeze VAE, learn unpaired responses.

Validation responses are never used for a gradient, loss scaling, negative-target
references, or latent standardization. Response fitting uses a fixed-step budget
plus a full-cell coverage tail, rather than selecting on test outcomes.
"""
import math
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .config import setup, write_json, sha256
from .data import Dataset
from .models import VAE, Delta, lognorm, to_counts, energy, pseudobulk, normalized


def save_checkpoint(path, payload):
    tmp = Path(str(path) + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def _assert_finite(value):
    if not torch.isfinite(value).all():
        raise FloatingPointError('Nonfinite loss/gradient; inspect counts, learning rate, and masks')


def _vae_check(v, data, ids, batch, device, alpha):
    v.eval()
    total = np.zeros(3)
    with torch.no_grad():
        for k in range(0, len(ids), batch):
            ix = ids[k:k + batch]
            terms = v.loss(*data.batch(ix, device), alpha, sample=False)
            total += np.array([float(t) for t in terms]) * len(ix)
    return (total / len(ids)).tolist()


def train_vae(c):
    rng, device = setup(c)
    data = Dataset(c['data']['prepared'], c['data']['control_label'])
    out = Path(c['run']['output'])
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'vae.pt').exists():
        raise FileExistsError('vae.pt exists; use a new run.output to avoid overwriting')
    vc = c['vae']
    main = np.flatnonzero(data.obs.split.eq('train'))
    # Internal state-reconstruction holdout is within training families. External
    # val/test responses remain reserved for measuring cross-context performance.
    perm = rng.permutation(main)
    ncheck = max(1, int(len(perm) * vc['validation_fraction']))
    if len(perm) <= ncheck:
        raise ValueError('Too few training cells for VAE reconstruction holdout')
    check, fit = perm[:ncheck], perm[ncheck:]
    adapt = np.flatnonzero(data.obs.split.eq('adapt')) if vc['use_adapt_controls'] else np.array([], dtype=int)
    if vc['use_adapt_controls'] and not len(adapt):
        raise ValueError('use_adapt_controls enabled but no adapt control cells supplied')
    v = VAE(len(data.genes), vc).to(device)
    opt = torch.optim.AdamW(v.parameters(), lr=vc['lr'], weight_decay=vc['weight_decay'])
    best, bad, history = float('inf'), 0, []
    # Cycling auxiliary queues reproduce weighted reconstruction batches, rather
    # than pretending unlabelled normal cells are perturbed training labels.
    aq, apos, avis = rng.permutation(adapt), 0, np.zeros(len(data.obs), dtype=bool)
    for epoch in range(1, vc['epochs'] + 1):
        v.train()
        sums = np.zeros(3)
        order = rng.permutation(fit)
        for k in range(0, len(order), vc['batch']):
            ix = order[k:k + vc['batch']]
            alpha = vc['kl'] * min(1, epoch / max(1, vc['epochs'] * .1))
            opt.zero_grad(set_to_none=True)
            terms = v.loss(*data.batch(ix, device), alpha)
            loss = terms[0]
            if len(adapt):
                if apos == len(aq):
                    aq, apos = rng.permutation(adapt), 0
                ai = aq[apos:apos + vc['mixture_batch']]
                apos += len(ai)
                avis[ai] = True
                loss = loss + vc['adapt_weight'] * v.loss(*data.batch(ai, device), alpha)[0]
            _assert_finite(loss)
            loss.backward()
            _assert_finite(torch.nn.utils.clip_grad_norm_(v.parameters(), 10))
            opt.step()
            sums += np.array([float(t.detach()) for t in terms]) * len(ix)
        rec = {'epoch': epoch, 'train': (sums / len(fit)).tolist()}
        if epoch % vc['check_every'] == 0 or epoch == vc['epochs']:
            rec['check'] = _vae_check(v, data, check, vc['batch'], device, vc['kl'])
            if rec['check'][1] < best:
                best, bad = rec['check'][1], 0
                save_checkpoint(out / 'vae.pt', {'state': v.state_dict(), 'config': c, 'genes': data.genes,
                                                'data_manifest_sha256': sha256(data.path / 'manifest.json'),
                                                'epoch': epoch, 'reconstruction': best})
            else:
                bad += 1
        history.append(rec)
        write_json(out / 'vae_history.json', history)
        print('VAE', rec, flush=True)
        if bad >= vc['patience']:
            break
    write_json(out / 'vae_training.json', {'epochs_run': epoch, 'fit_cells': len(fit), 'internal_check_cells': len(check),
        'adapt_cells': len(adapt), 'adapt_visited': int(avis[adapt].sum()), 'adapt_weight': vc['adapt_weight'],
        'early_stopped': bad >= vc['patience'], 'best_reconstruction': best})
    if len(adapt) and not avis[adapt].all():
        raise RuntimeError('Auxiliary pool not fully visited. Increase epochs/mixture_batch before claiming full-data training')


class CoverageQueue:
    """Alternate complete coverage tickets with balanced family/target tasks."""
    def __init__(self, data, groups, rng, size):
        self.rng, self.size, self.pos = rng, size, 0
        self.responses = [rng.permutation(data.ids(g)) for g in groups]
        self.controls, self.qkey, self.qcur = {}, [], {}
        self.rcur = np.zeros(len(groups), int)
        self.tickets = []
        family_groups = {}
        for i, g in enumerate(groups):
            key = (g['context'], g['batch'])
            self.qkey.append(key)
            if key not in self.controls:
                self.controls[key] = rng.permutation(data.ids(g, True))
                self.qcur[key] = 0
            self.tickets += [i] * math.ceil(len(self.responses[i]) / size)
            family = data.obs.iloc[self.responses[i][0]].family
            family_groups.setdefault(family, {}).setdefault(g['target'], []).append(i)
        for key, q in self.controls.items():
            choices = [i for i, k in enumerate(self.qkey) if k == key]
            self.tickets += rng.choice(choices, math.ceil(len(q) / size)).tolist()
        self.tickets = rng.permutation(self.tickets)
        self.family_groups = list(family_groups.values())

    def draw(self, count):
        tasks = []
        for k in range(count):
            if k % 2 == 0:
                if self.pos == len(self.tickets):
                    self.tickets, self.pos = self.rng.permutation(self.tickets), 0
                i = int(self.tickets[self.pos])
                self.pos += 1
            else:
                f = self.family_groups[self.rng.integers(len(self.family_groups))]
                ts = list(f.values())
                i = int(self.rng.choice(ts[self.rng.integers(len(ts))]))
            r = self.responses[i]
            ri = r[(np.arange(min(len(r), self.size)) + self.rcur[i]) % len(r)]
            self.rcur[i] = (self.rcur[i] + len(ri)) % len(r)
            key = self.qkey[i]
            q = self.controls[key]
            qi = q[(np.arange(min(len(q), self.size)) + self.qcur[key]) % len(q)]
            self.qcur[key] = (self.qcur[key] + len(qi)) % len(q)
            tasks.append((i, ri, qi))
        return tasks


def group_reference(data, groups):
    """Training-only full-group effects used for wrong-target contrastive loss."""
    effects, masks = [], []
    for g in groups:
        r, q = data.ids(g), data.ids(g, True)
        mask = data.masks[r[0]].toarray()[0].astype(bool) if data.masks is not None else np.ones(len(data.genes), bool)
        def pb(ids):
            s = np.asarray(data.x[ids].sum(0)).ravel() * mask
            return np.log1p(50000 * s / max(1e-8, s.sum()))
        effects.append(pb(r) - pb(q))
        masks.append(mask)
    return np.asarray(effects, np.float32), np.asarray(masks)


def response_loss(v, net, data, g, ri, qi, device, mean, std, scales, refs, negative, rng, b, gene_std):
    x, mask = data.batch(qi, device)
    truth, _ = data.batch(ri, device)
    measured = mask[0].bool()
    with torch.no_grad():
        z = v.encode(x, mask)[0]
    zs, u = (z - mean) / std, lognorm(x, mask)
    ti = torch.full((len(x),), data.target_index[g['target']], device=device, dtype=torch.long)
    delta = net(zs, ti)
    pu = v.relative(z, delta * std, u, mask)
    pred = to_counts(pu, x, mask)
    pp, rp, base = pseudobulk(pred, mask), pseudobulk(truth, mask[0]), pseudobulk(x, mask)
    bulk = (pp[measured] - rp[measured]).square().mean() / scales['bulk']
    pn, rn, cn = normalized(pred, mask).mean(0), normalized(truth, mask[0]).mean(0), normalized(x, mask).mean(0)
    plfc, rlfc = torch.log2((pn + .1) / (cn + .1)), torch.log2((rn + .1) / (cn + .1))
    lfc = ((plfc - rlfc).abs() * rlfc.abs() * mask[0]).sum() / ((rlfc.square() * mask[0]).sum() + .01)
    eng = energy(lognorm(pred, mask)[:, measured], lognorm(truth, mask[0])[:, measured]) / scales['energy']
    disc = bulk * 0
    if len(negative) > 1:
        effect, refmask = refs
        common = measured & torch.as_tensor(refmask[negative].all(0), device=device)
        if common.any():
            ref = torch.as_tensor(effect[negative][:, common.cpu().numpy()], device=device)
            logits = F.cosine_similarity(ref, (pp - base)[common][None], dim=-1, eps=1e-4) / .1
            disc = F.cross_entropy(logits[None], torch.zeros(1, device=device, dtype=torch.long)) / math.log(len(negative))
    l1 = ((pu - u).abs() * mask).sum() / mask.sum().clamp_min(1)
    consistency = bulk * 0
    if b['consistency_l2']:
        un = (u + torch.randn_like(u) * b['noise_scale'] * gene_std * mask).clamp_min(0) * mask
        with torch.no_grad():
            zn = v.encode_u(un, mask)[0]
        net.eval()
        dn, dc = net((zn - mean) / std, ti), net(zs, ti)
        pnu, pcu = v.relative(zn, dn * std, un, mask), v.relative(z, dc * std, u, mask)
        net.train()
        consistency = (((pnu - un) - (pcu - u)).square() * mask).sum() / mask.sum().clamp_min(1)
    loss = (b['bulk_weight'] * bulk + b['disc_weight'] * disc + b['lfc_weight'] * lfc
            + b['energy_weight'] * eng + b['delta_weight'] * delta.square().mean()
            + b['response_l1'] * l1 + b['consistency_l2'] * consistency)
    return loss, {k: float(t.detach()) for k, t in {'bulk': bulk, 'lfc': lfc, 'energy': eng, 'disc': disc}.items()}


def train_response(c):
    rng, device = setup(c)
    data = Dataset(c['data']['prepared'], c['data']['control_label'])
    out = Path(c['run']['output'])
    if (out / 'model.pt').exists():
        raise FileExistsError('model.pt exists; use a new run.output')
    ck = torch.load(out / 'vae.pt', map_location='cpu', weights_only=False)
    if ck['genes'] != data.genes or ck['config']['vae'] != c['vae']:
        raise ValueError('VAE gene order/config does not match this response run')
    if ck['data_manifest_sha256'] != sha256(data.path / 'manifest.json'):
        raise ValueError('Prepared data changed since VAE training; start a fresh run')
    v = VAE(len(data.genes), c['vae']).to(device)
    v.load_state_dict(ck['state'])
    v.eval().requires_grad_(False)
    b = dict(c['response'], latent=c['vae']['latent'])
    groups = data.role('train')
    ids = data.vae_ids(c['vae']['use_adapt_controls'])
    # Chunked sums avoid a whole-dataset dense latent cache.
    s, sq, n = np.zeros(b['latent']), np.zeros(b['latent']), 0
    gene_sum, gene_sq, gene_n = np.zeros(len(data.genes)), np.zeros(len(data.genes)), np.zeros(len(data.genes))
    with torch.no_grad():
        for k in range(0, len(ids), c['vae']['batch']):
            x, m = data.batch(ids[k:k + c['vae']['batch']], device)
            z = v.encode(x, m)[0].cpu().numpy().astype('float64')
            s += z.sum(0); sq += (z * z).sum(0); n += len(z)
            if b['consistency_l2']:
                u = lognorm(x, m).cpu().numpy(); mm = m.cpu().numpy()
                gene_sum += u.sum(0); gene_sq += (u * u).sum(0); gene_n += mm.sum(0)
    mean_np, std_np = (s / n).astype('float32'), np.sqrt(np.maximum(sq / n - (s / n)**2, 1e-6)).astype('float32')
    mean, std = torch.as_tensor(mean_np, device=device), torch.as_tensor(std_np, device=device)
    gene_std = torch.as_tensor(np.sqrt(np.maximum(gene_sq / np.maximum(gene_n, 1) - (gene_sum / np.maximum(gene_n, 1))**2, 0)).astype('float32'), device=device)
    refs = sorted(range(len(data.targets)), key=lambda i: hashlib.sha256(
        ('center32|' + data.targets[i]).encode()).hexdigest())[:32]
    net = Delta(b, data.features, refs).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=b['lr'], weight_decay=b['weight_decay'])
    reference = group_reference(data, groups)
    # Independent halves of training responses set fixed noise floors.
    bs, es = [], []
    with torch.no_grad():
        for gi in rng.choice(len(groups), min(256, len(groups)), replace=False):
            ri = data.ids(groups[int(gi)])
            ri = rng.choice(ri, min(len(ri), 128), replace=False)
            x, m = data.batch(ri, device); h = len(ri) // 2; mm = m[0].bool()
            bs.append(float((pseudobulk(x[:h], m[0])[mm] - pseudobulk(x[h:2*h], m[0])[mm]).square().mean()))
            es.append(float(energy(lognorm(x[:h], m[0])[:, mm], lognorm(x[h:2*h], m[0])[:, mm])))
    scales = {'bulk': max(float(np.median(bs)), 1e-4), 'energy': max(float(np.median(es)), 1e-4)}
    write_json(out / 'loss_scales.json', scales)
    queue = CoverageQueue(data, groups, rng, b['cells_per_group'])
    visited = np.zeros(len(data.obs), bool)
    required = np.unique(np.concatenate(queue.responses + list(queue.controls.values())))
    history, step = [], 0
    # Terminate only after both the configured budget and complete coverage.
    while step < b['steps'] or not visited[required].all():
        net.train(); opt.zero_grad(set_to_none=True)
        terms = []
        for gi, ri, qi in queue.draw(b['groups_per_update']):
            g = groups[gi]
            neg = [j for j, other in enumerate(groups) if j != gi and other['context'] == g['context']
                   and other['batch'] == g['batch'] and other['target'] != g['target']]
            neg = [gi] + list(rng.choice(neg, min(31, len(neg)), replace=False))
            loss, record = response_loss(v, net, data, g, ri, qi, device, mean, std, scales, reference, neg, rng, b, gene_std)
            _assert_finite(loss)
            (loss / b['groups_per_update']).backward()
            visited[ri] = True; visited[qi] = True
            terms.append(dict(record, loss=float(loss.detach())))
        _assert_finite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1))
        warm, j = max(1, int(.05 * b['steps'])), min(step, b['steps'] - 1)
        factor = (j + 1) / warm if j < warm else .1 + .9 * .5 * (1 + math.cos(math.pi * (j - warm) / max(1, b['steps'] - warm)))
        for pg in opt.param_groups:
            pg['lr'] = b['lr'] * factor
        opt.step(); step += 1
        if step % b['log_every'] == 0 or step == b['steps']:
            record = {'step': step, 'unvisited_cells': int((~visited[required]).sum()),
                      **{k: float(np.mean([x[k] for x in terms])) for k in terms[0]}}
            history.append(record); write_json(out / 'response_history.json', history)
            print('Response', record, flush=True)
    # A self-contained inference bundle: no fitted source-effect library is read
    # during prediction. Only weights, train latent statistics, and target features.
    save_checkpoint(out / 'model.pt', {'vae': v.state_dict(), 'delta': net.state_dict(), 'config': c,
        'genes': data.genes, 'targets': data.targets, 'features': data.features, 'references': refs,
        'mean': mean_np, 'std': std_np, 'steps': step, 'algorithm': 'latentdelta-relative-expression-v1'})
    write_json(out / 'response_training.json', {'steps': step, 'minimum_steps': b['steps'],
        'coverage_tail_steps': max(0, step - b['steps']), 'eligible_cells': len(required),
        'unvisited_cells': int((~visited[required]).sum()), 'groups': len(groups), 'checkpoint': 'model.pt'})
