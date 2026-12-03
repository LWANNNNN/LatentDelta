"""Prediction uses only a normal cell, target features, and fitted weights."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from .models import VAE, Delta, lognorm, to_counts
from .config import setup, write_json, sha256
from .data import Dataset


class Predictor:
    def __init__(self, checkpoint, device='cpu'):
        # Only load trusted locally trained checkpoints: torch pickle is not a
        # safe interchange format for untrusted files downloaded from strangers.
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.genes, self.targets, self.device = ck['genes'], ck['targets'], torch.device(device)
        self.config = ck['config']
        self.vae = VAE(len(self.genes), ck['config']['vae']).to(self.device)
        self.vae.load_state_dict(ck['vae']); self.vae.eval()
        b = dict(ck['config']['response'], latent=ck['config']['vae']['latent'])
        self.net = Delta(b, ck['features'], ck['references']).to(self.device)
        self.net.load_state_dict(ck['delta']); self.net.eval()
        self.mean = torch.as_tensor(ck['mean'], device=self.device)
        self.std = torch.as_tensor(ck['std'], device=self.device)

    @torch.no_grad()
    def predict(self, x, mask, target):
        if target not in self.targets:
            raise ValueError(f'Untrained target {target}; this model evaluates new contexts, not unseen interventions')
        if x.ndim != 2 or x.shape[1] != len(self.genes) or mask.shape != x.shape:
            raise ValueError('Counts and masks must share the checkpoint gene axis')
        if not torch.isfinite(x).all() or (x < 0).any():
            raise ValueError('Invalid normal counts')
        z = self.vae.encode(x, mask)[0]
        t = torch.full((len(x),), self.targets.index(target), device=x.device, dtype=torch.long)
        delta = self.net((z - self.mean) / self.std, t) * self.std
        counts = to_counts(self.vae.relative(z, delta, lognorm(x, mask), mask), x, mask)
        if not torch.isfinite(counts).all() or (counts.sum(-1) <= 0).any():
            raise FloatingPointError('Invalid predicted library; inspect the fitted response magnitude and normal input')
        return counts


def predict(c, query_path, target, destination):
    _, device = setup(c)
    model = Predictor(Path(c['run']['output']) / 'model.pt', device)
    p, out = Path(query_path), Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    genes = (p / 'genes.txt').read_text().splitlines()
    if genes != model.genes:
        raise ValueError('Query gene names/order must exactly match training')
    x = sparse.load_npz(p / 'counts.npz').tocsr()
    if (p / 'obs.csv').exists():
        query_obs = pd.read_csv(p / 'obs.csv', keep_default_na=False)
        if 'perturbation' in query_obs and not query_obs.perturbation.eq(c['data']['control_label']).all():
            raise ValueError('Prediction query metadata must contain normal control cells only')
    mp = p / 'masks.npz'
    masks = sparse.load_npz(mp).tocsr() if mp.exists() else None
    if x.shape[1] != len(genes) or (masks is not None and masks.shape != x.shape):
        raise ValueError('Invalid query shape')
    if not np.isfinite(x.data).all() or (x.data < 0).any() or not np.allclose(x.data, np.rint(x.data), rtol=0, atol=1e-5):
        raise ValueError('Query must contain raw nonnegative integer counts')
    if np.any(np.asarray(x.sum(1)).ravel() <= 0):
        raise ValueError('Zero-library query cell')
    if masks is not None and (not np.isin(masks.data, [0, 1]).all() or (x - x.multiply(masks)).nnz):
        raise ValueError('Query mask is invalid or excludes nonzero counts')
    chunks = []
    for k in range(0, x.shape[0], c['evaluation']['batch']):
        q = x[k:k + c['evaluation']['batch']].toarray().astype('float32')
        m = masks[k:k + len(q)].toarray().astype('float32') if masks is not None else np.ones_like(q)
        y = model.predict(torch.as_tensor(q, device=device), torch.as_tensor(m, device=device), target)
        chunks.append(sparse.csr_matrix(y.cpu().numpy()))
    if not chunks:
        raise ValueError('Query is empty')
    sparse.save_npz(out / 'predictions.npz', sparse.vstack(chunks, format='csr'))
    (out / 'genes.txt').write_text('\n'.join(genes) + '\n')
    if (p / 'obs.csv').exists():
        obs = pd.read_csv(p / 'obs.csv')
        if len(obs) != x.shape[0]:
            raise ValueError('Query obs.csv row count mismatch')
        obs['predicted_perturbation'] = target
        obs.to_csv(out / 'obs.csv', index=False)
    write_json(out / 'prediction.json', {'target': target, 'cells': x.shape[0], 'genes': len(genes),
        'representation': 'nonnegative expected counts; row depth preserved; no integer sampling',
        'model_sha256': sha256(Path(c['run']['output']) / 'model.pt')})


def evaluate(c, split, destination):
    """Population diagnostics on matched unpaired response groups.

    Energy is quadratic in cell count, so a declared deterministic cell cap is
    applied per group. These metrics do not include significance testing.
    """
    rng, device = setup(c)
    data = Dataset(c['data']['prepared'], c['data']['control_label'])
    model = Predictor(Path(c['run']['output']) / 'model.pt', device)
    if data.genes != model.genes:
        raise ValueError('Evaluation gene order differs from checkpoint')
    groups = data.role(split)
    if not groups:
        raise ValueError(f'No eligible {split} groups')
    from .models import normalized, energy
    records = []
    with torch.no_grad():
        for g in groups:
            qi, ri = data.ids(g, True), data.ids(g)
            cap = c['evaluation']['max_cells']
            qi = rng.choice(qi, min(cap, len(qi)), replace=False)
            ri = rng.choice(ri, min(cap, len(ri)), replace=False)
            x, m = data.batch(qi, device); y, _ = data.batch(ri, device)
            pred = model.predict(x, m, g['target']); mm = m[0].bool()
            u, v = lognorm(pred, m)[:, mm], lognorm(y, m[0])[:, mm]
            pn, rn, cn = normalized(pred, m).mean(0), normalized(y, m[0]).mean(0), normalized(x, m).mean(0)
            plfc, rlfc = torch.log2((pn + .1) / (cn + .1)), torch.log2((rn + .1) / (cn + .1))
            records.append(dict(g, predicted_cells=len(qi), scored_response_cells=len(ri),
                log_mean_mse=float((u.mean(0) - v.mean(0)).square().mean()),
                lfc_mae=float((plfc[mm] - rlfc[mm]).abs().mean()),
                energy=float(energy(u, v)),
                identity_log_mean_mse=float((lognorm(x, m)[:, mm].mean(0) - v.mean(0)).square().mean())))
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(records).to_csv(out / 'groups.csv', index=False)
    keys = ['log_mean_mse', 'lfc_mae', 'energy', 'identity_log_mean_mse']
    # Context-balanced aggregation prevents a high-coverage context dominating.
    df = pd.DataFrame(records)
    macro = df.groupby('context')[keys].mean().mean().to_dict()
    write_json(out / 'summary.json', {'split': split, 'groups': len(records), 'contexts': df.context.nunique(),
        'metrics': macro, 'aggregation': 'equal context mean of within-context group means',
        'metrics_kind': 'population_diagnostics', 'max_cells_per_group': c['evaluation']['max_cells'],
        'model_sha256': sha256(Path(c['run']['output']) / 'model.pt')})
    print(macro)
