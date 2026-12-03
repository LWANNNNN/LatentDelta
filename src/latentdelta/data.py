"""Sparse data contract, strict split checks, and unpaired group access."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from .config import sha256, write_json

REQUIRED = ['cell_id', 'context', 'family', 'batch', 'perturbation', 'split']


def prepare(c):
    """Validate explicit user splits; never silently invent a biological split."""
    src, dst = Path(c['data']['input']), Path(c['data']['prepared'])
    if src.resolve() == dst.resolve():
        raise ValueError('Input and prepared directories must differ')
    if dst.exists():
        raise FileExistsError(f'{dst} already exists; choose a new prepared directory')
    obs = pd.read_csv(src / 'obs.csv', keep_default_na=False, dtype=str)
    if set(REQUIRED) - set(obs):
        raise ValueError(f'obs.csv requires {REQUIRED}')
    if obs[REQUIRED].eq('').any().any() or not obs.cell_id.is_unique:
        raise ValueError('Empty metadata or duplicate cell_id')
    if not set(obs.split) <= {'train', 'val', 'test', 'adapt'}:
        raise ValueError('split must be train, val, test, or adapt')
    ntc = c['data']['control_label']
    if (obs.groupby(['context', 'batch']).family.nunique() > 1).any():
        raise ValueError('Each context/batch must belong to exactly one biological family')
    if (obs.loc[obs.split.eq('adapt'), 'perturbation'] != ntc).any():
        raise ValueError('adapt can contain only unlabelled control expression')
    # A family cannot contribute labelled responses to more than one role.
    response = obs[obs.perturbation.ne(ntc)]
    if c['data'].get('strict_family_split', True):
        if (response.groupby('family').split.nunique() > 1).any():
            raise ValueError('Response family appears in multiple splits')
        roles = obs[obs.split.ne('adapt')].groupby('family').split.nunique()
        if (roles > 1).any():
            raise ValueError('Family appears in multiple roles; put reconstruction-only normals in adapt')
    x = sparse.load_npz(src / 'counts.npz').tocsr().astype(np.float32)
    x.sum_duplicates()
    x.eliminate_zeros()
    genes = (src / 'genes.txt').read_text().splitlines()
    if x.shape != (len(obs), len(genes)) or len(set(genes)) != len(genes) or not all(genes):
        raise ValueError('Shape mismatch or duplicate/empty gene names')
    if not np.isfinite(x.data).all() or (x.data < 0).any() or not np.allclose(x.data, np.rint(x.data), atol=1e-5, rtol=0):
        raise ValueError('counts.npz must contain finite nonnegative raw integer counts')
    if np.any(np.asarray(x.sum(1)).ravel() <= 0):
        raise ValueError('Remove zero-library cells before prepare')
    mp = src / 'masks.npz'
    masks = sparse.load_npz(mp).tocsr() if mp.exists() else None
    if masks is not None:
        masks.sum_duplicates()
        if masks.shape != x.shape or not np.isin(masks.data, [0, 1]).all():
            raise ValueError('masks.npz must be binary cell-by-gene, same shape as counts')
        if (x - x.multiply(masks)).nnz:
            raise ValueError('Nonzero counts outside measured mask')
    # A matching experimental stratum must have one measurement panel.
    if masks is not None:
        for _, ids in obs.groupby(['split', 'context', 'batch']).indices.items():
            first = masks[ids[0]]
            if any((masks[i] != first).nnz for i in ids):
                raise ValueError('Use distinct batch labels for different gene panels')
    with np.load(src / 'features.npz', allow_pickle=False) as f:
        targets, features = f['targets'].astype(str), f['features'].astype(np.float32)
    if features.ndim != 2 or len(targets) != len(features) or len(set(targets)) != len(targets):
        raise ValueError('features.npz requires unique targets and a target-by-feature matrix')
    if not np.isfinite(features).all() or (np.linalg.norm(features, axis=1) == 0).any():
        raise ValueError('Target features must be finite, nonzero vectors')
    if set(response.perturbation) - set(targets):
        raise ValueError('A response target lacks a feature vector')
    minimum = c['data']['min_cells']
    counts = obs.groupby(['split', 'context', 'batch', 'perturbation']).size()
    groups = []
    for (split, ctx, batch, target), n in counts.items():
        if target == ntc or split == 'adapt':
            continue
        normal_n = int(counts.get((split, ctx, batch, ntc), 0))
        if n >= minimum and normal_n >= minimum:
            groups.append({'split': split, 'context': ctx, 'batch': batch, 'target': target,
                           'response_cells': int(n), 'control_cells': normal_n})
    if not any(g['split'] == 'train' for g in groups):
        raise ValueError('No eligible training group; each needs matched controls in the same batch')
    trained = {g['target'] for g in groups if g['split'] == 'train'}
    if not set(targets) <= trained:
        raise ValueError('Every declared target needs training responses; unseen-target prediction is unsupported')
    dst.mkdir(parents=True)
    sparse.save_npz(dst / 'counts.npz', x)
    obs.to_csv(dst / 'obs.csv', index=False)
    (dst / 'genes.txt').write_text('\n'.join(genes) + '\n')
    if masks is not None:
        sparse.save_npz(dst / 'masks.npz', masks.astype(bool))
    np.savez_compressed(dst / 'features.npz', targets=targets, features=features)
    write_json(dst / 'groups.json', groups)
    write_json(dst / 'manifest.json', {
        'cells': len(obs), 'genes': len(genes), 'targets': targets.tolist(),
        'split_cells': obs.split.value_counts().to_dict(), 'eligible_groups': len(groups),
        'input_sha256': {p.name: sha256(p) for p in src.iterdir() if p.is_file()},
        'control_label': ntc, 'preprocessing': 'raw counts retained; minibatch mask + normalize(10000) + log1p',
    })


class Dataset:
    def __init__(self, path, control_label='non-targeting'):
        import json
        self.path = Path(path)
        self.obs = pd.read_csv(self.path / 'obs.csv', keep_default_na=False, dtype=str)
        self.x = sparse.load_npz(self.path / 'counts.npz').tocsr()
        p = self.path / 'masks.npz'
        self.masks = sparse.load_npz(p).tocsr() if p.exists() else None
        self.genes = (self.path / 'genes.txt').read_text().splitlines()
        with np.load(self.path / 'features.npz', allow_pickle=False) as f:
            self.targets = f['targets'].astype(str).tolist()
            self.features = f['features'].astype('float32')
        self.groups = json.loads((self.path / 'groups.json').read_text())
        self.ntc = control_label
        self.target_index = {t: i for i, t in enumerate(self.targets)}

    def batch(self, ids, device):
        import torch
        ids = np.asarray(ids, dtype=int)
        x = self.x[ids].toarray().astype('float32')
        mask = self.masks[ids].toarray().astype('float32') if self.masks is not None else np.ones_like(x)
        return torch.as_tensor(x, device=device), torch.as_tensor(mask, device=device)

    def ids(self, g, controls=False):
        o = self.obs
        return np.flatnonzero(o.split.eq(g['split']) & o.context.eq(g['context']) & o.batch.eq(g['batch'])
                              & o.perturbation.eq(self.ntc if controls else g['target']))

    def role(self, split):
        return [g for g in self.groups if g['split'] == split]

    def vae_ids(self, transductive=False):
        o = self.obs
        # adapt normals enter the VAE only with explicit transductive permission;
        # heldout labelled responses never enter either training stage.
        return np.flatnonzero(o.split.eq('train') | (o.split.eq('adapt') & transductive))


def from_h5ad(input_path, output, layer, column_map):
    """Optional format conversion; filtering/splitting remain explicit user work."""
    import anndata as ad
    a = ad.read_h5ad(input_path)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    x = a.layers[layer] if layer else a.X
    sparse.save_npz(out / 'counts.npz', sparse.csr_matrix(x))
    obs = a.obs.rename(columns=column_map).copy()
    obs['cell_id'] = a.obs_names.astype(str)
    obs.to_csv(out / 'obs.csv', index=False)
    (out / 'genes.txt').write_text('\n'.join(a.var_names.astype(str)) + '\n')
    # Features must be prepared separately by the data owner.
