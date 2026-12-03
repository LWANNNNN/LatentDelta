"""Generate tiny artificial populations without external data or downloads.

This example checks software behavior, not biological predictive quality.
Run from any directory: python /path/to/examples/make_synthetic.py --output demo
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import sparse


def make(output):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    raw = out / 'input'; raw.mkdir()
    rng = np.random.default_rng(42)
    genes = [f'gene_{i:02}' for i in range(24)]
    rows, counts = [], []
    for split, context in [('train', 'ctx_a'), ('train', 'ctx_b'), ('val', 'ctx_c'), ('test', 'ctx_d')]:
        for target in ['non-targeting', 'target_a', 'target_b']:
            rate = np.full(24, 1.5)
            rate[8:12] += {'ctx_a': 0, 'ctx_b': .5, 'ctx_c': .7, 'ctx_d': 1}[context]
            if target == 'target_a': rate[:4] += 2
            if target == 'target_b': rate[4:8] += 2
            for i in range(16):
                counts.append(rng.poisson(rate))
                rows.append(dict(cell_id=f'{context}:{target}:{i}', context=context, family=context,
                                 batch='library_1', perturbation=target, split=split))
    x = sparse.csr_matrix(np.asarray(counts, dtype='float32'))
    sparse.save_npz(raw / 'counts.npz', x)
    pd.DataFrame(rows).to_csv(raw / 'obs.csv', index=False)
    (raw / 'genes.txt').write_text('\n'.join(genes) + '\n')
    np.savez_compressed(raw / 'features.npz', targets=np.array(['target_a', 'target_b']), features=np.eye(2, dtype='float32'))
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/default.yaml').read_text())
    cfg['data'].update(input='input', prepared='prepared', min_cells=4)
    cfg['run'].update(output='run', device='cpu', threads=1)
    cfg['vae'].update(latent=4, widths=[24, 12], batch=32, epochs=3, check_every=1, patience=3)
    cfg['response'].update(width=16, depth=1, steps=4, cells_per_group=8, groups_per_update=2, log_every=1)
    cfg['evaluation'].update(batch=16, max_cells=16)
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    query = out / 'query'; query.mkdir()
    idx = [i for i, r in enumerate(rows) if r['split'] == 'test' and r['perturbation'] == 'non-targeting']
    sparse.save_npz(query / 'counts.npz', x[idx])
    pd.DataFrame([rows[i] for i in idx]).to_csv(query / 'obs.csv', index=False)
    (query / 'genes.txt').write_text('\n'.join(genes) + '\n')
    print(out / 'config.yaml')
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', default='outputs/demo')
    make(p.parse_args().output)
