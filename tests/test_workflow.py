"""CPU workflow and invariant checks using generated synthetic populations."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse
from latentdelta.config import load_config
from latentdelta.data import prepare, Dataset
from latentdelta.models import VAE, Delta, lognorm
from latentdelta.training import train_vae, train_response
from latentdelta.inference import Predictor, evaluate, predict


def demo(tmp_path):
    script = Path(__file__).parents[1] / 'examples/make_synthetic.py'
    spec = importlib.util.spec_from_file_location('make_synthetic', script)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    p = mod.make(tmp_path / 'demo')
    return p, load_config(p / 'config.yaml')


def test_full_workflow_and_label_isolation(tmp_path, monkeypatch):
    p, c = demo(tmp_path)
    prepare(c)
    original_batch = Dataset.batch
    def training_batch(data, ids, device):
        # Any accidental read of val/test expression during either fitting
        # stage must fail the test, including preprocessing/statistics passes.
        assert data.obs.iloc[np.asarray(ids, dtype=int)].split.isin(['train', 'adapt']).all()
        return original_batch(data, ids, device)
    with monkeypatch.context() as guard:
        guard.setattr(Dataset, 'batch', training_batch)
        train_vae(c)
        train_response(c)
    model = Predictor(p / 'run/model.pt')
    d = Dataset(p / 'prepared')
    g = d.role('test')[0]
    x, m = d.batch(d.ids(g, True), 'cpu')
    y = model.predict(x, m, g['target'])
    assert torch.isfinite(y).all() and (y >= 0).all()
    torch.testing.assert_close(y.sum(1), x.sum(1), rtol=1e-5, atol=1e-4)
    # A zero latent change must cancel decoder background bias exactly.
    z = model.vae.encode(x, m)[0]
    torch.testing.assert_close(model.vae.relative(z, torch.zeros_like(z), lognorm(x, m), m), lognorm(x, m))
    # External test labels can change without changing the already-fitted
    # inference result. Prediction never requests any response expression.
    with pytest.raises(ValueError, match='Untrained target'):
        model.predict(x, m, 'never_seen')
    evaluate(c, 'val', p / 'val_metrics')
    evaluate(c, 'test', p / 'test_metrics')
    predict(c, p / 'query', 'target_a', p / 'export')
    exported = sparse.load_npz(p / 'export/predictions.npz')
    assert exported.shape == (16, 24)
    assert (p / 'test_metrics/summary.json').exists()


def test_reject_leakage_and_invalid_counts(tmp_path):
    p, c = demo(tmp_path)
    obs = pd.read_csv(p / 'input/obs.csv')
    obs.loc[obs.split.eq('val'), 'family'] = 'ctx_a'
    obs.to_csv(p / 'input/obs.csv', index=False)
    with pytest.raises(ValueError, match='family|Family'):
        prepare(c)
    obs.loc[obs.split.eq('val'), 'family'] = 'ctx_c'
    obs.to_csv(p / 'input/obs.csv', index=False)
    x = sparse.load_npz(p / 'input/counts.npz'); x.data[0] = .5
    sparse.save_npz(p / 'input/counts.npz', x)
    with pytest.raises(ValueError, match='raw integer counts'):
        prepare(c)


def test_mask_and_freeze_gradient():
    torch.manual_seed(7)
    vc = dict(latent=4, widths=[12, 8], dropout=0, reconstruction='nb', reconstruction_l1=0)
    v = VAE(6, vc).eval().requires_grad_(False)
    x = torch.tensor([[3., 1., 0., 2., 0., 0.], [2., 0., 1., 1., 0., 0.]])
    m = torch.tensor([[1., 1., 1., 1., 0., 0.]]).expand_as(x)
    z = v.encode(x, m)[0]
    delta = torch.randn_like(z, requires_grad=True)
    u = v.relative(z, delta, lognorm(x, m), m)
    u.sum().backward()
    assert delta.grad is not None and delta.grad.abs().sum() > 0
    assert all(p.grad is None for p in v.parameters())
    assert torch.count_nonzero(u[:, 4:]) == 0


def test_adapt_only_controls(tmp_path):
    p, c = demo(tmp_path)
    obs = pd.read_csv(p / 'input/obs.csv')
    obs.loc[0, ['split', 'perturbation']] = ['adapt', 'target_a']
    obs.to_csv(p / 'input/obs.csv', index=False)
    with pytest.raises(ValueError, match='adapt'):
        prepare(c)


def test_auxiliary_normal_reconstruction_and_optional_constraints(tmp_path):
    import yaml
    p, _ = demo(tmp_path)
    obs = pd.read_csv(p / 'input/obs.csv')
    x = sparse.load_npz(p / 'input/counts.npz')
    extra = obs.iloc[:8].copy()
    extra['cell_id'] = [f'aux:{i}' for i in range(8)]
    extra['context'], extra['family'], extra['split'] = 'aux', 'aux', 'adapt'
    extra['perturbation'] = 'non-targeting'
    sparse.save_npz(p / 'input/counts.npz', sparse.vstack([x, x[:8]], format='csr'))
    pd.concat([obs, extra], ignore_index=True).to_csv(p / 'input/obs.csv', index=False)
    # Run a different configured setting through both stages, including the
    # optional consistency branch; only normals are added to the VAE pool.
    raw = yaml.safe_load((p / 'config.yaml').read_text())
    raw['vae'].update(use_adapt_controls=True, mixture_batch=8)
    raw['response'].update(consistency_l2=.01, noise_scale=.001, common_fraction=.25)
    (p / 'config.yaml').write_text(yaml.safe_dump(raw))
    c = load_config(p / 'config.yaml')
    prepare(c)
    train_vae(c)
    train_response(c)
    import json
    record = json.loads((p / 'run/vae_training.json').read_text())
    assert record['adapt_cells'] == record['adapt_visited'] == 8
    assert json.loads((p / 'run/response_training.json').read_text())['unvisited_cells'] == 0
