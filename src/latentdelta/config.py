"""Configuration paths are relative to the YAML file, never to a lab machine."""
from pathlib import Path
import hashlib
import json
import random
import numpy as np
import torch
import yaml


def load_config(path):
    path = Path(path).resolve()
    c = yaml.safe_load(path.read_text())
    if not isinstance(c, dict):
        raise ValueError('Configuration must be a YAML mapping')
    if c['data']['min_cells'] < 2:
        raise ValueError('min_cells must be at least 2 for split-half loss scaling')
    for section, keys in {'vae': ['latent', 'batch', 'epochs', 'check_every', 'patience', 'mixture_batch'],
                          'response': ['width', 'depth', 'steps', 'groups_per_update', 'cells_per_group', 'log_every'],
                          'evaluation': ['batch', 'max_cells']}.items():
        if any(not isinstance(c[section][key], int) or c[section][key] < 1 for key in keys):
            raise ValueError(f'{section}: counts and dimensions must be positive integers')
    if c['response']['cells_per_group'] < 2 or c['evaluation']['max_cells'] < 2:
        raise ValueError('Population batches require at least two cells')
    if not 0 < c['vae']['validation_fraction'] < 1:
        raise ValueError('vae.validation_fraction must be between 0 and 1')
    if c['vae']['reconstruction'] not in ['nb', 'mse']:
        raise ValueError('vae.reconstruction must be nb or mse')
    if c['vae']['kl'] < 0 or c['vae']['adapt_weight'] < 0 or c['vae']['reconstruction_l1'] < 0:
        raise ValueError('VAE regularization and reconstruction weights must be nonnegative')
    if c['vae']['use_adapt_controls'] and c['vae']['adapt_weight'] <= 0:
        raise ValueError('Enabled adaptation needs a positive reconstruction weight')
    if not 0 <= c['vae']['dropout'] < 1 or not 0 <= c['response']['id_dropout'] < 1:
        raise ValueError('Dropout probabilities must lie in [0, 1)')
    if not 0 <= c['response']['common_fraction'] <= 1:
        raise ValueError('response.common_fraction must lie in [0, 1]')
    if not c['vae']['widths'] or any(x < 1 for x in c['vae']['widths']):
        raise ValueError('VAE widths must be positive')
    for section in ['vae', 'response']:
        if c[section]['lr'] <= 0 or c[section]['weight_decay'] < 0:
            raise ValueError(f'{section}: invalid optimizer parameters')
    if any(c['response'][k] < 0 for k in ['bulk_weight', 'disc_weight', 'lfc_weight', 'energy_weight',
                                        'delta_weight', 'response_l1', 'consistency_l2', 'noise_scale']):
        raise ValueError('Loss weights and input noise scale must be nonnegative')
    c['config_dir'] = str(path.parent)
    for section, keys in {'data': ['input', 'prepared'], 'run': ['output']}.items():
        for key in keys:
            value = Path(c[section][key]).expanduser()
            c[section][key] = str(value if value.is_absolute() else path.parent / value)
    return c


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def setup(c):
    seed = c['run']['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(c['run'].get('threads', 4))
    device = c['run'].get('device', 'cpu')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable; set run.device: cpu')
    return np.random.default_rng(seed), torch.device(device)
