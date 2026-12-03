<div align="center">

<img src="latentdelta_github_cover_2560x1280.png" alt="LatentDelta — predicting cellular responses to perturbations" width="100%">

# LatentDelta

**Predict cellular responses to known perturbations in new cellular backgrounds.**

[![CPU tests](https://github.com/LWANNNNN/LatentDelta/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/LWANNNNN/LatentDelta/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)
[![Version 0.1.0](https://img.shields.io/badge/version-0.1.0-blueviolet?style=flat-square)](CITATION.cff)

[English](README.md) · [简体中文](README.zh-CN.md)

</div>

> **2026 Virtual Cell Challenge.** This codebase was developed while preparing for the 2026 Virtual Cell Challenge, where the task is to predict how cells respond to perturbations in cellular backgrounds held out from training. It is released as a research preview: reproducible, tested, and honest about what it does not claim.

LatentDelta predicts how a cell population responds to a perturbation in a cellular background it has never seen. It pairs a count variational autoencoder (VAE) that learns the space of cell states with a conditional network that predicts a latent change Δz for every normal input cell. Training uses **unpaired** normal and perturbed populations, so you do not need individually matched before/after cells — which most perturbation datasets cannot provide.

Bring your own count matrix, cell metadata, and numeric perturbation descriptors. LatentDelta handles validation, two-stage training, evaluation, and prediction export. It ships no biological datasets, no pretrained weights, and no external embeddings.

## Contents

- [Install](#install)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [Prepare your data](#prepare-your-data)
- [Train, validate, and test](#train-validate-and-test)
- [Predict a new background](#predict-a-new-background)
- [Configuration and layout](#configuration-and-layout)
- [Validation and limitations](#validation-and-limitations)
- [FAQ](#faq)
- [Citation](#citation)
- [License](#license)

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
```

Requires Python 3.10+ (3.11 is tested). A CPU is enough to run the artificial example; use a CUDA GPU for realistic gene axes and population training.

<details>
<summary><b>Alternative installs</b> (conda, CUDA, H5AD)</summary>

```bash
# conda
conda env create -f environment.yml
conda activate latentdelta
```

For CUDA, install a matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) **before** installing this package.

Optional H5AD input support:

```bash
python -m pip install -e '.[h5ad]'
```

</details>

## Quickstart

Run the complete CPU example from the repository root:

```bash
bash scripts/smoke.sh outputs/demo
python -m pytest -q
```

The script generates small artificial populations, preprocesses them, trains both networks, evaluates the validation and test groups, and exports predictions. It downloads nothing.

> Short training budgets are there to exercise the code path. The demo proves the software runs; it says nothing about biological accuracy.

The same steps, one at a time:

```bash
python examples/make_synthetic.py --output outputs/demo_manual

latentdelta run      --config outputs/demo_manual/config.yaml
latentdelta evaluate --config outputs/demo_manual/config.yaml --split val  --output outputs/demo_manual/validation
latentdelta evaluate --config outputs/demo_manual/config.yaml --split test --output outputs/demo_manual/test
latentdelta predict  --config outputs/demo_manual/config.yaml \
  --query outputs/demo_manual/query --target target_a --output outputs/demo_manual/prediction
```

Use a fresh destination for every run: prepared data, export directories, and fitted models are protected against accidental overwrite. Paths you pass on the command line are shell paths; paths **inside YAML** are resolved relative to the YAML file.

## How it works

```mermaid
flowchart LR
    A["Normal cells<br/>counts + measured-gene mask"] --> B["log-normalize"]
    B --> C["VAE encoder<br/>mean z"]
    P["Perturbation descriptors<br/>+ target ID"] --> E
    C --> D["standardize z"]
    D --> E["conditional residual MLP"]
    E --> F["latent change Δz"]
    F --> G["relative decode<br/>decode(z + σ·Δz) − decode(z)"]
    C --> G
    G --> H["expected counts<br/>input library size restored"]
```

**Stage 1 — learn cell states.** Train a negative-binomial VAE with count reconstruction and KL regularization. Weights are selected on an internal reconstruction holdout *within* training families. An optional pool of normal cells contributes weighted reconstruction.

**Stage 2 — learn responses.** Freeze the VAE and train the conditional change network. Supervision compares predicted and observed populations through mean expression, fold changes, wrong-target contrastive loss, and energy distance, with a change-size penalty. No true single-cell change labels are assumed.

| Stage | Command | Trains | Objective |
| :--- | :--- | :--- | :--- |
| 1 | `train-vae` | Count VAE over cell states | NB reconstruction + KL |
| 2 | `train-response` | Conditional Δ network (VAE frozen) | Pseudobulk, fold-change, wrong-target contrastive, energy distance |

Because decoding is relative, a predicted change of zero reproduces the observed normal background exactly — reconstruction error cancels out instead of leaking into the prediction. Response prediction is a single forward pass.

Deeper reading: [method and losses](docs/METHOD.md) · [data preparation](docs/DATA.md) · [references and licensing](docs/REFERENCES.md).

## Prepare your data

Point LatentDelta at a directory laid out like this:

```text
input/
  counts.npz       # SciPy CSR, cells × genes; raw nonnegative integer counts
  obs.csv          # one metadata row per count-matrix row
  genes.txt        # unique gene names in matrix-column order
  features.npz     # Unicode `targets`, float `features` [targets, dimensions]
  masks.npz        # optional binary CSR; 1 = measured gene
```

`obs.csv` needs these columns:

```csv
cell_id,context,family,batch,perturbation,split
cell_001,line_A,family_A,library_1,non-targeting,train
cell_002,line_A,family_A,library_1,GENE_A,train
cell_003,line_B,family_B,library_2,non-targeting,val
cell_004,line_B,family_B,library_2,GENE_A,val
```

`context` identifies a cell background; `family` groups related backgrounds or donors that must stay together across train/val/test; `batch` identifies a matched experimental library. Each response group needs controls in the same context, batch, and split. The default minimum is 32 cells per group. Every requested target needs training responses — descriptors alone do not enable unseen-target prediction.

> **Raw counts only.** Keep integer counts, not normalized or log-transformed values. Genes that were not assayed need mask zero — they are not measured zeros. Apply assay-appropriate quality filters before writing the data.

Numeric target descriptors can be gene embeddings obtained under suitable terms, or one-hot vectors for a simple baseline. Feature dimensions are inferred from the array you supply.

Optional `split=adapt` rows must contain normal controls only. Enable `vae.use_adapt_controls` to use them for reconstruction, and disclose any controls taken from heldout contexts as transductive adaptation. No val/test expression is read for training automatically.

See [DATA.md](docs/DATA.md) for the full schema, mask semantics, QC guidance, and H5AD conversion.

## Train, validate, and test

Copy `configs/default.yaml` to `configs/my_run.yaml`, then set `data.input`, `data.prepared`, `run.output`, and `run.device` (`cpu`, `cuda`, or `auto`).

```bash
latentdelta prepare        --config configs/my_run.yaml
latentdelta train-vae      --config configs/my_run.yaml
latentdelta train-response --config configs/my_run.yaml
latentdelta evaluate       --config configs/my_run.yaml --split val  --output outputs/my_run/val

# Freeze every hyperparameter before you look at test results.
latentdelta evaluate       --config configs/my_run.yaml --split test --output outputs/my_run/test
```

`latentdelta run --config configs/my_run.yaml` chains preprocessing and both training stages. `configs/auxiliary_controls.yaml` enables a normal-only reconstruction pool — supply `adapt` rows before using it.

VAE early stopping counts validation checks, run every five epochs by default. Response fitting runs 40,000 updates by default and then extends training if needed to visit every eligible training control and response. Size both budgets to your dataset and your compute; the coverage extension can add runtime.

Training writes `vae.pt`, a self-contained `model.pt`, training histories, coverage receipts, and loss scales. Evaluation exports per-group records plus context-balanced mean-expression MSE, fold-change MAE, energy distance, and an identity baseline. All four diagnostics are lower-is-better, and the identity baseline predicts unchanged controls. They measure complementary properties and are **not** combined into a single overall score.

## Predict a new background

A query directory needs `counts.npz`, `genes.txt`, optionally `masks.npz`, and optionally `obs.csv`. The gene order must match training exactly.

```bash
latentdelta predict --config configs/my_run.yaml --query data/new_context \
  --target GENE_A --output outputs/my_run/GENE_A
```

```python
import torch
from scipy import sparse
from latentdelta.inference import Predictor

model = Predictor('outputs/my_run/model.pt')
x = torch.as_tensor(sparse.load_npz('data/new_context/counts.npz').toarray(), dtype=torch.float32)
mask = torch.ones_like(x)                            # or your measured-gene mask
predicted = model.predict(x, mask, 'GENE_A')         # same gene axis as training
```

Exports include `predictions.npz`, `genes.txt`, an annotated `obs.csv` when one was supplied, and `prediction.json` — a receipt carrying the model hash. Predicted values are floating-point **expected counts**: nonnegative, rescaled to each input cell's library size, and not integer samples. Unknown targets are rejected.

`model.pt` is a self-contained inference bundle — weights, gene axis, target descriptors, and training latent statistics. Prediction needs neither the training count matrix nor a source-response library.

| Artifact | Written by | Contains |
| :--- | :--- | :--- |
| `vae.pt` | `train-vae` | Stage-1 VAE state and the data manifest hash |
| `vae_history.json` | `train-vae` | Per-checkpoint reconstruction and KL records |
| `vae_training.json` | `train-vae` | Epochs run, fit and holdout cell counts |
| `model.pt` | `train-response` | Weights, gene axis, target descriptors, latent statistics |
| `response_history.json` | `train-response` | Loss terms and unvisited-cell count over training |
| `response_training.json` | `train-response` | Update count, coverage tail, unvisited cells |
| `loss_scales.json` | `train-response` | Frozen split-half noise floors |
| `groups.csv`, `summary.json` | `evaluate` | Per-group metrics and context-balanced summary |
| `prediction.json` | `predict` | Target, cell and gene counts, model SHA-256 |

## Configuration and layout

| Location | Responsibility |
| :--- | :--- |
| `src/latentdelta/data.py` | Input schema, split validation, sparse minibatches |
| `src/latentdelta/models.py` | Count VAE, conditional change network, relative decoding |
| `src/latentdelta/training.py` | Two-stage losses, balanced sampling, coverage |
| `src/latentdelta/inference.py` | Prediction and validation/test diagnostics |
| `src/latentdelta/cli.py` | Command-line entry points |
| `configs/` | Model, optimizer, loss, device, and path settings |
| `examples/` | Artificial data generator and optional Slurm script |
| `tests/` | Workflow, masks, gradients, leakage, and invalid-input checks |
| `docs/` | Method, data specification, validation, references |

Tune VAE dimensions, widths, KL weight, learning rates, group sizes, training budgets, and response loss weights on heldout validation families. Optional common-component subtraction, L1 change regularization, and consistency L2 all default to zero — enable them only after validation says so. The default seed is 42. For clusters, see [examples/train.slurm](examples/train.slurm).

## Validation and limitations

Automated CPU tests cover the full workflow and output depths, family leakage, masks, gradients through a frozen decoder, rejection of response-labelled adaptation cells, auxiliary reconstruction, and the optional regularizers. An installed wheel has also completed the artificial workflow outside the source directory. See [validation scope](docs/VALIDATION.md).

A negative-binomial VAE with unpaired population losses cannot identify a unique causal response for an individual cell, and good background reconstruction does not guarantee a correct response direction in a new context. The artificial example implies no biological benchmark performance and no universal accuracy claim. Evaluate on your own heldout data, and always compare against the identity baseline.

## FAQ

**Can I use normalized expression?** No. The negative-binomial objective expects raw counts. Obtain them from the provider, or design and validate an explicit alternative — do not pass normalized values off as counts.

**Some genes were not assayed.** Supply measurement masks. Each context/batch must use one consistent panel, and a query with a different gene axis is rejected.

**Can I predict an unseen target?** No. This implementation supports known targets in new cellular backgrounds.

**Why am I running out of memory?** Lower `vae.batch`, `response.cells_per_group`, `response.groups_per_update`, or the network widths. Sparse input lives in host RAM and energy distance is quadratic in the population batch. This is not a disk-streaming trainer for arbitrary atlas sizes.

**Is this a diffusion sampler?** No. The conditional network predicts a latent change directly, supervised by unpaired expression distributions.

**Can I resume from a checkpoint?** Automatic resume is not implemented. Use fresh run directories, and load only checkpoints you produced yourself.

## Citation

If LatentDelta is useful in your work, cite it via [CITATION.cff](CITATION.cff). The methodological references it builds on are listed in [docs/REFERENCES.md](docs/REFERENCES.md).

## License

MIT — see [LICENSE](LICENSE). No data, pretrained weights, or embeddings are bundled; obtain any external resource under its own terms. Dependencies keep their respective licenses; details in [references and licensing](docs/REFERENCES.md).

## Acknowledgements

Developed for the 2026 Virtual Cell Challenge. The architecture builds on variational autoencoders for count data and on prior work in single-cell perturbation modeling — see [docs/REFERENCES.md](docs/REFERENCES.md).
