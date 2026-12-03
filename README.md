# LatentDelta

![LatentDelta model overview](latentdelta_github_cover_2560x1280.png)

**Predict cellular responses to known perturbations in new cellular backgrounds.** LatentDelta combines a count variational autoencoder (VAE) with a conditional network that predicts a latent change for each normal input cell. Training uses unpaired normal and perturbed cell populations, so individually matched before/after cells are not required.

Supply your own count matrix, cell metadata, and numeric perturbation descriptors. The package provides data validation, two-stage training, evaluation, and prediction export. It includes no biological datasets, pretrained weights, or external embeddings.

## How it works

```text
normal cell counts + measured-gene mask
  → normalize and log-transform → VAE encoder mean z
  → standardize z + perturbation descriptors + target ID
  → conditional residual network → per-cell latent change Δ
  → shared decoder evaluates z + std·Δ and z
  → observed log expression + decoded difference
  → nonnegative expression → restore input cell library size
```

1. **Learn cell states.** Train a negative-binomial VAE using count reconstruction and KL regularization. An internal reconstruction holdout within training families selects the weights. An optional auxiliary pool of normal cells contributes weighted reconstruction.
2. **Learn responses.** Freeze the VAE and train the conditional change network. Supervision compares predicted and observed populations using mean expression, fold changes, wrong-target contrastive loss, and energy distance, with a change-size penalty. No true single-cell change labels are assumed.

Relative decoding preserves the observed normal background when the predicted change is zero. Response prediction is a direct forward pass. See [the method and losses](docs/METHOD.md), [data preparation](docs/DATA.md), and [references and licensing](docs/REFERENCES.md).

## Install

Python 3.10+; Python 3.11 is tested. A CPU is sufficient for the artificial example. A CUDA GPU is recommended for realistic gene axes and population training.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
```

Alternatively: `conda env create -f environment.yml`, then `conda activate latentdelta`. For CUDA, install a compatible PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) before installing this package. Optional H5AD support: `python -m pip install -e '.[h5ad]'`.

## Quick start

From the repository root, run the complete CPU example:

```bash
bash scripts/smoke.sh outputs/demo
python -m pytest -q
```

The script generates small artificial populations, preprocesses them, trains both networks, evaluates validation and test groups, and exports predictions. It downloads no data. Its short training budget tests software behavior; its results are not evidence of biological accuracy.

The same steps can be run separately:

```bash
python examples/make_synthetic.py --output outputs/demo_manual
latentdelta run --config outputs/demo_manual/config.yaml
latentdelta evaluate --config outputs/demo_manual/config.yaml --split val --output outputs/demo_manual/validation
latentdelta evaluate --config outputs/demo_manual/config.yaml --split test --output outputs/demo_manual/test
latentdelta predict --config outputs/demo_manual/config.yaml --query outputs/demo_manual/query \
  --target target_a --output outputs/demo_manual/prediction
```

Use a fresh destination for each run. Prepared data, export directories, and fitted models are protected against accidental overwrite. Paths passed on the command line are shell paths; paths **inside YAML** are relative to the YAML file.

## Prepare your data

Provide a directory with:

```text
input/
  counts.npz       # SciPy CSR, cells × genes; raw nonnegative integer counts
  obs.csv          # one metadata row per count-matrix row
  genes.txt        # unique gene names in matrix-column order
  features.npz     # Unicode `targets`, float `features` [targets, dimensions]
  masks.npz        # optional binary CSR; 1 = measured gene
```

Required metadata columns:

```csv
cell_id,context,family,batch,perturbation,split
cell_001,line_A,family_A,library_1,non-targeting,train
cell_002,line_A,family_A,library_1,GENE_A,train
cell_003,line_B,family_B,library_2,non-targeting,val
cell_004,line_B,family_B,library_2,GENE_A,val
```

`context` identifies a cell background; `family` groups related backgrounds or donors that must remain together across train/val/test; `batch` identifies a matched experimental library. Each response group needs controls in the same context, batch, and split. The default minimum is 32 cells per group. Every requested target needs training responses: descriptors alone do not enable unseen-target prediction.

Keep raw counts, not normalized or log-transformed values. Unmeasured genes require mask zero; they are not measured zeros. Choose assay-appropriate quality filters before writing the data. Numeric target descriptors can be gene embeddings obtained under suitable terms or one-hot vectors for a simple baseline. Feature dimensions are inferred from the supplied array.

Optional `split=adapt` rows must contain only normal controls. Enable `vae.use_adapt_controls` to use them for reconstruction. Disclose use of controls from heldout contexts as transductive adaptation. No val/test expression is automatically used for training. See [DATA.md](docs/DATA.md) for the full schema, masks, QC guidance, and H5AD conversion.

## Train, validate, and test

Copy `configs/default.yaml` to `configs/my_run.yaml`. Set `data.input`, `data.prepared`, and `run.output`. Choose `run.device: cpu`, `cuda`, or `auto`.

```bash
latentdelta prepare --config configs/my_run.yaml
latentdelta train-vae --config configs/my_run.yaml
latentdelta train-response --config configs/my_run.yaml
latentdelta evaluate --config configs/my_run.yaml --split val --output outputs/my_run/val
# Freeze hyperparameters before inspecting test results.
latentdelta evaluate --config configs/my_run.yaml --split test --output outputs/my_run/test
```

`latentdelta run --config configs/my_run.yaml` combines preprocessing and both training stages. `configs/auxiliary_controls.yaml` enables a normal-only reconstruction pool; supply `adapt` rows before using it.

VAE early stopping counts validation checks, with checks every five epochs by default. Response fitting uses 40,000 updates by default and extends training if needed to visit all eligible training controls and responses. Set budgets to fit your dataset and available compute. A complete-coverage extension can increase runtime.

Training writes `vae.pt`, a self-contained `model.pt`, training histories, coverage receipts, and loss scales. The inference bundle contains weights, gene order, target descriptors, and training latent statistics. Prediction does not require the training count matrix or a source-response library. Automatic interrupted-job resume is not implemented.

Evaluation exports context-balanced mean-expression MSE, fold-change MAE, energy distance, and an identity baseline, with per-group records and sampling limits. All four diagnostics are lower-is-better; the identity baseline predicts unchanged controls. These diagnostics assess complementary properties and are not combined into a single overall score.

## Predict a new background

Provide normal input cells in a query directory with `counts.npz`, `genes.txt`, optional `masks.npz`, and optional `obs.csv`. Match the trained gene order exactly.

```bash
latentdelta predict --config configs/my_run.yaml --query data/new_context \
  --target GENE_A --output outputs/my_run/GENE_A
```

Exports include `predictions.npz`, `genes.txt`, optional annotated `obs.csv`, and a model-hash receipt. Predicted values are floating-point **expected counts**, nonnegative and rescaled to each input cell's library size. They are not integer samples. Unknown targets are rejected.

## Configuration and layout

| Location | Responsibility |
|---|---|
| `src/latentdelta/data.py` | Input schema, split validation, sparse minibatches |
| `src/latentdelta/models.py` | Count VAE, conditional change network, relative decoding |
| `src/latentdelta/training.py` | Two-stage losses, balanced sampling, coverage |
| `src/latentdelta/inference.py` | Prediction and validation/test diagnostics |
| `src/latentdelta/cli.py` | Command-line entry points |
| `configs/` | Model, optimizer, loss, device, and path settings |
| `examples/` | Artificial data generator and optional Slurm script |
| `tests/` | Workflow, masks, gradients, leakage, and invalid-input checks |
| `docs/` | Method, data specification, validation, and references |

Tune VAE dimensions, widths, KL weight, learning rates, group sizes, training budgets, and response loss weights on heldout validation families. Optional common-component subtraction, L1 change regularization, and consistency L2 default to zero; enable them only after validation. The reproducible default random seed is 42. Optional cluster entry: [examples/train.slurm](examples/train.slurm).

## Validation and limitations

The software has CPU workflow and invariant tests, including family leakage checks, frozen-decoder gradients, auxiliary reconstruction, and optional regularizers. An installed wheel has also completed the artificial workflow outside the source directory. See [validation scope](docs/VALIDATION.md).

Unpaired population losses cannot identify a unique causal response for each cell. Good background reconstruction does not guarantee correct response direction in a new context. No biological benchmark performance or universal accuracy claim is implied by the artificial example. Evaluate on your own heldout data and compare with the identity baseline.

## FAQ

- **Can I use normalized expression?** The negative-binomial objective expects raw counts. Obtain them from the provider or design and validate an explicit alternative; do not treat normalized values as counts.
- **Some genes were not assayed.** Supply measurement masks. One context/batch must use a consistent panel. A different query gene axis is rejected.
- **Can I predict an unseen target?** No. This implementation supports known targets in new cellular backgrounds.
- **Why am I running out of memory?** Reduce `vae.batch`, `response.cells_per_group`, `response.groups_per_update`, or network widths. Sparse input resides in host RAM; energy distance has quadratic population-batch cost. Training reference effects also consume memory. This is not a disk-streaming trainer for arbitrary atlas sizes.
- **Is this a diffusion sampler?** No. The conditional network predicts a latent change directly, supervised by unpaired expression distributions.
- **Can I resume from a checkpoint?** Automatic resume is not implemented. Use fresh run directories, and load only trusted checkpoints.

## License and citation

The implementation is MIT licensed. Data, pretrained weights, and embeddings are not bundled; obtain them under their own terms. Dependencies retain their respective licenses. See [references and licensing](docs/REFERENCES.md) and [CITATION.cff](CITATION.cff).
