# Data preparation

The repository consumes **raw count data**, aligned metadata, a common gene axis, and numeric perturbation descriptors. It includes no dataset or model download.

1. Remove low-quality cells using thresholds appropriate to your assay (e.g. too few detected genes, excessive mitochondrial fraction, known doublets). Record your thresholds and source accessions. No universal biological QC threshold is silently applied.
2. Resolve gene identifiers and aggregate duplicate gene columns explicitly. Choose a fixed gene axis. Retain sparse raw counts; do not call log normalization before writing `counts.npz`. All measured genes may be used; there is no mandatory 2,000-HVG restriction.
3. Assign `context` (cell background), `family` (related contexts/donors to hold together), `batch` (matched experimental library), and `perturbation` (a single canonical target label). Resolve guides/multiplets upstream using a documented rule; the model does not infer these labels.
4. Split complete families into `train`, `val`, and `test`. Train on train responses; tune using val responses; score test once after freezing choices. Cells must have unique `cell_id`. Related families may not cross supervised roles by default.
5. Optionally add normal-only `adapt` rows. Set `vae.use_adapt_controls: true` and the reconstruction weight only after choosing this policy on validation. Putting external test controls here is transductive training and must be disclosed. The command never automatically reads val/test controls for reconstruction. Never put test responses in adapt. A cell must occur once in the combined matrix.
6. Write the files below and run `latentdelta prepare`. It validates dimensions, finite integer counts, zero libraries, measurement masks, unique genes/targets, family roles, and matched group sizes. It records input hashes and the list of eligible groups. Counts remain sparse; normalization happens inside model minibatches.

## Minimal writer

```python
from pathlib import Path
import numpy as np
from scipy import sparse

out = Path('data/input')
out.mkdir(parents=True)
sparse.save_npz(out / 'counts.npz', sparse.csr_matrix(raw_counts))
# metadata must have exactly one row per raw_counts row, in identical order.
metadata.to_csv(out / 'obs.csv', index=False)
(out / 'genes.txt').write_text('\n'.join(gene_names) + '\n')
np.savez_compressed(out / 'features.npz',
                    targets=np.asarray(target_names, dtype=str),
                    features=np.asarray(target_descriptors, dtype=np.float32))
```

`obs.csv`: strings in `cell_id,context,family,batch,perturbation,split`. Context/batch combinations in a role must contain both controls and eligible responses. Different gene panels require different batch labels. Missing measured genes use zero counts **and** mask zero. If `masks.npz` is omitted all genes are assumed measured. For an explicit mask use binary CSR of the same shape; nonzero counts outside the mask are rejected. Structural missingness is not biological sparsity.

`features.npz`: no pickle; `targets` is a unique Unicode string array, `features` is finite nonzero 2-D float data with one row per target. Preserve the descriptors' meaning across runs. Every target must have train responses; descriptors alone do not make unseen-target extrapolation validated. Descriptors may be numeric gene embeddings or one-hot target vectors. Obtain any external embeddings under their own license; none are bundled. One-hot vectors provide a simple baseline, but do not encode biological similarity between targets.

## H5AD input

Install the `h5ad` extra. The optional helper only converts formats; you must first create the required metadata roles and choose the layer containing raw counts:

```python
from latentdelta.data import from_h5ad
from_h5ad('my_counts.h5ad', 'data/input', layer='counts',
          column_map={'cell_line': 'context', 'donor_family': 'family',
                      'library': 'batch', 'target': 'perturbation'})
# Provide split in adata.obs, then write features.npz separately.
# If panels differ, also write masks.npz as described above.
```

The helper assigns cell IDs from `obs_names`. It does not download data, guess missing metadata, construct target embeddings, or silently normalize counts.

## New query data

The prediction CLI needs `counts.npz`, `genes.txt`, optional mask and metadata. Query rows are normal cells only. The gene list must exactly match the checkpoint. Export preserves input cell order and measured-gene depths; it does not enforce integer values. Unknown targets are rejected.

## Evaluation meaning

The diagnostics compare matched unpaired populations. They cap cells per group using a fixed RNG seed, record the cap, then average groups within context and contexts equally. Outputs are mean-expression MSE, fold-change MAE, energy distance, and an identity baseline; all are lower-is-better. They measure complementary properties and are not combined into a single overall score. They do not compute differentially expressed gene sets or significance tests. Preserve biological replicates where available; counting cells does not manufacture independent experiments.
