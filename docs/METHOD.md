# Method and implementation contract

## State representation

For measured mask m, raw counts x are converted to `u = log1p(10000·x·m / sum(x·m))`.
The encoder reads concatenated `[u·m, m]`; each hidden layer is Linear → LayerNorm → SiLU → Dropout. Two heads produce μ and clipped log variance (−12 to 8). Defaults: widths 1024/512, latent size 128, dropout 0.1. The reversed-width decoder produces positive gene rates (softplus), masked and normalized to sum one. Per-gene NB dispersion is learned.

The VAE objective is mean measured-gene NB negative log likelihood plus `α·KL / measured_gene_count`. KL sums latent coordinates. α warms to 0.1 over the first 10% of the configured epoch budget. Internal reconstruction validation uses deterministic encoder μ, no dropout, and selects the lowest NB reconstruction. AdamW, gradient clip 10, default learning rate 3e−4. Optional auxiliary controls add their own weighted reconstruction minibatch. No auxiliary or heldout response labels enter gradients.

## Conditional response

Use the frozen encoder μ. Standardize it by training latent mean/std (std floor 0.001). A unit-normalized perturbation feature vector passes through feature_dimension→256→128; feature_dimension is inferred from user-supplied descriptors. Concatenate with a learned 32-dimensional target ID (20% unknown-ID dropout), then concatenate with the cell latent vector. Project to width 512; apply four residual MLP blocks (LayerNorm → Linear → SiLU → Linear); output a latent change. Output weights/bias start at zero.

The predicted change is in standardized latent coordinates. Multiply by training latent std before decoding:

`u_pred = max(0, u + decode(z + std·Δ) − decode(z)) · m`.

Exponentiate with `expm1`, mask, and rescale to the observed input cell depth. This relative output cancels background reconstruction error when Δ=0. The VAE weights remain frozen, but decoder operations remain differentiable with respect to Δ.

## Unpaired response supervision

Compare a batch of predicted cells with an independently sampled response batch from the same training context, library, and target. There is no random one-to-one biological pairing.

| Term | Exact implementation |
|---|---|
| Pseudobulk | `mean((pb(pred)−pb(real))²)` on measured genes, `pb(x)=log1p(50000·sum_cells(x)/sum_all(x))`; divide by fixed training split-half noise floor |
| Fold-change | Per-cell normalize to 1e6 then average. Compute log2 fold changes against the input controls with pseudocount 0.1. Sum `abs(predLFC−realLFC)·abs(realLFC)`; divide by `sum(realLFC²)+0.01` |
| Wrong-target contrastive | Cosine similarity of predicted pseudobulk change to up to 31 other target effects from the same training context/library plus the correct effect; temperature 0.1; cross-entropy divided by log(number of choices) |
| Distribution | Biased energy V-statistic `(2 mean distance(X,Y) − mean distance(X,X) − mean distance(Y,Y))/sqrt(measured_genes)`; divide by fixed training split-half noise floor |
| Change penalty | Mean squared standardized latent Δ |

Weights: 1, 0.5, 0.5, 0.1, 0.01, respectively. Noise floors are medians over up to 256 training response groups split into independent halves, with floor 1e−4. They are frozen before response training. Optional L1 penalizes output change magnitude; optional L2 penalizes changes under a small input-expression perturbation. Both default to zero; tune their weights on validation families before enabling them.

AdamW lr 3e−4, weight decay 1e−4, 5% linear warmup then cosine decay to 10%, gradient clip 1. Each update combines eight context/target groups of up to 128 cells. Alternate coverage tickets with equal family/target sampling. After 40k updates, extend only if needed to visit every eligible training cell. This prevents a small nominal budget being mistaken for full-data coverage.

## Scope and assumptions

The encoder and response network have configurable gene axes, latent dimensions, and perturbation feature dimensions. Input is sparse raw counts with explicit biological splits; a random within-training reconstruction holdout selects VAE weights. Optional normal-only auxiliary cells can improve representation fitting, but using cells from heldout contexts must be disclosed as transductive adaptation.

The response network predicts a change in one forward pass. It uses neither an artificial forward-noising process nor a reverse diffusion sampler. Population losses do not identify a unique causal change for an individual cell, and they do not guarantee transfer to a new context. The method supports known perturbations in new backgrounds; unseen perturbations are rejected.

Training uses float32 operations. CPU and GPU numerical trajectories can differ. No pretrained weights, gene descriptors, or biological data are needed to run the synthetic example; real use requires the user's own appropriately licensed data and perturbation descriptors.
