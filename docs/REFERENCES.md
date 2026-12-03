# References and licensing

LatentDelta combines a negative-binomial variational autoencoder, a conditional residual network, relative decoding, and unpaired population supervision. Related literature provides background for representation learning and single-cell response prediction:

- Kingma & Welling. *Auto-Encoding Variational Bayes*. https://arxiv.org/abs/1312.6114
- Lotfollahi et al. *scGen predicts single-cell perturbation responses*. Nature Methods (2019). https://doi.org/10.1038/s41592-019-0494-8

These references do not imply that the package bundles their implementations or pretrained models. The response network predicts a conditional change directly; it does not implement a diffusion sampler.

## Software and resource terms

The MIT license in this repository applies to its own source. NumPy, SciPy, pandas, PyTorch, PyYAML, and optional AnnData are installed dependencies governed by their respective licenses; their source is not vendored here.

The package distributes no biological data, pretrained weights, or perturbation embeddings. Users must obtain any external resources under the provider's terms and cite the corresponding sources. An embedding's acceptance by the input schema does not grant permission to redistribute it.

Use `CITATION.cff` to cite this software. Before publication, maintainers should confirm copyright ownership, agree the author list, and fill the repository URL.
