# Reproducibility and Verification

## Repository contents

The repository includes an executed end-to-end analysis notebook, a seven-experiment command-line benchmark, shared computational functions, an automated public data downloader, environment specifications, smoke and numerical parity tests, and full-resolution figures and numerical outputs under `results/`.

Supporting outputs include split manifests, selected genes, model configurations, cluster assignments, confusion tables, and neural network training traces. Inline notebook figures are compressed for browser viewing, with full-resolution versions available separately.

Raw expression data, original GEO annotation files, cached latent representations, model checkpoints, and local computational environments are excluded. Required datasets can be obtained through the documented data acquisition workflow.

## Computational verification

| Check | Result |
|---|---|
| Data acquisition | Fresh downloads of all three source files succeeded and matched recorded checksums. The H5AD also matched the published Zenodo MD5. |
| Environment | Verified using Python 3.11.11 on Apple Silicon macOS. Package versions matched the specified environment, and `pip check` reported no broken requirements. |
| Smoke testing | Synthetic data splitting, highly variable gene isolation, sample ordering, model dimensions, controls, evaluation metrics, and real-source checks passed. |
| Notebook execution | The complete notebook was rerun in a clean Jupyter kernel from source data with embedding caching disabled. |
| Numerical parity | Data splits and selected genes matched exactly. Primary numerical tables matched within a tolerance of 1e-6, and all six latent arrays matched the development reference. |
| Cached execution | A separate clean kernel successfully loaded and verified both regenerated embedding caches without retraining. |
| Command-line execution | The packaged one-fold pilot completed successfully in a separate output directory. The full packaged CLI was not independently rerun. |
| Repository audit | Figures, embedded previews, local Markdown rendering, relative links, portable paths, and file sizes were reviewed. |

## Reproducibility limitations

The benchmark was verified in an existing Python environment on Apple Silicon macOS using CPU execution. A fresh dependency installation and execution on Linux, WSL2, or GPU-based environments were not independently tested.

Numerical results may vary across hardware platforms, operating systems, and computational library versions.

## Data provenance

Dataset sources, acquisition instructions, integrity checks, and redistribution considerations are documented in [Data acquisition and provenance](../data/README.md).
