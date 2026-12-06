# Contributing

Thanks for your interest! This repository is a personal learning portfolio from the
Tuwaiq Academy AI Model Development & Building Bootcamp, but feedback and suggestions are welcome.

## How to contribute

1. **Open an issue first** — describe the bug, the idea, or the question.
2. **Fork** the repository and create a branch: `git checkout -b fix/short-description`.
3. Keep each project **self-contained** inside its own folder (`features.py`, `train.py`, `project.ipynb`, `results/`).
4. **Reproducibility:** keep `SEED = 42`, tune on the training split only, and never use the holdout set for model selection.
5. Do **not** commit fitted models (`*.joblib`) or customer-level predictions — they are ignored by `.gitignore`.
6. Open a **Pull Request** and fill in the template.

## Code style

- Python 3.11+ (developed with 3.13).
- Clear function names and short docstrings.
- Run the training script end-to-end before submitting:

```bash
python train.py --task classification --n-iter 4
```
