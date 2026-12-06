<p align="center">
  <img src="assets/banner.svg" alt="AI Model Development & Building Bootcamp — Tuwaiq Academy" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/pandas-2.2-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/NumPy-2.3-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT">
</p>

<p align="center">
  Hands-on machine learning projects built during the <b>AI Model Development &amp; Building Bootcamp</b> at <b>Tuwaiq Academy</b> —<br>
  from raw, messy transactions to tuned, cross-validated and honestly evaluated models.
</p>

---

## 📑 Table of Contents

- [Projects](#-projects)
- [At a Glance](#-at-a-glance)
- [ML Workflow](#-ml-workflow)
- [Results](#-results)
- [Quick Start](#-quick-start)
- [Repository Structure](#-repository-structure)
- [Skills Demonstrated](#-skills-demonstrated)
- [Author](#-author)

---

## 🚀 Projects

| # | Project | Task | Question | Models | Best result (holdout) |
|:-:|---|---|---|:-:|---|
| 1 | [**Customer Spending — Classification**](Supervised-Learning/customer-spending-classification/) | Binary classification | Will a customer spend **more than SAR 250** in October? | 7 | F1 **0.725** · ROC-AUC **0.803** (Decision Tree) |
| 2 | [**Customer Spending — Regression**](Supervised-Learning/customer-spending-regression/) | Regression | **How much** (SAR) will a customer spend in October? | 6 | MAE **257.6 SAR** (SVR) vs 305.8 baseline |

Both projects use June–September 2026 purchase history to predict October behaviour for the same customer base.

## 📊 At a Glance

<table>
  <tr>
    <td align="center"><h3>420</h3>customers</td>
    <td align="center"><h3>4,887</h3>raw transactions</td>
    <td align="center"><h3>16</h3>engineered features</td>
    <td align="center"><h3>13</h3>algorithms</td>
    <td align="center"><h3>416</h3>tuned configurations</td>
    <td align="center"><h3>5-fold</h3>cross-validation</td>
  </tr>
</table>

## 🔁 ML Workflow

```mermaid
flowchart LR
    A[Raw CSVs<br/>profiles + transactions] --> B[Data cleaning<br/>duplicates · conflicts · invalid rows]
    B --> C[Feature engineering<br/>16 RFM-style features]
    C --> D[80/20 stratified split<br/>holdout locked away]
    D --> E[Pipeline per fold<br/>impute → SelectKBest → scale]
    E --> F[Hyperparameter search<br/>5-fold CV]
    F --> G[Select winner by CV only]
    G --> H[Final evaluation<br/>on untouched holdout]
```

**Leakage prevention by design:** October transactions are never used as features, customer IDs are never predictors, and imputation, feature selection and scaling are fitted *inside* each CV fold.

## 🏆 Results

### Classification — high-spender prediction

| Model | CV F1 | Test F1 | Recall | ROC-AUC |
|---|:-:|:-:|:-:|:-:|
| Gaussian Naive Bayes *(selected by CV)* | **0.688** | 0.644 | 0.707 | 0.702 |
| Decision Tree | 0.687 | **0.725** | **0.805** | **0.803** |
| Random Forest | 0.644 | 0.707 | 0.707 | 0.779 |
| Dummy baseline | — | 0.000 | 0.000 | 0.500 |

<p align="center">
  <img src="Supervised-Learning/customer-spending-classification/results/images/roc_curves.png" width="48%" alt="ROC curves">
  <img src="Supervised-Learning/customer-spending-classification/results/images/model_comparison.png" width="48%" alt="Classification model comparison">
</p>

### Regression — October spend (SAR)

| Model | CV MAE | Test MAE | RMSE | R² |
|---|:-:|:-:|:-:|:-:|
| SVR *(selected by CV)* | **229.3** | **257.6** | 415.5 | 0.250 |
| Gradient Boosting | 235.0 | 263.5 | 422.0 | 0.226 |
| Linear Regression | 245.5 | 262.6 | **390.4** | **0.338** |
| Dummy baseline | — | 305.8 | 502.8 | -0.098 |

<p align="center">
  <img src="Supervised-Learning/customer-spending-regression/results/images/actual_vs_predicted.png" width="48%" alt="Actual vs predicted">
  <img src="Supervised-Learning/customer-spending-regression/results/images/model_comparison.png" width="48%" alt="Regression model comparison">
</p>

> **Honest evaluation:** the winner is chosen by cross-validation only; the holdout is reported, never used to re-pick the model. Full tables, tuned hyperparameters and limitations are in each project's README.

## ⚡ Quick Start

```bash
# 1. Clone
git clone https://github.com/HassaanA1/AI-Model-Development-and-Building-Bootcamp-Tuwaiq.git
cd AI-Model-Development-and-Building-Bootcamp-Tuwaiq/Supervised-Learning/customer-spending-classification

# 2. Environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Train & evaluate (writes metrics and plots to results/)
python train.py --task classification --n-iter 32 --n-jobs 4

# 4. Explore the analysis
jupyter notebook project.ipynb
```

For the regression project, `cd` into `customer-spending-regression` and use `--task regression`.

## 🗂️ Repository Structure

```text
.
├── Supervised-Learning/
│   ├── customer-spending-classification/
│   │   ├── data/              # raw CSVs + data dictionary
│   │   ├── results/           # metrics (CSV/JSON) and plots
│   │   ├── features.py        # cleaning & feature engineering
│   │   ├── train.py           # pipelines, tuning, evaluation
│   │   ├── project.ipynb      # guided analysis notebook
│   │   └── README.md
│   └── customer-spending-regression/   # same layout
├── assets/                    # README graphics
├── .github/                   # issue & PR templates
├── CONTRIBUTING.md
└── LICENSE
```

## 🧠 Skills Demonstrated

| Area | Skills |
|---|---|
| **Data** | EDA · data cleaning · data-quality auditing · feature engineering (RFM, trends, channel & category mix) |
| **Modeling** | Linear/Logistic Regression · KNN · Decision Tree · Random Forest · Gradient Boosting · SVM · Naive Bayes |
| **Validation** | scikit-learn Pipelines · fold-local feature selection · Randomized/Grid search · Stratified K-Fold · leakage prevention |
| **Evaluation** | MAE · RMSE · R² · Accuracy · Precision · Recall · F1 · ROC-AUC · baseline comparison |
| **Tooling** | Python · pandas · NumPy · scikit-learn · Matplotlib · Jupyter · Git & GitHub |

## 👤 Author

**Hassaan Masmali**
Participant — AI Model Development & Building Bootcamp, Tuwaiq Academy

[![GitHub](https://img.shields.io/badge/GitHub-HassaanA1-181717?logo=github)](https://github.com/HassaanA1)

---

<p align="center">
  Licensed under the <a href="LICENSE">MIT License</a> · ⭐ Star the repo if you find it useful
</p>
