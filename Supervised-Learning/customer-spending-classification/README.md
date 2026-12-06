# Customer Spending | Classification

Supervised learning bootcamp project comparing 7 algorithms with reproducible feature engineering and tuning.

## Problem statement
Predict **Whether October net customer spending exceeds SAR 250 (1=yes, 0=no)** before October 2026, using customer history from June–September 2026.

## Dataset description
Two related CSV tables supplied for the bootcamp: 420 customer profiles (11 fields) and 4,887 transactions (13 fields). The join key is `customer_id`. After cleaning, 4,821 transactions remain: 3,781 historical and 1,040 October. All 420 profiles are retained, including 50 customers with zero observed October net spending; 203 customers exceed SAR 250. Data sharing rights have not been verified; raw files are excluded.

## Exploratory data analysis
Training-only feature summaries, correlations and target distribution are exported in `results/`. The maximum absolute pairwise training-feature Pearson correlation was 0.799. The customer sample is small and spending is right-skewed.

![Target distribution](results/images/target_distribution.png)

![Feature correlations](results/images/feature_correlation.png)

## Data preprocessing
- Standardize dates (ISO, YYYY/MM/DD, and DD/MM/YYYY) and categorical text (strip, lowercase); missing transaction categories become `unknown`.
- Remove 17 exact duplicate rows, quarantine all 18 rows belonging to 9 conflicting transaction IDs, drop 20 missing/unparseable order dates and 11 invalid quantity or financial records (sequential counts).
- Define net spend as `max(0, subtotal - discount + shipping - refund)`; cancelled orders contribute zero. 92 non-cancelled negative residuals are floored. This is an analytical convention, not a verified accounting policy.
- Retain two unusually high historical subtotals rather than invent corrections. Median paid-order value is used instead of mean order value to limit their influence.
- Customer IDs are join keys, never predictors. The registration date is used to calculate historical tenure. Other profile attributes are excluded because the snapshot date is unknown. Missing numeric values are median-imputed inside each training fold.
- Do not use October transactions as features. The original transaction date is assumed to represent information availability; refund/status update timestamps were not provided.

## Feature engineering
16 candidate features represent frequency, monetary value, recency, purchasing consistency, promotion, channel, and category preferences without adding multiple copies of the same aggregate. Fold-local feature selection chooses the useful subset for each model.

| Feature | Definition |
|---|---|
| `tenure_days` | Days since registration as of October 1; invalid/missing dates imputed. |
| `order_count` | Number of historical orders, including cancellations. |
| `median_net_order` | Median positive net value per paid order; robust to historical price spikes. |
| `recency_days` | Days since latest positive paid order; 123 for no observed purchase. |
| `active_months` | Number of months with a positive paid order. |
| `mean_quantity` | Average units per positive paid order. |
| `discount_rate` | Total historical discount divided by total historical subtotal. |
| `return_rate` | Share of historical orders returned. |
| `cancel_rate` | Share of historical orders cancelled. |
| `promo_rate` | Share of historical orders with a known promotion. |
| `app_share` | Share of orders on the app. |
| `electronics_share` | Share of orders in electronics category. |
| `bnpl_share` | Share of orders with buy-now-pay-later payment. |
| `category_diversity` | Number of known distinct categories among paid orders. |
| `recent_spend_change` | Difference of log1p spending in Aug–Sep versus Jun–Jul. |
| `monthly_spend_cv` | Population standard deviation of four monthly spending totals divided by their mean. |

## Model implementation and hyperparameter tuning
One observation per customer; 336 training customers and 84 held-out customers, random seed 42, shared split stratified by high-spender status. Five-fold StratifiedKFold on training only. The pipeline fits imputation, univariate SelectKBest (f_classif; k=5,8,12,all), and scaling where appropriate separately within every fold. Search uses 32 randomized configurations per model except exhaustive grids for Gaussian Naive Bayes. The native class prediction threshold is used; ROC-AUC is calculated using continuous scores, including SVC decision scores. Selection is based on maximum CV F1, not the holdout. All model holdout metrics are reported. CV standard deviation and training scores are saved. No global hyperparameter optimum or statistically significant winner is claimed.

## Model comparison
| Model                        |   CV_F1 |   CV_SD |   Accuracy |   Precision |   Recall |    F1 |   ROC_AUC |
|:-----------------------------|--------:|--------:|-----------:|------------:|---------:|------:|----------:|
| Gaussian Naive Bayes         |   0.688 |   0.037 |      0.619 |       0.592 |    0.707 | 0.644 |     0.702 |
| Decision Tree Classifier     |   0.687 |   0.049 |      0.702 |       0.660 |    0.805 | 0.725 |     0.803 |
| KNN Classifier               |   0.670 |   0.044 |      0.631 |       0.619 |    0.634 | 0.627 |     0.679 |
| SVC                          |   0.669 |   0.040 |      0.631 |       0.619 |    0.634 | 0.627 |     0.706 |
| Logistic Regression          |   0.658 |   0.018 |      0.643 |       0.617 |    0.707 | 0.659 |     0.699 |
| Random Forest Classifier     |   0.644 |   0.053 |      0.714 |       0.707 |    0.707 | 0.707 |     0.779 |
| Gradient Boosting Classifier |   0.641 |   0.078 |      0.619 |       0.615 |    0.585 | 0.600 |     0.708 |

Dummy baseline (holdout): Accuracy: 0.512; Precision: 0.000; Recall: 0.000; F1: 0.000; ROC_AUC: 0.500; TN: 43.000; FP: 0.000; FN: 41.000; TP: 0.000.

![Model comparison](results/images/model_comparison.png)

## Best model
**Gaussian Naive Bayes**. Gaussian Naive Bayes achieved the highest mean validation F1 (0.688) among the tested configurations. On the holdout, the selected model achieved F1 0.644, recall 0.707 and ROC-AUC 0.702. Highest holdout accuracy was 0.714 (Random Forest Classifier); accuracy is not the selection objective. Any explanation of relative performance is a hypothesis, not proof.

Selected features (8): `order_count`, `median_net_order`, `recency_days`, `active_months`, `mean_quantity`, `discount_rate`, `category_diversity`, `monthly_spend_cv`.

| Hyperparameter | Selected value |
|---|---|
| `model__var_smoothing` | `0.1` |
| `select__k` | `8` |

## Evaluation results
![roc curves](results/images/roc_curves.png)

![confusion matrices](results/images/confusion_matrices.png)

## Conclusion and limitations
Decision Tree is essentially tied on CV F1 (0.687 vs 0.688) and has the highest holdout F1, recall and ROC-AUC. Random Forest has the highest holdout accuracy and precision. The decision tree is a strong candidate for a new independent validation, but the current holdout should not be reused to select it. Gaussian Naive Bayes assumes conditional independence; the observed feature correlations mean this assumption may not hold.

Gaussian Naive Bayes achieved the highest mean validation F1 (0.688) among the tested configurations. On the holdout, the selected model achieved F1 0.644, recall 0.707 and ROC-AUC 0.702. Highest holdout accuracy was 0.714 (Random Forest Classifier); accuracy is not the selection objective. Any explanation of relative performance is a hypothesis, not proof.

Results apply only to a customer holdout for October 2026, not a future-month temporal holdout. The files do not establish when order status/refunds were recorded or when profile attributes were captured; future production validation requires as-of snapshots. Excluded October records or unknown dates can understate observed spending. Feature shortlist and target definition are analytical choices; full-data summaries were inspected during initial exploration, so the holdout is independent of automated tuning but not a pristine external validation. Validation scores are estimates, and the winner is conditional on the search space and objective. Both projects use the same two linked tables; confirm with the instructor if two distinct datasets are mandated.

## How to run
Python 3.13 was used. Download the bootcamp CSVs privately and rename as documented in `data/README.md`. From repository root:

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -r requirements.txt
python train.py --task classification --data-dir data --out-dir results --n-iter 32 --n-jobs 4
jupyter notebook project.ipynb
```

The notebook includes saved aggregate results; set `RETRAIN=True` to rerun the full search. The script also creates a private fitted model and customer-level predictions, excluded from Git.

## Repository structure
- `project.ipynb`: guided analysis with saved results
- `features.py`: data cleaning and feature engineering
- `train.py`: model definitions, tuning, evaluation and plots
- `results/`: aggregate metrics, all search configurations, plots and feature lists
- `data/README.md`: private input data instructions

## References
- [scikit-learn: Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html)
- [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Hyperparameter tuning](https://scikit-learn.org/stable/modules/grid_search.html)
- [GitHub README documentation](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes)
