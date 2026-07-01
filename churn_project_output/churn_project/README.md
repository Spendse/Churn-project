# Customer Churn Prediction

Binary classification pipeline predicting telecom customer churn, with
in-depth EDA on churn drivers and a reproducible preprocessing pipeline.

## Project Structure
```
churn_project/
├── 01_generate_data.py      # Synthetic Telco-style dataset (7,043 customers)
├── 02_eda.py                 # EDA: churn drivers, distributions, correlations
├── 03_model_pipeline.py      # Preprocessing → SMOTE → LogReg + RF → evaluation
├── data/telco_churn.csv
├── plots/                    # All generated charts
└── outputs/model_results_summary.csv
```

## Dataset
No source dataset was provided, so a synthetic dataset was generated matching
the schema of the widely-used IBM Telco Customer Churn dataset (customer
demographics, account info, services, and churn label). The generator embeds
realistic relationships (e.g., month-to-month contracts + low tenure + high
monthly charges → higher churn probability) so downstream EDA and modeling
behave the way they would on the real dataset. **Swap in a real CSV** by
replacing `data/telco_churn.csv` with the same columns — everything downstream
runs unchanged.

## Methodology

**EDA** — uncovered churn drivers via correlation analysis, distribution
plots, and grouped churn rates:
- Contract type is the strongest driver: month-to-month customers churn far
  more than one/two-year contract holders
- Shorter tenure correlates strongly with churn
- Fiber optic internet and electronic check payment correlate with higher churn
- Tech support / online security subscriptions correlate with retention

**Preprocessing** — `ColumnTransformer` + `Pipeline` (scikit-learn) for
reproducibility: `StandardScaler` on numeric features, `OneHotEncoder` on
categoricals, fit only on the training split to avoid leakage.

**Class imbalance (SMOTE)** — the dataset is ~80/20 (No Churn/Churn).
`imbalanced-learn` isn't installable in this offline sandbox, so SMOTE is
implemented from scratch using `sklearn.neighbors.NearestNeighbors` —
the same nearest-neighbor interpolation algorithm from the original SMOTE
paper. Applied only to the training set, after the train/test split.

**Models** — Logistic Regression (baseline, interpretable) and Random Forest
(captures non-linear interactions), both trained on the SMOTE-balanced
training data.

**Evaluation** — F1-score and ROC-AUC (chosen over raw accuracy since the
classes are imbalanced and false negatives — missed churners — are the
costlier error for the business).

## Results

| Model               | F1-Score | ROC-AUC |
|----------------------|----------|---------|
| Logistic Regression  | 0.487    | 0.780   |
| Random Forest         | 0.512    | 0.785   |

Random Forest edges out Logistic Regression on both metrics, capturing
non-linear interactions (e.g., fiber + month-to-month + low tenure combining
to elevate risk beyond what any single factor suggests).

**Top churn drivers (Random Forest feature importance):** contract type
(month-to-month), tenure, monthly charges, fiber optic internet service, and
electronic check payment method.

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python 01_generate_data.py
python 02_eda.py
python 03_model_pipeline.py
```

## Business Takeaways
1. **Target month-to-month, low-tenure customers** with retention offers or
   contract-upgrade incentives — they're the highest-risk segment.
2. **Push tech support / online security add-ons** to fiber customers —
   these correlate with meaningfully lower churn.
3. **Electronic check payers churn more** — consider incentivizing autopay
   enrollment (bank transfer / credit card).
