"""
03_model_pipeline.py
Binary classification pipeline to predict customer churn.
- Preprocessing via sklearn Pipeline/ColumnTransformer (reproducible)
- Class imbalance handled with SMOTE (implemented manually, see smote.py,
  since imbalanced-learn isn't installable in this offline environment —
  the algorithm is faithful to the original SMOTE paper)
- Models: Logistic Regression & Random Forest
- Evaluation: F1-score, ROC-AUC, confusion matrix, ROC curve
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, roc_curve
)
from sklearn.neighbors import NearestNeighbors

RANDOM_STATE = 42
sns.set_style("whitegrid")

# ---------------------------------------------------------------
# 1. Load & clean
# ---------------------------------------------------------------
df = pd.read_csv("/home/claude/churn_project/data/telco_churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df = df.drop(columns=["customerID"])

y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn"])

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_features = [c for c in X.columns if c not in numeric_features + ["SeniorCitizen"]]
categorical_features_all = categorical_features + ["SeniorCitizen"]

# ---------------------------------------------------------------
# 2. Train / test split (stratified, before any resampling to avoid leakage)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------
# 3. Preprocessing pipeline (reproducible: fit on train, applied to test)
# ---------------------------------------------------------------
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical_features_all),
])

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

if hasattr(X_train_proc, "toarray"):
    X_train_proc = X_train_proc.toarray()
    X_test_proc = X_test_proc.toarray()

print(f"Processed feature matrix: {X_train_proc.shape[1]} features")
print(f"Train class balance before SMOTE: {np.bincount(y_train)}")

# ---------------------------------------------------------------
# 4. SMOTE (manual implementation — same algorithm imbalanced-learn uses)
# ---------------------------------------------------------------
def smote_oversample(X, y, minority_class=1, k_neighbors=5, random_state=42):
    """Synthetic Minority Over-sampling Technique.
    Generates synthetic minority samples by interpolating between a
    minority sample and one of its k nearest minority-class neighbors.
    """
    rng = np.random.RandomState(random_state)
    X_min = X[y == minority_class]
    n_majority = (y != minority_class).sum()
    n_minority = X_min.shape[0]
    n_to_generate = n_majority - n_minority

    if n_to_generate <= 0:
        return X, y

    nn = NearestNeighbors(n_neighbors=k_neighbors + 1).fit(X_min)
    _, neighbor_idx = nn.kneighbors(X_min)

    synthetic = np.zeros((n_to_generate, X.shape[1]))
    for i in range(n_to_generate):
        sample_idx = rng.randint(0, n_minority)
        neighbor_choice = rng.randint(1, k_neighbors + 1)  # skip self (index 0)
        neighbor = X_min[neighbor_idx[sample_idx, neighbor_choice]]
        base = X_min[sample_idx]
        gap = rng.rand()
        synthetic[i] = base + gap * (neighbor - base)

    X_resampled = np.vstack([X, synthetic])
    y_resampled = np.concatenate([y, np.full(n_to_generate, minority_class)])
    return X_resampled, y_resampled

X_train_res, y_train_res = smote_oversample(X_train_proc, y_train.values)
print(f"Train class balance after SMOTE:  {np.bincount(y_train_res)}")

# ---------------------------------------------------------------
# 5. Train models
# ---------------------------------------------------------------
log_reg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
log_reg.fit(X_train_res, y_train_res)

rf = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train_res, y_train_res)

# ---------------------------------------------------------------
# 6. Evaluate
# ---------------------------------------------------------------
results = {}
for name, model in [("Logistic Regression", log_reg), ("Random Forest", rf)]:
    y_pred = model.predict(X_test_proc)
    y_proba = model.predict_proba(X_test_proc)[:, 1]
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    results[name] = {"f1": f1, "auc": auc, "y_pred": y_pred, "y_proba": y_proba}
    print(f"\n=== {name} ===")
    print(f"F1-score: {f1:.4f} | ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

# ---------------------------------------------------------------
# 7. Plots: confusion matrices + ROC curves
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    ax.set_title(f"Confusion Matrix — {name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("/home/claude/churn_project/plots/04_confusion_matrices.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(6.5, 5.5))
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    plt.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("/home/claude/churn_project/plots/05_roc_curves.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 8. Feature importance (Random Forest)
# ---------------------------------------------------------------
feature_names = (
    numeric_features
    + list(preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_features_all))
)
importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False).head(15)

plt.figure(figsize=(8, 6))
sns.barplot(x=importances.values, y=importances.index, palette="viridis")
plt.title("Top 15 Feature Importances — Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("/home/claude/churn_project/plots/06_feature_importance.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 9. Save summary
# ---------------------------------------------------------------
summary = pd.DataFrame({
    "Model": list(results.keys()),
    "F1-Score": [results[m]["f1"] for m in results],
    "ROC-AUC": [results[m]["auc"] for m in results],
})
summary.to_csv("/home/claude/churn_project/outputs/model_results_summary.csv", index=False)
print("\n" + summary.to_string(index=False))
print("\nAll plots saved to plots/. Summary saved to outputs/model_results_summary.csv")
