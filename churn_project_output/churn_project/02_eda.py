"""
02_eda.py
Exploratory Data Analysis: uncover key churn drivers
(tenure, contract type, monthly charges, and more).
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

df = pd.read_csv("/home/claude/churn_project/data/telco_churn.csv")

print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nChurn distribution:\n", df["Churn"].value_counts(normalize=True))

# 1. Churn rate by contract type
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

contract_churn = df.groupby("Contract")["Churn"].apply(lambda x: (x == "Yes").mean()).sort_values()
sns.barplot(x=contract_churn.index, y=contract_churn.values, ax=axes[0], palette="Reds_r")
axes[0].set_title("Churn Rate by Contract Type")
axes[0].set_ylabel("Churn Rate")
for i, v in enumerate(contract_churn.values):
    axes[0].text(i, v + 0.01, f"{v:.0%}", ha="center")

# 2. Tenure distribution by churn
sns.kdeplot(data=df, x="tenure", hue="Churn", fill=True, common_norm=False, ax=axes[1])
axes[1].set_title("Tenure Distribution by Churn")

# 3. Monthly charges by churn
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=axes[2], palette="Set2")
axes[2].set_title("Monthly Charges by Churn")

plt.tight_layout()
plt.savefig("/home/claude/churn_project/plots/01_key_drivers.png", bbox_inches="tight")
plt.close()

# 4. Correlation heatmap (numeric + encoded key categoricals)
df_corr = df.copy()
df_corr["Churn_bin"] = (df_corr["Churn"] == "Yes").astype(int)
df_corr["Contract_MTM"] = (df_corr["Contract"] == "Month-to-month").astype(int)
df_corr["Fiber"] = (df_corr["InternetService"] == "Fiber optic").astype(int)
df_corr["TechSupport_Yes"] = (df_corr["TechSupport"] == "Yes").astype(int)
df_corr["ElecCheck"] = (df_corr["PaymentMethod"] == "Electronic check").astype(int)

corr_cols = ["Churn_bin", "tenure", "MonthlyCharges", "TotalCharges",
             "Contract_MTM", "Fiber", "TechSupport_Yes", "ElecCheck", "SeniorCitizen"]
plt.figure(figsize=(8, 6))
sns.heatmap(df_corr[corr_cols].corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation with Churn (feature-engineered view)")
plt.tight_layout()
plt.savefig("/home/claude/churn_project/plots/02_correlation_heatmap.png", bbox_inches="tight")
plt.close()

# 5. Churn rate by internet service & payment method
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
isv = df.groupby("InternetService")["Churn"].apply(lambda x: (x == "Yes").mean()).sort_values()
sns.barplot(x=isv.index, y=isv.values, ax=axes[0], palette="Blues_r")
axes[0].set_title("Churn Rate by Internet Service")
axes[0].set_ylabel("Churn Rate")

pm = df.groupby("PaymentMethod")["Churn"].apply(lambda x: (x == "Yes").mean()).sort_values()
sns.barplot(y=pm.index, x=pm.values, ax=axes[1], palette="Purples_r")
axes[1].set_title("Churn Rate by Payment Method")
axes[1].set_xlabel("Churn Rate")

plt.tight_layout()
plt.savefig("/home/claude/churn_project/plots/03_service_payment_churn.png", bbox_inches="tight")
plt.close()

print("\nEDA plots saved to plots/")
print("\nTop churn drivers (by correlation magnitude):")
print(df_corr[corr_cols].corr()["Churn_bin"].drop("Churn_bin").abs().sort_values(ascending=False))
