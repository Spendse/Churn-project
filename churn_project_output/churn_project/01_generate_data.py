"""
01_generate_data.py
Generates a realistic synthetic telecom customer churn dataset
(schema matches the widely-used IBM Telco Customer Churn dataset).

Why synthetic: no dataset was supplied. The generation logic bakes in
real-world relationships (e.g., month-to-month + low tenure + high
monthly charges => higher churn probability) so the EDA and modeling
steps behave like they would on the real dataset.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 7043  # matches size of the classic Telco churn dataset

customer_id = [f"CUST-{100000+i}" for i in range(N)]
gender = np.random.choice(["Male", "Female"], N)
senior_citizen = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N, p=[0.48, 0.52])
dependents = np.random.choice(["Yes", "No"], N, p=[0.30, 0.70])

tenure = np.random.gamma(shape=2.0, scale=15, size=N).clip(0, 72).astype(int)

contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.21, 0.24]
)
paperless_billing = np.random.choice(["Yes", "No"], N, p=[0.59, 0.41])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    N, p=[0.34, 0.23, 0.22, 0.21]
)

internet_service = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22])
phone_service = np.random.choice(["Yes", "No"], N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "No", "No phone service",
    np.random.choice(["Yes", "No"], N, p=[0.42, 0.58])
)

def addon(base_prob=0.4):
    return np.where(
        internet_service == "No", "No internet service",
        np.random.choice(["Yes", "No"], N, p=[base_prob, 1 - base_prob])
    )

online_security = addon(0.29)
online_backup = addon(0.34)
device_protection = addon(0.34)
tech_support = addon(0.29)
streaming_tv = addon(0.38)
streaming_movies = addon(0.39)

# Monthly charges depend on services subscribed
base_charge = np.where(internet_service == "Fiber optic", 70,
              np.where(internet_service == "DSL", 45, 20))
addon_cost = (
    (online_security == "Yes").astype(int) * 5
    + (online_backup == "Yes").astype(int) * 5
    + (device_protection == "Yes").astype(int) * 5
    + (tech_support == "Yes").astype(int) * 5
    + (streaming_tv == "Yes").astype(int) * 8
    + (streaming_movies == "Yes").astype(int) * 8
    + (phone_service == "Yes").astype(int) * 10
)
monthly_charges = (base_charge + addon_cost + np.random.normal(0, 5, N)).clip(18, 120).round(2)
total_charges = (monthly_charges * tenure + np.random.normal(0, 50, N)).clip(0, None).round(2)

# ---- Churn probability model (drives realistic correlations) ----
churn_logit = (
    -1.8
    + 1.6 * (contract == "Month-to-month")
    + 0.5 * (contract == "One year")
    - 0.04 * tenure
    + 0.02 * (monthly_charges - 65)
    + 0.5 * (internet_service == "Fiber optic")
    - 0.35 * (tech_support == "Yes")
    - 0.35 * (online_security == "Yes")
    + 0.3 * (payment_method == "Electronic check")
    + 0.25 * senior_citizen
    - 0.2 * (partner == "Yes")
)
churn_prob = 1 / (1 + np.exp(-churn_logit))
churn = np.where(np.random.rand(N) < churn_prob, "Yes", "No")

df = pd.DataFrame({
    "customerID": customer_id,
    "gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Churn": churn,
})

# Introduce a few missing values in TotalCharges, like the real dataset has
missing_idx = df.sample(frac=0.002, random_state=1).index
df.loc[missing_idx, "TotalCharges"] = np.nan

df.to_csv("/home/claude/churn_project/data/telco_churn.csv", index=False)
print(f"Generated {len(df)} rows. Churn rate: {(df['Churn']=='Yes').mean():.2%}")
print(df.head())
