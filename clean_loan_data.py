import pandas as pd
import numpy as np

# === Load dataset ===
df = pd.read_csv("loan_dataset_20000.csv")

# === Standardize categorical text ===
cat_cols = ["gender", "marital_status", "education_level", "employment_status", "loan_purpose", "grade_subgrade"]
for col in cat_cols:
    df[col] = df[col].astype(str).str.strip().str.title()

# === Handle missing values ===
# Numeric: fill with median
num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Categorical: fill with mode
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# === Add derived metrics ===
# Annual debt payment ratio = installment * 12 / annual_income
df["annual_payment_ratio"] = (df["installment"] * 12) / df["annual_income"]

# Effective interest rate per month (in decimal)
df["monthly_interest_rate"] = df["interest_rate"] / 12 / 100

# Log transforms for skewed numeric distributions
df["log_annual_income"] = np.log1p(df["annual_income"])
df["log_loan_amount"] = np.log1p(df["loan_amount"])
df["log_credit_limit"] = np.log1p(df["total_credit_limit"])

# === Save cleaned dataset ===
df.to_csv("loan_dataset_clean.csv", index=False)

print("✅ Clean dataset saved as: loan_dataset_clean.csv")
