from pathlib import Path

import pandas as pd

data = pd.read_csv(Path(__file__).parent / "data/raw/churn.csv")
print("Customers:", len(data))
print("Columns:", len(data.columns))
print(data["Churn"].value_counts())
print(f"Churn rate: {data['Churn'].eq('Yes').mean():.1%}")

# Blank strings can hide missing charges. Convert them to missing numbers.
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
missing = data.isna().sum()
print("\nMissing values:")
print(missing[missing > 0])
print("Duplicate customer IDs:", data["customerID"].duplicated().sum())
print("Tenure in months for missing charges:")
print(data.loc[data["TotalCharges"].isna(), "tenure"].value_counts())

# The mean of True/False values is the fraction of customers who left.
churned = data["Churn"].eq("Yes")
print("\nChurn by contract:")
print(churned.groupby(data["Contract"]).mean().map("{:.1%}".format))
