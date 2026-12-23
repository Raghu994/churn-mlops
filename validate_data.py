from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

DATA = Path(__file__).parent / "data/raw/churn.csv"


def choices(*values):
    return pa.Column(checks=pa.Check.isin(values))


def valid_totals(df):
    raw = df["TotalCharges"]
    blank = raw.isna() | raw.astype("string").str.strip().eq("")
    amounts = pd.to_numeric(raw, errors="coerce")
    return (blank & df["tenure"].eq(0)) | (amounts.ge(0) & np.isfinite(amounts))


schema = pa.DataFrameSchema({
    "customerID": pa.Column(str, pa.Check.str_matches(r".*\S"), unique=True),
    "tenure": pa.Column(int, pa.Check.ge(0)),
    "MonthlyCharges": pa.Column(float, [pa.Check.ge(0), pa.Check(np.isfinite)], coerce=True),
    "TotalCharges": pa.Column(nullable=True),
    "SeniorCitizen": choices(0, 1),
    "gender": choices("Male", "Female"),
    "Contract": choices("Month-to-month", "One year", "Two year"),
    "PaymentMethod": choices("Electronic check", "Mailed check",
                             "Bank transfer (automatic)", "Credit card (automatic)"),
    "InternetService": choices("DSL", "Fiber optic", "No"),
    "MultipleLines": choices("Yes", "No", "No phone service"),
    **{key: choices("Yes", "No") for key in
       ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]},
    **{key: choices("Yes", "No", "No internet service") for key in
       ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies"]},
}, strict=True, checks=[
    pa.Check(lambda df: len(df) > 0, error="Empty dataset"),
    pa.Check(valid_totals, ignore_na=False,
             error="TotalCharges must be finite and nonnegative, or blank at zero tenure"),
])


def load_validated():
    # Preserve literal strings such as 'NA' so invalid charges cannot pass as blanks.
    data = pd.read_csv(DATA, keep_default_na=False)
    return schema.validate(data, lazy=True)


if __name__ == "__main__":
    data = load_validated()
    print(f"Validation passed: {len(data):,} customers, {len(data.columns)} columns.")
