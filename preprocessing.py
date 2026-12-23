import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def load_splits():
    from validate_data import load_validated

    data = load_validated()
    X = data.drop(columns=["customerID", "Churn"])
    y = data["Churn"].map({"No": 0, "Yes": 1})

    # Keep roughly the same churn rate in each split.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=42, stratify=y_rest
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def clean_charges(X):
    X = X.copy()
    charges = pd.to_numeric(
        X["TotalCharges"].replace(r"^\s*$", np.nan, regex=True)
    )
    # Assume new customers with no recorded bill have paid zero so far.
    X["TotalCharges"] = charges.mask(charges.isna() & X["tenure"].eq(0), 0)
    return X


def build_preprocessor():
    numeric = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categories = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    columns = ColumnTransformer([("numbers", numbers, numeric)], remainder=categories)
    return make_pipeline(FunctionTransformer(clean_charges), columns)


if __name__ == "__main__":
    train, validation, test = load_splits()
    pipeline = build_preprocessor()
    # Learn scaling and categories only from training data.
    pipeline.fit(train[0])
    for name, (X, y) in zip(["Train", "Validation", "Test"], [train, validation, test]):
        features = pipeline.transform(X)
        assert np.isfinite(features).all()
        print(f"{name}: {len(X)} customers, {features.shape[1]} features, {y.mean():.1%} churn")
