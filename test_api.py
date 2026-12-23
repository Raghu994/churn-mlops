import pytest
from pydantic import ValidationError
from api import Customer, EXAMPLE
from preprocessing import load_splits


@pytest.mark.parametrize("bad", [
    {"tenure": -1}, {"MonthlyCharges": -5}, {"TotalCharges": None},
    {"Churn": "Yes"}, {"Contract": "invalid"}, {"InternetService": "No"},
])
def test_bad_request(bad):
    with pytest.raises(ValidationError):
        Customer(**{**EXAMPLE, **bad})


def test_new_customer():
    Customer(**{**EXAMPLE, "tenure": 0, "TotalCharges": None})


def test_partitions():
    splits = load_splits()
    ids = set()
    for X, y in splits:
        assert ids.isdisjoint(X.index)
        ids.update(X.index)
        assert X.index.equals(y.index)
        assert set(X.columns) == set(Customer.model_fields)
