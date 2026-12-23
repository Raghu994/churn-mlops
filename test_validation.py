import unittest

from pandera.errors import SchemaErrors
from validate_data import load_validated, schema


class ValidationTests(unittest.TestCase):
    def test_invalid_inputs(self):
        data = load_validated()
        sample = data[data.tenure > 0].head(3)
        cases = {
            "duplicate IDs": sample.assign(customerID="same"),
            "negative charge": sample.assign(MonthlyCharges=-1),
            "missing charge": sample.assign(TotalCharges=" "),
            "invalid number": sample.assign(TotalCharges="oops", tenure=0),
            "negative tenure": sample.assign(tenure=-1),
            "invalid label": sample.assign(Churn="Maybe"),
            "missing column": sample.drop(columns="Contract"),
            "extra column": sample.assign(extra=1),
            "empty file": sample.head(0),
        }
        for name, frame in cases.items():
            with self.subTest(name=name), self.assertRaises(SchemaErrors):
                schema.validate(frame, lazy=True)
