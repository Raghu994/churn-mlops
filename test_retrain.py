import joblib
import pytest
from retrain import install, passes, split_batch
from validate_data import load_validated


@pytest.mark.parametrize("gain,recall,reference,expected", [
    (.02, .81, .63, True),
    (.005, .81, .63, False),
    (.02, .79, .63, False),
    (.02, .81, .61, False),
])
def test_gate(gain, recall, reference, expected):
    assert passes(dict(f1=.6, recall=.8), dict(f1=.6+gain, recall=recall),
                  dict(f1=.63), dict(f1=reference)) is expected


def test_split_is_independent():
    rows = load_validated()
    (train, _), (holdout, _) = split_batch(rows)
    assert train.index.intersection(holdout.index).empty
    assert "Churn" not in train and "customerID" not in train
    with pytest.raises(ValueError):
        split_batch(rows.head(20))


@pytest.mark.parametrize("failure", [True, False])
def test_promotion_and_rollback(tmp_path, failure):
    path = tmp_path / "serving.joblib"
    joblib.dump({"version": 3}, path)

    def check(rollback_bundle, promote):
        assert promote and joblib.load(rollback_bundle)["version"] == 3
        assert joblib.load(path)["version"] == 4
        if failure:
            raise RuntimeError("forced failure")

    if failure:
        with pytest.raises(RuntimeError):
            install({"version": 4}, path, check)
    else:
        install({"version": 4}, path, check)
    assert joblib.load(path)["version"] == (3 if failure else 4)


def test_no_drift_skips_training(tmp_path, monkeypatch):
    import retrain
    monkeypatch.setattr(retrain, "STATE", tmp_path)
    monkeypatch.setattr(retrain, "check_drift", lambda frame, demo: {"data_drift": False})
    assert retrain.process()["decision"] == "No drift; skipped training"


def test_reused_customer_ids_blocked(tmp_path, monkeypatch):
    import retrain
    monkeypatch.setattr(retrain, "STATE", tmp_path)
    monkeypatch.setattr(retrain, "INBOX", tmp_path / "example.csv")
    load_validated().head(500).to_csv(retrain.INBOX, index=False)
    with pytest.raises(ValueError, match="overlap"):
        retrain.process(demo=False)
