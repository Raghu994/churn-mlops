from monitor import load_splits, simulate, stats, score, ROOT
import joblib


def test_simulation_is_separate():
    X, _ = load_splits()[1]
    original = X.copy()
    shifted = simulate(X)
    assert X.equals(original)
    assert len(shifted) == len(X)
    assert shifted.tenure.max() <= 6
    assert shifted.Contract.eq("Month-to-month").all()


def test_metrics_require_labels():
    X, y = load_splits()[1]
    model = joblib.load(ROOT / "models/serving.joblib")["model"]
    scored = score(model, X)
    assert "f1_score" not in stats(scored)
    assert 0 <= stats(scored, y)["f1_score"] <= 1


def test_local_alert_summary(tmp_path):
    import json
    from monitor import publish_alert

    for drift in (True, False):
        publish_alert({"data_drift": drift, "other": "ignored"}, tmp_path)
        status = json.loads((tmp_path / "latest.json").read_text())
        assert status["drift"] is drift
        assert set(status) == {"drift", "timestamp"}
