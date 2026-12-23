from pathlib import Path
import joblib
import mlflow
import json

root = Path(__file__).resolve().parent
mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
active = root / "models/serving.joblib"
if active.exists():
    VERSION = int(joblib.load(active)["version"])
else:
    report = root / "models/evaluation.json"
    if not report.is_file():
        raise SystemExit("Run python tune.py first to register a tuned model.")
    VERSION = int(json.loads(report.read_text())["version"])
model = mlflow.sklearn.load_model(f"models:/ChurnClassifier/{VERSION}")
(root / "models").mkdir(exist_ok=True)
joblib.dump({"version": VERSION, "model": model}, root / "models/serving.joblib")
