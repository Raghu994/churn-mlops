"""Use the training environment to score local batches with the exported API model."""
import argparse
import os
import json
from pathlib import Path
import subprocess
import tempfile
import time

import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from api import Customer
from preprocessing import load_splits, clean_charges

ROOT = Path(__file__).resolve().parent


def simulate(frame):
    # Overrepresent new month-to-month customers, preserving realistic records.
    recent = frame[(frame.tenure <= 6) & (frame.Contract == "Month-to-month")]
    return recent.sample(n=len(frame), replace=True, random_state=42).reset_index(drop=True)


def score(model, frame):
    result = clean_charges(frame)
    result["churn_score"] = model.predict_proba(frame)[:, 1]
    return result


def stats(frame, labels=None):
    scores = frame["churn_score"]
    pred = scores >= 0.5
    values = {"rows": len(frame), "predicted_churn_rate": float(pred.mean())}
    if labels is not None:
        for metric in (f1_score, precision_score, recall_score):
            values[metric.__name__] = float(metric(labels, pred, zero_division=0))
        if labels.nunique() == 2:
            values["roc_auc"] = float(roc_auc_score(labels, scores))
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=Path, help="Local CSV of API inputs, optionally with Churn")
    args = parser.parse_args()
    bundle = joblib.load(ROOT / "models/serving.joblib")
    (train, _), (val, y), _ = load_splits()
    batches = {"validation": (val, y), "simulated": (simulate(val), None)}
    if args.batch:
        frame = pd.read_csv(args.batch, keep_default_na=False)
        labels = None
        if "Churn" in frame:
            labels = frame.pop("Churn").map({"Yes": 1, "No": 0})
            if labels.isna().any():
                raise ValueError("Expected Yes or No labels")
        if frame.empty:
            raise ValueError("Empty batch")
        frame["TotalCharges"] = pd.to_numeric(frame.TotalCharges.replace(r"^\s*$", float("nan"), regex=True))
        frame.loc[frame.tenure.eq(0), "TotalCharges"] = frame.loc[frame.tenure.eq(0), "TotalCharges"].fillna(0)
        for row in frame.to_dict("records"):
            Customer(**row)
        batches = {"current": (frame[list(train.columns)], labels)}

    reports = Path(os.environ.get("CHURN_REPORT_DIR", ROOT / "reports"))
    reports.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=reports) as tmp:
        folder = Path(tmp)
        reference = score(bundle["model"], train)
        reference.to_csv(folder / "reference.csv", index=False)
        summary = {"model_version": bundle["version"], "reference": stats(reference)}
        for name, (inputs, labels) in batches.items():
            current = score(bundle["model"], inputs)
            current.to_csv(folder / f"{name}.csv", index=False)
            summary[name] = stats(current, labels)
        (folder / "stats.json").write_text(json.dumps(summary))
        subprocess.run([ROOT / ".monitor-env/Scripts/python.exe", ROOT / "drift_report.py",
                        folder, *batches], check=True)


    if args.batch:
        latest = json.loads((reports / "current.json").read_text())["current"]
        publish_alert(latest, ROOT / "reports/alerts")


def publish_alert(batch, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as f:
        json.dump({"drift": bool(batch["data_drift"]), "timestamp": int(time.time())}, f)
    Path(f.name).replace(folder / "latest.json")


if __name__ == "__main__":
    main()
