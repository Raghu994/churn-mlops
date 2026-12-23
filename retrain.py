"""Local drift-triggered retraining. Only the fixed inbox accepts live batches."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from preprocessing import load_splits
from validate_data import load_validated, schema

ROOT = Path(__file__).resolve().parent
ACTIVE = ROOT / "models/serving.joblib"
INBOX = ROOT / "data/incoming.csv"
STATE = ROOT / "data/retraining"


def passes(old, new, baseline, challenger):
    return (new["f1"] >= old["f1"] + 0.01
            and new["recall"] >= old["recall"]
            and challenger["f1"] >= baseline["f1"] - 0.005)


def split_batch(frame):
    y = frame.Churn.map({"No": 0, "Yes": 1})
    if len(frame) < 500 or min(y.sum(), len(y)-y.sum()) < 100:
        raise ValueError("Need 500+ labeled rows including at least 100 of each class")
    X = frame.drop(columns=["customerID", "Churn"])
    a, b, c, d = train_test_split(X, y, test_size=.3, random_state=42, stratify=y)
    return (a, c), (b, d)


def install(bundle, path=ACTIVE, deploy=None):
    import local_ci
    backup = path.with_name("previous.joblib")
    staged = path.with_name("staged.joblib")
    shutil.copyfile(path, backup)
    joblib.dump(bundle, staged)
    staged.replace(path)
    try:
        (deploy or local_ci.main)(rollback_bundle=backup, promote=True)
    except BaseException:
        backup.replace(path)
        raise


def check_drift(frame, demo):
    with tempfile.TemporaryDirectory(dir=STATE) as tmp:
        folder = Path(tmp)
        args = [sys.executable, "monitor.py"]
        if not demo:
            frame.drop(columns="customerID").to_csv(folder / "input.csv", index=False)
            args.extend(["--batch", str(folder / "input.csv")])
        subprocess.run(args, cwd=ROOT, check=True, env=dict(os.environ, CHURN_REPORT_DIR=tmp))
        kind, name = ("demo", "simulated") if demo else ("current", "current")
        return json.loads((folder / f"{kind}.json").read_text())[name]


def process(demo=True):
    from tune import evaluate, mlflow
    STATE.mkdir(exist_ok=True)
    if not demo and not INBOX.is_file():
        return {"decision": "Waiting for data/incoming.csv"}
    active = joblib.load(ACTIVE)
    old = active["model"]
    train, validation, _ = load_splits()
    frame = None
    if not demo:
        frame = schema.validate(pd.read_csv(INBOX, keep_default_na=False,
                                            dtype={"customerID": str}), lazy=True)
        ids = set(frame.customerID)
        if ids.intersection(load_validated().customerID):
            raise ValueError("Incoming IDs overlap the original dataset")
        for prior in STATE.glob("accepted-*.csv"):
            if ids.intersection(pd.read_csv(prior, dtype=str, keep_default_na=False).customerID):
                raise ValueError("Previously accepted customer IDs cannot be reused")
        extra, holdout = split_batch(frame)
    drift = check_drift(frame, demo)
    if not drift["data_drift"]:
        return {"decision": "No drift; skipped training", "version": active["version"]}
    X, y = train
    if demo:
        # Mirror the simulated shift using training records only.
        mask = (X.tenure <= 6) & (X.Contract == "Month-to-month")
        extra = X.loc[mask], y.loc[mask]
        holdout = validation
    else:
        for prior in sorted(STATE.glob("accepted-*.csv")):
            history = pd.read_csv(prior, keep_default_na=False)
            history = history[history.partition == "train"]
            X = pd.concat([X, history[X.columns]])
            y = pd.concat([y, history.Churn.map({"Yes": 1, "No": 0})])
    X = pd.concat([X, extra[0]], ignore_index=True)
    y = pd.concat([y, extra[1]], ignore_index=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("Churn - retraining")
    with mlflow.start_run(run_name="Dry run" if demo else "Inbox retraining"):
        candidate = clone(old).fit(X, y)
        scores = [evaluate(model, *batch)[0] for batch in (holdout, validation)
                  for model in (old, candidate)]
        for key, metrics in zip(("old", "new", "reference_old", "reference_new"), scores):
            mlflow.log_metrics({f"{key}_{k}": v for k,v in metrics.items()})
        result = dict(version=active["version"], old_f1=scores[0]["f1"],
                      new_f1=scores[1]["f1"], drifted=len(drift["drifted_features"]),
                      decision="Dry run only" if demo else "Rejected")
        mlflow.log_params({"demo": demo, "active": active["version"], "rows": len(X)})
        if not demo and passes(*scores):
            import local_ci
            if local_ci.output("git", "branch", "--show-current") != "main" or local_ci.output("git", "status", "--porcelain"):
                raise RuntimeError("Promotion requires clean main")
            local_ci.smoke(8001)
            logged = mlflow.sklearn.log_model(candidate, name="pipeline",
                        serialization_format="cloudpickle", code_paths=[str(ROOT/"preprocessing.py")],
                        pip_requirements=str(ROOT/"requirements.txt"))
            version = mlflow.register_model(logged.model_uri, "ChurnClassifier")
            restored = mlflow.sklearn.load_model(f"models:/ChurnClassifier/{version.version}")
            stage = STATE / "pending.csv"
            frame.assign(partition=frame.index.map(lambda i: "train" if i in extra[0].index else "holdout")).to_csv(stage, index=False)
            install({"model": restored, "version": int(version.version)})
            stage.replace(STATE / f"accepted-{version.version}.csv")
            result.update(decision="Promoted", version=int(version.version))
        mlflow.set_tag("decision", result["decision"])
        return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--inbox", action="store_true")
    args = parser.parse_args()
    print(json.dumps(process(demo=not args.inbox)))
