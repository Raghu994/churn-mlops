from pathlib import Path

import joblib
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from preprocessing import build_preprocessor, load_splits


def train(candidate_only=False):
    root = Path(__file__).resolve().parent
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("Churn - Prefect" if candidate_only else "Customer Churn")

    (X_train, y_train), (X_val, y_val), _ = load_splits()
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(max_depth=4, learning_rate=0.05, random_state=42, n_jobs=2),
    }

    best_f1 = -1
    print("Validation results")
    print(f"{'Model':22} Precision  Recall     F1  ROC-AUC")
    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, "threshold": 0.5, "split_seed": 42})
            mlflow.log_params({k: v for k, v in model.get_params().items() if v is not None})
            pipeline = make_pipeline(build_preprocessor(), model)
            pipeline.fit(X_train, y_train)
            probabilities = pipeline.predict_proba(X_val)[:, 1]
            predictions = probabilities >= 0.5

            precision = precision_score(y_val, predictions, zero_division=0)
            recall = recall_score(y_val, predictions)
            f1 = f1_score(y_val, predictions)
            auc = roc_auc_score(y_val, probabilities)
            print(f"{name:22} {precision:9.3f} {recall:7.3f} {f1:6.3f} {auc:8.3f}")

            mlflow.log_metrics({
                "precision": precision, "recall": recall, "f1": f1, "roc_auc": auc
            })
            logged = mlflow.sklearn.log_model(
                pipeline, name="pipeline", serialization_format="cloudpickle",
                code_paths=[str(root / "preprocessing.py")],
                pip_requirements=str(root / "requirements.txt"),
            )

            # F1 balances precision and recall at our chosen threshold.
            if f1 > best_f1:
                best_uri = logged.model_uri
                best_f1, best_name, best_pipeline = f1, name, pipeline

    if candidate_only:
        import json
        print(json.dumps({"model": best_name, "validation_f1": best_f1, "uri": best_uri}))
        return

    version = mlflow.register_model(best_uri, "ChurnClassifier")
    print(f"Registered ChurnClassifier version {version.version}")
    path = Path(__file__).parent / "models/best.joblib"
    path.parent.mkdir(exist_ok=True)
    joblib.dump(best_pipeline, path)
    print(f"Saved {best_name} with preprocessing to models/best.joblib")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-only", action="store_true")
    train(candidate_only=parser.parse_args().candidate_only)

