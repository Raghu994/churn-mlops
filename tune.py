"""Tune the baseline winner on validation F1. Reserve test data for the final run."""
from pathlib import Path
import json

import joblib
import mlflow
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline

from preprocessing import build_preprocessor, load_splits

ROOT = Path(__file__).resolve().parent


def build_model(C, churn_weight):
    return make_pipeline(build_preprocessor(), LogisticRegression(
        alpha=1 / C, class_weight={0: 1.0, 1: churn_weight}, max_iter=1000
    ))


def evaluate(model, X, y):
    scores = model.predict_proba(X)[:, 1]
    predicted = scores >= 0.5
    return {
        "f1": float(f1_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, scores)),
    }, confusion_matrix(y, predicted, labels=[0, 1]).tolist()


def main():
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("Customer Churn - Optuna")
    train, validation, test = load_splits()

    def objective(trial):
        # C controls regularization. Higher churn weight penalizes missed churners.
        params = {
            "C": trial.suggest_float("C", 0.001, 100, log=True),
            "churn_weight": trial.suggest_float("churn_weight", 1.0, 3.0),
        }
        with mlflow.start_run(run_name=f"Trial {trial.number}", nested=True):
            mlflow.log_params(params)
            model = build_model(**params).fit(*train)
            metrics, _ = evaluate(model, *validation)
            mlflow.log_metrics(metrics)
            return metrics["f1"]

    with mlflow.start_run(run_name="Logistic Regression - final evaluation"):
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        study.enqueue_trial({"C": 1.0, "churn_weight": 1.0})
        study.optimize(objective, n_trials=30)
        mlflow.log_params(dict(study.best_params, threshold=0.5, seed=42,
                               best_trial=study.best_trial.number))
        winner = build_model(**study.best_params).fit(*train)
        logged = mlflow.sklearn.log_model(
            winner, name="pipeline", serialization_format="cloudpickle",
            code_paths=[str(ROOT / "preprocessing.py")],
            pip_requirements=str(ROOT / "requirements.txt"),
        )
        version = mlflow.register_model(logged.model_uri, "ChurnClassifier")
        saved = mlflow.sklearn.load_model(f"models:/ChurnClassifier/{version.version}")
        (ROOT / "models").mkdir(exist_ok=True)
        joblib.dump(saved, ROOT / "models/tuned.joblib")

        # The test labels play no part in choosing the winner.
        metrics, matrix = evaluate(saved, *test)
        results = {"baseline_validation_f1": study.trials[0].value,
                   "best_validation_f1": study.best_value,
                   **{"test_" + k: v for k, v in metrics.items()}}
        report = dict(results, test_confusion_matrix=matrix, test_rows=len(test[0]),
                      parameters=study.best_params, version=version.version)
        print(json.dumps(report, indent=2))
        (ROOT / "models/evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
        mlflow.log_metrics(results)
        mlflow.log_dict(report, "evaluation.json")


if __name__ == "__main__":
    main()
