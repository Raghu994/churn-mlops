"""Run using .prefect-env on Windows. Model training stays in .venv."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ.update(
    PREFECT_HOME=str(ROOT / ".prefect-local"),
    PREFECT_API_URL="http://127.0.0.1:4200/api",
    PREFECT_SERVER_ANALYTICS_ENABLED="false",
    PREFECT_CLOUD_ENABLE_ORCHESTRATION_TELEMETRY="false",
    MLFLOW_ENABLE_TELEMETRY="false",
)

from prefect import flow, task, get_run_logger
from prefect.artifacts import create_markdown_artifact


def execute(*args):
    result = subprocess.run([ROOT / ".venv/Scripts/python.exe", *args],
                            cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:] or result.stdout[-1000:])
    get_run_logger().info(result.stdout.strip())
    return result.stdout.strip()


@task(name="Validate customer data")
def validate():
    execute("validate_data.py")


@task(name="Train and compare three models", retries=1, retry_delay_seconds=15)
def compare():
    output = execute("train.py", "--candidate-only")
    return json.loads(output.splitlines()[-1])


@task(name="Publish local validation report")
def report(best):
    reference = json.loads((ROOT / "evaluation.json").read_text())["best_validation_f1"]
    decision = "Review candidate" if best["validation_f1"] > reference else "Below historical benchmark"
    message = (f"## {decision}\n\nBest candidate: {best['model']}\n\n"
               f"Validation F1: {best['validation_f1']:.2%} (historical v3: {reference:.2%})\n\n"
               f"MLflow: {best['uri']}\n\nNo production changes.")
    get_run_logger().info(message)
    create_markdown_artifact(key="churn-validation", markdown=message)
    return decision


@flow(name="Customer churn training")
def pipeline():
    validate()
    best = compare()
    return report(best)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        pipeline.serve(name="local-training", cron="0 9 * * 1", paused=True)
    else:
        pipeline()
