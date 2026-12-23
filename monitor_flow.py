"""Run a one-off batch monitoring flow on the local Prefect server."""
import argparse
import json
from pathlib import Path

from flow import ROOT, execute, flow, task, create_markdown_artifact


@task(name="Score batch and measure drift")
def measure(batch):
    execute("monitor.py", *(["--batch", batch] if batch else []))
    report = "current.json" if batch else "demo.json"
    return json.loads((ROOT / "reports" / report).read_text())


@flow(name="Customer churn monitoring")
def monitor(batch=None):
    summary = measure(batch)
    lines = ["## Churn monitoring", f"Reference: training split. Model v{summary['model_version']}."]
    for name in ("validation", "simulated", "current"):
        if name not in summary:
            continue
        result = summary[name]
        lines.extend([f"### {name}", f"Flagged inputs: {len(result['drifted_features'])}/19",
                      f"Data drift: {result['data_drift']}. Score drift: {result['score_drift']}.",
                      f"Predicted churn: {result['predicted_churn_rate']:.1%}"])
        if "f1_score" in result:
            lines.append(f"F1: {result['f1_score']:.2%}")
    create_markdown_artifact(key="churn-monitoring", markdown="\n\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=Path)
    args = parser.parse_args()
    monitor(str(args.batch.resolve()) if args.batch else None)
