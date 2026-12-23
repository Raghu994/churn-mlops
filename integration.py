"""Local integration suite. Run in the training environment with the stack up."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen
from uuid import uuid4

import joblib
import local_ci as ci
from retrain import install

ROOT = Path(__file__).resolve().parent
ACTIVE = ROOT / "models/serving.joblib"


def get(port, path):
    with urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
        return json.load(r)


def check_stack():
    ci.smoke(8001)
    ci.run("docker", "compose", "exec", "-T", "prometheus", "promtool",
           "test", "rules", "/etc/prometheus/rules/alerts.test")
    targets = get(9090, "/api/v1/targets")["data"]["activeTargets"]
    assert {"churn", "alertmanager", "churn_monitor"} <= {
        t["labels"]["job"] for t in targets if t["health"] == "up"}
    rules = get(9090, "/api/v1/rules")["data"]["groups"]
    assert sum(r["health"] == "ok" for g in rules for r in g["rules"]) >= 5
    assert isinstance(get(9093, "/api/v2/alerts"), list)
    panels = get(3000, "/api/dashboards/uid/churn-live")["dashboard"]["panels"]
    assert len(panels) >= 12
    values = get(3000, "/api/datasources/proxy/uid/churn-prom/api/v1/query?query=up")["data"]["result"]
    assert any(v["metric"]["job"] == "churn" and v["value"][1] == "1" for v in values)
    assert get(4200, "/api/health")
    print("PASS: application, dashboards, alerts and Prefect", flush=True)


def exercise_deployment(folder):
    # Only the disposable Compose project and tags are changed in this process.
    name = "churn-e2e-" + uuid4().hex[:10]
    live, candidate, backup = [f"{name}:{t}" for t in ("live", "candidate", "backup")]
    os.environ.update(COMPOSE_PROJECT_NAME=name, COMPOSE_FILE=str(folder / "compose.yaml"))
    os.chdir(folder)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    Path("compose.yaml").write_text(f"""services:
  api:
    image: {live}
    ports: ["127.0.0.1:{port}:8000"]
""")
    Path("models").mkdir()
    path = Path("models/serving.joblib")
    base = joblib.load(ACTIVE)
    joblib.dump(base, path)
    Path("Dockerfile").write_text("FROM churn-api:live\nCOPY models/serving.joblib /app/models/serving.joblib\n")

    def rollout(rollback_bundle, promote):
        assert promote
        ci.deploy(rollback_bundle, port=port, backup_tag=backup, live=live, candidate=candidate)

    try:
        ci.run("docker", "tag", "churn-api:live", live)
        ci.run("docker", "compose", "up", "-d", "--pull", "never", "--wait", "--wait-timeout", "100")
        ci.smoke(port)
        # A distinct image and sentinel version exercise the actual promotion path.
        good = dict(base, version=90001)
        joblib.dump(good, path)
        ci.run("docker", "build", "--network=none", "-t", candidate, ".")
        joblib.dump(base, path)
        install(good, path, rollout)
        assert get(port, "/health")["model_version"] == 90001
        expected_image = ci.output("docker", "compose", "images", "-q", "api")
        print("PASS: isolated promotion", flush=True)
        # Image serves the original version, while the staged bundle expects 90002.
        ci.run("docker", "tag", "churn-api:live", candidate)
        try:
            install(dict(base, version=90002), path, rollout)
        except RuntimeError as exc:
            if "model_version" not in str(exc):
                raise
        else:
            raise AssertionError("Mismatched image was accepted")
        assert joblib.load(path)["version"] == 90001
        assert ci.output("docker", "compose", "images", "-q", "api") == expected_image
        ci.smoke(port)
        print("PASS: rejected version mismatch and restored image, bundle and predictions", flush=True)
    finally:
        ci.run("docker", "compose", "down", "--timeout", "10")
        subprocess.run(["docker", "image", "rm", live, candidate, backup], check=False)
        os.chdir(ROOT)


def check_training():
    import mlflow
    import numpy as np
    from preprocessing import load_splits

    ci.run(ROOT / ".dvc-env/Scripts/dvc.exe", "status")
    dvc = json.loads(ci.output(ROOT / ".dvc-env/Scripts/dvc.exe", "status", "--json"))
    if dvc:
        raise RuntimeError(f"DVC data changed: {dvc}")
    bundle = joblib.load(ACTIVE)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    registry = mlflow.sklearn.load_model(f"models:/ChurnClassifier/{bundle['version']}")
    X = load_splits()[1][0]
    np.testing.assert_allclose(registry.predict_proba(X), bundle["model"].predict_proba(X))
    started = int(time.time() * 1000)
    runner = ROOT / ".prefect-env/Scripts/python.exe"
    ci.run(runner, "monitor_flow.py")
    report = json.loads((ROOT / "reports/demo.json").read_text())
    assert report["model_version"] == bundle["version"]
    assert not report["validation"]["data_drift"] and report["simulated"]["data_drift"]
    ci.run(runner, "retrain_flow.py")
    runs = mlflow.search_runs(experiment_names=["Churn - retraining"],
                              filter_string=f"attributes.start_time >= {started}")
    assert any((runs.status == "FINISHED") & (runs["tags.decision"] == "Dry run only"))
    print("PASS: DVC, validation predictions, drift, retraining and MLflow tracking", flush=True)


def main():
    before = hashlib.sha256(ACTIVE.read_bytes()).digest()
    check_stack()
    check_training()
    with tempfile.TemporaryDirectory(dir=ROOT / "reports") as tmp:
        subprocess.run([sys.executable, __file__, "--isolated", tmp], check=True)
    assert hashlib.sha256(ACTIVE.read_bytes()).digest() == before
    check_stack()
    print("PASS: live bundle unchanged")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--isolated":
        exercise_deployment(Path(sys.argv[2]))
    else:
        main()
