"""Local checks and guarded deployment of the active pipeline."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import urlopen

os.chdir(Path(__file__).resolve().parent)
LIVE = "churn-api:live"
CANDIDATE = "churn-api:check"


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def run(*args):
    subprocess.run(args, check=True)


def smoke(port, bundle_path="models/serving.joblib"):
    url = f"http://127.0.0.1:{port}"

    def request(path, body=None):
        from urllib.request import Request
        req = Request(url + path, None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=5) as response:
            return json.load(response)

    for _ in range(60):
        try:
            health = request("/health")
            break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError("API startup timeout")
    import joblib
    import pandas as pd
    bundle = joblib.load(bundle_path)
    if health != {"status": "ready", "model_version": bundle["version"]}:
        raise RuntimeError(health)
    example = request("/openapi.json")["components"]["schemas"]["Customer"]["examples"][0]
    stable = dict(example, gender="Male", Dependents="Yes", tenure=72, MultipleLines="Yes",
                  InternetService="DSL", OnlineSecurity="Yes", DeviceProtection="Yes",
                  TechSupport="Yes", StreamingTV="No", Contract="Two year",
                  PaperlessBilling="No", PaymentMethod="Bank transfer (automatic)",
                  MonthlyCharges=65, TotalCharges=4680)
    for customer, label in [(example, "Yes"), (stable, "No")]:
        score = bundle["model"].predict_proba(pd.DataFrame([customer]))[0, 1]
        result = request("/predict", customer)
        if (result["churn"] != label or result["model_version"] != bundle["version"]
                or not abs(result["churn_score"] - score) < 1e-6):
            raise RuntimeError(result)
    try:
        request("/predict", dict(example, tenure=-1))
    except HTTPError as error:
        if error.code != 422:
            raise
    else:
        raise RuntimeError("Negative tenure accepted")
    print(f"Port {port}: health, Yes, No and invalid input passed", flush=True)


def deploy(rollback_bundle="models/serving.joblib", *, port=8001,
           backup_tag="churn-api:previous", live=LIVE, candidate=CANDIDATE):
    current = output("docker", "compose", "ps", "-q", "api")
    previous = output("docker", "inspect", "-f", "{{.Image}}", current) if current else None
    up = ["docker", "compose", "up", "-d", "--no-build", "--pull", "never",
          "--wait", "--wait-timeout", "120", "api"]
    if previous:
        # A previous rebuild may have moved the tag off the running image.
        if subprocess.run(["docker", "image", "inspect", previous],
                          capture_output=True).returncode:
            if output("docker", "inspect", "-f", "{{len .Mounts}}", current) != "0":
                raise RuntimeError("Cannot snapshot a service with external mounts")
            previous = output("docker", "commit", "--pause=false", current,
                              backup_tag)
        else:
            run("docker", "tag", previous, backup_tag)
    try:
        run("docker", "tag", candidate, live)
        run(*up)
        smoke(port)
    except Exception:
        if previous:
            print("Deployment failed. Restoring previous image.", flush=True)
            run("docker", "tag", previous, live)
            run(*up)
            smoke(port, rollback_bundle)
        raise


def main(rollback_bundle="models/serving.joblib", promote=False):
    run(sys.executable, "validate_data.py")
    run(sys.executable, "-m", "pytest", "-q", "test_validation.py", "test_api.py", "test_monitor.py", "test_retrain.py")
    run("docker", "build", "-t", CANDIDATE, ".")
    cid = output("docker", "run", "-d", "-p", "127.0.0.1::8000", CANDIDATE)
    try:
        port = output("docker", "port", cid, "8000/tcp").split(":")[-1]
        smoke(port)
        with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
            samples = response.read().decode().splitlines()
        for expected in ('churn_requests_total{status="2xx"} 2.0',
                         'churn_requests_total{status="4xx"} 1.0',
                         'churn_predictions_total{decision="Yes"} 1.0',
                         'churn_predictions_total{decision="No"} 1.0',
                         'churn_latency_seconds_count 3.0'):
            if expected not in samples:
                raise RuntimeError(f"Missing metric: {expected}")
    finally:
        run("docker", "rm", "-f", cid)
    if promote or "--deploy" in sys.argv:
        if output("git", "branch", "--show-current") != "main" or output("git", "status", "--porcelain"):
            raise RuntimeError("Deployment requires a clean main branch")
        deploy(rollback_bundle)


if __name__ == "__main__":
    main()
