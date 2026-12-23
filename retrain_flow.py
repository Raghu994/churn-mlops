"""One safe demo by default. Watch only data/incoming.csv with --watch."""
import hashlib
import json
import sys
import time

from flow import ROOT, create_markdown_artifact, execute, flow, task


@task(name="Check drift, retrain and gate deployment")
def evaluate_inbox(demo):
    output = execute("retrain.py", *([] if demo else ["--inbox"]))
    return json.loads(output.splitlines()[-1])


@flow(name="Churn retraining")
def pipeline(demo=True):
    result = evaluate_inbox(demo)
    create_markdown_artifact(key="churn-retraining", markdown=json.dumps(result, indent=2))
    return result


def watch():
    inbox = ROOT / "data/incoming.csv"
    state = ROOT / "data/retraining"
    state.mkdir(exist_ok=True)
    marker = state / "last.txt"
    last = marker.read_text() if marker.exists() else ""
    print("Watching local data/incoming.csv every 60 seconds", flush=True)
    while True:
        if inbox.is_file():
            digest = hashlib.sha256(inbox.read_bytes()).hexdigest()
            if digest != last:
                try:
                    pipeline(demo=False)
                    marker.write_text(digest)
                except Exception as exc:
                    print(f"Failed. Correct or replace batch before retrying: {exc}", flush=True)
                last = digest
        time.sleep(60)


if __name__ == "__main__":
    if sys.argv[1:] == ["--watch"]:
        watch()
    elif sys.argv[1:] == ["--inbox"]:
        pipeline(demo=False)
    else:
        pipeline()
