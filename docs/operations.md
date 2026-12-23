# Local operations guide

[Project overview](../README.md)

Run commands from the project root in PowerShell after completing the README setup.

## Track a deliberate dataset update

```powershell
.\.dvc-env\Scripts\dvc.exe add data/raw/churn.csv
git add data/raw/churn.csv.dvc
git commit -m "Update churn dataset version"
```

DVC stores copies in a local cache. No shared DVC remote is configured.

## Data validation

Run python validate_data.py to check the CSV and python -m unittest test_validation to test invalid inputs. Training runs the same checks before splitting the data. Blank total charges are allowed only for zero tenure.

## Local CI/CD

With Docker Desktop running, the local CSV and exported model bundle present, install
pytest using `.venv/Scripts/python.exe -m pip install -r requirements-dev.txt`.
Enable the repository hook with `git config --local core.hooksPath .githooks`.
Disable it with `git config --local --unset core.hooksPath`.

After each commit with a clean working tree, the hook validates the CSV, runs
pytest, builds a candidate and checks it on a temporary localhost port.
Only main deploys to port 8001. A failed deployment attempts to restore the
previous running image. Results appear in the terminal. A failed post-commit
check does not undo your commit. No image or source is published.

With the virtual environment active, run `python local_ci.py` for checks alone
or `python local_ci.py --deploy` to retry deployment from a clean main branch.
The checks compare API scores with the active local bundle.

## Prefect on Windows

Use the project folder in each terminal. Create the separate runner environment once
with `python -m venv .prefect-env` and
`.\.prefect-env\Scripts\python.exe -m pip install -r requirements-prefect.txt`.
The existing .venv holds training dependencies. Restore the DVC dataset first.

1. Run `.\prefect-server.ps1` and wait for http://127.0.0.1:4200 to load.
2. In another terminal, run `.\.prefect-env\Scripts\python.exe flow.py` for one run.
3. For dashboard runs use `.\.prefect-env\Scripts\python.exe flow.py --serve`.
   This registers local-training with an example Monday 09:00 cron, paused on startup.
   Verify the timezone before enabling it. Keep the server and runner open for scheduling.

Validation failures stop training. Training retries once after 15 seconds.
The Churn - Prefect experiment saves three candidate pipelines to local MLflow.
The report compares validation F1 with evaluation.json, without test scoring,
registry changes or deployment. Restart the local processes after reboot.

## Local batch monitoring

Keep the exported model, DVC dataset and training environment in place.
Create the monitoring environment once with `python -m venv .monitor-env` and
`.\.monitor-env\Scripts\python.exe -m pip install -r requirements-monitor.txt`.

- Run `.\.venv\Scripts\python.exe monitor.py` to generate validation and simulated
  HTML reports plus demo.json in reports/. No server is needed.
- With the Prefect server running, use `.\.prefect-env\Scripts\python.exe monitor_flow.py`
  instead to also save a local Prefect artifact.
- Append `--batch path/to/batch.csv` to either command for current.html and current.json.
  Provide the same 19 fields as the prediction API, optionally including Churn (Yes/No).
  Use a representative batch. Avoid concurrent runs because report names are reused.

Each run compares active model scores and features against the training split. The demo resamples
validation customers with month-to-month contracts and tenure of at most six months.
It deliberately omits labels for this artificial group. Scores use a 0.5 decision cutoff.
F1, precision and recall require labels. ROC-AUC also requires both classes.

The starting rule flags a Jensen-Shannon distance of at least 0.10 per feature.
Four of 19 flagged inputs trigger the 20% batch alert. Score drift is separate.
These are demonstration thresholds. Calibrate them with historical batches before
acting on alerts. The watcher below is opt-in. API requests are not stored as training data.
Keep local reports private because they contain distribution statistics.

## Local live monitoring

For a new checkout, create a private .env in the project root with a unique
GRAFANA_PASSWORD value before running Compose. Never commit this file.
Run `docker compose up -d` to start the stack. Open http://127.0.0.1:3000/d/churn-live
as a viewer, http://127.0.0.1:9090/targets for scrape health and
http://127.0.0.1:8001/docs for manual predictions.

Only POST /predict is counted. Counters reset when the API restarts.
Prometheus scrapes every five seconds and retains up to seven days with a 512 MB
retention target. Grafana displays one-minute mean latency and predicted churn
share only when requests occur. Smoke tests generate requests including 4xx.
The dashboard tracks decisions, not actual customer outcomes. No customer
fields are used as labels. Ports are loopback-only. Local users can view metrics.

## Automated retraining and local promotion

With Prefect running, use the following commands in a project terminal.
The watcher is a foreground process. Stop with Ctrl+C and restart after reboot.

```powershell
.\.prefect-env\Scripts\python.exe retrain_flow.py          # simulation only
.\.prefect-env\Scripts\python.exe retrain_flow.py --watch  # poll every minute
.\.prefect-env\Scripts\python.exe retrain_flow.py --inbox  # one real run
```

Deliver a complete data/incoming.csv by renaming a finished file into place.
Only use new labeled customers with the 21 original columns, unique IDs and
at least 500 rows including 100 of each class. Keep one watcher and avoid
concurrent commits or deployments. The watcher remembers the last successful
file hash and skips unchanged input. For a failed batch, correct the file or
rerun manually. Incoming and accepted data remain local under data/.

Evidently must flag input drift. The candidate refits the active classifier on
original training rows plus the training portions of accepted batches and 70%
of the incoming batch. The remaining 30% is held out. Require a gain of at
least 0.01 F1 with no recall loss on this holdout, and at most 0.005 F1 loss
on original validation. These thresholds are initial policy choices.
The original test set is never scored. The demo overweights recent monthly
customers from the training split and only compares on validation.

A passing candidate receives a local MLflow version. Registration alone does
not activate it. Clean main, CI, temporary Docker smoke checks and live checks
must pass. The active bundle models/serving.joblib and churn-api:live determine
the served version. Failure restores the prior bundle and attempts Docker
rollback. The separate original training flow is a historical v3 comparison.

## Local alerts

Open http://127.0.0.1:3000/d/churn-live for firing and pending counts,
http://127.0.0.1:9090/alerts for rule details and http://127.0.0.1:9093
for active alerts. Use `docker compose logs -f alert-log` for firing and
resolved notifications. Delivery stays in Docker. No external notifications
or desktop popups are configured. Recreating the log container loses its logs.

- API metrics unreachable for 30s or monitoring component unreachable for 30s.
- Mean latency above 500 ms for 1m or more than 5% server errors for 30s.
  Both need at least ten estimated requests in a rolling two-minute window.
- Drift in the most recent explicit CSV batch for 10s. A new clear batch resets it.
  Demo runs never update the signal. No batch means unknown. Check the age with
  `time() - churn_batch_timestamp_seconds` in Prometheus.
- Scrapes and evaluations run every 5s. The first notification waits another 5s.
  An outage of Prometheus or Docker itself cannot be reported by this stack.
  Check Prometheus directly if Alertmanager or the receiver is unavailable.

Test without affecting live traffic using
`docker compose exec -T prometheus promtool test rules /etc/prometheus/rules/alerts.test`.

## End-to-end integration test

With Docker Compose up, local Prefect running, the DVC data present, and the
exported model and registry available, run from the project root:

```powershell
.\.venv\Scripts\python.exe integration.py
```

Run without concurrent deployments. This checks the live stack with synthetic
requests (including expected 422s), compares the registry and exported model
on validation rows, refreshes demo reports and creates local Prefect and
MLflow dry runs. It checks normal and simulated drift and runs promtool tests.
The simulation has promotion disabled. No test labels are scored.

A separate localhost Compose project reuses the existing model with a test
version number to exercise deployment. A deliberate version mismatch must
restore the prior container image and bundle. The script checks predictions,
removes its temporary Docker resources and verifies the live bundle checksum.
It does not promote a real newly trained model or inject live outages.
