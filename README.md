# Customer churn prediction · Local MLOps

Train a churn classifier, serve it through FastAPI, and see how it behaves when the customer mix changes. A local pipeline checks new labeled batches for drift, evaluates a replacement model, and rolls back a deployment if the API fails verification.

[Quick start](#quick-start) · [Evaluation results](evaluation.json) · [Operations guide](docs/operations.md) · [Integration tests](integration.py)

[![Training, drift detection, model promotion, Docker deployment and monitoring](docs/architecture.png)](docs/architecture.svg)

## What the model caught

On 1,057 held-out customers, the tuned logistic regression model caught **210 of 281 churners**. It missed 71 and flagged 179 customers who stayed. The trade-off matters if each retention call costs time or money.

| ROC-AUC | Recall | Precision | F1 |
| ---: | ---: | ---: | ---: |
| 0.845 | 74.7% | 54.0% | 62.7% |

The experiment used a stratified 70/15/15 split of 7,043 IBM Telco records. Preprocessing was fit on the training split. After comparing logistic regression, random forest and XGBoost, 30 Optuna trials improved validation F1 from 0.618 to 0.632. Test labels were reserved for final evaluation. The class-weighted score uses a 0.5 cutoff and should not be interpreted as a calibrated probability.

## Quick start

Tested with Python 3.14, Git and PowerShell on Windows. Docker Desktop with Linux containers is needed for the full stack. Run commands from the project root. The data, trained artifacts and service credentials stay on your machine.

### 1. Set up the environment and verify the data

```powershell
git clone https://github.com/Raghu994/churn-mlops.git
cd churn-mlops
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m venv .dvc-env
.\.dvc-env\Scripts\python.exe -m pip install dvc==3.67.1
Invoke-WebRequest https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv -OutFile data/raw/churn.csv
.\.dvc-env\Scripts\dvc.exe status
python validate_data.py
```

Check that DVC reports the data is up to date before training. The [IBM source](https://github.com/IBM/telco-customer-churn-on-icp4d) is external. The [DVC pointer](data/raw/churn.csv.dvc) records the expected version.

### 2. Train, tune and serve

```powershell
python train.py
python tune.py
python export_model.py
python -m pytest -q
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs), expand **POST /predict** and run the supplied example. **GET /health** shows the actual local model version. Stop Uvicorn with Ctrl+C.

On first export, the version comes from the new run in `models/evaluation.json`. Later exports preserve the active version. The committed [evaluation snapshot](evaluation.json) documents the original experiment. Only load model files from trusted sources.

### 3. Start the monitored API

Create a local Grafana password once. The following command leaves an existing `.env` untouched.

```powershell
if (!(Test-Path .env)) { python -c "import secrets; open('.env','x').write('GRAFANA_PASSWORD='+secrets.token_urlsafe(32))" }
docker compose up --build -d
docker compose ps
```

| Local service | What to check |
| --- | --- |
| [FastAPI](http://127.0.0.1:8001/docs) | Send a prediction and inspect the response |
| [Grafana](http://127.0.0.1:3000/d/churn-live) | Watch latency, error counts and churn decisions |
| [Prometheus](http://127.0.0.1:9090/targets) | Verify scrape health |
| [Alertmanager](http://127.0.0.1:9093) | Inspect active alerts |

Stop the stack with `docker compose down`. To inspect experiments separately, run `mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001`.

## Try the drift and rollback tests

The [operations guide](docs/operations.md) covers the separate Prefect and Evidently environments, alert rules and optional Git hook. With those environments installed, Prefect running and the Compose stack healthy, run the integration suite.

```powershell
python integration.py
```

The suite compares the served model with MLflow, simulates a shift toward newer month-to-month customers and exercises deployment in an isolated Docker project. A deliberate version mismatch should trigger recovery. The test checks the restored image, bundle and predictions.

## When can a model replace the current one?

1. **Detect drift.** The optional watcher expects at least 500 new labeled customers, including 100 per class. Four flagged inputs out of 19 trigger retraining.
2. **Compare models.** On the new batch holdout, F1 must gain at least one percentage point without reducing recall. Original validation F1 may drop at most half a point.
3. **Verify deployment.** Local tests and an isolated container check run before the API switches. A failed live check triggers a rollback attempt.

These thresholds are starting assumptions for a local demonstration. Drift tests use resampled data and the rollback exercise uses a test version. A real promotion on newly collected customer outcomes has yet to be evaluated. The CI/CD workflow uses a local Git hook. Publishing this repository does not deploy a public API.
