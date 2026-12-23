import os
from time import perf_counter
from fastapi import Request, Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator

VERSION = 3
EXAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 1020.0
}
YesNo = Literal["Yes", "No"]
Addon = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
                              json_schema_extra={"examples": [EXAMPLE]})
    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Addon
    OnlineBackup: Addon
    DeviceProtection: Addon
    TechSupport: Addon
    StreamingTV: Addon
    StreamingMovies: Addon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)",
                           "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)

    @model_validator(mode="after")
    def check_services(self):
        if self.TotalCharges is None and self.tenure:
            raise ValueError("TotalCharges can be null only at zero tenure")
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("MultipleLines must match PhoneService")
        for addon in (self.OnlineSecurity, self.OnlineBackup, self.DeviceProtection,
                      self.TechSupport, self.StreamingTV, self.StreamingMovies):
            if (self.InternetService == "No") != (addon == "No internet service"):
                raise ValueError("Internet add-ons must match InternetService")
        return self


@asynccontextmanager
async def lifespan(app):
    path = os.getenv("CHURN_MODEL_PATH", str(Path(__file__).parent / "models/serving.joblib"))
    app.state.version = VERSION
    if Path(path).is_file():
        import joblib
        bundle = joblib.load(path)
        app.state.version = int(bundle["version"])
        app.state.model = bundle["model"]
    else:
        import mlflow
        db = Path(__file__).resolve().with_name("mlflow.db")
        mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
        app.state.model = mlflow.sklearn.load_model(f"models:/ChurnClassifier/{VERSION}")
    yield


app = FastAPI(title="Customer Churn API", lifespan=lifespan)


requests = Counter("churn_requests", "POST /predict responses by status class", ["status"])
predictions = Counter("churn_predictions", "Model predictions by decision", ["decision"])
latency = Histogram("churn_latency_seconds", "Time to handle POST /predict",
                    buckets=(.005, .01, .02, .05, .1, .25, .5, 1, 2.5, 5))
for status in ("2xx", "4xx", "5xx"):
    requests.labels(status)
for label in ("Yes", "No"):
    predictions.labels(label)


@app.middleware("http")
async def measure(request: Request, call_next):
    if request.method != "POST" or request.url.path != "/predict":
        return await call_next(request)
    start = perf_counter()
    status = "5xx"
    try:
        response = await call_next(request)
        status = f"{response.status_code // 100}xx"
        return response
    finally:
        requests.labels(status).inc()
        latency.observe(perf_counter() - start)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health():
    return {"status": "ready", "model_version": app.state.version}


@app.post("/predict")
def predict(customer: Customer):
    """Return a weighted model score, not a calibrated probability."""
    frame = pd.DataFrame([customer.model_dump()])
    score = float(app.state.model.predict_proba(frame)[0, 1])
    decision = "Yes" if score >= 0.5 else "No"
    predictions.labels(decision).inc()
    return {"churn": decision,
            "churn_score": score, "model_version": app.state.version}
