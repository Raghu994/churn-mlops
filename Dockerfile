FROM python:3.14-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CHURN_MODEL_PATH=/app/models/serving.joblib
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-api.txt
COPY api.py preprocessing.py ./
COPY models/serving.joblib ./models/serving.joblib
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"]
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
