# Containerized MLflow tracking server provisioned under the `mlops` Docker Compose profile
FROM python:3.12-slim

WORKDIR /mlflow

RUN pip install --no-cache-dir "mlflow>=2.16,<3.0" "sqlalchemy>=2.0,<2.1"

EXPOSE 5000

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "sqlite:////mlflow/db/mlflow.db", "--default-artifact-root", "file:///mlflow/artifacts/mlflow"]
