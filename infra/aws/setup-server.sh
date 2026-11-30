#!/bin/bash
# Run on the server by deploy.ps1, after the code bundle has been unpacked.
# Safe to run again: it keeps the API key and the server's MLflow records.
set -euo pipefail

BUCKET="$1"
HOST="$2"
cd /opt/payguard

echo "== downloading model, MLflow records and data"
aws s3 cp "s3://${BUCKET}/release/artifacts.tar.gz" /tmp/artifacts.tar.gz --only-show-errors
aws s3 cp "s3://${BUCKET}/release/data.tar.gz" /tmp/data.tar.gz --only-show-errors

# The Airflow container (user 50000) owns its work folder after the first run.
sudo rm -rf /tmp/release && mkdir -p /tmp/release
tar -xzf /tmp/artifacts.tar.gz -C /tmp/release
tar -xzf /tmp/data.tar.gz -C .

mkdir -p models reports/demo
cp /tmp/release/models/payguard-lightgbm.joblib models/

if [ ! -d mlflow-store ]; then
    mkdir mlflow-store
    cp /tmp/release/mlflow.db mlflow-store/
    cp -r /tmp/release/mlruns mlflow-store/
    python3 infra/aws/rewrite_mlflow_paths.py mlflow-store/mlflow.db file:/mlflow/mlruns
fi

if [ ! -d reports/demo/airflow ]; then
    cp -r /tmp/release/reports/demo/airflow reports/demo/
    sudo chown -R 50000:0 reports/demo/airflow
fi
chmod -R a+rX data models
rm -f /tmp/artifacts.tar.gz /tmp/data.tar.gz

# Settings and the API key live only on the server.
if [ ! -f .env ]; then
    umask 077
    {
        echo "COMPOSE_PROJECT_NAME=payguard"
        echo "COMPOSE_FILE=docker-compose.yml:infra/aws/docker-compose.aws.yml"
        echo "PAYGUARD_HOST=${HOST}"
        echo "PAYGUARD_API_KEY=$(openssl rand -hex 32)"
    } > .env
else
    sed -i "s|^PAYGUARD_HOST=.*|PAYGUARD_HOST=${HOST}|" .env
fi

bash infra/aws/setup-web.sh

echo "== building and starting the services"
docker compose up -d --build

echo "== waiting for the API"
for _ in $(seq 1 60); do
    if curl --fail --silent http://127.0.0.1:8000/health > /dev/null; then
        docker compose ps
        exit 0
    fi
    sleep 5
done

echo "The API did not become healthy." >&2
docker compose ps
docker compose logs --tail 50 payguard-api
exit 1
