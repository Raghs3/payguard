"""Console settings, all from environment variables (defaults suit a local run)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    api_url: str
    mlflow_url: str
    airflow_url: str
    airflow_user: str
    airflow_password: str
    redis_host: str
    redis_port: int
    mlflow_public_url: str
    airflow_public_url: str
    replay_dir: Path          # full labelled data: payments to replay, promotion demo
    sample_dir: Path          # sample used by the drift check and by Airflow
    live_model: Path          # model the API serves (read only)
    airflow_model: Path       # copy that Airflow retrains against
    reports_dir: Path         # shared with Airflow: monitoring/ and retraining/
    benchmark_csv: Path
    work_dir: Path            # scratch space for the promotion demo
    replay_rows: int


def load_settings(env=None) -> Settings:
    env = os.environ if env is None else env

    def text(name, default):
        return env.get(name) or default

    def path(name, default):
        return Path(text(name, default))

    return Settings(
        api_url=text("PAYGUARD_API_URL", "http://127.0.0.1:8000"),
        mlflow_url=text("MLFLOW_URL", "http://127.0.0.1:5000"),
        airflow_url=text("AIRFLOW_URL", "http://127.0.0.1:8080"),
        airflow_user=text("AIRFLOW_USER", "admin"),
        airflow_password=text("AIRFLOW_PASSWORD", ""),
        redis_host=text("REDIS_HOST", "127.0.0.1"),
        redis_port=int(text("REDIS_PORT", "6379")),
        mlflow_public_url=text("MLFLOW_PUBLIC_URL", "http://127.0.0.1:5000"),
        airflow_public_url=text("AIRFLOW_PUBLIC_URL", "http://127.0.0.1:8080"),
        replay_dir=path("PAYGUARD_REPLAY_DIR", "data/raw"),
        sample_dir=path("PAYGUARD_SAMPLE_DIR", "data/processed/airflow_sample"),
        live_model=path("PAYGUARD_MODEL_PATH", "models/payguard-lightgbm.joblib"),
        airflow_model=path("PAYGUARD_AIRFLOW_MODEL",
                           "reports/demo/airflow/models/payguard-lightgbm.joblib"),
        reports_dir=path("PAYGUARD_REPORTS_DIR", "reports/demo/airflow/reports"),
        benchmark_csv=path("PAYGUARD_BENCHMARK_CSV", "reports/benchmark_results.csv"),
        work_dir=path("PAYGUARD_WORK_DIR", "data/processed/console_work"),
        replay_rows=int(text("PAYGUARD_REPLAY_ROWS", "2000")),
    )
