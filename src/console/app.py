"""Web console API and page.

It has no login of its own: it must only be reachable through the HTTPS proxy,
which asks for the password (see infra/aws/Caddyfile).

    uvicorn src.console.app:app --port 8090
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import shutil
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.console.clients import TASKS, Airflow, MLflow, ServiceError, http
from src.console.drift import DEFAULT_DRIFT, MONITORED, DriftCheck
from src.console.history import HISTORY_FEATURES, HistoryComparison
from src.console.jobs import Busy, Job
from src.console.lab import STEPS, Lab
from src.console.live import LiveConsumer, LiveStats
from src.console.payments import Payments
from src.console.settings import load_settings
from src.ingestion.common import load_config
from src.models.model_package import load_model_package

logger = logging.getLogger("payguard.console")
STATIC = Path(__file__).parent / "static"
# Browsers cannot add this header to a cross-site request, so other sites
# cannot press the console's buttons with a saved login.
ACTION_HEADER = "x-payguard-console"


class ScoreRequest(BaseModel):
    transaction: dict[str, Any]
    via_kafka: bool = False


class StreamRequest(BaseModel):
    count: int = Field(300, ge=1, le=2000)
    rate: float = Field(15, ge=1, le=100)


class DriftRequest(BaseModel):
    mode: str = Field(pattern="^(normal|drift)$")
    amount_multiplier: float = Field(DEFAULT_DRIFT["amount_multiplier"], ge=0.1, le=20)
    product_share: float = Field(DEFAULT_DRIFT["product_share"], ge=0, le=1)
    counter_scale: float = Field(DEFAULT_DRIFT["counter_scale"], ge=0.1, le=10)
    counter_offset: float = Field(DEFAULT_DRIFT["counter_offset"], ge=0, le=20)


def file_hash(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def read_manifests(reports_dir, limit=6):
    files = sorted((Path(reports_dir) / "retraining").glob("retraining_manifest_*.json"), reverse=True)
    found = []
    for path in files[:limit]:
        try:
            found.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return found


def _time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def create_app(settings=None, start_background=True):
    settings = settings or load_settings()
    cfg = load_config()
    cfg["api_url"] = settings.api_url

    stats = LiveStats()
    live = LiveConsumer(cfg, stats)
    payments = Payments(cfg, settings.replay_dir, settings.replay_rows)
    airflow = Airflow(settings.airflow_url, settings.airflow_user, settings.airflow_password)
    mlflow = MLflow(settings.mlflow_url)
    drift = DriftCheck(settings.sample_dir, settings.airflow_model, settings.reports_dir)
    lab = Lab(settings.replay_dir, settings.work_dir, tracker=mlflow)
    history = HistoryComparison(settings.replay_dir, settings.work_dir)
    # One heavy job at a time: the server has two processors.
    heavy = Job("A drift check, promotion step or comparison")
    heavy_kind = {"value": None}
    model_cache: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(_app):
        if start_background:
            live.start()
            payments.load_in_background()
        yield

    app = FastAPI(title="PayGuard Console", lifespan=lifespan)
    app.state.stats, app.state.payments, app.state.drift, app.state.lab = stats, payments, drift, lab
    app.state.history = history

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD") and ACTION_HEADER not in request.headers:
            return JSONResponse(status_code=403, content={"detail": "Missing console header"})
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ServiceError)
    async def service_error(_request, exc):
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(Busy)
    async def busy(_request, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    def ask(check):
        try:
            return {"ok": bool(check()), "detail": ""}
        except Exception as exc:
            return {"ok": False, "detail": str(exc)[:200]}

    def redis_client():
        import redis

        return redis.Redis(host=settings.redis_host, port=settings.redis_port,
                           decode_responses=True, socket_timeout=3, socket_connect_timeout=3)

    def model_info():
        digest = file_hash(settings.live_model)
        if digest and model_cache.get("hash") != digest:
            package = load_model_package(settings.live_model)
            model = package["model"]
            model_cache.update(hash=digest, features=len(package["feature_names"]),
                               trees=getattr(model, "n_estimators", None),
                               leaves=getattr(model, "num_leaves", None))
        copy = file_hash(settings.airflow_model)
        return {**model_cache, "hash": digest, "airflow_copy_hash": copy,
                "copy_matches": bool(digest) and digest == copy}

    @app.get("/api/status")
    def status():
        keys = {}

        def redis_ok():
            client = redis_client()
            keys["count"] = client.dbsize()
            return True

        services = {
            "Model API": ask(lambda: http(settings.api_url + "/health", timeout=5).get("model_loaded")),
            "Kafka stream": {"ok": live.connected and live.is_alive(), "detail": ""},
            "Redis": ask(redis_ok),
            "Airflow": ask(airflow.healthy),
            "MLflow": ask(lambda: mlflow.experiments() is not None),
        }
        return {"services": services, "redis_keys": keys.get("count"), "model": model_info(),
                "payments": payments.state(),
                "links": {"mlflow": settings.mlflow_public_url, "airflow": settings.airflow_public_url}}

    # ---- payments ---------------------------------------------------------
    @app.get("/api/payments/sample")
    def sample(kind: str = "genuine"):
        try:
            return payments.sample(kind)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.post("/api/payments/score")
    def score(request: ScoreRequest):
        started = time.perf_counter()
        try:
            result = http(settings.api_url + "/predict", method="POST", body=request.transaction, timeout=20)
        except ServiceError as exc:
            if exc.status == 422:
                raise HTTPException(422, str(exc)) from exc
            raise
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        result["sent_to_kafka"] = False
        if request.via_kafka:
            try:
                payments.send_one(request.transaction)
            except Exception as exc:
                raise HTTPException(502, f"Scored, but Kafka refused it: {exc}") from exc
            result["sent_to_kafka"] = True
        return result

    @app.post("/api/stream/start")
    def stream_start(request: StreamRequest):
        try:
            payments.start_stream(request.count, request.rate)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return payments.state()

    @app.post("/api/stream/stop")
    def stream_stop():
        payments.stop_stream()
        return payments.state()

    @app.get("/api/live")
    def live_view():
        redis_keys = None
        try:
            redis_keys = redis_client().dbsize()
        except Exception:
            pass
        return {**stats.snapshot(), "stream": payments.state(), "redis_keys": redis_keys}

    @app.post("/api/live/reset")
    def live_reset():
        stats.reset()
        return {"ok": True}

    @app.get("/api/card/{card}")
    def card(card: str):
        if not card.isalnum():
            raise HTTPException(422, "A card key is letters and numbers only")
        try:
            value = redis_client().get(f"payguard:user:{card}")
        except Exception as exc:
            raise HTTPException(502, f"Redis is unavailable: {exc}") from exc
        if value is None:
            raise HTTPException(404, "No history stored for this card yet")
        return {"card": card, "state": json.loads(value)}

    # ---- does card history help? -----------------------------------------
    @app.get("/api/history")
    def history_state():
        return {"job": heavy.state() if heavy_kind["value"] == "history" else {"running": False},
                "results": history.results, "summary": history.summary(), "features": HISTORY_FEATURES}

    @app.post("/api/history/run")
    def history_run():
        def work(job):
            def progress(text):
                job.message = text

            history.run(progress)
            job.message = "Finished"

        previous = heavy_kind["value"]
        heavy_kind["value"] = "history"
        if not heavy.running:
            history.reset()  # so the page never shows the previous result as this one
        try:
            heavy.start(work)
        except Busy:
            heavy_kind["value"] = previous
            raise
        return heavy.state()

    # ---- drift and retraining --------------------------------------------
    @app.get("/api/drift")
    def drift_state():
        return {"job": heavy.state() if heavy_kind["value"] == "drift" else {"running": False},
                "result": drift.last, "saved_trigger": drift.saved_trigger(),
                "defaults": DEFAULT_DRIFT, "monitored": MONITORED}

    @app.post("/api/drift/run")
    def drift_run(request: DriftRequest):
        settings_used = request.model_dump(exclude={"mode"})

        def work(job):
            def progress(text):
                job.message = text

            result = drift.run(request.mode, settings_used, progress)
            try:
                mlflow.log_run("payguard-monitoring", f"{request.mode}_traffic",
                               {"pr_auc": result["performance"]["cur_pr_auc"],
                                "drifted_features": result["data"]["drifted_features_count"]},
                               {"retrain_needed": result["retrain"]})
            except Exception as exc:
                logger.warning("Could not log the drift check to MLflow: %s", exc)
            job.message = "Finished"

        previous = heavy_kind["value"]
        heavy_kind["value"] = "drift"
        if not heavy.running:
            drift.last = None  # so the page never shows the previous result as this one
        try:
            heavy.start(work)
        except Busy:
            heavy_kind["value"] = previous
            raise
        return heavy.state()

    @app.get("/api/drift/report")
    def drift_report():
        page = drift.monitoring_dir / "monitoring_dashboard.html"
        if not page.exists():
            raise HTTPException(404, "No report yet: run a drift check first")
        return FileResponse(page, media_type="text/html")

    @app.get("/api/airflow/runs")
    def airflow_runs():
        return {"runs": airflow.runs(), "tasks": TASKS}

    @app.post("/api/airflow/trigger")
    def airflow_trigger():
        if heavy.running:
            raise HTTPException(409, "Wait for the running check to finish first")
        if any(run["state"] in ("queued", "running") for run in airflow.runs()):
            raise HTTPException(409, "A DAG run is already in progress")
        run_id = "console_" + datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        airflow.trigger(run_id)
        return {"run_id": run_id}

    @app.get("/api/airflow/run")
    def airflow_run(run_id: str):
        info = airflow.run(run_id)
        manifest = None
        if info.get("start_date"):
            start = _time(info["start_date"])
            end = _time(info["end_date"]) if info.get("end_date") else None
            for item in read_manifests(settings.reports_dir, limit=30):
                written = _time(item["timestamp"])
                if written >= start and (end is None or written <= end):
                    manifest = item
                    break
        return {"run": info, "manifest": manifest}

    @app.get("/api/airflow/log")
    def airflow_log(run_id: str, task_id: str, try_number: int = 1):
        if task_id not in TASKS:
            raise HTTPException(422, "Unknown task")
        return {"log": airflow.log(run_id, task_id, max(try_number, 1))[-20_000:]}

    # ---- promotion demo ---------------------------------------------------
    @app.get("/api/lab")
    def lab_state():
        return {"job": heavy.state() if heavy_kind["value"] == "lab" else {"running": False},
                "steps": STEPS, "results": lab.results}

    def start_lab(run_all):
        def work(job):
            def progress(text):
                job.message = text

            while lab.run_next(progress) is not None and run_all:
                pass
            job.message = "Finished"

        previous = heavy_kind["value"]
        heavy_kind["value"] = "lab"
        try:
            heavy.start(work)
        except Busy:
            heavy_kind["value"] = previous
            raise
        return heavy.state()

    @app.post("/api/lab/step")
    def lab_step():
        return start_lab(run_all=False)

    @app.post("/api/lab/all")
    def lab_all():
        return start_lab(run_all=True)

    @app.post("/api/lab/reset")
    def lab_reset():
        if heavy.running:
            raise HTTPException(409, "Wait for the running step to finish first")
        lab.reset()
        return {"ok": True}

    # ---- models -----------------------------------------------------------
    @app.get("/api/models")
    def models():
        benchmark = []
        try:
            with open(settings.benchmark_csv, newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    benchmark.append({"model": row["model"], "pr_auc": float(row["pr_auc_mean"]),
                                      "roc_auc": float(row["roc_auc_mean"]),
                                      "precision_at_k": float(row["precision_at_k_mean"])})
        except OSError:
            pass
        try:
            experiments, versions, error = mlflow.experiments(), mlflow.model_versions(), None
        except ServiceError as exc:
            experiments, versions, error = [], [], str(exc)
        return {"benchmark": benchmark, "experiments": experiments, "versions": versions,
                "model": model_info(), "mlflow_error": error}

    @app.get("/api/models/runs")
    def model_runs(experiment_id: str):
        return {"runs": mlflow.runs(experiment_id)}

    @app.get("/api/retraining")
    def retraining():
        return {"manifests": read_manifests(settings.reports_dir)}

    # ---- reset ------------------------------------------------------------
    @app.post("/api/reset")
    def reset():
        """Return the demo to its starting state. Never changes the deployed model."""
        if heavy.running or payments.job.running:
            raise HTTPException(409, "Stop the stream and wait for running checks first")
        done = ["Cleared the live view"]
        stats.reset()
        done.append("Restored the saved monitoring report" if drift.restore()
                    else "No saved monitoring report to restore")
        lab.reset()
        done.append("Cleared the promotion demo")
        history.reset()
        done.append("Cleared the card history comparison")
        live_hash = file_hash(settings.live_model)
        if live_hash and file_hash(settings.airflow_model) != live_hash:
            staged = Path(str(settings.airflow_model) + ".tmp")
            shutil.copyfile(settings.live_model, staged)
            os.replace(staged, settings.airflow_model)
            done.append("Copied the deployed model over the Airflow copy")
        else:
            done.append("Airflow model copy already matches the deployed model")
        return {"done": done}

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main_app():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return create_app()
