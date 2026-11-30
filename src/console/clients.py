"""Small HTTP clients for the API, Airflow and MLflow (standard library only)."""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request

DAG_ID = "payguard_fraud_model_retraining"
TASKS = ["check_drift_triggers", "prepare_training_data", "train_and_gate_challenger", "notify_status"]


class ServiceError(RuntimeError):
    """A service could not be reached or refused the request."""

    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


def http(url, method="GET", body=None, headers=None, timeout=10, as_text=False):
    headers = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:600]
        raise ServiceError(f"HTTP {exc.code}: {detail}", status=exc.code) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ServiceError(f"Cannot reach {urllib.parse.urlsplit(url).netloc}: {exc}") from exc
    if as_text:
        return payload
    try:
        return json.loads(payload) if payload else {}
    except ValueError as exc:
        raise ServiceError("The service did not answer with JSON") from exc


class Airflow:
    def __init__(self, url, user, password):
        self.url = url.rstrip("/")
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        self.headers = {"Authorization": f"Basic {token}"}

    def _call(self, path, **kwargs):
        headers = {**self.headers, **kwargs.pop("headers", {})}
        return http(f"{self.url}/api/v1{path}", headers=headers, timeout=20, **kwargs)

    def healthy(self):
        state = http(f"{self.url}/health", timeout=5)
        return all(state.get(part, {}).get("status") == "healthy" for part in ("metadatabase", "scheduler"))

    def runs(self, limit=8):
        found = self._call(f"/dags/{DAG_ID}/dagRuns?order_by=-start_date&limit={limit}")
        return found.get("dag_runs", [])

    def trigger(self, run_id):
        # A paused DAG would leave the new run queued for ever.
        self._call(f"/dags/{DAG_ID}", method="PATCH", body={"is_paused": False})
        return self._call(f"/dags/{DAG_ID}/dagRuns", method="POST", body={"dag_run_id": run_id})

    def run(self, run_id):
        quoted = urllib.parse.quote(run_id, safe="")
        info = self._call(f"/dags/{DAG_ID}/dagRuns/{quoted}")
        found = self._call(f"/dags/{DAG_ID}/dagRuns/{quoted}/taskInstances").get("task_instances", [])
        by_id = {task["task_id"]: task for task in found}
        info["tasks"] = [
            {"task_id": name,
             "state": by_id.get(name, {}).get("state"),
             "duration": by_id.get(name, {}).get("duration"),
             "try_number": by_id.get(name, {}).get("try_number")}
            for name in TASKS
        ]
        return info

    def log(self, run_id, task_id, try_number=1):
        quoted = urllib.parse.quote(run_id, safe="")
        return self._call(
            f"/dags/{DAG_ID}/dagRuns/{quoted}/taskInstances/{task_id}/logs/{int(try_number)}?full_content=true",
            headers={"Accept": "text/plain"}, as_text=True,
        )


class MLflow:
    def __init__(self, url):
        self.url = url.rstrip("/") + "/api/2.0/mlflow"

    def _post(self, path, body):
        return http(self.url + path, method="POST", body=body)

    def _get(self, path):
        return http(self.url + path)

    def experiments(self):
        return self._get("/experiments/search?max_results=50").get("experiments", [])

    def runs(self, experiment_id, limit=25):
        body = {"experiment_ids": [experiment_id], "max_results": limit,
                "order_by": ["attributes.start_time DESC"]}
        found = []
        for run in self._post("/runs/search", body).get("runs", []):
            info, data = run.get("info", {}), run.get("data", {})
            tags = {t["key"]: t["value"] for t in data.get("tags", [])}
            found.append({
                "name": info.get("run_name") or tags.get("mlflow.runName") or info.get("run_id"),
                "start_time": info.get("start_time"),
                "status": info.get("status"),
                "metrics": {m["key"]: m["value"] for m in data.get("metrics", [])},
                "decision": tags.get("decision"),
            })
        return found

    def model_versions(self):
        return self._get("/model-versions/search?max_results=50").get("model_versions", [])

    def log_run(self, experiment, run_name, metrics, tags=None):
        """Record one finished run with its metrics; creates the experiment if needed."""
        match = [e for e in self.experiments() if e["name"] == experiment]
        experiment_id = (match[0]["experiment_id"] if match
                         else self._post("/experiments/create", {"name": experiment})["experiment_id"])
        now = int(time.time() * 1000)
        run_id = self._post("/runs/create", {
            "experiment_id": experiment_id, "start_time": now, "run_name": run_name})["run"]["info"]["run_id"]
        self._post("/runs/log-batch", {
            "run_id": run_id,
            "metrics": [{"key": k, "value": float(v), "timestamp": now, "step": 0} for k, v in metrics.items()],
            "tags": [{"key": k, "value": str(v)} for k, v in (tags or {}).items()],
        })
        self._post("/runs/update", {"run_id": run_id, "status": "FINISHED", "end_time": now})
