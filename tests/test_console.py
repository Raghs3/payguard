"""Web console: live totals, drift injection and the API guard. No services needed."""
import asyncio
import json

import pandas as pd
import pytest

from src.console.app import create_app
from src.console.drift import DriftCheck, inject_drift
from src.console.history import HistoryComparison, add_history_features
from src.console.jobs import Busy, Job
from src.console.lab import FEATURES
from src.console.live import LiveStats
from src.console.settings import load_settings


def score(txn, probability, flagged):
    return {"TransactionID": txn, "fraud_probability": probability,
            "fraud_prediction": flagged, "latency_ms": 10.0}


def test_live_stats_join_labels_that_arrive_late():
    stats = LiveStats()
    stats.add("scores", score(1, 0.9, True))
    stats.add("scores", score(2, 0.8, True))
    stats.add("scores", score(3, 0.01, False))
    for txn, fraud in ((1, 1), (2, 0), (3, 1)):
        stats.add("labels", {"TransactionID": txn, "isFraud": fraud})
    stats.add("dlq", {"reason": "invalid_json"})

    view = stats.snapshot()

    assert view["counts"] == {"scored": 3, "alerts": 2, "dead_lettered": 1, "labelled": 3,
                              "frauds": 2, "caught": 1, "false_alarms": 1}
    assert [event["TransactionID"] for event in view["recent"]] == [3, 2, 1]
    assert view["recent"][0]["actual"] == 1
    assert [event["TransactionID"] for event in view["alerts"]] == [2, 1]
    assert sum(view["histogram"]) == 3
    stats.reset()
    assert stats.snapshot()["counts"]["scored"] == 0


def test_inject_drift_changes_a_copy_only():
    frame = pd.DataFrame({"TransactionAmt": [10.0, 20.0], "ProductCD": ["W", "W"], "C1": [1.0, 2.0]})

    drifted = inject_drift(frame, amount_multiplier=2, product_share=1, counter_scale=3, counter_offset=2)

    assert drifted["TransactionAmt"].tolist() == [20.0, 40.0]
    assert drifted["ProductCD"].tolist() == ["C", "C"]
    assert drifted["C1"].tolist() == [5.0, 8.0]
    assert frame["TransactionAmt"].tolist() == [10.0, 20.0]


def test_restore_puts_back_the_saved_report(tmp_path):
    check = DriftCheck(tmp_path, tmp_path / "model.joblib", tmp_path)
    assert check.restore() is False
    check.monitoring_dir.mkdir(parents=True)
    check.original_path.write_text(json.dumps({"retraining_trigger": True}), encoding="utf-8")
    check.report_path.write_text(json.dumps({"retraining_trigger": False}), encoding="utf-8")
    assert check.saved_trigger() is False

    assert check.restore() is True
    assert check.saved_trigger() is True


def test_job_refuses_to_run_twice_and_records_errors():
    import threading

    release = threading.Event()
    job = Job("Test")
    job.start(lambda _job: release.wait(5))
    with pytest.raises(Busy):
        job.start(lambda _job: None)
    release.set()
    job.thread.join(5)

    job.start(lambda _job: 1 / 0)
    job.thread.join(5)
    assert job.state()["running"] is False
    assert "ZeroDivisionError" in job.state()["error"]


def test_card_history_only_sees_earlier_payments():
    frame = pd.DataFrame({"TransactionID": [1, 2, 3], "TransactionDT": [100, 130, 150],
                          "TransactionAmt": [10.0, 30.0, 20.0], "card1": [7, 7, 8], "addr2": [87.0, 87.0, None]})

    enriched = add_history_features(frame)

    assert enriched["txn_count_1h"].tolist() == [0, 1, 0]
    # The 1-hour total includes the payment being scored; the count does not.
    assert enriched["total_amt_1h"].tolist() == [10.0, 40.0, 20.0]
    assert "txn_count_1h" not in frame


def test_history_comparison_reports_every_window(tmp_path):
    rows = 1000
    data = pd.DataFrame({name: [i % 7 for i in range(rows)] for name in FEATURES})
    data["ProductCD"] = "W"
    data["TransactionID"] = range(rows)
    data["TransactionDT"] = range(0, rows * 60, 60)
    data["isFraud"] = [int(i % 9 == 0) for i in range(rows)]
    data.to_csv(tmp_path / "train_transaction.csv", index=False)
    comparison = HistoryComparison(tmp_path, tmp_path / "work", rows=rows, trees=5)
    assert comparison.summary() is None

    results = comparison.run()

    assert [row["payments"] for row in results] == [400, 200, 200, 200, 1000]
    assert all(row["change"] == pytest.approx(row["with"] - row["without"]) for row in results)
    assert comparison.summary()["total"] == 5
    comparison.reset()
    assert comparison.results == []


class Client:
    """Calls the app directly, so the tests need no extra HTTP test package."""

    def __init__(self, app):
        self.app = app

    def call(self, method, path, body=None, headers=None):
        path, _, query = path.partition("?")
        payload = b"" if body is None else json.dumps(body).encode()
        sent = dict(headers or {})
        if body is not None:
            sent["content-type"] = "application/json"
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
                 "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
                 "query_string": query.encode(), "client": ("test", 1), "server": ("test", 80),
                 "headers": [(k.lower().encode(), v.encode()) for k, v in sent.items()]}
        messages = []

        async def run():
            incoming = [{"type": "http.request", "body": payload, "more_body": False}]

            async def receive():
                if incoming:
                    return incoming.pop()
                await asyncio.sleep(3600)

            async def send(message):
                messages.append(message)

            await self.app(scope, receive, send)

        asyncio.run(run())
        status = next(m["status"] for m in messages if m["type"] == "http.response.start")
        return status, b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")


@pytest.fixture
def client(tmp_path):
    settings = load_settings({"PAYGUARD_REPORTS_DIR": str(tmp_path), "PAYGUARD_WORK_DIR": str(tmp_path),
                              "PAYGUARD_MODEL_PATH": str(tmp_path / "missing.joblib"),
                              "PAYGUARD_AIRFLOW_MODEL": str(tmp_path / "missing-copy.joblib")})
    return Client(create_app(settings, start_background=False))


HEADERS = {"X-PayGuard-Console": "1"}


def test_page_is_served(client):
    status, body = client.call("GET", "/")
    assert status == 200
    assert b"PayGuard Console" in body


def test_actions_need_the_console_header(client):
    assert client.call("POST", "/api/reset", {})[0] == 403
    status, body = client.call("POST", "/api/reset", {}, HEADERS)
    assert status == 200
    assert "Cleared the live view" in json.loads(body)["done"]


def test_payments_report_that_they_are_still_loading(client):
    assert client.call("GET", "/api/payments/sample")[0] == 503
    assert client.call("POST", "/api/stream/start", {}, HEADERS)[0] == 409


def test_bad_input_is_rejected(client):
    assert client.call("POST", "/api/drift/run", {"mode": "other"}, HEADERS)[0] == 422
    assert client.call("POST", "/api/stream/start", {"count": 0}, HEADERS)[0] == 422
    assert client.call("GET", "/api/airflow/log?run_id=x&task_id=x")[0] == 422
    assert client.call("GET", "/api/card/a.b")[0] == 422
