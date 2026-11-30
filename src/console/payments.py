"""Real unseen payments: look one up, or replay many into Kafka."""
from __future__ import annotations

import logging
import random
import threading

from src.console.jobs import Job
from src.ingestion.common import Publisher, ensure_topics, producer_settings
from src.ingestion.producer import load_replay_rows, replay, to_messages

logger = logging.getLogger("payguard.console.payments")

# Positions (1-based) of a genuine and a flagged payment in the replay order.
PRESETS = {"genuine": 2, "fraud": 79}
EDITABLE = ["TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain", "C1", "C13", "C14"]


class _Stopped(Exception):
    pass


class Payments:
    def __init__(self, cfg, replay_dir, rows):
        self.cfg, self.replay_dir, self.limit = cfg, replay_dir, rows
        self.rows = None
        self.messages = []
        self.load_error = None
        self.job = Job("Stream")
        self.sent = 0
        self.total = 0
        self.stop_requested = threading.Event()

    def load_in_background(self):
        threading.Thread(target=self.load, daemon=True).start()

    def load(self):
        try:
            rows = load_replay_rows(self.replay_dir, self.cfg["holdout_fraction"], self.limit)
            self.messages = list(to_messages(rows, self.cfg["key_column"]))
            self.rows = rows
            logger.info("Loaded %d replay payments", len(rows))
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            logger.exception("Could not load replay payments")

    @property
    def ready(self):
        return self.rows is not None

    def _require_ready(self):
        if not self.ready:
            raise RuntimeError(self.load_error or "Payments are still loading; try again in a few seconds")

    def sample(self, kind):
        self._require_ready()
        if kind in PRESETS:
            index = min(PRESETS[kind], len(self.messages)) - 1
        elif kind == "random_fraud":
            index = random.choice([i for i, m in enumerate(self.messages) if m[2] == 1])
        elif kind == "random":
            index = random.randrange(len(self.messages))
        else:
            raise ValueError(f"Unknown payment kind: {kind}")
        _, record, label = self.messages[index]
        return {"transaction": record, "actual": label, "position": index + 1, "editable": EDITABLE}

    def send_one(self, transaction, publisher=None):
        """Put one payment on the raw topic, as a payment system would."""
        publisher = publisher or self._publisher()
        key = transaction.get(self.cfg["key_column"])
        publisher.send(self.cfg["topics"]["raw"], transaction, key=None if key is None else str(key))
        publisher.flush()

    def _publisher(self):
        from confluent_kafka import Producer

        ensure_topics(self.cfg)
        return Publisher(Producer(producer_settings(self.cfg)))

    def start_stream(self, count, rate):
        self._require_ready()
        count = min(count, len(self.rows))
        if self.job.running:
            raise RuntimeError("A stream is already running")
        self.stop_requested.clear()
        self.sent, self.total = 0, count

        def work(job):
            publisher = self._publisher()

            def pace(seconds):
                self.sent += 1
                job.message = f"Sent {self.sent} of {count}"
                if self.stop_requested.wait(seconds):
                    raise _Stopped

            try:
                replay(self.rows.iloc[:count], publisher, self.cfg, rate=rate, sleep=pace)
                self.sent = count
                job.message = f"Finished: {count} payments sent"
            except _Stopped:
                publisher.flush()
                job.message = f"Stopped after {self.sent} payments"

        self.job.start(work)

    def stop_stream(self):
        self.stop_requested.set()

    def state(self):
        return {**self.job.state(), "sent": self.sent, "total": self.total,
                "ready": self.ready, "available": len(self.messages), "load_error": self.load_error}
