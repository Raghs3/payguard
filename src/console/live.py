"""A running view of the scoring stream, read from the Kafka output topics."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict, deque

logger = logging.getLogger("payguard.console.live")

ID_COL = "TransactionID"
MAX_LABELS = 20_000


class LiveStats:
    """Totals and recent events since the last reset. Safe to use from two threads."""

    def __init__(self, clock=time.monotonic):
        self.lock = threading.Lock()
        self.clock = clock
        self.labels: OrderedDict = OrderedDict()   # confirmed outcomes by transaction id
        self.reset()

    def reset(self):
        with self.lock:
            self.events = deque(maxlen=5000)
            self.alerts = deque(maxlen=200)
            self.latencies = deque(maxlen=2000)
            self.times = deque(maxlen=2000)
            self.histogram = [0] * 10
            self.counts = {"scored": 0, "alerts": 0, "dead_lettered": 0,
                           "labelled": 0, "frauds": 0, "caught": 0, "false_alarms": 0}

    def add(self, kind, message):
        with self.lock:
            if kind == "labels":
                self.labels[message.get(ID_COL)] = message.get("isFraud")
                self.labels.move_to_end(message.get(ID_COL))
                while len(self.labels) > MAX_LABELS:
                    self.labels.popitem(last=False)
            elif kind == "dlq":
                self.counts["dead_lettered"] += 1
            elif kind == "scores":
                self._add_score(message)

    def _add_score(self, event):
        self.counts["scored"] += 1
        alert = bool(event.get("fraud_prediction"))
        self.counts["alerts"] += alert
        probability = event.get("fraud_probability")
        if probability is not None:
            self.histogram[min(int(probability * 10), 9)] += 1
        if event.get("latency_ms") is not None:
            self.latencies.append(event["latency_ms"])
        self.times.append(self.clock())
        self.events.append(dict(event))
        if alert:
            self.alerts.append(dict(event))

    def snapshot(self, limit=40):
        with self.lock:
            counts = dict(self.counts)
            # Joined when read: a label can arrive after its score.
            def newest(events):
                return [{**e, "actual": self.labels.get(e.get(ID_COL))} for e in list(events)[-limit:][::-1]]
            labelled = frauds = caught = false_alarms = 0
            for event in self.events:
                actual = self.labels.get(event.get(ID_COL))
                if actual is None:
                    continue
                labelled += 1
                frauds += actual == 1
                caught += actual == 1 and bool(event.get("fraud_prediction"))
                false_alarms += actual == 0 and bool(event.get("fraud_prediction"))
            ordered = sorted(self.latencies)
            now = self.clock()
            last_ten = sum(1 for t in self.times if now - t <= 10)
            counts.update(labelled=labelled, frauds=frauds, caught=caught, false_alarms=false_alarms)

            def pct(fraction):
                if not ordered:
                    return None
                return ordered[min(len(ordered) - 1, max(0, round(fraction * len(ordered)) - 1))]

            return {"counts": counts, "recent": newest(self.events), "alerts": newest(self.alerts),
                    "histogram": list(self.histogram),
                    "per_second": round(last_ten / 10, 1),
                    "latency": {"p50": pct(0.50), "p95": pct(0.95), "p99": pct(0.99)},
                    "window": len(self.events)}


class LiveConsumer(threading.Thread):
    """Reads scores, labels and dead letters. Starts at the newest message."""

    def __init__(self, cfg, stats):
        super().__init__(daemon=True)
        self.cfg, self.stats = cfg, stats
        self.connected = False

    def run(self):
        from confluent_kafka import Consumer

        from src.ingestion.common import ensure_topics

        topics = {self.cfg["topics"][kind]: kind for kind in ("scores", "labels", "dlq")}
        while True:
            consumer = None
            try:
                ensure_topics(self.cfg)
                consumer = Consumer({
                    "bootstrap.servers": self.cfg["bootstrap_servers"],
                    "group.id": "payguard-console",
                    "auto.offset.reset": "latest",
                    "enable.auto.commit": True,
                })
                consumer.subscribe(list(topics))
                while True:
                    message = consumer.poll(0.5)
                    self.connected = True
                    if message is None or message.error():
                        continue
                    try:
                        self.stats.add(topics[message.topic()], json.loads(message.value()))
                    except (TypeError, ValueError, AttributeError):
                        logger.warning("Skipped an unreadable message on %s", message.topic())
            except Exception:
                self.connected = False
                logger.exception("Live view lost Kafka; retrying")
                time.sleep(5)
            finally:
                if consumer is not None:
                    consumer.close()
