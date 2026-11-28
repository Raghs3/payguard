"""Settings, topic setup and reliable publishing shared by the producer and consumer."""
from __future__ import annotations

import json
import os
from pathlib import Path

CONFIG_PATH = Path("configs/kafka.json")


def load_config(path=CONFIG_PATH, env=None):
    """Read the JSON config; environment variables override the two addresses."""
    env = os.environ if env is None else env
    cfg = json.loads(Path(path).read_text())
    cfg["bootstrap_servers"] = env.get("KAFKA_BOOTSTRAP_SERVERS", cfg["bootstrap_servers"])
    cfg["api_url"] = env.get("PAYGUARD_API_URL", cfg["api_url"])
    return cfg


def producer_settings(cfg):
    """Durable settings: wait for all in-sync replicas and never duplicate on retry."""
    return {
        "bootstrap.servers": cfg["bootstrap_servers"],
        "enable.idempotence": True,
        "acks": "all",
        "compression.type": "lz4",
        "linger.ms": 5,
    }


def ensure_topics(cfg):
    """Create any missing PayGuard topic. Safe to call on every start."""
    from confluent_kafka import KafkaError, KafkaException
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": cfg["bootstrap_servers"]})
    topics = []
    for kind, name in cfg["topics"].items():
        settings = {}
        if kind == "raw":
            settings["retention.ms"] = str(cfg["raw_retention_days"] * 24 * 60 * 60 * 1000)
        topics.append(NewTopic(name, num_partitions=cfg["partitions"],
                               replication_factor=cfg["replication_factor"], config=settings))
    for future in admin.create_topics(topics).values():
        try:
            future.result(timeout=30)
        except KafkaException as exc:
            if exc.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


class Publisher:
    """Wrap a Kafka producer so failed deliveries raise instead of passing silently."""

    def __init__(self, producer):
        self.producer = producer
        self.errors = []

    def _on_delivery(self, error, _message):
        if error is not None:
            self.errors.append(str(error))

    def send(self, topic, value, key=None):
        if isinstance(value, dict):
            value = json.dumps(value).encode("utf-8")
        while True:
            try:
                self.producer.produce(topic, value=value, key=key, on_delivery=self._on_delivery)
                break
            except BufferError:  # local queue is full: let deliveries drain, then retry
                self.producer.poll(1.0)
        self.producer.poll(0)

    def flush(self, timeout=30.0):
        """Block until everything sent so far is confirmed by the broker."""
        remaining = self.producer.flush(timeout)
        if remaining or self.errors:
            errors, self.errors = self.errors, []
            raise RuntimeError(f"Kafka delivery failed: {remaining} unconfirmed, errors={errors[:5]}")
