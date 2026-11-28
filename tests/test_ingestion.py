"""Kafka ingestion tests. No broker, API or private data needed."""
import json

import numpy as np
import pandas as pd
import pytest

from src.ingestion import consumer as scorer
from src.ingestion.common import Publisher, load_config
from src.ingestion.producer import load_replay_rows, replay, to_messages

CFG = load_config(env={})
TOPICS = CFG["topics"]
SOURCE = {"topic": TOPICS["raw"], "partition": 0, "offset": 7}


class FakeProducer:
    def __init__(self, delivery_error=None):
        self.sent = []
        self.delivery_error = delivery_error

    def produce(self, topic, value, key, on_delivery):
        self.sent.append((topic, key, json.loads(value)))
        on_delivery(self.delivery_error, None)

    def poll(self, _timeout):
        return 0

    def flush(self, _timeout):
        return 0


class FakeMessage:
    def __init__(self, value, offset=0):
        self._value, self._offset = value, offset

    def error(self):
        return None

    def value(self):
        return self._value

    def key(self):
        return b"1234"

    def topic(self):
        return TOPICS["raw"]

    def partition(self):
        return 0

    def offset(self):
        return self._offset


class FakeConsumer:
    def __init__(self, messages):
        self.messages = list(messages)
        self.committed = []
        self.closed = False

    def poll(self, _timeout):
        return self.messages.pop(0) if self.messages else None

    def commit(self, message, asynchronous):
        self.committed.append(message.offset())

    def close(self):
        self.closed = True


def api_returning(status, body):
    calls = []

    def post(url, data, timeout):
        calls.append(url)
        return status, json.dumps(body).encode()

    post.calls = calls
    return post


def handle(value, post, producer):
    return scorer.handle_message(value, b"1234", SOURCE, Publisher(producer), CFG,
                                 post=post, sleep=lambda _: None)


def topics_sent(producer):
    return [topic for topic, _, _ in producer.sent]


TRANSACTION = json.dumps({"TransactionID": 1, "TransactionAmt": 50.0}).encode()


def test_environment_overrides_addresses():
    cfg = load_config(env={"KAFKA_BOOTSTRAP_SERVERS": "kafka:19092",
                           "PAYGUARD_API_URL": "http://api:8000"})
    assert cfg["bootstrap_servers"] == "kafka:19092"
    assert cfg["api_url"] == "http://api:8000"


def test_replay_rows_are_oldest_holdout_rows_in_time_order(tmp_path):
    # Written out of order on purpose: times 100..109, holdout is the newest 20%.
    times = [105, 109, 100, 108, 101, 107, 102, 106, 103, 104]
    pd.DataFrame({"TransactionID": range(10), "TransactionDT": times,
                  "isFraud": 0}).to_csv(tmp_path / "train_transaction.csv", index=False)
    pd.DataFrame({"TransactionID": [3], "DeviceType": ["mobile"]}).to_csv(
        tmp_path / "train_identity.csv", index=False)

    rows = load_replay_rows(tmp_path, holdout_fraction=0.2, limit=5, chunksize=3)

    assert rows["TransactionDT"].tolist() == [108, 109]
    assert rows["DeviceType"].tolist()[0] == "mobile"


def test_messages_drop_the_label_and_turn_missing_values_into_null():
    rows = pd.DataFrame({"TransactionID": [1], "card1": [1234], "isFraud": [1],
                         "dist1": [np.nan], "DeviceType": [None]})

    [(key, record, label)] = list(to_messages(rows, "card1"))

    assert key == "1234"
    assert label == 1
    assert "isFraud" not in record
    assert record["dist1"] is None and record["DeviceType"] is None


def test_replay_publishes_transaction_and_label_under_the_card_key():
    rows = pd.DataFrame({"TransactionID": [1, 2], "card1": [7, 8], "isFraud": [0, 1]})
    producer = FakeProducer()

    assert replay(rows, Publisher(producer), CFG) == 2

    assert topics_sent(producer) == [TOPICS["raw"], TOPICS["labels"]] * 2
    assert producer.sent[0][1] == "7"
    assert producer.sent[3][2] == {"TransactionID": 2, "isFraud": 1}


def test_failed_delivery_raises():
    publisher = Publisher(FakeProducer(delivery_error="broker down"))
    publisher.send(TOPICS["raw"], {"a": 1})
    with pytest.raises(RuntimeError, match="broker down"):
        publisher.flush()


def test_legitimate_transaction_goes_to_scores_only():
    producer = FakeProducer()
    post = api_returning(200, {"fraud_prediction": False, "fraud_probability": 0.01})

    outcome, latency = handle(TRANSACTION, post, producer)

    assert outcome == "scored" and latency >= 0
    assert topics_sent(producer) == [TOPICS["scores"]]
    assert producer.sent[0][2]["TransactionID"] == 1
    assert post.calls == [CFG["api_url"] + "/predict"]


def test_flagged_transaction_also_raises_an_alert():
    producer = FakeProducer()
    post = api_returning(200, {"fraud_prediction": True, "fraud_probability": 0.97})

    outcome, _ = handle(TRANSACTION, post, producer)

    assert outcome == "alert"
    assert topics_sent(producer) == [TOPICS["scores"], TOPICS["alerts"]]


@pytest.mark.parametrize("value", [b"not json", b"[1, 2]", None])
def test_unreadable_message_is_dead_lettered_without_calling_the_api(value):
    producer = FakeProducer()
    post = api_returning(200, {})

    outcome, _ = handle(value, post, producer)

    assert outcome == "dlq" and post.calls == []
    assert topics_sent(producer) == [TOPICS["dlq"]]
    assert producer.sent[0][2]["reason"] == "invalid_json"


def test_rejected_transaction_is_dead_lettered_without_retry():
    producer = FakeProducer()
    post = api_returning(422, {"detail": {"missing_features": ["card1"]}})

    outcome, _ = handle(TRANSACTION, post, producer)

    assert outcome == "dlq" and len(post.calls) == 1
    assert "missing_features" in producer.sent[0][2]["error"]


@pytest.mark.parametrize("status", [500, 503, 404])
def test_unavailable_api_retries_then_stops_without_output(status):
    producer = FakeProducer()
    post = api_returning(status, {})

    with pytest.raises(scorer.ApiUnavailable):
        handle(TRANSACTION, post, producer)

    assert len(post.calls) == CFG["api_max_attempts"]
    assert producer.sent == []


def test_connection_error_is_retried_until_it_succeeds():
    attempts = []

    def flaky(url, data, timeout):
        attempts.append(url)
        if len(attempts) < 3:
            raise ConnectionRefusedError("not up yet")
        return 200, b'{"fraud_prediction": false, "fraud_probability": 0.2}'

    outcome, _ = handle(TRANSACTION, flaky, FakeProducer())

    assert outcome == "scored" and len(attempts) == 3


def test_run_commits_each_delivered_message():
    consumer = FakeConsumer([FakeMessage(TRANSACTION, 0), FakeMessage(b"bad", 1)])
    post = api_returning(200, {"fraud_prediction": False, "fraud_probability": 0.1})

    counts = scorer.run(consumer, Publisher(FakeProducer()), CFG, max_messages=2,
                        post=post, sleep=lambda _: None)

    assert counts == {"scored": 1, "alert": 0, "dlq": 1}
    assert consumer.committed == [0, 1] and consumer.closed


@pytest.mark.parametrize("producer, status, error", [
    (FakeProducer(), 503, scorer.ApiUnavailable),
    (FakeProducer(delivery_error="broker down"), 200, RuntimeError),
])
def test_run_does_not_commit_when_scoring_or_delivery_fails(producer, status, error):
    consumer = FakeConsumer([FakeMessage(TRANSACTION)])
    post = api_returning(status, {"fraud_prediction": False, "fraud_probability": 0.1})

    with pytest.raises(error):
        scorer.run(consumer, Publisher(producer), CFG, max_messages=1,
                   post=post, sleep=lambda _: None)

    assert consumer.committed == [] and consumer.closed


def test_percentile_uses_nearest_rank():
    values = list(range(1, 101))
    assert scorer.percentile(values, 0.50) == 50
    assert scorer.percentile(values, 0.99) == 99
    assert scorer.percentile([5.0], 0.95) == 5.0
