"""Score the transaction stream through the PayGuard API.

Run from the repo root (Kafka and the API must be up):
    python -m src.ingestion.consumer

For each message on the raw topic:
  * a scored transaction goes to the scores topic, and also to alerts if flagged
  * a message that can never be scored goes to the dead-letter topic
  * if the API is unavailable the consumer retries, then stops without committing,
    so the transaction is read again later and is never silently approved

The offset is committed only after the output is confirmed by Kafka (at-least-once),
so downstream readers should treat TransactionID as the unique key.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import signal
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from src.ingestion.common import CONFIG_PATH, Publisher, ensure_topics, load_config, producer_settings

ID_COL = "TransactionID"
AMOUNT_COL = "TransactionAmt"
REJECTED_STATUSES = (400, 422)  # the transaction itself is bad; retrying cannot help

logger = logging.getLogger("payguard.consumer")


class ApiUnavailable(RuntimeError):
    """The scoring API could not give an answer after all attempts."""


class RejectedTransaction(ValueError):
    """The scoring API refused this transaction."""


def http_post(url, body, timeout):
    """POST a JSON body and return (status code, response bytes)."""
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def score(body, cfg, post=http_post, sleep=time.sleep):
    """Return (API result, request latency in ms), retrying temporary failures."""
    url = cfg["api_url"].rstrip("/") + "/predict"
    failure = "no attempt made"
    for attempt in range(1, cfg["api_max_attempts"] + 1):
        started = time.perf_counter()
        try:
            status, response = post(url, body, cfg["request_timeout_seconds"])
        except OSError as exc:  # refused connection, DNS failure, timeout
            failure = repr(exc)
        else:
            if status == 200:
                return json.loads(response), (time.perf_counter() - started) * 1000
            if status in REJECTED_STATUSES:
                raise RejectedTransaction(f"HTTP {status}: {response[:2000].decode(errors='replace')}")
            failure = f"HTTP {status}"
        if attempt < cfg["api_max_attempts"]:
            delay = cfg["api_backoff_seconds"] * 2 ** (attempt - 1)
            logger.warning("API call failed (%s); retrying in %.1fs", failure, delay)
            sleep(delay)
    raise ApiUnavailable(f"Scoring API unavailable at {url}: {failure}")


def _now():
    return datetime.now(timezone.utc).isoformat()


def handle_message(value, key, source, publisher, cfg, post=http_post, sleep=time.sleep):
    """Score one raw message and publish the outcome.

    Returns (outcome, latency_ms) where outcome is "scored", "alert" or "dlq".
    """
    def dead_letter(reason, error):
        logger.error("dead-lettered %s: %s (%s)", source, reason, error[:200])
        publisher.send(cfg["topics"]["dlq"], {
            "reason": reason,
            "error": error,
            "raw": None if value is None else value.decode("utf-8", errors="replace"),
            "source": source,
            "failed_at": _now(),
        }, key=key)
        return "dlq", None

    try:
        transaction = json.loads(value)
        if not isinstance(transaction, dict):
            raise ValueError("message is not a JSON object")
    except (TypeError, ValueError) as exc:
        return dead_letter("invalid_json", str(exc))

    try:
        result, latency_ms = score(value, cfg, post=post, sleep=sleep)
    except RejectedTransaction as exc:
        return dead_letter("rejected_by_api", str(exc))

    event = {
        ID_COL: transaction.get(ID_COL),
        AMOUNT_COL: transaction.get(AMOUNT_COL),
        "card_key": None if key is None else key.decode("utf-8", errors="replace"),
        "fraud_probability": result["fraud_probability"],
        "fraud_prediction": result["fraud_prediction"],
        "latency_ms": round(latency_ms, 2),
        "scored_at": _now(),
        "source": source,
    }
    publisher.send(cfg["topics"]["scores"], event, key=key)
    outcome = "scored"
    if result["fraud_prediction"]:
        publisher.send(cfg["topics"]["alerts"], event, key=key)
        outcome = "alert"
    logger.info("%-5s txn=%s card=%s amount=%s p=%s %.1f ms",
                "ALERT" if outcome == "alert" else "ok", event[ID_COL], event["card_key"],
                event[AMOUNT_COL], _format_probability(event["fraud_probability"]), latency_ms)
    return outcome, latency_ms


def _format_probability(probability):
    return "n/a" if probability is None else f"{probability:.4f}"


def percentile(values, fraction):
    """Nearest-rank percentile of a non-empty list."""
    ordered = sorted(values)
    rank = math.ceil(fraction * len(ordered))
    return ordered[max(0, min(len(ordered), rank) - 1)]


def summarize(counts, latencies):
    text = (f"processed={sum(counts.values())} ok={counts['scored']} "
            f"alerts={counts['alert']} dead-lettered={counts['dlq']}")
    if latencies:
        text += "".join(f" p{int(f * 100)}={percentile(latencies, f):.1f}ms"
                        for f in (0.50, 0.95, 0.99))
    return text


def run(consumer, publisher, cfg, max_messages=None, should_stop=lambda: False,
        post=http_post, sleep=time.sleep, summary_every=100):
    """Consume until stopped. Commits each offset only after its output is delivered."""
    counts = {"scored": 0, "alert": 0, "dlq": 0}
    latencies = []
    try:
        while not should_stop() and (max_messages is None or sum(counts.values()) < max_messages):
            message = consumer.poll(1.0)
            if message is None:
                continue
            if message.error():
                if message.error().fatal():
                    raise RuntimeError(f"Fatal Kafka error: {message.error()}")
                logger.warning("Kafka error: %s", message.error())
                continue
            source = {"topic": message.topic(), "partition": message.partition(),
                      "offset": message.offset()}
            outcome, latency_ms = handle_message(message.value(), message.key(), source,
                                                 publisher, cfg, post=post, sleep=sleep)
            publisher.flush()
            consumer.commit(message=message, asynchronous=False)
            counts[outcome] += 1
            if latency_ms is not None:
                latencies.append(latency_ms)
                del latencies[:-10_000]  # percentiles cover the most recent requests
            if sum(counts.values()) % summary_every == 0:
                logger.info(summarize(counts, latencies))
    finally:
        logger.info("summary: %s", summarize(counts, latencies))
        consumer.close()
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-messages", type=int, help="stop after this many messages")
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from confluent_kafka import Consumer, Producer

    cfg = load_config(args.config)
    ensure_topics(cfg)

    stop_requested = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop_requested.append(True))

    consumer = Consumer({
        "bootstrap.servers": cfg["bootstrap_servers"],
        "group.id": cfg["consumer_group"],
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    })
    consumer.subscribe([cfg["topics"]["raw"]])
    logger.info("consuming %s, scoring at %s", cfg["topics"]["raw"], cfg["api_url"])
    run(consumer, Publisher(Producer(producer_settings(cfg))), cfg,
        max_messages=args.max_messages, should_stop=lambda: bool(stop_requested))


if __name__ == "__main__":
    main()
