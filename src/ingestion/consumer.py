"""Score transactions through PayGuard API and update Redis feature state.

Processing order:
1. Consume raw transaction.
2. Validate transaction.
3. Score through FastAPI.
4. Publish score/alert or DLQ event.
5. Confirm Kafka delivery.
6. Update Redis feature state atomically.
7. Commit Kafka offset.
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

from src.ingestion.common import (
    CONFIG_PATH,
    Publisher,
    ensure_topics,
    load_config,
    producer_settings,
)

from src.features.store_service import (
    FeatureStoreService,
    RedisFeatureStoreBackend,
)

ID_COL = "TransactionID"
AMOUNT_COL = "TransactionAmt"

REJECTED_STATUSES = (400, 422)

logger = logging.getLogger("payguard.consumer")


class ApiUnavailable(RuntimeError):
    """Scoring API unavailable after retries."""


class RejectedTransaction(ValueError):
    """API rejected the transaction."""


def http_post(url, body, timeout):
    """POST JSON and return status code and response bytes."""

    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()

    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def score(body, cfg, post=http_post, sleep=time.sleep):
    """Score a transaction with retry handling."""

    url = cfg["api_url"].rstrip("/") + "/predict"
    failure = "no attempt made"

    for attempt in range(1, cfg["api_max_attempts"] + 1):

        started = time.perf_counter()

        try:
            status, response = post(
                url,
                body,
                cfg["request_timeout_seconds"],
            )

        except OSError as exc:
            failure = repr(exc)

        else:

            if status == 200:
                return (
                    json.loads(response),
                    (time.perf_counter() - started) * 1000,
                )

            if status in REJECTED_STATUSES:
                raise RejectedTransaction(
                    f"HTTP {status}: "
                    f"{response[:2000].decode(errors='replace')}"
                )

            failure = f"HTTP {status}"

        if attempt < cfg["api_max_attempts"]:

            delay = cfg["api_backoff_seconds"] * 2 ** (attempt - 1)

            logger.warning(
                "API call failed (%s); retrying in %.1fs",
                failure,
                delay,
            )

            sleep(delay)

    raise ApiUnavailable(
        f"Scoring API unavailable at {url}: {failure}"
    )


def _now():
    return datetime.now(timezone.utc).isoformat()


def _extract_card_identifier(transaction):
    """Use the same identity precedence as FastAPI."""

    identifier = transaction.get("user_id")

    if identifier is None or not str(identifier).strip():
        identifier = transaction.get("card1")

    if identifier is None or not str(identifier).strip():
        return None

    return str(identifier).strip()


def _validate_feature_state_fields(transaction):
    """Validate fields required for an idempotent Redis update."""

    transaction_id = transaction.get(ID_COL)

    if transaction_id is None or not str(transaction_id).strip():
        raise ValueError("TransactionID is required")

    card_id = _extract_card_identifier(transaction)

    if card_id is None:
        raise ValueError("user_id or card1 is required")

    timestamp = transaction.get("timestamp")

    if timestamp is None:
        timestamp = transaction.get("TransactionDT")

    if timestamp is None:
        raise ValueError("timestamp or TransactionDT is required")

    amount = transaction.get("amount")

    if amount is None:
        amount = transaction.get(AMOUNT_COL)

    if amount is None:
        raise ValueError("TransactionAmt or amount is required")

    try:
        amount = float(amount)
    except (TypeError, ValueError):
        raise ValueError("Transaction amount must be numeric")

    if not math.isfinite(amount) or amount < 0:
        raise ValueError("Transaction amount must be finite and non-negative")

    return card_id


def handle_message(
    value,
    key,
    source,
    publisher,
    cfg,
    post=http_post,
    sleep=time.sleep,
):
    """Score and publish one transaction."""

    def dead_letter(reason, error):

        logger.error(
            "dead-lettered %s: %s (%s)",
            source,
            reason,
            error[:200],
        )

        publisher.send(
            cfg["topics"]["dlq"],
            {
                "reason": reason,
                "error": error,
                "raw": (
                    None
                    if value is None
                    else value.decode("utf-8", errors="replace")
                ),
                "source": source,
                "failed_at": _now(),
            },
            key=key,
        )

        return "dlq", None

    # 1. Parse JSON.
    try:
        transaction = json.loads(value)

        if not isinstance(transaction, dict):
            raise ValueError("Message is not a JSON object")

    except (TypeError, ValueError) as exc:
        return dead_letter("invalid_json", str(exc))

    # 3. Score through FastAPI.
    try:
        result, latency_ms = score(
            value,
            cfg,
            post=post,
            sleep=sleep,
        )

    except RejectedTransaction as exc:
        return dead_letter("rejected_by_api", str(exc))

    # 4. Construct scoring event.
    event = {
        ID_COL: transaction.get(ID_COL),
        AMOUNT_COL: transaction.get(AMOUNT_COL, transaction.get("amount")),
        "card_key": (
            None
            if key is None
            else key.decode("utf-8", errors="replace")
        ),
        "fraud_probability": result["fraud_probability"],
        "fraud_prediction": result["fraud_prediction"],
        "latency_ms": round(latency_ms, 2),
        "scored_at": _now(),
        "source": source,
    }

    # 5. Publish score.
    publisher.send(
        cfg["topics"]["scores"],
        event,
        key=key,
    )

    outcome = "scored"

    # 6. Publish alert if fraudulent.
    if result["fraud_prediction"]:

        publisher.send(
            cfg["topics"]["alerts"],
            event,
            key=key,
        )

        outcome = "alert"

    logger.info(
        "%-5s txn=%s card=%s amount=%s p=%s %.1f ms",
        "ALERT" if outcome == "alert" else "ok",
        event[ID_COL],
        event["card_key"],
        event[AMOUNT_COL],
        _format_probability(event["fraud_probability"]),
        latency_ms,
    )

    return outcome, latency_ms


def _format_probability(probability):
    return "n/a" if probability is None else f"{probability:.4f}"


def percentile(values, fraction):
    """Nearest-rank percentile."""

    ordered = sorted(values)
    rank = math.ceil(fraction * len(ordered))

    return ordered[max(0, min(len(ordered), rank) - 1)]


def summarize(counts, latencies):

    text = (
        f"processed={sum(counts.values())} "
        f"ok={counts['scored']} "
        f"alerts={counts['alert']} "
        f"dead-lettered={counts['dlq']}"
    )

    if latencies:

        text += "".join(
            f" p{int(f * 100)}={percentile(latencies, f):.1f}ms"
            for f in (0.50, 0.95, 0.99)
        )

    return text


def run(
    consumer,
    publisher,
    cfg,
    feature_store=None,
    max_messages=None,
    should_stop=lambda: False,
    post=http_post,
    sleep=time.sleep,
    summary_every=100,
):
    """Consume, publish, update Redis, and finally commit offsets."""

    

    counts = {
        "scored": 0,
        "alert": 0,
        "dlq": 0,
    }

    latencies = []

    try:
        if (
            feature_store is not None
            and not isinstance(feature_store.backend, RedisFeatureStoreBackend)
        ):
            raise RuntimeError("Kafka consumer requires Redis backend")

        while (
            not should_stop()
            and (
                max_messages is None
                or sum(counts.values()) < max_messages
            )
        ):

            message = consumer.poll(1.0)

            if message is None:
                continue

            if message.error():

                if message.error().fatal():
                    raise RuntimeError(
                        f"Fatal Kafka error: {message.error()}"
                    )

                logger.warning("Kafka error: %s", message.error())
                continue

            source = {
                "topic": message.topic(),
                "partition": message.partition(),
                "offset": message.offset(),
            }

            # STEP 1: Score and publish.
            outcome, latency_ms = handle_message(
                message.value(),
                message.key(),
                source,
                publisher,
                cfg,
                post=post,
                sleep=sleep,
            )

            # STEP 2: Confirm Kafka output delivery.
            publisher.flush()

            # STEP 3: Update Redis only for successfully scored messages.
            if outcome in ("scored", "alert") and feature_store is not None:

                transaction = json.loads(message.value())

                card_id = _extract_card_identifier(transaction)

                if card_id is None and message.key() is not None:
                    card_id = message.key().decode("utf-8")

                # Bad data can never succeed on a retry, so it must not stop
                # the stream: the score is already published. Redis errors are
                # not caught, so the offset stays uncommitted until Redis is back.
                try:
                    if card_id is None:
                        raise ValueError("card identifier missing")

                    feature_store.update_user_state_with_transaction(
                        user_id=card_id,
                        transaction=transaction,
                    )

                except (TypeError, ValueError, OverflowError) as exc:
                    logger.warning(
                        "Feature state not updated: transaction=%s (%s)",
                        transaction.get(ID_COL),
                        exc,
                    )

                else:
                    logger.debug(
                        "Redis updated: transaction=%s card=%s",
                        transaction.get(ID_COL),
                        card_id,
                    )

            # STEP 4: Commit after the output and any state update are done.
            consumer.commit(
                message=message,
                asynchronous=False,
            )

            counts[outcome] += 1

            if latency_ms is not None:

                latencies.append(latency_ms)
                del latencies[:-10_000]

            if sum(counts.values()) % summary_every == 0:

                logger.info(
                    summarize(counts, latencies)
                )

    finally:

        logger.info(
            "summary: %s",
            summarize(counts, latencies),
        )

        consumer.close()

    return counts


def main(argv=None):

    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )

    parser.add_argument(
        "--max-messages",
        type=int,
        help="Stop after this many messages",
    )

    parser.add_argument(
        "--config",
        default=CONFIG_PATH,
    )

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    from confluent_kafka import Consumer, Producer

    cfg = load_config(args.config)

    ensure_topics(cfg)

    # Redis is mandatory for the Kafka state-update workflow.
    feature_store = FeatureStoreService(prefer_redis=True)

    if not isinstance(feature_store.backend, RedisFeatureStoreBackend):

        raise RuntimeError(
            "Redis is unavailable. Kafka consumer will not start "
            "with an in-memory feature store."
        )

    logger.info("Redis feature store connected successfully")

    stop_requested = []

    for signum in (signal.SIGINT, signal.SIGTERM):

        signal.signal(
            signum,
            lambda *_: stop_requested.append(True),
        )

    consumer = Consumer({
        "bootstrap.servers": cfg["bootstrap_servers"],
        "group.id": cfg["consumer_group"],
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    })

    consumer.subscribe([
        cfg["topics"]["raw"]
    ])

    logger.info(
        "consuming %s, scoring at %s",
        cfg["topics"]["raw"],
        cfg["api_url"],
    )

    run(
        consumer,
        Publisher(Producer(producer_settings(cfg))),
        cfg,
        feature_store=feature_store,
        max_messages=args.max_messages,
        should_stop=lambda: bool(stop_requested),
    )


if __name__ == "__main__":
    main()