"""Replay unseen IEEE-CIS transactions into Kafka, oldest first.

Run from the repo root:
    python -m src.ingestion.producer --limit 200 --rate 10

Only the newest 20% of the labelled data (the model's holdout) is replayed, so the
stream contains transactions the model did not train on. The fraud label is removed
from each transaction and published separately, the way confirmed outcomes would
arrive later in a real payment system.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd

from src.ingestion.common import CONFIG_PATH, Publisher, ensure_topics, load_config, producer_settings

TARGET = "isFraud"
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"

logger = logging.getLogger("payguard.producer")


def load_replay_rows(raw_dir, holdout_fraction, limit, chunksize=50_000):
    """Return the first `limit` holdout transactions in time order, joined with identity.

    The transaction file is large, so it is read in chunks.
    """
    raw_dir = Path(raw_dir)
    transactions_path = raw_dir / "train_transaction.csv"
    times = pd.read_csv(transactions_path, usecols=[TIME_COL])[TIME_COL].sort_values()
    holdout_start = times.iloc[int(len(times) * (1 - holdout_fraction))]

    selected = None
    for chunk in pd.read_csv(transactions_path, chunksize=chunksize):
        chunk = chunk[chunk[TIME_COL] >= holdout_start]
        if chunk.empty:
            continue
        selected = chunk if selected is None else pd.concat([selected, chunk])
        selected = selected.nsmallest(limit, TIME_COL)

    identity = pd.read_csv(raw_dir / "train_identity.csv")
    merged = selected.merge(identity, on=ID_COL, how="left")
    return merged.sort_values(TIME_COL, kind="stable").reset_index(drop=True)


def to_messages(rows, key_column):
    """Yield (key, transaction, label). Missing values become JSON null."""
    records = json.loads(rows.to_json(orient="records", double_precision=15))
    for record in records:
        label = record.pop(TARGET, None)
        key = record.get(key_column)
        yield None if key is None else str(key), record, label


def replay(rows, publisher, cfg, rate=0.0, sleep=time.sleep):
    """Publish each transaction (and its label). `rate` is messages per second; 0 = no limit."""
    sent = 0
    for key, record, label in to_messages(rows, cfg["key_column"]):
        publisher.send(cfg["topics"]["raw"], record, key=key)
        if label is not None:
            publisher.send(cfg["topics"]["labels"],
                           {ID_COL: record[ID_COL], TARGET: label}, key=key)
        sent += 1
        if sent % 100 == 0:
            logger.info("sent %d transactions", sent)
        if rate > 0:
            sleep(1.0 / rate)
    publisher.flush()
    return sent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=200, help="number of transactions to replay")
    parser.add_argument("--rate", type=float, default=10.0, help="messages per second, 0 = no limit")
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from confluent_kafka import Producer

    cfg = load_config(args.config)
    ensure_topics(cfg)
    logger.info("loading %d holdout transactions from %s", args.limit, cfg["raw_dir"])
    rows = load_replay_rows(cfg["raw_dir"], cfg["holdout_fraction"], args.limit)
    sent = replay(rows, Publisher(Producer(producer_settings(cfg))), cfg, rate=args.rate)
    logger.info("done: %d transactions delivered to %s", sent, cfg["topics"]["raw"])


if __name__ == "__main__":
    main()
