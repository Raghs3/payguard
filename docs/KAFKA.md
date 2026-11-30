# Kafka streaming: how to run, demo and build on it

Transactions are replayed into Kafka, scored through the FastAPI service, and published to result topics.

```text
holdout CSV -> producer -> payguard.txn.raw.v1 -> consumer -> POST /predict (FastAPI + LightGBM)
                   |                                 |
                   v                                 +-> payguard.txn.scores.v1   every scored transaction
          payguard.txn.labels.v1                     +-> payguard.txn.alerts.v1   flagged as fraud
          (true outcome, kept apart)                 +-> payguard.txn.dlq.v1      cannot be scored
```

## Prerequisites

1. Docker Desktop running.
2. `data/raw/train_transaction.csv` and `train_identity.csv` (see [`data/README.md`](../data/README.md)).
3. A model package at `models/payguard-lightgbm.joblib`. Create it once with `python -m src.models.train_final` (a few minutes). It is not in Git.

## Run

```powershell
docker compose up -d --build                                  # Kafka, Redis, API, consumer
docker compose logs -f consumer                               # terminal 1: watch scoring
docker compose run --rm producer --limit 300 --rate 15        # terminal 2: send transactions
docker compose down                                           # stop (topics are kept)
```

`docker compose down -v` also deletes the Kafka topics, offsets and Redis history, for a clean start.

The producer takes about 25 seconds to read the CSV before the first message appears.

Read a topic directly (PowerShell):

```powershell
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:19092 --topic payguard.txn.alerts.v1 --from-beginning
```

To run the producer or consumer outside Docker, install `confluent-kafka` and run `python -m src.ingestion.producer` or `python -m src.ingestion.consumer`. Stop the Docker consumer first (`docker compose stop consumer`), or the two will share the partitions.

## Demo script (live demo and video)

The replay is deterministic. With a clean start, `--limit 300` raises alerts at transactions 79, 196, 197, 198 and 267.

1. `docker compose up -d`, then show `docker compose ps`.
2. Open `http://127.0.0.1:8000/docs` to show the API.
3. Follow the consumer logs, start the producer, and point at the `ALERT` lines.
4. Optional failure demo: `docker compose stop payguard-api`, send a few transactions, show the retries, then `docker compose up -d payguard-api` and show them being scored. Nothing is lost.

For a 15 to 30 second video, record step 3 and start recording just before the first log lines appear.

## Settings

[`configs/kafka.json`](../configs/kafka.json) holds topic names, partitions and retry settings. `KAFKA_BOOTSTRAP_SERVERS` and `PAYGUARD_API_URL` override the two addresses. The alert threshold is the API's `PAYGUARD_FRAUD_THRESHOLD` (default 0.5).

## Design choices

| Choice | Reason |
|---|---|
| One broker in KRaft mode, `apache/kafka:4.1.1` | Enough for a local demo; no ZooKeeper |
| 6 partitions, key = `card1` | Keeps one card's transactions in order. `card1` is an anonymised card field used as a stand-in for a card ID |
| Idempotent producer, `acks=all` | No duplicates from producer retries |
| Offset committed only after output is delivered | At-least-once: a crash can repeat a result, but cannot lose a transaction. Treat `TransactionID` as unique downstream |
| HTTP 400/422 or unreadable message goes to the dead-letter topic | Retrying cannot fix a bad message |
| API unavailable: retry, then stop without committing | A transaction is never silently approved; Compose restarts the consumer |
| Replay only the newest 20% of data | These rows were not used to fit the model |
| Label published to a separate topic | The scorer never sees the answer; real outcomes arrive later |

## Measured on 2026-11-28

One laptop, Docker Desktop, one consumer, first 1,000 holdout transactions sent with no rate limit.

| Measure | Result |
|---|---|
| Transactions scored | 1,000 of 1,000, none dead-lettered |
| Difference between streamed and offline model probability | none above 1e-6 |
| Throughput | 16.6 transactions per second |
| API call latency | p50 50.5 ms, p95 70.4 ms, p99 88.6 ms, max 101.8 ms |
| Flagged at threshold 0.5 | 15, all real fraud |
| Real fraud in the sample | 59, so 25% were caught at this threshold |

Latency is the API call as timed by the consumer. It excludes time spent waiting in Kafka, which grows when messages arrive faster than about 16 per second.

Failure tests (manual, same day):

| Test | Result |
|---|---|
| Invalid JSON, and a transaction with missing fields | Both reached the dead-letter topic with a reason |
| API stopped while transactions arrived, then restarted | All were scored afterwards |
| API down longer than all retries | Consumer exited, was restarted twice, committed nothing, then scored everything |
| Kafka container re-created | Topics and offsets survived |

## For the next owners

- **Monitoring and drift:** `src/monitoring/` exists but does not read the stream yet. Read `payguard.txn.scores.v1` (probability, decision, latency, time), join it with `payguard.txn.labels.v1` on `TransactionID`, and use your own consumer group.
- **Feature store:** the consumer updates Redis card history after publishing each score ([`FEATURE_STORE.md`](FEATURE_STORE.md)). The measurements above were taken before Redis was added.
- **Retraining:** labels give confirmed outcomes for the replayed rows.
- **Deployment:** the broker address comes from the environment. MSK or another managed Kafka will also need security settings, which are not implemented.

## Not implemented

Avro and Schema Registry, replication across several brokers, encryption and authentication, more than one consumer (not tested), and using the Redis features in the model.
