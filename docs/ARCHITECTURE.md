# Architecture — PayGuard

High-level system design. Update this as decisions solidify; log the *why* behind each choice in `docs/DECISIONS.md`.

## What is built today (2026-11-30)

The streaming path runs locally with Docker Compose. Run guide: [`KAFKA.md`](KAFKA.md).

```text
IEEE-CIS holdout CSV -> producer -> Kafka (raw) -> consumer -> FastAPI + LightGBM
                                                      |
                                                      |       ^
                                                      |       +-- reads card history --- Redis
                                                      +-> scores / alerts / dead-letter topics
                                                      +-> updates card history -------> Redis

Training (offline):   CSV -> train_final -> model package (.joblib) + MLflow registry
Monitoring (by hand): data frames -> drift and performance report
Retraining (by hand): CSV -> pipelines.retrain -> champion-challenger gate -> model package
```

Redis features are not model inputs. Monitoring does not read the Kafka topics and Feast is not run. The Airflow DAG is weekly where an Airflow server runs it (the AWS deployment), and works on a data sample and a model copy.

The same stack runs on one AWS EC2 server ([`infra/aws/README.md`](../infra/aws/README.md)), with MLflow, Airflow and a web console (`src/console/`) alongside. All public access is over HTTPS: the API needs an API key; the console, MLflow and Airflow need a shared password.

## 1. Target design: data flow (end to end)

```
                 ┌────────────┐
 Transactions →  │   Kafka    │  (streaming ingestion)
                 └─────┬──────┘
                       │
              ┌────────▼─────────┐
              │  Feature builder  │  (real-time + batch features)
              └────────┬─────────┘
                       │
             ┌─────────▼──────────┐
             │  Feature store      │  (Feast + Redis, online/offline split)
             └─────────┬──────────┘
                       │
        ┌──────────────▼───────────────┐
        │   Inference service            │  (Triton / Seldon, ONNX/TFLite export)
        │   Model: XGBoost / LightGBM     │
        │   + Isolation Forest (anomaly)  │
        │   + GNN (stretch — relational)  │
        └──────────────┬───────────────┘
                       │
          ┌────────────▼─────────────┐
          │  Decision: allow / flag /  │
          │  block + explanation       │
          └────────────┬─────────────┘
                       │
        ┌──────────────▼───────────────┐
        │  Monitoring (Evidently/WhyLabs) │ → drift/perf alerts
        └──────────────┬───────────────┘
                       │
          ┌────────────▼─────────────┐
          │  Airflow: retraining DAG  │ → new model version → MLflow registry
          └───────────────────────────┘
```

## 2. Components

| Layer | Target choice | Why | Status |
|---|---|---|---|
| Streaming | Kafka | Real-time transaction events | Built: one local broker, producer and consumer |
| Orchestration | Airflow | Scheduled or triggered retraining | DAG runs weekly on the AWS server, on a data sample and a model copy |
| Feature store | Feast + Redis | Feast for feature definitions/versioning; Redis for low-latency online serving | Redis built; Feast definitions only; features not used by the model |
| Experiment tracking | MLflow | Every training run logged: params, metrics, artifacts, model registry | Built (local SQLite) |
| Model serving | Triton / Seldon, ONNX / TFLite | Framework-agnostic, low-latency inference; ONNX export decouples training framework from serving | FastAPI serving the packaged model instead; Triton/Seldon and ONNX not built |
| Models | XGBoost, LightGBM, Isolation Forest, GNN (stretch), BERT embeddings (if text/metadata features used) | Gradient-boosted trees for tabular fraud signal; Isolation Forest for unsupervised anomaly detection; GNN if transaction-graph relationships are modeled | Final model is LightGBM; XGBoost and Isolation Forest benchmarked only; GNN and BERT not started |
| Monitoring | Evidently, WhyLabs | Data/prediction drift detection, triggers retraining | Own PSI/KS checks and HTML report; not connected to the stream; Evidently and WhyLabs not installed |
| Dataset | IEEE-CIS Fraud | Public benchmark, real fraud patterns, avoids AgroScan-style data-acquisition risk | In use |

**Model status:** tuned LightGBM scores PR-AUC 0.571 on the newest 20% of data (XGBoost baseline: 0.494); slightly optimistic, see [`BENCHMARK.md`](BENCHMARK.md).

## 3. Key design questions (open)

- **Real-time feature store design** — what features need online (sub-100ms) computation vs. can be precomputed offline? How is feature freshness guaranteed at inference time? *Draft answer in `docs/FEATURE_STORE_DESIGN.md`.*
- **Retraining pipeline** — trigger conditions (scheduled vs. drift-triggered), how new labels (confirmed fraud/not-fraud) flow back in, rollback strategy if a new model regresses.

## 4. Metrics that matter

- **Model:** precision-recall AUC (fraud is rare — accuracy is meaningless), precision@k for the review queue.
- **System:** inference latency (p50/p99), throughput under load.
- **MLOps:** time from drift detection → retrained model in production; experiment reproducibility via MLflow.

## 5. Mapping to repo structure

| Component | Code lives in |
|---|---|
| Kafka producer and consumer | `src/ingestion/` |
| Feature engineering and Redis feature store | `src/features/` |
| Model training and model package | `src/models/` |
| Inference service (FastAPI) | `src/serving/` |
| Web console (AWS deployment) | `src/console/` |
| Drift and performance monitoring | `src/monitoring/` |
| Retraining pipeline and Airflow DAG | `pipelines/` |
| Dockerfiles and image requirements | `infra/` (Compose file at the repo root) |

## 6. Deployment target: AWS, developed local-first

Build and test locally, run in Docker, then deploy to AWS. The first deployment (2026-11-30) puts the containers on one EC2 server and uses S3 only to hand release files to it. The right-hand column is the target with managed services, which is not built:

| Component | Local | AWS target |
|---|---|---|
| Data / artifacts | `data/`, local folders | S3 |
| MLflow backend | `mlflow.db` (SQLite) | RDS (metadata) + S3 (artifacts) |
| Streaming | Kafka in docker-compose | MSK or Kinesis |
| Feature store online | Redis in docker-compose | ElastiCache |
| Orchestration | Run by hand; Airflow DAG defined | MWAA |
| Serving | container via docker-compose | ECS/EKS (or SageMaker) |
| CI/CD | GitHub Actions (tests and image builds) | GitHub Actions deploying with IAM roles |

Portability habits (follow from day one so the move is small, not a rewrite):

1. **Config over hard-coding** — paths, hostnames, and settings live in `configs/` or environment variables, never inside code. Local folder vs `s3://` bucket becomes a config change.
2. **MLflow location is configurable** — tracking URI and artifact location come from config/env, so `mlflow.db` can later become RDS + S3.
3. **Containerize** — everything must be runnable in Docker (`infra/`), so the same image runs locally and on AWS (ECS/EKS).
4. **Secrets never in code or git** — credentials go in environment variables / `.env` (gitignored); on AWS use IAM roles.
5. **Keep cloud-specific calls behind small wrappers** — e.g. one storage helper, so swapping local disk for S3 touches one file.
