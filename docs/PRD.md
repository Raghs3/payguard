# PRD — PayGuard: Real-Time Payment Fraud Detection

**Status as of 2026-11-30:** model training, scoring API, Kafka streaming, Redis feature store and local Docker deployment are built. Drift monitoring and retraining are built as offline tools. The stack has also been deployed to one AWS EC2 server.
**Course:** AI3206C (MLOps elective) | **Team size:** 4

## 1. Problem statement

Sponsor-assigned problem: detect fraudulent digital payment transactions in real time, minimizing false negatives (missed fraud) while keeping false positives low enough to avoid blocking legitimate customers.

## 2. Why this, over the alternatives

The team evaluated three sponsor-assigned problem statements before selecting PayGuard:

| Option | Verdict |
|---|---|
| **PayGuard** — real-time fraud detection | **Selected.** Accessible public data (IEEE-CIS Fraud), structurally similar to ClaimShield (transferable lessons), clear real-time latency angle that showcases MLOps skills (streaming, feature store, low-latency serving). |
| AgroScan — crop disease detection | Rejected for now — needs real field images beyond PlantVillage to hold up to scrutiny; higher data-acquisition risk. |
| ClaimShield — insurance claim fraud screening | Rejected — similar structure to PayGuard but less real-time/streaming emphasis. |

## 3. Users & use case

- **Primary user:** a payments platform's fraud/risk team.
- **Use case:** each transaction is scored the moment it happens and high-risk transactions are flagged for review.
- **Built today:** each transaction gets a fraud probability and a yes/no flag; flagged ones go to a Kafka alerts topic.
- **Not built:** blocking a payment, a review queue interface, and explaining *why* a transaction was flagged.

## 4. Scope

**v1 scope** (ticked items are complete):

- [x] Streaming ingestion of transaction data (Kafka), replaying historical transactions
- [x] Feature engineering + online feature store (Redis) — features are not yet model inputs; Feast not run ([`FEATURE_STORE.md`](FEATURE_STORE.md))
- [x] Baseline (XGBoost) and tuned final model (LightGBM)
- [ ] Anomaly signal from Isolation Forest — benchmarked alone, not part of the final model
- [ ] Graph neural network (stretch goal) — not started
- [x] Inference service (FastAPI, in Docker)
- [ ] Triton/Seldon serving with ONNX export — not started
- [x] Drift/performance monitoring (own PSI/KS checks) — not connected to the stream; Evidently/WhyLabs not used
- [x] Retraining pipeline with champion-challenger gate — by hand, or weekly by Airflow on the AWS server (data sample and model copy)
- [x] Cloud deployment on AWS (see section 5b) — one EC2 server; no managed services

**Out of scope (v1):**

- Production-grade auth/user management
- Multi-region deployment

## 5. Data

- **Dataset:** IEEE-CIS Fraud Detection (public benchmark) — see [`data/README.md`](../data/README.md) for access.
- **Class imbalance handling:** about 3.5% of transactions are fraud. The XGBoost baseline up-weights fraud (`scale_pos_weight`). Tuning searched how strongly to up-weight, and the best settings used no up-weighting. SMOTE is not used.
- **Data risk:** low — public benchmark, unlike AgroScan's field-image dependency.

## 5b. Deployment target

- **Goal:** deploy on **AWS** (cloud MLOps), not only run locally.
- **Approach:** develop local-first (venv, then Docker/docker-compose), then move to AWS. Moving early would slow the modeling work; moving later stays cheap if the portability habits in `docs/ARCHITECTURE.md` section 6 are followed from day one.
- **Cost guardrail:** use free tier/credits, set a billing alert before creating anything, shut resources down when idle.
- **Status:** deployed 2026-11-30 to one EC2 server with S3, using [`infra/aws/`](../infra/aws/README.md). Managed services (e.g. ECS, MSK, ElastiCache, MWAA) are not used.

## 6. Success metrics

| Metric | Result so far |
|---|---|
| Precision-recall AUC (newest 20% of data) | 0.571, against 0.494 for the baseline ([`BENCHMARK.md`](BENCHMARK.md); slightly optimistic) |
| Precision in the top 1% of scores | 0.893 |
| Latency (target not decided: under 100 ms or 200 ms) | API call p99 88.6 ms on one laptop; excludes time waiting in Kafka ([`KAFKA.md`](KAFKA.md)) |
| Experiment tracking | Benchmark, tuning and final runs logged in MLflow |
| Drift monitoring with automated retraining trigger | Trigger logic built; the DAG runs weekly on AWS, but drift checks are started by hand ([`MONITORING_AND_RETRAINING.md`](MONITORING_AND_RETRAINING.md)) |

## 7. Milestones

| Milestone | Status | Owner |
|---|---|---|
| Architecture pitch (all 3 problem statements) presented to sponsor board | Done | Team |
| PayGuard finalized as chosen problem statement | Done | Team |
| Data pipeline, baseline and final model | Done (2026-09-20) | Raghav |
| Feature store design draft | Done (2026-09-20) | Raghav |
| Midsem review | Code merged to `main` for it (2026-09-21) | Team |
| Scoring API, Docker and CI image build | Done (2026-11-17) | Sneha |
| Kafka streaming | Done (2026-11-28) | Raghav |
| Redis feature store | Done (2026-11-29) | Nehal |
| Monitoring and retraining | Done as offline tools (2026-11-29) | Nikeeta |
| Integration and end-to-end check | Done (2026-11-30) | Raghav |
| Final evaluation | Due 2026-11-30 | Team |

## 8. Open questions

- Real-time feature store: which features are computed online and which offline (draft in [`FEATURE_STORE_DESIGN.md`](FEATURE_STORE_DESIGN.md)).
- Retraining pipeline: trigger conditions, how confirmed labels flow back, and rollback.
- Whether to move from one server to managed AWS services (serving, orchestration, Kafka vs Kinesis).
- Latency target.

Resolved decisions are in [`DECISIONS.md`](DECISIONS.md).
