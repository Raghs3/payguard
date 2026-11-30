# Decisions

Design decisions and why they were made. Newest first.

| Date | Decision | Reason |
|---|---|---|
| 2026-11-30 | A web console (plain HTML/JS and FastAPI), MLflow and Airflow are public behind HTTPS and one shared password; replaces the SSH-tunnel-only rule below | The demo can be run from any browser without the laptop, using no new libraries |
| 2026-11-30 | First AWS deployment is one EC2 server running Docker Compose, defined in CloudFormation | Reuses the tested stack, costs little and could be built the same day; managed services need more setup and money |
| 2026-11-30 | Only the API is public, through HTTPS with an API key; dashboards use an SSH tunnel | Kafka, Redis, MLflow and Airflow have no protection suited to the internet |
| 2026-11-30 | Redis is part of the main Compose file | One command starts the whole stack |
| 2026-11-30 | Redis features are computed but not fed to the model | The model was trained without them; adding them needs retraining |
| 2026-11-30 | Bad data skips the feature update; a Redis outage stops the consumer without committing | Bad data never succeeds on retry; an outage does |
| 2026-11-30 | Retraining keeps the champion when it cannot be compared | Never replace a model without evidence |
| 2026-11-28 | One `apache/kafka:4.1.1` broker in KRaft mode | Enough for a local demo; no ZooKeeper |
| 2026-11-28 | `confluent-kafka` client (replaces `kafka-python`) | Idempotent producing |
| 2026-11-28 | JSON messages; Avro, Schema Registry and replication left for later | Keep the first streaming version small |
| 2026-11-28 | Commit offsets only after output is delivered (at-least-once) | A crash can repeat a result but cannot lose a transaction |
| 2026-11-28 | The consumer scores through the HTTP API | One scoring path for single requests and streaming |
| 2026-09-21 | Lock away the newest 20% of data before any tuning | The first tuning run saw it, so its final score is slightly optimistic |
| 2026-09-20 | LightGBM is the final model | Best PR-AUC; nearly tied with XGBoost after tuning, and about 1.75 times faster to train |
| 2026-09-20 | Deploy on AWS later, develop local-first | Moving early would slow the modelling work |
| 2026-09-20 | Time-based train/test split | Random splits leak future information |
| 2026-09-20 | Up-weight fraud in the baseline; SMOTE deferred | Handles class imbalance without synthetic rows |
| 2026-09-20 | JSON config files | Standard library, no extra dependency |
| 2026-09-20 | Python 3.12 for the development environment | Python 3.14 risked missing package builds |
| Before 2026-09-20 | PayGuard chosen over AgroScan and ClaimShield | See [`PRD.md`](PRD.md) section 2 |
