# PayGuard Feature Store & Feature Engineering
**Teammate B (Nehal Pande) — Feature Engineering & Feast/Redis Feature Store**

---

## 1. What is built

```text
Kafka raw topic -> consumer -> POST /predict (FastAPI) ---- reads card history ----> Redis
                      |                 |                                              ^
                      |                 +-> LightGBM scores the original 431 features  |
                      +---------- after publishing the score, updates card history ----+
```

- **State per card** (`card1`, or `user_id` when supplied): transaction times for 24 hours, amounts for 1 hour, running average, merchants, first-seen device and country. Updates are atomic and counted once per `TransactionID`. Keys expire after 30 days.
- **Features computed at scoring time:** velocity over 1 minute, 10 minutes, 1 hour and 24 hours; time since the previous transaction; 1-hour totals and ratios; amount z-score; new merchant, new device and foreign country flags.
- **The model does not use these features.** It was trained on the original 431 columns, so they do not change any score. Using them needs retraining with the same features computed over the training data.
- **Redis outage:** the API keeps scoring and skips enrichment for 30 seconds after a failure. The consumer stops without committing and catches up when Redis returns.
- **Placeholders:** the amount standard deviation is fixed at 50, and merchant risk profiles are demo values. IEEE-CIS has no merchant or device ID, so those flags stay empty in the replay.
- **Feast:** `feature_definitions.py` and `feature_store.yaml` describe the intended Feast setup. Feast is not installed or run.

---

## 2. Directory Layout (`src/features/`)

```
src/features/
├── __init__.py                # Package exports
├── transformations.py         # Pure mathematical feature transformation functions
├── feature_definitions.py     # Feast Entity, Sources, and FeatureView definitions
├── feature_store.yaml         # Feast local & Redis online store configuration
├── store_service.py           # FeatureStoreService client (Redis + in-memory fallback)
└── dummy_data_loader.py       # Seeds synthetic cardholder & merchant profiles for demo
```

---

## 3. Running it

Redis starts with the rest of the stack:

```powershell
docker compose up -d --build
Invoke-RestMethod -Uri http://127.0.0.1:8000/health/features
```

Feature demo with seeded profiles, run inside the API image:

```powershell
docker compose run --rm --no-deps -v "${PWD}/demo_redis_features.py:/app/demo_redis_features.py:ro" payguard-api python demo_redis_features.py
```

List the stored cards:

```powershell
docker compose exec payguard-redis redis-cli --scan --pattern "payguard:user:*"
```

`infra/docker-compose.redis.yml` starts Redis alone, for running Python outside Docker. Do not run it at the same time as the main stack: both use port 6379.

Tests:

```powershell
python -m pytest tests/test_features.py tests/test_feature_store_serving.py -q
```
