# PayGuard Feature Store & Feature Engineering
**Teammate B (Nehal Pande) — Feature Engineering & Feast/Redis Feature Store**

---

## 1. Overview & Architecture

PayGuard requires low-latency ($<10\text{ ms}$) behavioral feature retrieval during transaction inference. When an incoming payment request arrives:
1. **Raw payload** contains basic transaction details (amount, merchant, timestamp, card/user ID).
2. **Feature Store (Redis)** provides real-time state:
   - Rolling transaction velocity (1m, 10m, 1h, 24h)
   - Spending anomaly stats (1h rolling average, $z$-score against user history)
   - Recency flags (seconds since last transaction, rapid-fire indicator)
   - Merchant & device consistency (new merchant visited, new device ID)
   - Merchant risk profile (chargeback rate, merchant fraud risk score)
3. **Enriched feature vector** is passed to Sneha's FastAPI scoring service and evaluated by the LightGBM model.

```
       [ Incoming Transaction Stream ]
                     │
                     ▼
          Raghav's Kafka Consumer
                     │ (update_user_state_with_transaction)
                     ▼
           ┌──────────────────┐
           │   Redis Online   │  ◄── Feast Feature Store Definition
           │   Feature Store  │      (user_behavioral_features)
           └──────────────────┘
                     │ (enrich_transaction: < 10ms lookup)
                     ▼
           Sneha's FastAPI Model
               Serving API
                     │
                     ▼
            [ LightGBM Model ] ──► Fraud Score & Alert
```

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

## 3. Integration Points

### For Raghav (Kafka Streaming Ingestion — `src/ingestion/`)
When the Kafka consumer reads a message from the raw transaction topic:
```python
from src.features.store_service import FeatureStoreService

feature_service = FeatureStoreService()

# In Kafka consumer loop:
feature_service.update_user_state_with_transaction(
    user_id=tx["user_id"],
    transaction=tx
)
```

### For Sneha (FastAPI Inference Service — `src/serving/`)
In the FastAPI `/predict` route:
```python
from src.features.store_service import FeatureStoreService

feature_service = FeatureStoreService()

@app.post("/predict")
def predict_fraud(raw_tx: TransactionRequest):
    # Enrich in < 10ms with behavioral, velocity, and merchant risk features
    enriched_features = feature_service.enrich_transaction(raw_tx.dict())
    
    # Pass enriched features to the LightGBM model
    score = model.predict_proba([enriched_features])
    return {"fraud_score": score, "is_fraud": score > 0.5}
```

---

## 4. Running the Online Store Locally via Docker

Start Redis:
```bash
docker compose -f infra/docker-compose.redis.yml up -d
```

Seed demo profiles:
```bash
python -m src.features.dummy_data_loader
```

Run tests:
```bash
python -m pytest tests/test_features.py -v
```
