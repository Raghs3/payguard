"""
PayGuard Feature Store & Redis Demo Runner
Executes end-to-end simulation of state storage and online feature retrieval.
"""

import json
import time
from src.features.store_service import FeatureStoreService
from src.features.dummy_data_loader import seed_demo_feature_store


def main():
    print("=" * 70)
    print("PAYGUARD FEATURE STORE: LIVE REDIS / ONLINE CACHE DEMONSTRATION")
    print("=" * 70)

    # 1. Initialize Feature Store Service
    service = FeatureStoreService()
    backend_type = type(service.backend).__name__
    print(f"\n[STEP 1] Service Initialized. Active Backend: {backend_type}")

    # 2. Seed initial cardholder profiles
    count = seed_demo_feature_store(service)
    print(f"[STEP 2] Seeded {count} initial profiles into online store.")

    # 3. Inspect Redis-style key
    user_id = "user_1001"
    key = f"payguard:user:{user_id}"
    state = service.get_user_state(user_id)
    print(f"\n[STEP 3] Inspecting stored Redis Key: [{key}]")
    print(json.dumps(state, indent=2))

    # 4. Simulate Raghav's Kafka Consumer
    print(f"\n[STEP 4] Simulating Raghav's Kafka Consumer event:")
    incoming_tx = {
        "user_id": user_id,
        "amount": 35.00,
        "merchant_id": "merch_starbucks",
        "device_id": "device_ios_nehal",
        "country": "US",
        "timestamp": time.time(),
    }
    print(f"  Incoming stream payload: amount=${incoming_tx['amount']}, merchant={incoming_tx['merchant_id']}")
    updated = service.update_user_state_with_transaction(user_id, incoming_tx)
    print(f"  -> State updated in Redis. Running txn count: {updated['lifetime_txn_count']}, historical avg: ${updated['historical_avg_amount']}")

    # 5. Simulate Sneha's FastAPI scoring endpoint 3 seconds later
    print(f"\n[STEP 5] Simulating Sneha's FastAPI Inference Endpoint (/predict):")
    suspicious_tx = {
        "user_id": user_id,
        "amount": 890.00,  # Sudden 25x spending spike
        "merchant_id": "crypto_exchange_x",
        "device_id": "emulator_foreign_device",
        "country": "RO",  # Foreign country
        "timestamp": time.time() + 3.0,  # 3 seconds after last transaction!
    }

    t0 = time.perf_counter()
    enriched = service.enrich_transaction(suspicious_tx)
    latency_ms = (time.perf_counter() - t0) * 1000

    print(f"  Retrieval & Enrichment Latency: {latency_ms:.2f} ms (< 10 ms SLA requirement)")
    print("\n  [ENRICHED FEATURE VECTOR FOR LIGHTGBM MODEL]:")
    print(f"  - Time Since Last Txn:        {enriched['time_since_last_txn_sec']}s")
    print(f"  - Rapid-Fire Flag (< 10s):    {enriched['is_rapid_fire_txn']}  <-- SUSPICIOUS")
    print(f"  - Velocity (1-min count):     {enriched['txn_count_1m']}")
    print(f"  - Velocity (1-hour count):    {enriched['txn_count_1h']}")
    print(f"  - 1-Hour Rolling Avg Amount:  ${enriched['avg_amt_1h']:.2f}")
    print(f"  - Spending Surge Ratio:       {enriched['amt_to_1h_avg_ratio']:.2f}x  <-- ANOMALY")
    print(f"  - Historical Amount Z-Score:  {enriched['amt_historical_zscore']:+.2f}")
    print(f"  - New Merchant Flag:          {enriched['is_new_merchant']}")
    print(f"  - New Device Flag:            {enriched['is_new_device']}  <-- UNRECOGNIZED DEVICE")
    print(f"  - Foreign Country Flag:       {enriched['is_foreign_country']}  <-- LOCATION HOPPING")
    print(f"  - Merchant Fraud Risk Score:  {enriched['merchant_fraud_risk_score']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
