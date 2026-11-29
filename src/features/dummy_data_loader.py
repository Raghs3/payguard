"""
PayGuard Demo Data Loader & Historical Materializer
Prepares synthetic cardholder profiles and materializes them into the online store.
"""

import time
from typing import Optional
from .store_service import FeatureStoreService


def seed_demo_feature_store(service: Optional[FeatureStoreService] = None) -> int:
    """
    Seeds the feature store with simulated cardholder and merchant profiles
    for demo transactions.
    """
    fs = service or FeatureStoreService(prefer_redis=False)
    now = time.time()

    demo_profiles = {
        # Normal user with low velocity and steady $40 transactions
        "user_1001": {
            "last_transaction_timestamp": now - 3600,
            "history_timestamps": [now - 7200, now - 3600],
            "recent_amounts_1h": [],
            "recent_merchants_24h": ["merch_amazon", "merch_starbucks"],
            "lifetime_txn_count": 45,
            "historical_avg_amount": 42.50,
            "historical_std_amount": 12.00,
            "primary_device_id": "device_ios_nehal",
            "primary_country": "US",
        },
        # Compromised account with rapid-fire bursts
        "user_1002": {
            "last_transaction_timestamp": now - 4.0,  # 4 seconds ago!
            "history_timestamps": [now - 20.0, now - 12.0, now - 8.0, now - 4.0],
            "recent_amounts_1h": [499.0, 520.0, 610.0, 550.0],
            "recent_merchants_24h": ["crypto_exchange_x", "luxury_watches_y"],
            "lifetime_txn_count": 8,
            "historical_avg_amount": 35.0,
            "historical_std_amount": 15.0,
            "primary_device_id": "device_android_orig",
            "primary_country": "US",
        },
    }

    demo_merchants = {
        "merch_amazon": {
            "historical_chargeback_rate": 0.002,
            "total_transactions_30d": 150000,
            "merchant_fraud_risk_score": 0.01,
        },
        "crypto_exchange_x": {
            "historical_chargeback_rate": 0.085,
            "total_transactions_30d": 4200,
            "merchant_fraud_risk_score": 0.72,
        },
    }

    for uid, state in demo_profiles.items():
        fs.backend.save_user_state(uid, state)

    for mid, profile in demo_merchants.items():
        fs.backend.save_merchant_profile(mid, profile)

    return len(demo_profiles)


if __name__ == "__main__":
    service = FeatureStoreService()
    count = seed_demo_feature_store(service)
    print(f"Successfully seeded {count} demo profiles into the feature store.")
