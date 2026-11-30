"""
Unit tests for PayGuard Feature Engineering & Store Service
Teammate B Test Suite
"""

import time
import pytest

from src.features.transformations import (
    parse_timestamp,
    compute_time_delta_features,
    compute_velocity_features,
    compute_spending_anomaly_features,
    compute_merchant_and_device_features,
    enrich_transaction_vector,
)
from src.features.store_service import FeatureStoreService
from src.features.dummy_data_loader import seed_demo_feature_store


def test_parse_timestamp():
    # Numeric
    assert parse_timestamp(1700000000) == 1700000000.0
    # ISO string
    ts_iso = "2026-11-28T12:00:00Z"
    parsed = parse_timestamp(ts_iso)
    assert parsed > 1700000000


def test_time_delta_features():
    # Cold start (no previous txn)
    res_cold = compute_time_delta_features(1000.0, None)
    assert res_cold["time_since_last_txn_sec"] == 86400.0
    assert res_cold["is_rapid_fire_txn"] == 0.0

    # Normal gap (2 hours = 7200s)
    res_normal = compute_time_delta_features(8200.0, 1000.0)
    assert res_normal["time_since_last_txn_sec"] == 7200.0
    assert res_normal["is_rapid_fire_txn"] == 0.0

    # Rapid fire gap (3 seconds)
    res_rapid = compute_time_delta_features(1003.0, 1000.0)
    assert res_rapid["time_since_last_txn_sec"] == 3.0
    assert res_rapid["is_rapid_fire_txn"] == 1.0


def test_velocity_features():
    now = 100000.0
    # Timestamps in past: 20s ago, 50s ago, 500s ago, 2000s ago, 10000s ago
    history = [
        now - 20.0,    # in 1m, 10m, 1h, 24h
        now - 50.0,    # in 1m, 10m, 1h, 24h
        now - 500.0,   # in 10m, 1h, 24h
        now - 2000.0,  # in 1h, 24h
        now - 10000.0, # in 24h
        now - 90000.0, # expired (> 24h)
    ]

    vel = compute_velocity_features(history, now)
    assert vel["txn_count_1m"] == 2
    assert vel["txn_count_10m"] == 3
    assert vel["txn_count_1h"] == 4
    assert vel["txn_count_24h"] == 5


def test_spending_anomaly_features():
    current_amt = 500.0
    recent_amts = [50.0, 50.0, 50.0]  # past avg was 50

    spending = compute_spending_anomaly_features(
        current_amount=current_amt,
        recent_amounts_1h=recent_amts,
        historical_avg_amount=50.0,
        historical_std_amount=10.0,
    )

    assert spending["total_amt_1h"] == 650.0
    assert spending["avg_amt_1h"] == 162.5
    assert spending["amt_to_1h_avg_ratio"] > 3.0  # Spike detected
    assert spending["amt_historical_zscore"] > 4.0  # Extreme statistical outlier


def test_merchant_and_device_features():
    # Existing merchant, matching device, matching country
    res_normal = compute_merchant_and_device_features(
        current_merchant_id="m1",
        recent_merchants_24h=["m1", "m2"],
        current_device_id="iphone_14",
        primary_device_id="iphone_14",
        current_ip_country="US",
        primary_country="US",
    )
    assert res_normal["distinct_merchants_24h"] == 2
    assert res_normal["is_new_merchant"] == 0
    assert res_normal["is_new_device"] == 0
    assert res_normal["is_foreign_country"] == 0

    # Suspicious anomaly: new merchant, new device, foreign country
    res_suspicious = compute_merchant_and_device_features(
        current_merchant_id="m_crypto",
        recent_merchants_24h=["m1", "m2"],
        current_device_id="emulator_x",
        primary_device_id="iphone_14",
        current_ip_country="RU",
        primary_country="US",
    )
    assert res_suspicious["distinct_merchants_24h"] == 3
    assert res_suspicious["is_new_merchant"] == 1
    assert res_suspicious["is_new_device"] == 1
    assert res_suspicious["is_foreign_country"] == 1


def test_feature_store_service_lifecycle():
    # Test service using in-memory fallback
    service = FeatureStoreService(prefer_redis=False)

    user_id = "test_user_42"
    txn_1 = {
        "user_id": user_id,
        "amount": 25.0,
        "merchant_id": "coffee_shop",
        "device_id": "pixel_7",
        "country": "US",
        "timestamp": 1000.0,
    }

    # Simulate Raghav's Kafka consumer processing txn_1
    service.update_user_state_with_transaction(user_id, txn_1)

    # Simulate Sneha's FastAPI receiving txn_2 5 seconds later
    txn_2 = {
        "user_id": user_id,
        "amount": 450.0,  # Sudden spike
        "merchant_id": "luxury_store",
        "device_id": "unknown_laptop",
        "country": "US",
        "timestamp": 1005.0,
    }

    enriched = service.enrich_transaction(txn_2)

    # Assertions on enriched vector
    assert enriched["time_since_last_txn_sec"] == 5.0
    assert enriched["is_rapid_fire_txn"] == 1.0  # Caught 5s rapid fire!
    assert enriched["txn_count_1m"] == 1
    assert enriched["is_new_merchant"] == 1
    assert enriched["is_new_device"] == 1
    assert enriched["amt_to_1h_avg_ratio"] > 1.5
    assert "historical_chargeback_rate" in enriched


def test_seed_demo_feature_store():
    service = FeatureStoreService(prefer_redis=False)
    count = seed_demo_feature_store(service)
    assert count == 2

    # Verify seed data is accessible
    state = service.get_user_state("user_1001")
    assert state["primary_device_id"] == "device_ios_nehal"
    assert state["historical_avg_amount"] == 42.50

def test_velocity_excludes_future_timestamps():
    now = 100000.0

    history = [
        now - 30,       # Valid
        now - 300,      # Valid
        now + 100,      # Future: exclude
        now - 90000,    # Older than 24 hours: exclude
    ]

    result = compute_velocity_features(history, now)

    assert result["txn_count_1m"] == 1
    assert result["txn_count_10m"] == 2
    assert result["txn_count_24h"] == 2


def test_spending_window_uses_only_recent_amounts():
    current_amount = 100.0

    # Only amounts supplied to this function should be included.
    recent_amounts = [50.0, 75.0]

    result = compute_spending_anomaly_features(
        current_amount=current_amount,
        recent_amounts_1h=recent_amounts,
    )

    assert result["total_amt_1h"] == 225.0
    assert result["avg_amt_1h"] == 75.0


def test_time_delta_handles_future_previous_timestamp():
    result = compute_time_delta_features(
        current_timestamp=1000.0,
        previous_timestamp=1100.0,
    )

    assert result["time_since_last_txn_sec"] == 0.0
    assert result["is_rapid_fire_txn"] == 0.0


def test_relative_transaction_time_is_not_unix_time():
    relative_time = 86400

    parsed = parse_timestamp(relative_time)

    assert parsed == 86400.0

def test_amounts_expire_after_one_hour():
    service = FeatureStoreService(prefer_redis=False)

    service.update_user_state_with_transaction("user1", {
        "amount": 100,
        "timestamp": 1000,
        "merchant_id": "m1",
    })

    service.update_user_state_with_transaction("user1", {
        "amount": 200,
        "timestamp": 2000,
        "merchant_id": "m2",
    })

    state = service.update_user_state_with_transaction("user1", {
        "amount": 300,
        "timestamp": 5000,
        "merchant_id": "m3",
    })

    assert state["recent_amounts_1h"] == [200.0, 300.0]


def test_amounts_expire_outside_one_hour():
    service = FeatureStoreService(prefer_redis=False)

    service.update_user_state_with_transaction("user1", {
        "amount": 100,
        "timestamp": 1000,
        "merchant_id": "m1",
    })

    state = service.update_user_state_with_transaction("user1", {
        "amount": 200,
        "timestamp": 5000,
        "merchant_id": "m2",
    })

    assert state["recent_amounts_1h"] == [200.0]


def test_future_transaction_timestamps_are_excluded():
    service = FeatureStoreService(prefer_redis=False)

    service.backend.save_user_state("user1", {
        "history_timestamps": [900.0, 1100.0],
        "recent_amounts_1h": [],
        "recent_amount_timestamps_1h": [],
    })

    state = service.update_user_state_with_transaction("user1", {
        "amount": 100,
        "timestamp": 1000,
    })

    assert state["history_timestamps"] == [900.0, 1000.0]


def test_product_code_is_not_used_as_merchant():
    service = FeatureStoreService(prefer_redis=False)

    state = service.update_user_state_with_transaction("user1", {
        "amount": 100,
        "timestamp": 1000,
        "ProductCD": "W",
    })

    assert state["recent_merchants_24h"] == []

def test_duplicate_transaction_is_not_counted_twice():
    service = FeatureStoreService(prefer_redis=False)

    transaction = {
        "TransactionID": "txn_001",
        "amount": 100.0,
        "timestamp": 1000.0,
        "merchant_id": "merchant_1",
    }

    first_state = service.update_user_state_with_transaction(
        "card_123",
        transaction,
    )

    second_state = service.update_user_state_with_transaction(
        "card_123",
        transaction,
    )

    assert first_state["lifetime_txn_count"] == 1
    assert second_state["lifetime_txn_count"] == 1