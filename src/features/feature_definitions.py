"""
Feast Feature Definitions for PayGuard
Defines Entities, Sources, and Feature Views for real-time online fraud scoring.
"""

from datetime import timedelta
from feast import (
    Entity,
    FeatureView,
    Field,
    FileSource,
    PushSource,
    RequestSource,
)
from feast.types import Array, Float32, Float64, Int32, Int64, String

# ---------------------------------------------------------------------------
# 1. ENTITIES
# ---------------------------------------------------------------------------
# Primary key for consumer / cardholder profiling
user_entity = Entity(
    name="user_id",
    join_keys=["user_id"],
    description="Unique identifier for the cardholder or customer account",
)

# Secondary key for merchant risk profiling
merchant_entity = Entity(
    name="merchant_id",
    join_keys=["merchant_id"],
    description="Merchant or vendor identification",
)

# ---------------------------------------------------------------------------
# 2. DATA SOURCES
# ---------------------------------------------------------------------------
# Offline batch historical source (Parquet)
user_stats_batch_source = FileSource(
    name="user_stats_source",
    path="data/features/user_aggregates.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# Real-time streaming push source (fed directly by Kafka consumer)
user_stats_push_source = PushSource(
    name="user_stats_push_source",
    batch_source=user_stats_batch_source,
)

# Request-time features (sent directly in the incoming transaction payload)
transaction_request_source = RequestSource(
    name="transaction_request",
    schema=[
        Field(name="amount", dtype=Float64),
        Field(name="merchant_id", dtype=String),
        Field(name="device_id", dtype=String),
        Field(name="ip_country", dtype=String),
    ],
)

# ---------------------------------------------------------------------------
# 3. FEATURE VIEWS
# ---------------------------------------------------------------------------
# User Behavioral & Velocity Feature View (Materialized to Redis)
user_behavioral_feature_view = FeatureView(
    name="user_behavioral_features",
    entities=[user_entity],
    ttl=timedelta(days=30),
    schema=[
        Field(name="txn_count_1m", dtype=Int32),
        Field(name="txn_count_10m", dtype=Int32),
        Field(name="txn_count_1h", dtype=Int32),
        Field(name="txn_count_24h", dtype=Int32),
        Field(name="total_amt_1h", dtype=Float64),
        Field(name="avg_amt_1h", dtype=Float64),
        Field(name="amt_to_1h_avg_ratio", dtype=Float32),
        Field(name="time_since_last_txn_sec", dtype=Float32),
        Field(name="is_rapid_fire_txn", dtype=Float32),
        Field(name="distinct_merchants_24h", dtype=Int32),
        Field(name="is_new_merchant", dtype=Int32),
        Field(name="is_new_device", dtype=Int32),
        Field(name="is_foreign_country", dtype=Int32),
        Field(name="historical_avg_amount", dtype=Float64),
        Field(name="historical_std_amount", dtype=Float64),
        Field(name="primary_device_id", dtype=String),
        Field(name="primary_country", dtype=String),
    ],
    online=True,
    source=user_stats_push_source,
    tags={"team": "PayGuard", "tier": "critical-path", "owner": "teammate_b"},
)

# Merchant Risk Profile Feature View
merchant_risk_feature_view = FeatureView(
    name="merchant_risk_features",
    entities=[merchant_entity],
    ttl=timedelta(days=90),
    schema=[
        Field(name="historical_chargeback_rate", dtype=Float32),
        Field(name="total_transactions_30d", dtype=Int64),
        Field(name="merchant_fraud_risk_score", dtype=Float32),
    ],
    online=True,
    source=FileSource(
        name="merchant_stats_source",
        path="data/features/merchant_aggregates.parquet",
        timestamp_field="event_timestamp",
    ),
    tags={"team": "PayGuard", "tier": "critical-path", "owner": "teammate_b"},
)
