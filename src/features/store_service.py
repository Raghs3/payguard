"""
PayGuard Feature Store Service Client
Provides sub-10ms online feature retrieval for FastAPI inference (Sneha)
and stream state updates for Kafka consumer (Raghav).
"""

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional



from .transformations import (
    enrich_transaction_vector,
    parse_timestamp,
)

logger = logging.getLogger("payguard.features")

# Placeholder returned for a merchant with no stored profile.
DEFAULT_MERCHANT_PROFILE = {
    "historical_chargeback_rate": 0.01,
    "total_transactions_30d": 100,
    "merchant_fraud_risk_score": 0.05,
}


class InMemoryFeatureStore:
    """In-memory feature cache for local testing, CI, and fallback."""

    def __init__(self):
        self._users: Dict[str, Dict[str, Any]] = {}
        self._merchants: Dict[str, Dict[str, Any]] = {}

    def get_user_state(self, user_id: str) -> Dict[str, Any]:
        return self._users.get(str(user_id), {})

    def save_user_state(
        self,
        user_id: str,
        state: Dict[str, Any],
    ) -> None:
        self._users[str(user_id)] = state

    def update_user_state_atomic(
        self,
        user_id: str,
        transaction_id: str,
        update_fn,
    ) -> Dict[str, Any]:
        """Update state once per transaction ID."""

        user_id = str(user_id)
        transaction_id = str(transaction_id)

        state = self._users.get(user_id, {})
        processed = state.get("processed_transaction_ids", [])

        if transaction_id in processed:
            return state

        updated_state = update_fn(state)

        processed = list(processed)
        processed.append(transaction_id)

        updated_state["processed_transaction_ids"] = processed[-10000:]

        self._users[user_id] = updated_state

        return updated_state

    def get_merchant_profile(self, merchant_id: str) -> Dict[str, Any]:
        return self._merchants.get(
            str(merchant_id),
            dict(DEFAULT_MERCHANT_PROFILE),
        )

    def save_merchant_profile(
        self,
        merchant_id: str,
        profile: Dict[str, Any],
    ) -> None:
        self._merchants[str(merchant_id)] = profile


class RedisFeatureStoreBackend:
    """Redis-backed online feature store."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 6379,
        db: int = 0,
    ):
        import redis

        self.client = redis.Redis(
            host=host,
            port=port,
            db=db,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )

    def get_user_state(self, user_id: str) -> Dict[str, Any]:
        key = f"payguard:user:{user_id}"

        val = self.client.get(key)

        if val:
            return json.loads(val)

        return {}

    def save_user_state(
        self,
        user_id: str,
        state: Dict[str, Any],
        ttl_seconds: int = 2592000,
    ) -> None:
        key = f"payguard:user:{user_id}"

        self.client.setex(
            key,
            ttl_seconds,
            json.dumps(state),
        )

    def get_merchant_profile(self, merchant_id: str) -> Dict[str, Any]:
        val = self.client.get(f"payguard:merchant:{merchant_id}")

        if val:
            return json.loads(val)

        return dict(DEFAULT_MERCHANT_PROFILE)

    def save_merchant_profile(
        self,
        merchant_id: str,
        profile: Dict[str, Any],
        ttl_seconds: int = 7776000,
    ) -> None:
        self.client.setex(
            f"payguard:merchant:{merchant_id}",
            ttl_seconds,
            json.dumps(profile),
        )

    def update_user_state_atomic(
        self,
        user_id: str,
        transaction_id: str,
        update_fn,
        ttl_seconds: int = 2592000,
    ) -> Dict[str, Any]:
        """Atomically update Redis state and prevent duplicate transactions."""

        import redis

        key = f"payguard:user:{user_id}"
        transaction_id = str(transaction_id)

        while True:
            with self.client.pipeline() as pipe:
                try:
                    pipe.watch(key)

                    raw_state = pipe.get(key)
                    state = json.loads(raw_state) if raw_state else {}

                    processed = state.get(
                        "processed_transaction_ids", []
                    )

                    if transaction_id in processed:
                        pipe.unwatch()
                        return state

                    updated_state = update_fn(state)

                    processed = list(processed)
                    processed.append(transaction_id)

                    updated_state["processed_transaction_ids"] = (
                        processed[-10000:]
                    )

                    pipe.multi()

                    pipe.setex(
                        key,
                        ttl_seconds,
                        json.dumps(updated_state),
                    )

                    pipe.execute()

                    return updated_state

                except redis.exceptions.WatchError:
                    continue

class FeatureStoreService:
    """
    Main integration point for PayGuard feature serving and state updates.
    """

    def __init__(
        self,
        redis_host: Optional[str] = None,
        redis_port: Optional[int] = None,
        prefer_redis: bool = True,
    ):
        self.redis_host = redis_host or os.getenv("REDIS_HOST", "127.0.0.1")
        self.redis_port = int(redis_port or os.getenv("REDIS_PORT", 6379))
        self.backend = None

        if prefer_redis:
            try:
                backend = RedisFeatureStoreBackend(self.redis_host, self.redis_port)
                backend.client.ping()
                self.backend = backend
                logger.info(f"Connected to Redis online feature store at {self.redis_host}:{self.redis_port}")
            except Exception as e:
                logger.warning(f"Could not connect to Redis ({e}). Using in-memory feature store.")
                self.backend = InMemoryFeatureStore()
        else:
            self.backend = InMemoryFeatureStore()

    def get_user_state(self, user_id: str) -> Dict[str, Any]:
        """Fetches cardholder behavioral profile from online store."""
        return self.backend.get_user_state(user_id)

    def get_merchant_profile(self, merchant_id: str) -> Dict[str, Any]:
        """Fetches merchant risk statistics."""
        return self.backend.get_merchant_profile(merchant_id)

    def update_user_state_with_transaction(
        self,
        user_id: str,
        transaction: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Atomically update behavioural state once per transaction.

        Maintains:
        - Transaction timestamps within 24 hours.
        - Transaction amounts within 1 hour.
        - Merchant history within 24 hours.
        - Lifetime transaction statistics.
        - Processed transaction IDs for idempotency.
        """

        # 1. Validate transaction identifier.
        transaction_id = transaction.get("TransactionID")

        if transaction_id is not None:
            transaction_id = str(transaction_id).strip()

        if not transaction_id:
            transaction_id = None

        # 2. Require a valid timestamp.
        timestamp_value = transaction.get("timestamp")

        if timestamp_value is None:
            timestamp_value = transaction.get("TransactionDT")

        if timestamp_value is None:
            raise ValueError(
                "Transaction timestamp is required; refusing Unix-time fallback"
            )

        ts = parse_timestamp(timestamp_value)

        # 3. Extract transaction attributes.
        amount_value = transaction.get("amount")

        if amount_value is None:
            amount_value = transaction.get("TransactionAmt", 0.0)

        amt = float(amount_value)

        if amt < 0:
            raise ValueError("Transaction amount cannot be negative")

        merchant_value = transaction.get("merchant_id")
        merchant = (
            str(merchant_value)
            if merchant_value is not None
            else None
        )

        device = transaction.get("device_id")
        country = transaction.get("country") or transaction.get("addr2")

        # 4. Calculate the new state.
        def calculate_updated_state(current_state):
            # 24-hour transaction history.
            history_ts = [
                float(x)
                for x in current_state.get("history_timestamps", [])
                if 0 <= ts - float(x) <= 86400
            ]

            # One-hour amount history.
            raw_amounts = current_state.get("recent_amounts_1h", [])
            raw_amount_timestamps = current_state.get(
                "recent_amount_timestamps_1h", []
            )

            if len(raw_amounts) != len(raw_amount_timestamps):
                raw_amounts = []
                raw_amount_timestamps = []

            recent_amount_pairs = [
                (float(amount), float(amount_ts))
                for amount, amount_ts in zip(
                    raw_amounts, raw_amount_timestamps
                )
                if 0 <= ts - float(amount_ts) <= 3600
            ]

            recent_amount_pairs.append((amt, ts))

            recent_amounts = [
                amount for amount, _ in recent_amount_pairs
            ]

            recent_amount_timestamps = [
                amount_ts for _, amount_ts in recent_amount_pairs
            ]

            # 24-hour merchant history.
            raw_merchants = current_state.get("recent_merchants_24h", [])
            raw_merchant_timestamps = current_state.get(
                "recent_merchant_timestamps_24h", []
            )

            if len(raw_merchants) != len(raw_merchant_timestamps):
                raw_merchants = []
                raw_merchant_timestamps = []

            merchant_history = [
                (str(m), float(m_ts))
                for m, m_ts in zip(
                    raw_merchants, raw_merchant_timestamps
                )
                if 0 <= ts - float(m_ts) <= 86400
            ]

            if merchant is not None:
                merchant_history.append((merchant, ts))

            recent_merchants = list(dict.fromkeys(
                m for m, _ in merchant_history
            ))

            # Lifetime statistics.
            prev_count = int(
                current_state.get("lifetime_txn_count", 0)
            )

            prev_avg = float(
                current_state.get("historical_avg_amount", amt)
            )

            new_count = prev_count + 1
            new_avg = (
                (prev_avg * prev_count) + amt
            ) / new_count

            return {
                "last_transaction_timestamp": ts,
                "history_timestamps": history_ts + [ts],

                "recent_amounts_1h": recent_amounts,
                "recent_amount_timestamps_1h": recent_amount_timestamps,

                "recent_merchants_24h": recent_merchants,
                "recent_merchant_timestamps_24h": [
                    merchant_ts
                    for _, merchant_ts in merchant_history
                ],

                "lifetime_txn_count": new_count,
                "historical_avg_amount": round(new_avg, 2),

                "historical_std_amount": float(
                    current_state.get("historical_std_amount", 50.0)
                ),

                "primary_device_id": (
                    current_state.get("primary_device_id") or device
                ),

                "primary_country": (
                    current_state.get("primary_country") or country
                ),
            }

        # 5. Atomically update state and record transaction ID.
        if transaction_id is None:
            current_state = self.backend.get_user_state(user_id)
            updated_state = calculate_updated_state(current_state)
            self.backend.save_user_state(user_id, updated_state)
            return updated_state

        return self.backend.update_user_state_atomic(
            user_id=str(user_id),
            transaction_id=transaction_id,
            update_fn=calculate_updated_state,
        )

    def enrich_transaction(self, raw_transaction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Called by Sneha's FastAPI scoring endpoint before invoking model.predict.
        Latency target: < 10ms.
        """
        user_id = str(raw_transaction.get("user_id") or raw_transaction.get("card1") or "anonymous")
        merchant_id = str(raw_transaction.get("merchant_id") or raw_transaction.get("ProductCD") or "unknown")

        user_state = self.backend.get_user_state(user_id)
        merchant_profile = self.backend.get_merchant_profile(merchant_id)

        enriched = enrich_transaction_vector(raw_transaction, user_state)
        enriched.update(merchant_profile)

        return enriched
