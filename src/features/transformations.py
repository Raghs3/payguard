"""
PayGuard Real-Time Feature Transformations
Computes behavioral, velocity, and spending deviation features from transaction streams.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import math


def parse_timestamp(ts: Any) -> float:
    """Parses various timestamp representations into a unix timestamp in seconds."""
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, datetime):
        return ts.timestamp()
    if isinstance(ts, str):
        try:
            # Try ISO format
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return dt.timestamp()
        except ValueError:
            try:
                return float(ts)
            except ValueError:
                return datetime.now(timezone.utc).timestamp()
    return datetime.now(timezone.utc).timestamp()


def compute_time_delta_features(
    current_timestamp: float,
    previous_timestamp: Optional[float] = None,
) -> Dict[str, float]:
    """
    Computes time elapsed since previous transaction.
    Rapid-fire transactions (e.g. < 5 seconds apart) are strong fraud indicators.
    """
    if previous_timestamp is None or previous_timestamp <= 0:
        return {
            "time_since_last_txn_sec": 86400.0,  # default: 1 day (safe cold start)
            "is_rapid_fire_txn": 0.0,
        }

    if current_timestamp < previous_timestamp:
        return {
            "time_since_last_txn_sec": 0.0,
            "is_rapid_fire_txn": 0.0,
        }

    delta_sec = current_timestamp - previous_timestamp
    is_rapid = 1.0 if 0 < delta_sec < 10.0 else 0.0

    return {
        "time_since_last_txn_sec": round(delta_sec, 2),
        "is_rapid_fire_txn": is_rapid,
    }


def compute_velocity_features(
    history_timestamps: List[float],
    current_timestamp: float,
) -> Dict[str, int]:
    """
    Calculates sliding window transaction velocity for:
    - 1 minute (60 seconds)
    - 10 minutes (600 seconds)
    - 1 hour (3600 seconds)
    - 24 hours (86400 seconds)
    """
    cnt_1m = 0
    cnt_10m = 0
    cnt_1h = 0
    cnt_24h = 0

    for ts in history_timestamps:
        diff = current_timestamp - ts
        if 0 <= diff <= 60:
            cnt_1m += 1
        if 0 <= diff <= 600:
            cnt_10m += 1
        if 0 <= diff <= 3600:
            cnt_1h += 1
        if 0 <= diff <= 86400:
            cnt_24h += 1

    return {
        "txn_count_1m": cnt_1m,
        "txn_count_10m": cnt_10m,
        "txn_count_1h": cnt_1h,
        "txn_count_24h": cnt_24h,
    }


def compute_spending_anomaly_features(
    current_amount: float,
    recent_amounts_1h: List[float],
    historical_avg_amount: float = 0.0,
    historical_std_amount: float = 0.0,
) -> Dict[str, float]:
    """
    Computes spending anomaly indicators:
    - total_amt_1h: cumulative volume in past hour
    - avg_amt_1h: rolling average
    - amt_to_1h_avg_ratio: ratio of current amount to 1-hour average
    - amt_zscore: how many standard deviations current amount deviates from user's history
    """
    total_1h = sum(recent_amounts_1h) + current_amount
    count_1h = len(recent_amounts_1h) + 1
    rolling_avg_1h = total_1h / count_1h

    # Ratio against rolling window
    amt_to_avg_ratio = current_amount / (rolling_avg_1h + 1e-5)

    # Z-score against user's historical profile
    if historical_std_amount > 1e-4 and historical_avg_amount > 0:
        zscore = (current_amount - historical_avg_amount) / historical_std_amount
    else:
        zscore = 0.0

    return {
        "total_amt_1h": round(total_1h, 2),
        "avg_amt_1h": round(rolling_avg_1h, 2),
        "amt_to_1h_avg_ratio": round(amt_to_avg_ratio, 4),
        "amt_historical_zscore": round(max(-5.0, min(5.0, zscore)), 4),
    }


def compute_merchant_and_device_features(
    current_merchant_id: str,
    recent_merchants_24h: List[str],
    current_device_id: Optional[str] = None,
    primary_device_id: Optional[str] = None,
    current_ip_country: Optional[str] = None,
    primary_country: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Computes diversity and consistency features:
    - distinct_merchants_24h: number of unique merchants visited in 24h
    - is_new_merchant: whether merchant was seen in recent 24h
    - is_new_device: flag if current device differs from primary registered device
    - is_foreign_country: flag if country differs from account primary
    """
    unique_merchants = set(recent_merchants_24h)
    is_new_merchant = 1 if current_merchant_id not in unique_merchants else 0
    unique_merchants.add(current_merchant_id)

    is_new_device = 0
    if primary_device_id and current_device_id:
        is_new_device = 1 if current_device_id != primary_device_id else 0

    is_foreign_country = 0
    if primary_country and current_ip_country:
        # IEEE-CIS addr2 is a numeric country code, so compare as text.
        is_foreign_country = 1 if str(current_ip_country).lower() != str(primary_country).lower() else 0

    return {
        "distinct_merchants_24h": len(unique_merchants),
        "is_new_merchant": is_new_merchant,
        "is_new_device": is_new_device,
        "is_foreign_country": is_foreign_country,
    }


def enrich_transaction_vector(
    raw_transaction: Dict[str, Any],
    user_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Merges raw transaction payload with online state from Feast/Redis to output
    the full model-ready feature dictionary for FastAPI inference.
    """
    ts = parse_timestamp(raw_transaction.get("timestamp") or raw_transaction.get("TransactionDT") or 0)
    amt = float(raw_transaction.get("amount") or raw_transaction.get("TransactionAmt") or 0.0)
    merchant = str(raw_transaction.get("merchant_id") or raw_transaction.get("ProductCD") or "unknown")
    device = raw_transaction.get("device_id")
    country = raw_transaction.get("country") or raw_transaction.get("addr2")

    user_state = user_state or {}

    history_ts = [float(x) for x in user_state.get("history_timestamps", [])]
    recent_amts = [float(x) for x in user_state.get("recent_amounts_1h", [])]
    recent_merchants = [str(x) for x in user_state.get("recent_merchants_24h", [])]
    prev_ts = float(user_state.get("last_transaction_timestamp", 0.0))
    hist_avg = float(user_state.get("historical_avg_amount", 0.0))
    hist_std = float(user_state.get("historical_std_amount", 0.0))
    primary_device = user_state.get("primary_device_id")
    primary_country = user_state.get("primary_country")

    # Compute behavioral features
    delta_feats = compute_time_delta_features(ts, prev_ts)
    velocity_feats = compute_velocity_features(history_ts, ts)
    spending_feats = compute_spending_anomaly_features(amt, recent_amts, hist_avg, hist_std)
    diversity_feats = compute_merchant_and_device_features(
        merchant, recent_merchants, device, primary_device, country, primary_country
    )

    enriched = dict(raw_transaction)
    enriched.update(delta_feats)
    enriched.update(velocity_feats)
    enriched.update(spending_feats)
    enriched.update(diversity_feats)

    return enriched
