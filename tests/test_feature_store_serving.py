
import numpy as np
import pytest

from fastapi import HTTPException

from src.serving.app import create_app
from src.models.model_package import PayGuardPreprocessor


class MockModel:
    def __init__(self):
        self.received_features = None

    def predict_proba(self, features):
        self.received_features = features.copy()
        return np.array([[0.1, 0.9]])


class MockFeatureStore:
    def __init__(self):
        self.user_state = {
            "last_transaction_timestamp": 1000.0,
            "history_timestamps": [950.0],
            "recent_amounts_1h": [100.0],
            "recent_merchants_24h": [],
            "historical_avg_amount": 100.0,
            "historical_std_amount": 20.0,
            "primary_device_id": "device_a",
            "primary_country": "US",
        }
        self.requested_users = []

    def get_user_state(self, user_id):
        self.requested_users.append(user_id)
        return self.user_state


class BrokenFeatureStore:
    def __init__(self):
        self.backend = None

    def get_user_state(self, user_id):
        raise ConnectionError("Redis unavailable")


def make_app(feature_store_factory=None):
    preprocessor = PayGuardPreprocessor(
        feature_names=["amount", "ProductCD", "card1"],
        categorical_mappings={"ProductCD": ["C", "W"]},
    )

    model = MockModel()

    package = {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": preprocessor.feature_names,
        "format_version": 1,
    }

    app = create_app(
        model_loader=lambda _: package,
        feature_store_factory=feature_store_factory,
    )

    return app, model


def route(app, path):
    return next(
        item.endpoint
        for item in app.routes
        if getattr(item, "path", None) == path
    )


def test_feature_store_retrieves_card_history():
    store = MockFeatureStore()
    app, model = make_app(lambda: store)

    result = route(app, "/predict")({
        "amount": 500.0,
        "ProductCD": "W",
        "card1": 12345,
        "TransactionDT": 1005.0,
    })

    assert result["fraud_prediction"] is True
    assert store.requested_users == ["12345"]


def test_feature_store_does_not_change_model_input_schema():
    store = MockFeatureStore()
    app, model = make_app(lambda: store)

    route(app, "/predict")({
        "amount": 500.0,
        "ProductCD": "W",
        "card1": 12345,
        "TransactionDT": 1005.0,
    })

    assert list(model.received_features.columns) == [
        "amount",
        "ProductCD",
        "card1",
    ]


def test_missing_card_identifier_skips_feature_store():
    store = MockFeatureStore()

    preprocessor = PayGuardPreprocessor(
        feature_names=["amount", "ProductCD"],
        categorical_mappings={"ProductCD": ["C", "W"]},
    )

    model = MockModel()

    package = {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": preprocessor.feature_names,
        "format_version": 1,
    }

    app = create_app(
        model_loader=lambda _: package,
        feature_store_factory=lambda: store,
    )

    result = route(app, "/predict")({
        "amount": 100.0,
        "ProductCD": "W",
    })

    assert result["fraud_prediction"] is True
    assert store.requested_users == []

def test_feature_store_failure_does_not_break_prediction():
    app, model = make_app(BrokenFeatureStore)

    result = route(app, "/predict")({
        "amount": 100.0,
        "ProductCD": "W",
        "card1": 12345,
    })

    assert result == {
        "fraud_prediction": True,
        "fraud_probability": 0.9,
    }

def test_feature_store_health_reports_redis_backend():
    from src.features.store_service import RedisFeatureStoreBackend

    class HealthyFeatureStore:
        def __init__(self):
            self.backend = RedisFeatureStoreBackend.__new__(
                RedisFeatureStoreBackend
            )

    store = HealthyFeatureStore()
    app, _ = make_app(lambda: store)

    result = route(app, "/health/features")()

    assert result["status"] == "ok"
    assert result["redis_connected"] is True