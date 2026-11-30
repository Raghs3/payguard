"""Regression tests for defects found when the team's parts were integrated."""
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from pipelines.retrain import load_training_data, make_features_and_target, retrain_pipeline
from src.features.store_service import (
    FeatureStoreService,
    InMemoryFeatureStore,
    RedisFeatureStoreBackend,
)
from src.features.transformations import enrich_transaction_vector
from src.ingestion import consumer as scorer
from src.models.model_package import PayGuardPreprocessor, load_model_package, save_model_package
from src.monitoring.drift_detector import PerformanceDriftDetector
from src.serving import app as serving


def test_numeric_country_code_does_not_break_enrichment():
    store = FeatureStoreService(prefer_redis=False)
    txn = {"TransactionID": 1, "TransactionDT": 100, "TransactionAmt": 10.0, "card1": 5, "addr2": 87.0}
    store.update_user_state_with_transaction("5", txn)

    same = enrich_transaction_vector({**txn, "TransactionDT": 200}, store.get_user_state("5"))
    other = enrich_transaction_vector({**txn, "addr2": 60.0}, store.get_user_state("5"))

    assert same["is_foreign_country"] == 0
    assert other["is_foreign_country"] == 1


class _OneMessage:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()
        self.committed = 0

    def poll(self, timeout):
        message = type("Message", (), {})()
        message.value = lambda: self.payload
        message.key = lambda: b"9"
        message.error = lambda: None
        message.topic = lambda: "raw"
        message.partition = message.offset = lambda: 0
        return message

    def commit(self, **kwargs):
        self.committed += 1

    def close(self):
        pass


class _Publisher:
    def send(self, topic, value, key=None):
        pass

    def flush(self):
        pass


class _RedisLikeBackend(InMemoryFeatureStore, RedisFeatureStoreBackend):
    """Passes the consumer's Redis type check without a server."""


def test_consumer_commits_when_feature_state_cannot_be_updated():
    store = FeatureStoreService(prefer_redis=False)
    store.backend = _RedisLikeBackend()
    consumer = _OneMessage({"TransactionID": 7, "TransactionAmt": 5.0, "card1": 9})  # no timestamp

    counts = scorer.run(
        consumer, _Publisher(), scorer.load_config(), feature_store=store, max_messages=1,
        post=lambda *_: (200, b'{"fraud_prediction": false, "fraud_probability": 0.1}'),
    )

    assert counts["scored"] == 1 and consumer.committed == 1


def _transactions(n=600):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": np.arange(n),
        "TransactionAmt": rng.random(n) * 100,
        "extra": rng.random(n),
        "isFraud": (rng.random(n) < 0.1).astype(int),
    })


def test_champion_that_cannot_be_evaluated_is_kept(tmp_path):
    data = _transactions()
    features, target = make_features_and_target(data)
    preprocessor = PayGuardPreprocessor.fit(features)
    champion = LGBMClassifier(n_estimators=5, verbose=-1).fit(preprocessor.transform(features), target)
    path = tmp_path / "champion.joblib"
    save_model_package(path, champion, preprocessor)
    before = path.read_bytes()
    config = {
        "backup_dir": str(tmp_path / "backups"),
        "reports_dir": str(tmp_path / "reports"),
        "gating": {"max_p99_latency_ms": 1000},
        "lightgbm_params": {"n_estimators": 5, "verbose": -1},
    }

    outcome = retrain_pipeline(data.drop(columns="extra"), config, override_model_path=path)

    assert not outcome.promoted
    assert "could not be loaded or evaluated" in outcome.reason
    assert path.read_bytes() == before


def test_promotion_replaces_champion_and_leaves_no_staging_file(tmp_path):
    data = _transactions()
    path = tmp_path / "champion.joblib"
    config = {
        "backup_dir": str(tmp_path / "backups"),
        "reports_dir": str(tmp_path / "reports"),
        "gating": {"min_pr_auc_improvement": -1.0, "max_p99_latency_ms": 1000},
        "lightgbm_params": {"n_estimators": 5, "verbose": -1},
    }
    retrain_pipeline(data, config, override_model_path=path)

    outcome = retrain_pipeline(data, config, override_model_path=path)

    assert outcome.promoted and outcome.backup_path
    assert load_model_package(path)["format_version"] == 1
    assert list(tmp_path.glob("*.tmp")) == []


def test_training_data_includes_identity_columns(tmp_path):
    pd.DataFrame({"TransactionID": [1, 2], "isFraud": [0, 1]}).to_csv(
        tmp_path / "train_transaction.csv", index=False)
    pd.DataFrame({"TransactionID": [1], "DeviceType": ["mobile"]}).to_csv(
        tmp_path / "train_identity.csv", index=False)

    data = load_training_data(tmp_path)

    assert "DeviceType" in data.columns and len(data) == 2


def test_labels_without_fraud_do_not_report_degradation():
    report = PerformanceDriftDetector().check_performance([0] * 100, [0.01] * 100)

    assert not report.is_degraded
    assert "not measurable" in report.recommendation


def test_feature_health_fails_when_redis_stops_responding():
    class DownClient:
        def ping(self):
            raise ConnectionError("Redis stopped")

    backend = RedisFeatureStoreBackend.__new__(RedisFeatureStoreBackend)
    backend.client = DownClient()
    store = type("Store", (), {"backend": backend})()
    app = serving.create_app(feature_store_factory=lambda: store)
    health = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/health/features")

    assert health().status_code == 503


def test_redis_backend_stores_merchant_profiles():
    class DictClient(dict):
        def setex(self, key, ttl, value):
            self[key] = value

    backend = RedisFeatureStoreBackend.__new__(RedisFeatureStoreBackend)
    backend.client = DictClient()

    assert backend.get_merchant_profile("unknown")["merchant_fraud_risk_score"] == 0.05
    backend.save_merchant_profile("m1", {"merchant_fraud_risk_score": 0.7})
    assert backend.get_merchant_profile("m1") == {"merchant_fraud_risk_score": 0.7}


def test_feature_store_outage_is_not_retried_on_every_prediction():
    calls = []

    class DownStore:
        def get_user_state(self, user_id):
            calls.append(user_id)
            raise ConnectionError("Redis stopped")

    class Model:
        def predict_proba(self, features):
            return np.array([[0.9, 0.1]])

    package = {"model": Model(), "preprocessor": PayGuardPreprocessor(["card1"], {})}
    app = serving.create_app(model_loader=lambda _: package, feature_store_factory=DownStore)
    predict = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/predict")

    for _ in range(3):
        assert predict({"card1": 5})["fraud_probability"] == 0.1

    assert len(calls) == 1


def test_api_serves_the_trained_model_by_default():
    assert serving.DEFAULT_MODEL_PATH.name == "payguard-lightgbm.joblib"
