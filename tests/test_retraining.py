"""Automated tests for PayGuard champion-challenger retraining and Airflow pipeline."""
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from pipelines.retrain import (
    evaluate_model,
    make_features_and_target,
    retrain_pipeline,
)
from pipelines.retraining_dag import (
    check_drift_triggers_task,
    dag,
    prepare_training_data_task,
)
from src.models.model_package import PayGuardPreprocessor, load_model_package, save_model_package


@pytest.fixture
def synthetic_transactions():
    rng = np.random.default_rng(123)
    n = 800
    is_fraud = (rng.random(n) < 0.08).astype(int)
    return pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": np.arange(n) * 30,
        "TransactionAmt": rng.exponential(scale=60, size=n) + is_fraud * 150,
        "ProductCD": rng.choice(["W", "C", "R"], size=n),
        "card1": rng.integers(1000, 5000, size=n),
        "isFraud": is_fraud,
    })


def test_make_features_and_target(synthetic_transactions):
    X, y = make_features_and_target(synthetic_transactions)
    assert "isFraud" not in X.columns
    assert "TransactionID" not in X.columns
    assert "TransactionDT" not in X.columns
    assert len(X) == len(y)
    assert X["ProductCD"].dtype.name == "category"


def test_evaluate_model_returns_metrics(synthetic_transactions):
    X, y = make_features_and_target(synthetic_transactions)
    preprocessor = PayGuardPreprocessor.fit(X)
    X_enc = preprocessor.transform(X)

    model = LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
    model.fit(X_enc, y)

    metrics = evaluate_model(model, preprocessor, synthetic_transactions, y)
    assert 0.0 <= metrics.pr_auc <= 1.0
    assert 0.0 <= metrics.roc_auc <= 1.0
    assert metrics.latency_p99_ms >= 0.0


def test_retrain_pipeline_initial_promotion(synthetic_transactions, tmp_path):
    model_file = tmp_path / "model.joblib"
    cfg = {
        "holdout_fraction": 0.25,
        "precision_at_k_fraction": 0.05,
        "random_state": 42,
        "backup_dir": str(tmp_path / "backups"),
        "reports_dir": str(tmp_path / "reports"),
        "model_path": str(model_file),
        "gating": {
            "min_pr_auc_improvement": 0.005,
            "min_acceptable_pr_auc": 0.40,
            "max_p99_latency_ms": 100.0,
        },
        "lightgbm_params": {"n_estimators": 15, "verbose": -1, "random_state": 42},
    }

    outcome = retrain_pipeline(synthetic_transactions, cfg, override_model_path=model_file)
    assert outcome.promoted
    assert model_file.exists()
    assert "PROMOTED" in outcome.reason

    # Verify model package can be loaded and scored
    pkg = load_model_package(model_file)
    assert "model" in pkg
    assert "preprocessor" in pkg


def test_champion_challenger_rejection_prevents_regression(synthetic_transactions, tmp_path):
    model_file = tmp_path / "model.joblib"
    cfg = {
        "holdout_fraction": 0.25,
        "precision_at_k_fraction": 0.05,
        "random_state": 42,
        "backup_dir": str(tmp_path / "backups"),
        "reports_dir": str(tmp_path / "reports"),
        "model_path": str(model_file),
        "gating": {
            "min_pr_auc_improvement": 0.005,
            "min_acceptable_pr_auc": 0.40,
            "max_p99_latency_ms": 100.0,
        },
        "lightgbm_params": {"n_estimators": 10, "verbose": -1, "random_state": 42},
    }

    # Initial model
    outcome1 = retrain_pipeline(synthetic_transactions, cfg, override_model_path=model_file)
    assert outcome1.promoted

    # Try retraining with an impossibly high improvement threshold (e.g. +0.50 PR-AUC)
    strict_cfg = dict(cfg)
    strict_cfg["gating"] = dict(cfg["gating"])
    strict_cfg["gating"]["min_pr_auc_improvement"] = 0.50

    outcome2 = retrain_pipeline(synthetic_transactions, strict_cfg, override_model_path=model_file)
    assert not outcome2.promoted
    assert "REJECTED" in outcome2.reason
    assert outcome2.backup_path is None  # Incumbent was not overwritten


def test_champion_challenger_latency_sla_violation(synthetic_transactions, tmp_path):
    model_file = tmp_path / "model.joblib"
    cfg = {
        "holdout_fraction": 0.25,
        "precision_at_k_fraction": 0.05,
        "random_state": 42,
        "backup_dir": str(tmp_path / "backups"),
        "reports_dir": str(tmp_path / "reports"),
        "model_path": str(model_file),
        "gating": {
            "min_pr_auc_improvement": 0.001,
            "min_acceptable_pr_auc": 0.40,
            "max_p99_latency_ms": -1.0,  # Negative threshold guarantees SLA violation
        },
        "lightgbm_params": {"n_estimators": 5, "verbose": -1, "random_state": 42},
    }

    outcome = retrain_pipeline(synthetic_transactions, cfg, override_model_path=model_file)
    assert not outcome.promoted
    assert "exceeds production SLA" in outcome.reason


def test_airflow_dag_structure_and_tasks():
    # Test task functions
    trigger_status = check_drift_triggers_task()
    assert isinstance(trigger_status, bool)

    prep_status = prepare_training_data_task()
    assert prep_status["data_ready"] is True

    # Test DAG validation
    assert hasattr(dag, "dag_id")
    assert dag.dag_id == "payguard_fraud_model_retraining"
