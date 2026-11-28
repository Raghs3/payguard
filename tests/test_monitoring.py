"""Comprehensive unit tests for PayGuard drift detection and monitoring service."""
import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift_detector import (
    DataDriftDetector,
    PerformanceDriftDetector,
    PredictionDriftDetector,
)
from src.monitoring.metrics import (
    calculate_categorical_chi2,
    calculate_ks_test,
    calculate_precision_at_k,
    calculate_psi,
    calculate_wasserstein_distance,
    evaluate_classification_performance,
)
from src.monitoring.service import MonitoringService


@pytest.fixture
def sample_transactions():
    rng = np.random.default_rng(42)
    n = 1000
    is_fraud = (rng.random(n) < 0.05).astype(int)
    return pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": np.arange(n) * 60,
        "TransactionAmt": rng.exponential(scale=50, size=n) + is_fraud * 200,
        "ProductCD": rng.choice(["W", "C", "H", "R"], size=n, p=[0.7, 0.15, 0.1, 0.05]),
        "card1": rng.integers(1000, 9999, size=n),
        "card4": rng.choice(["visa", "mastercard", "discover"], size=n, p=[0.6, 0.35, 0.05]),
        "isFraud": is_fraud,
    })


def test_psi_identical_distributions_is_near_zero():
    data = np.random.normal(loc=100, scale=15, size=1000)
    psi = calculate_psi(data, data)
    assert psi < 0.01


def test_psi_shifted_distribution_detects_drift():
    ref = np.random.normal(loc=100, scale=15, size=1000)
    cur = np.random.normal(loc=150, scale=30, size=1000)  # Significant shift
    psi = calculate_psi(ref, cur)
    assert psi > 0.25  # Breaches standard critical PSI threshold


def test_psi_categorical():
    ref = ["A"] * 800 + ["B"] * 200
    cur = ["A"] * 200 + ["B"] * 800  # Large category shift
    psi = calculate_psi(ref, cur)
    assert psi > 0.25


def test_ks_test_detects_shift():
    ref = np.random.normal(0, 1, 500)
    cur = np.random.normal(2, 1, 500)
    stat, p_val = calculate_ks_test(ref, cur)
    assert p_val < 0.001
    assert stat > 0.4


def test_precision_at_k_calculation():
    y_true = [1, 0, 1, 0, 0, 0, 0, 0, 0, 0]  # 2 frauds out of 10
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    # Top 20% = top 2 transactions (indices 0 and 1) -> 1 fraud, 1 legit -> 50%
    prec = calculate_precision_at_k(y_true, scores, k_fraction=0.2)
    assert prec == 0.5


def test_data_drift_detector_clean_and_drifted(sample_transactions):
    detector = DataDriftDetector(
        reference_data=sample_transactions,
        features=["TransactionAmt", "ProductCD", "card4"],
        psi_threshold=0.2,
    )

    # Identical sample should pass without drift
    clean_report = detector.check_drift(sample_transactions)
    assert not clean_report.is_drifted
    assert clean_report.drifted_features_count == 0

    # Create heavily drifted current data
    drifted_df = sample_transactions.copy()
    drifted_df["TransactionAmt"] = drifted_df["TransactionAmt"] * 5 + 500
    drifted_df["ProductCD"] = "NEW_CAT"

    drifted_report = detector.check_drift(drifted_df)
    assert drifted_report.is_drifted
    assert drifted_report.drifted_features_count >= 2


def test_prediction_drift_detector():
    ref_scores = np.random.beta(a=1, b=20, size=1000)  # Low fraud probabilities
    detector = PredictionDriftDetector(reference_scores=ref_scores, threshold=0.5, psi_threshold=0.15)

    # Stable scores
    stable_cur = np.random.beta(a=1, b=20, size=500)
    stable_rep = detector.check_drift(stable_cur)
    assert not stable_rep.is_drifted

    # Drifted scores (sudden attack / alert surge)
    attack_scores = np.random.uniform(0.6, 0.95, size=500)
    drifted_rep = detector.check_drift(attack_scores)
    assert drifted_rep.is_drifted
    assert drifted_rep.alert_rate_anomaly


def test_performance_drift_detector():
    detector = PerformanceDriftDetector(reference_pr_auc=0.571, drop_threshold=0.05)

    # High performance
    y_true = np.array([1] * 50 + [0] * 950)
    good_scores = np.where(y_true == 1, 0.9, 0.05)
    good_rep = detector.check_performance(y_true, good_scores)
    assert not good_rep.is_degraded

    # Degraded model (random predictions)
    random_scores = np.random.uniform(0, 1, size=len(y_true))
    bad_rep = detector.check_performance(y_true, random_scores)
    assert bad_rep.is_degraded
    assert bad_rep.pr_auc_drop > 0.05


def test_monitoring_service_end_to_end(sample_transactions, tmp_path):
    service = MonitoringService(
        reference_data=sample_transactions,
        config={
            "window_size": 200,
            "drift_thresholds": {
                "psi_warning": 0.15,
                "dataset_drift_share_threshold": 0.20,
                "pr_auc_drop_threshold": 0.05,
            },
            "reports_dir": str(tmp_path),
            "features_to_monitor": ["TransactionAmt", "ProductCD"],
        },
    )

    # Log some streaming transactions
    for idx, row in sample_transactions.head(50).iterrows():
        service.log_inference(row.to_dict(), score=0.08)
        service.log_ground_truth(row["TransactionID"], is_fraud=int(row["isFraud"]), score=0.08)

    data_rep, pred_rep, perf_rep = service.run_drift_analysis()
    should_retrain, reasons = service.should_trigger_retraining(data_rep, pred_rep, perf_rep)

    assert isinstance(should_retrain, bool)
    assert isinstance(reasons, list)

    # Test report export
    paths = service.export_reports(data_rep, pred_rep, perf_rep, output_dir=tmp_path)
    assert paths["json"].exists()
    assert paths["html"].exists()
    assert "PayGuard Monitoring Dashboard" in paths["html"].read_text(encoding="utf-8")
