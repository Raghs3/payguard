"""Comprehensive drift detection for PayGuard features, model predictions, and performance."""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.monitoring.metrics import (
    calculate_categorical_chi2,
    calculate_ks_test,
    calculate_precision_at_k,
    calculate_psi,
    calculate_wasserstein_distance,
    evaluate_classification_performance,
)

logger = logging.getLogger("payguard.monitoring")


@dataclass
class FeatureDriftResult:
    feature: str
    feature_type: str
    is_drifted: bool
    psi: float
    p_value: float | None = None
    statistic: float | None = None
    method: str = "PSI"
    ref_missing_pct: float = 0.0
    cur_missing_pct: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataDriftReport:
    timestamp: str
    is_drifted: bool
    drifted_features_count: int
    total_features_count: int
    drifted_features_share: float
    threshold: float
    features: dict[str, dict[str, Any]]
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PredictionDriftReport:
    timestamp: str
    is_drifted: bool
    score_psi: float
    ks_p_value: float
    ref_mean_score: float
    cur_mean_score: float
    ref_alert_rate: float
    cur_alert_rate: float
    alert_rate_anomaly: bool
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PerformanceDriftReport:
    timestamp: str
    is_degraded: bool
    ref_pr_auc: float
    cur_pr_auc: float
    pr_auc_drop: float
    ref_precision_at_k: float
    cur_precision_at_k: float
    cur_roc_auc: float
    sample_size: int
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DataDriftDetector:
    """Detects distribution shift across tabular input features."""

    def __init__(
        self,
        reference_data: pd.DataFrame,
        features: list[str] | None = None,
        psi_threshold: float = 0.20,
        ks_p_threshold: float = 0.05,
        dataset_drift_threshold: float = 0.20,
        missing_rate_threshold: float = 0.15,
    ):
        self.reference_data = reference_data.copy()
        self.features = features or [c for c in reference_data.columns if c not in ("isFraud", "TransactionID", "TransactionDT")]
        self.psi_threshold = psi_threshold
        self.ks_p_threshold = ks_p_threshold
        self.dataset_drift_threshold = dataset_drift_threshold
        self.missing_rate_threshold = missing_rate_threshold

    def evaluate_feature(self, ref_col: pd.Series, cur_col: pd.Series, feature_name: str) -> FeatureDriftResult:
        ref_clean = ref_col.dropna()
        cur_clean = cur_col.dropna()

        ref_missing = float(ref_col.isna().mean())
        cur_missing = float(cur_col.isna().mean())
        missing_drift = (cur_missing - ref_missing) > self.missing_rate_threshold

        is_numeric = pd.api.types.is_numeric_dtype(ref_col) and pd.api.types.is_numeric_dtype(cur_col)

        if is_numeric and len(ref_clean.unique()) > 10:
            # Continuous numerical feature
            feat_type = "numerical"
            psi = calculate_psi(ref_clean, cur_clean)
            ks_stat, p_val = calculate_ks_test(ref_clean, cur_clean)
            emd = calculate_wasserstein_distance(ref_clean, cur_clean)

            # Drift if PSI exceeds threshold OR (p-value < alpha AND PSI warning) OR critical missingness surge
            drift_detected = (psi >= self.psi_threshold) or (p_val < self.ks_p_threshold and psi >= (self.psi_threshold * 0.5)) or missing_drift
            method = "KS + PSI"
            details = {
                "wasserstein_distance": emd,
                "ks_statistic": ks_stat,
                "missing_drift": missing_drift,
            }
            stat = ks_stat
        else:
            # Categorical or discrete numerical feature
            feat_type = "categorical"
            psi = calculate_psi(ref_clean, cur_clean)
            try:
                chi2_stat, p_val = calculate_categorical_chi2(ref_clean, cur_clean)
            except Exception:
                chi2_stat, p_val = 0.0, 1.0

            drift_detected = (psi >= self.psi_threshold) or missing_drift
            method = "Chi2 + PSI"
            details = {
                "chi2_statistic": chi2_stat,
                "missing_drift": missing_drift,
            }
            stat = chi2_stat

        return FeatureDriftResult(
            feature=feature_name,
            feature_type=feat_type,
            is_drifted=bool(drift_detected),
            psi=float(psi),
            p_value=float(p_val) if p_val is not None else None,
            statistic=float(stat) if stat is not None else None,
            method=method,
            ref_missing_pct=ref_missing,
            cur_missing_pct=cur_missing,
            details=details,
        )

    def check_drift(self, current_data: pd.DataFrame) -> DataDriftReport:
        results: dict[str, dict[str, Any]] = {}
        drifted_count = 0
        evaluated_features = [f for f in self.features if f in current_data.columns and f in self.reference_data.columns]

        if not evaluated_features:
            logger.warning("No matching features found between reference and current data")
            return DataDriftReport(
                timestamp=datetime.now(timezone.utc).isoformat(),
                is_drifted=False,
                drifted_features_count=0,
                total_features_count=0,
                drifted_features_share=0.0,
                threshold=self.dataset_drift_threshold,
                features={},
                recommendation="No features available for comparison.",
            )

        for feat in evaluated_features:
            res = self.evaluate_feature(self.reference_data[feat], current_data[feat], feat)
            if res.is_drifted:
                drifted_count += 1
            results[feat] = asdict(res)

        total_count = len(evaluated_features)
        drifted_share = float(drifted_count / total_count) if total_count > 0 else 0.0
        dataset_drifted = drifted_share >= self.dataset_drift_threshold

        if dataset_drifted:
            rec = f"Dataset drift detected: {drifted_count}/{total_count} ({drifted_share:.1%}) features drifted. Retraining recommended."
        elif drifted_count > 0:
            rec = f"Mild feature drift detected: {drifted_count}/{total_count} features drifted. Monitor closely."
        else:
            rec = "No significant data drift detected. Feature distributions are stable."

        return DataDriftReport(
            timestamp=datetime.now(timezone.utc).isoformat(),
            is_drifted=dataset_drifted,
            drifted_features_count=drifted_count,
            total_features_count=total_count,
            drifted_features_share=drifted_share,
            threshold=self.dataset_drift_threshold,
            features=results,
            recommendation=rec,
        )


class PredictionDriftDetector:
    """Monitors model inference outputs (fraud probabilities and alert/flag rates)."""

    def __init__(
        self,
        reference_scores: Sequence[float] | np.ndarray,
        threshold: float = 0.5,
        psi_threshold: float = 0.15,
        ks_p_threshold: float = 0.05,
        alert_rate_multiplier: float = 2.0,
    ):
        self.ref_scores = np.asarray(reference_scores, dtype=float)
        self.threshold = threshold
        self.psi_threshold = psi_threshold
        self.ks_p_threshold = ks_p_threshold
        self.alert_rate_multiplier = alert_rate_multiplier
        self.ref_alert_rate = float((self.ref_scores >= self.threshold).mean()) if len(self.ref_scores) > 0 else 0.0

    def check_drift(self, current_scores: Sequence[float] | np.ndarray) -> PredictionDriftReport:
        cur_scores = np.asarray(current_scores, dtype=float)
        if len(cur_scores) == 0:
            return PredictionDriftReport(
                timestamp=datetime.now(timezone.utc).isoformat(),
                is_drifted=False,
                score_psi=0.0,
                ks_p_value=1.0,
                ref_mean_score=float(self.ref_scores.mean()) if len(self.ref_scores) > 0 else 0.0,
                cur_mean_score=0.0,
                ref_alert_rate=self.ref_alert_rate,
                cur_alert_rate=0.0,
                alert_rate_anomaly=False,
                recommendation="No prediction scores provided to evaluate.",
            )

        psi = calculate_psi(self.ref_scores, cur_scores)
        ks_stat, ks_p = calculate_ks_test(self.ref_scores, cur_scores)
        cur_alert_rate = float((cur_scores >= self.threshold).mean())

        # Check for alert storm or sudden collapse
        min_expected = max(0.001, self.ref_alert_rate / self.alert_rate_multiplier)
        max_expected = max(0.02, self.ref_alert_rate * self.alert_rate_multiplier)
        alert_rate_anomaly = (cur_alert_rate > max_expected) or (cur_alert_rate < min_expected and len(cur_scores) > 500)

        is_drifted = (psi >= self.psi_threshold) or (ks_p < self.ks_p_threshold and psi >= (self.psi_threshold * 0.7)) or alert_rate_anomaly

        if alert_rate_anomaly:
            rec = f"Alert rate anomaly: current alert rate is {cur_alert_rate:.2%} (reference: {self.ref_alert_rate:.2%}). Investigation required."
        elif is_drifted:
            rec = f"Prediction drift detected (PSI={psi:.3f}, p={ks_p:.4f}). Score distribution shifted from baseline."
        else:
            rec = "Prediction distributions are stable within expected confidence bounds."

        return PredictionDriftReport(
            timestamp=datetime.now(timezone.utc).isoformat(),
            is_drifted=is_drifted,
            score_psi=float(psi),
            ks_p_value=float(ks_p),
            ref_mean_score=float(self.ref_scores.mean()),
            cur_mean_score=float(cur_scores.mean()),
            ref_alert_rate=self.ref_alert_rate,
            cur_alert_rate=cur_alert_rate,
            alert_rate_anomaly=alert_rate_anomaly,
            recommendation=rec,
        )


class PerformanceDriftDetector:
    """Monitors model efficacy as ground truth fraud labels arrive."""

    def __init__(
        self,
        reference_pr_auc: float = 0.571,
        reference_precision_at_k: float = 0.862,
        drop_threshold: float = 0.05,
        k_fraction: float = 0.01,
    ):
        self.ref_pr_auc = reference_pr_auc
        self.ref_precision_at_k = reference_precision_at_k
        self.drop_threshold = drop_threshold
        self.k_fraction = k_fraction

    def check_performance(self, y_true: Sequence[int], scores: Sequence[float]) -> PerformanceDriftReport:
        metrics = evaluate_classification_performance(y_true, scores, k_fraction=self.k_fraction)
        cur_pr_auc = metrics["pr_auc"]
        cur_prec_at_k = metrics["precision_at_k"]
        pr_auc_drop = float(self.ref_pr_auc - cur_pr_auc)

        # PR-AUC is undefined when the labels are all one class.
        measurable = len(set(y_true)) > 1
        is_degraded = measurable and (pr_auc_drop >= self.drop_threshold) and (len(y_true) >= 50)

        if not measurable:
            rec = "Performance not measurable: labels must include both fraud and non-fraud."
        elif is_degraded:
            rec = (
                f"Model degradation detected! PR-AUC dropped by {pr_auc_drop:.3f} "
                f"({self.ref_pr_auc:.3f} -> {cur_pr_auc:.3f}). Urgent retraining required."
            )
        else:
            rec = f"Performance is stable. Current PR-AUC: {cur_pr_auc:.3f} (Baseline: {self.ref_pr_auc:.3f})."

        return PerformanceDriftReport(
            timestamp=datetime.now(timezone.utc).isoformat(),
            is_degraded=is_degraded,
            ref_pr_auc=self.ref_pr_auc,
            cur_pr_auc=cur_pr_auc,
            pr_auc_drop=pr_auc_drop,
            ref_precision_at_k=self.ref_precision_at_k,
            cur_precision_at_k=cur_prec_at_k,
            cur_roc_auc=metrics["roc_auc"],
            sample_size=len(y_true),
            recommendation=rec,
        )
