"""Unified monitoring service for PayGuard streaming and batch transactions."""
from __future__ import annotations

import json
import logging
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.monitoring.drift_detector import (
    DataDriftDetector,
    DataDriftReport,
    PerformanceDriftDetector,
    PerformanceDriftReport,
    PredictionDriftDetector,
    PredictionDriftReport,
)
from src.monitoring.evidently_runner import generate_html_report, run_evidently_report_if_available

logger = logging.getLogger("payguard.monitoring.service")
CONFIG_PATH = Path("configs/monitoring.json")


class MonitoringService:
    """Manages transaction windows, monitors drift, and produces alerting reports."""

    def __init__(
        self,
        reference_data: pd.DataFrame,
        reference_scores: Sequence[float] | None = None,
        config: dict[str, Any] | None = None,
    ):
        self.config = config or self._load_config()
        self.reference_data = reference_data.copy()

        # Initialize reference scores if not provided
        if reference_scores is not None and len(reference_scores) > 0:
            self.ref_scores = np.asarray(reference_scores, dtype=float)
        else:
            # Generate representative baseline scores if not provided
            fraud_col = reference_data["isFraud"] if "isFraud" in reference_data.columns else None
            if fraud_col is not None:
                # Frauds get higher scores
                self.ref_scores = np.where(fraud_col == 1, 0.85, 0.05)
            else:
                self.ref_scores = np.random.uniform(0.01, 0.1, size=len(reference_data))

        # Sliding buffers for online streaming events
        window_size = int(self.config.get("window_size", 1000))
        self.event_buffer: deque[dict[str, Any]] = deque(maxlen=window_size)
        self.score_buffer: deque[float] = deque(maxlen=window_size)
        self.label_buffer: deque[tuple[int, float]] = deque(maxlen=window_size)  # (y_true, score)

        thresholds = self.config.get("drift_thresholds", {})
        self.data_detector = DataDriftDetector(
            reference_data=self.reference_data,
            features=self.config.get("features_to_monitor"),
            psi_threshold=thresholds.get("psi_warning", 0.15),
            ks_p_threshold=thresholds.get("ks_p_value_threshold", 0.05),
            dataset_drift_threshold=thresholds.get("dataset_drift_share_threshold", 0.20),
            missing_rate_threshold=thresholds.get("missing_rate_increase_threshold", 0.15),
        )

        self.pred_detector = PredictionDriftDetector(
            reference_scores=self.ref_scores,
            threshold=float(self.config.get("fraud_score_threshold", 0.5)),
            psi_threshold=thresholds.get("psi_warning", 0.15),
            ks_p_threshold=thresholds.get("ks_p_value_threshold", 0.05),
            alert_rate_multiplier=thresholds.get("alert_rate_multiplier_threshold", 2.0),
        )

        self.perf_detector = PerformanceDriftDetector(
            reference_pr_auc=0.571,
            reference_precision_at_k=0.862,
            drop_threshold=thresholds.get("pr_auc_drop_threshold", 0.05),
            k_fraction=float(self.config.get("top_k_fraction", 0.01)),
        )

    @staticmethod
    def _load_config() -> dict[str, Any]:
        if CONFIG_PATH.exists():
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return {
            "window_size": 1000,
            "drift_thresholds": {
                "psi_warning": 0.1,
                "psi_critical": 0.25,
                "ks_p_value_threshold": 0.05,
                "dataset_drift_share_threshold": 0.2,
                "missing_rate_increase_threshold": 0.15,
                "alert_rate_multiplier_threshold": 2.5,
                "pr_auc_drop_threshold": 0.05,
            },
            "fraud_score_threshold": 0.5,
            "top_k_fraction": 0.01,
        }

    def log_inference(self, transaction: dict[str, Any], score: float) -> None:
        """Log a live transaction and model inference score into the sliding buffer."""
        self.event_buffer.append(transaction)
        self.score_buffer.append(float(score))

    def log_ground_truth(self, transaction_id: Any, is_fraud: int, score: float) -> None:
        """Log confirmed ground truth label for a previously scored transaction."""
        self.label_buffer.append((int(is_fraud), float(score)))

    def run_drift_analysis(
        self,
        current_data: pd.DataFrame | None = None,
        current_scores: Sequence[float] | None = None,
        current_labels: Sequence[int] | None = None,
    ) -> tuple[DataDriftReport, PredictionDriftReport, PerformanceDriftReport]:
        """Run complete data, prediction, and performance drift checks."""
        # Current data
        if current_data is None:
            if not self.event_buffer:
                raise ValueError("No events available in buffer or passed to evaluate")
            current_df = pd.DataFrame(list(self.event_buffer))
        else:
            current_df = current_data

        # Current scores
        if current_scores is None:
            cur_scores = list(self.score_buffer) if self.score_buffer else [0.0] * len(current_df)
        else:
            cur_scores = list(current_scores)

        # Current labels
        if current_labels is None:
            if self.label_buffer:
                y_true = [item[0] for item in self.label_buffer]
                eval_scores = [item[1] for item in self.label_buffer]
            else:
                y_true = []
                eval_scores = []
        else:
            y_true = list(current_labels)
            eval_scores = cur_scores

        data_report = self.data_detector.check_drift(current_df)
        pred_report = self.pred_detector.check_drift(cur_scores)
        perf_report = self.perf_detector.check_performance(y_true, eval_scores)

        return data_report, pred_report, perf_report

    def should_trigger_retraining(
        self,
        data_report: DataDriftReport,
        pred_report: PredictionDriftReport,
        perf_report: PerformanceDriftReport,
    ) -> tuple[bool, list[str]]:
        """Evaluate whether any critical drift threshold was breached requiring model retraining."""
        reasons: list[str] = []

        if data_report.is_drifted:
            reasons.append(
                f"Data drift detected: {data_report.drifted_features_count}/{data_report.total_features_count} "
                f"({data_report.drifted_features_share:.1%}) features breached drift threshold"
            )

        if pred_report.is_drifted and pred_report.score_psi >= 0.25:
            reasons.append(f"Severe prediction drift detected: Score PSI is {pred_report.score_psi:.3f} (>= 0.25)")

        if perf_report.is_degraded:
            reasons.append(
                f"Model performance degraded: PR-AUC dropped by {perf_report.pr_auc_drop:.3f} "
                f"({perf_report.ref_pr_auc:.3f} -> {perf_report.cur_pr_auc:.3f})"
            )

        should_retrain = len(reasons) > 0
        return should_retrain, reasons

    def export_reports(
        self,
        data_report: DataDriftReport,
        pred_report: PredictionDriftReport,
        perf_report: PerformanceDriftReport,
        output_dir: str | Path | None = None,
    ) -> dict[str, Path]:
        """Export JSON metrics and rich HTML dashboard."""
        out_dir = Path(output_dir or self.config.get("reports_dir", "reports/monitoring"))
        out_dir.mkdir(parents=True, exist_ok=True)

        combined_json = {
            "timestamp": data_report.timestamp,
            "data_drift": data_report.to_dict(),
            "prediction_drift": pred_report.to_dict(),
            "performance_drift": perf_report.to_dict(),
            "retraining_trigger": self.should_trigger_retraining(data_report, pred_report, perf_report)[0],
        }

        json_path = out_dir / "latest_monitoring_report.json"
        json_path.write_text(json.dumps(combined_json, indent=2), encoding="utf-8")

        html_path = out_dir / "monitoring_dashboard.html"
        generate_html_report(
            data_drift_report=data_report.to_dict(),
            pred_drift_report=pred_report.to_dict(),
            perf_drift_report=perf_report.to_dict(),
            output_path=html_path,
        )

        return {"json": json_path, "html": html_path}
