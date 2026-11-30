"""Check the newest transactions for drift and write the report the Airflow DAG reads.

The model was trained on the oldest 80% of the data. Both compared windows come
from the newest 20%, so the "earlier window" score is not measured on training
data. Drift, when asked for, is injected here, in memory only.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from pipelines.retrain import load_training_data
from src.models.model_package import load_model_package
from src.monitoring.metrics import evaluate_classification_performance
from src.monitoring.service import MonitoringService

MONITORED = ["TransactionAmt", "ProductCD", "card4", "card6", "C1", "C13"]
THRESHOLDS = {"psi_warning": 0.2, "dataset_drift_share_threshold": 0.5,
              "alert_rate_multiplier_threshold": 3.0, "pr_auc_drop_threshold": 0.10}
DEFAULT_DRIFT = {"amount_multiplier": 4.0, "product_share": 0.6, "counter_scale": 3.0, "counter_offset": 2.0}


def inject_drift(frame, amount_multiplier=4.0, product_share=0.6, counter_scale=3.0,
                 counter_offset=2.0, seed=1):
    """A sudden change in behaviour: bigger amounts, new product mix, higher counters."""
    rng = np.random.default_rng(seed)
    frame = frame.copy()
    frame["TransactionAmt"] *= amount_multiplier
    frame.loc[rng.random(len(frame)) < product_share, "ProductCD"] = "C"
    for column in [f"C{i}" for i in range(1, 15)]:
        if column in frame.columns:
            frame[column] = frame[column] * counter_scale + counter_offset
    return frame


class DriftCheck:
    def __init__(self, sample_dir, model_path, reports_dir):
        self.sample_dir = Path(sample_dir)
        self.model_path = Path(model_path)
        self.monitoring_dir = Path(reports_dir) / "monitoring"
        self.windows = None
        self.last = None

    @property
    def report_path(self):
        return self.monitoring_dir / "latest_monitoring_report.json"

    @property
    def original_path(self):
        return self.monitoring_dir / "original_report.json"

    def _load(self):
        if self.windows is None:
            data = load_training_data(self.sample_dir)
            if data is None:
                raise FileNotFoundError(f"No transaction data under {self.sample_dir}")
            data = data.sort_values("TransactionDT").reset_index(drop=True)
            cut = int(len(data) * 0.8)
            middle = cut + (len(data) - cut) // 2
            self.windows = data.iloc[:cut], data.iloc[cut:middle], data.iloc[middle:]
        return self.windows

    def run(self, mode, settings=None, progress=lambda text: None):
        if mode not in ("normal", "drift"):
            raise ValueError("mode must be normal or drift")
        progress("Loading transactions (the first run takes longest)")
        history, baseline, current = self._load()
        used = None
        if mode == "drift":
            used = {**DEFAULT_DRIFT, **(settings or {})}
            current = inject_drift(current, **used)

        progress("Scoring both windows with a copy of the deployed model")
        package = load_model_package(self.model_path)

        def score(frame):
            encoded = package["preprocessor"].transform_transactions(frame)
            return package["model"].predict_proba(encoded)[:, 1]

        baseline_scores = score(baseline)
        scores = score(current)

        progress("Comparing distributions and performance")
        service = MonitoringService(
            reference_data=history, reference_scores=baseline_scores,
            config={"features_to_monitor": MONITORED, "fraud_score_threshold": 0.5,
                    "top_k_fraction": 0.01, "drift_thresholds": THRESHOLDS},
        )
        service.perf_detector.ref_pr_auc = evaluate_classification_performance(
            baseline["isFraud"].tolist(), baseline_scores.tolist(), k_fraction=0.01)["pr_auc"]
        reports = service.run_drift_analysis(current, scores, current["isFraud"].tolist())
        service.export_reports(*reports, output_dir=self.monitoring_dir)
        retrain, reasons = service.should_trigger_retraining(*reports)
        data_report, prediction, performance = reports
        self.last = {
            "mode": mode, "settings": used, "rows": len(current),
            "data": data_report.to_dict(), "prediction": prediction.to_dict(),
            "performance": performance.to_dict(), "retrain": retrain, "reasons": reasons,
            "psi_threshold": THRESHOLDS["psi_warning"],
            "pr_auc_drop_threshold": THRESHOLDS["pr_auc_drop_threshold"],
        }
        return self.last

    def saved_trigger(self):
        """What the report on disk tells Airflow: retrain (True), skip (False), or no report."""
        try:
            return bool(json.loads(self.report_path.read_text(encoding="utf-8")).get("retraining_trigger"))
        except (OSError, ValueError):
            return None

    def restore(self):
        """Put back the monitoring report saved before the first demo run."""
        self.last = None
        if not self.original_path.exists():
            return False
        shutil.copyfile(self.original_path, self.report_path)
        return True
