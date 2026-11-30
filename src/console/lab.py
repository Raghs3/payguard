"""Promotion demo: monitor -> drift -> retrain -> gate -> monitor again.

Real IEEE-CIS transactions with injected drift. It trains small 24-feature demo
models in its own scratch folder and never touches the deployed model.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pandas as pd

from pipelines.retrain import evaluate_model, retrain_pipeline
from src.console.drift import MONITORED, THRESHOLDS, inject_drift
from src.models.model_package import load_model_package
from src.monitoring.service import MonitoringService

logger = logging.getLogger("payguard.console.lab")

FEATURES = (["TransactionAmt", "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
             "addr1", "addr2"] + [f"C{i}" for i in range(1, 15)])
COLUMNS = ["TransactionID", "TransactionDT", "isFraud"] + FEATURES
EXPERIMENT = "payguard-drift-demo"

STEPS = [
    {"id": "1_first_model", "title": "Train the first model and deploy it", "kind": "retrain"},
    {"id": "2_normal_traffic", "title": "Normal traffic arrives: monitor it", "kind": "monitor"},
    {"id": "3_drifted_traffic", "title": "Behaviour changes (injected drift): monitor it", "kind": "monitor"},
    {"id": "4_retrain_after_drift", "title": "Retrain: champion against challenger", "kind": "retrain"},
    {"id": "5_after_retraining", "title": "Monitor newer drifted traffic", "kind": "monitor"},
    {"id": "6_retrain_no_gain", "title": "Retrain with nothing new: the gate should refuse", "kind": "retrain"},
]


class Lab:
    def __init__(self, data_dir, work_dir, tracker=None, window=40_000, trees=150):
        self.data_file = Path(data_dir) / "train_transaction.csv"
        self.work_dir = Path(work_dir) / "lab"
        self.tracker = tracker
        self.window, self.trees = window, trees
        self.data = None
        self.results = []

    @property
    def model_path(self):
        return self.work_dir / "model.joblib"

    def reset(self):
        self.results = []
        # Only this demo's own scratch folder.
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def _windows(self):
        if self.data is None:
            data = pd.read_csv(self.data_file, usecols=COLUMNS, nrows=5 * self.window)
            data = data.sort_values("TransactionDT").reset_index(drop=True)
            size = self.window
            history, normal = data.iloc[: 2 * size], data.iloc[2 * size: 3 * size]
            shifted = inject_drift(data.iloc[3 * size: 4 * size], seed=1)
            newest = inject_drift(data.iloc[4 * size:], seed=2)
            self.data = {"history": history, "normal": normal, "shifted": shifted, "newest": newest}
        return self.data

    def _config(self):
        return {
            "holdout_fraction": 0.2, "precision_at_k_fraction": 0.01,
            "backup_dir": str(self.work_dir / "backups"),
            "reports_dir": str(self.work_dir / "retraining"),
            "gating": {"min_pr_auc_improvement": 0.005, "min_acceptable_pr_auc": 0.30,
                       "max_p99_latency_ms": 50.0},
            "lightgbm_params": {"n_estimators": self.trees, "learning_rate": 0.05, "num_leaves": 31,
                                "random_state": 42, "verbose": -1},
        }

    def _score(self, frame):
        package = load_model_package(self.model_path)
        encoded = package["preprocessor"].transform_transactions(frame[COLUMNS])
        return package["model"].predict_proba(encoded)[:, 1]

    def _pr_auc(self, frame):
        package = load_model_package(self.model_path)
        return evaluate_model(package["model"], package["preprocessor"], frame[COLUMNS], frame["isFraud"]).pr_auc

    def _monitor(self, reference, current):
        baseline = reference.iloc[int(len(reference) * 0.8):]
        service = MonitoringService(
            reference_data=reference, reference_scores=self._score(baseline),
            config={"features_to_monitor": MONITORED, "fraud_score_threshold": 0.5,
                    "top_k_fraction": 0.01, "drift_thresholds": THRESHOLDS},
        )
        service.perf_detector.ref_pr_auc = self._pr_auc(baseline)
        reports = service.run_drift_analysis(current, self._score(current), current["isFraud"].tolist())
        retrain, reasons = service.should_trigger_retraining(*reports)
        data, _, performance = reports
        return {"pr_auc": performance.cur_pr_auc, "reference_pr_auc": performance.ref_pr_auc,
                "drifted": data.drifted_features_count, "monitored": data.total_features_count,
                "retrain": retrain, "reasons": reasons}

    def _retrain(self, frame):
        outcome = retrain_pipeline(frame[COLUMNS], self._config(), override_model_path=self.model_path)
        champion = outcome.champion_metrics
        return {"pr_auc": outcome.challenger_metrics.pr_auc,
                "champion_pr_auc": champion.pr_auc if champion else None,
                "promoted": outcome.promoted, "reason": outcome.reason}

    def run_next(self, progress=lambda text: None):
        """Run the next of the six steps and return its result (None when all are done)."""
        number = len(self.results)
        if number >= len(STEPS):
            return None
        if number == 0:
            self.reset()
        step = STEPS[number]
        progress(f"Step {number + 1}: {step['title']}")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        data = self._windows()
        if number == 0:
            result = self._retrain(data["history"])
        elif number == 1:
            result = self._monitor(data["history"], data["normal"])
        elif number == 2:
            result = self._monitor(data["history"], data["shifted"])
        elif number == 3:
            if self.results[2]["result"]["retrain"]:
                result = self._retrain(data["shifted"])
            else:
                result = {"skipped": True, "reason": "No retraining trigger, so nothing was trained."}
        elif number == 4:
            result = self._monitor(data["shifted"], data["newest"])
        else:
            result = self._retrain(data["shifted"])
        self.results.append({**step, "result": result})
        self._track(step["id"], result)
        return result

    def _track(self, name, result):
        if self.tracker is None or "pr_auc" not in result:
            return
        metrics = {"pr_auc": result["pr_auc"]}
        tags = {}
        if "drifted" in result:
            metrics["drifted_features"] = result["drifted"]
            tags["retrain_needed"] = result["retrain"]
        else:
            tags["decision"] = "PROMOTED" if result["promoted"] else "REJECTED"
            if result["champion_pr_auc"] is not None:
                metrics["champion_pr_auc"] = result["champion_pr_auc"]
        try:
            self.tracker.log_run(EXPERIMENT, name, metrics, tags)
        except Exception as exc:  # tracking is a record, never a reason to stop the demo
            logger.warning("Could not log %s to MLflow: %s", name, exc)
