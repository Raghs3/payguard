"""Does card history help? Demo models without and with the card-history features.

Payments are replayed in time order through an in-memory copy of the feature store,
using the same code the live consumer runs for Redis, so each row only sees what
happened before it. The live Redis and the deployed model are never touched.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from pipelines.retrain import retrain_pipeline
from src.console.lab import COLUMNS, FEATURES
from src.features.store_service import FeatureStoreService
from src.features.transformations import enrich_transaction_vector

# Merchant and device flags are left out: this dataset has no merchant or device ID.
HISTORY_FEATURES = ["time_since_last_txn_sec", "is_rapid_fire_txn", "txn_count_1m", "txn_count_10m",
                    "txn_count_1h", "txn_count_24h", "total_amt_1h", "avg_amt_1h", "amt_to_1h_avg_ratio",
                    "amt_historical_zscore", "is_foreign_country"]
KEYS = [name for name in COLUMNS if name not in FEATURES]
# (label, first and one-past-last position, in blocks of a tenth of the rows)
WINDOWS = [("First 40% of payments", 0, 4), ("Next 20%", 4, 6), ("Following 20%", 6, 8),
           ("Last 20%", 8, 10), ("All payments", 0, 10)]


def add_history_features(frame):
    """Return `frame` (already in time order) with the card-history columns added."""
    store = FeatureStoreService(prefer_redis=False)
    columns = ["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr2"]
    rows = []
    for values in frame[columns].itertuples(index=False, name=None):
        txn = {name: (None if value != value else value) for name, value in zip(columns, values)}
        card = str(txn["card1"])
        enriched = enrich_transaction_vector(txn, store.get_user_state(card))
        rows.append([enriched[name] for name in HISTORY_FEATURES])
        store.update_user_state_with_transaction(card, txn)
    return pd.concat([frame, pd.DataFrame(rows, columns=HISTORY_FEATURES, index=frame.index)], axis=1)


class HistoryComparison:
    def __init__(self, data_dir, work_dir, rows=200_000, trees=150):
        self.data_file = Path(data_dir) / "train_transaction.csv"
        self.work_dir = Path(work_dir) / "history"
        self.rows, self.trees = rows, trees
        self.results = []

    def reset(self):
        self.results = []

    def _score(self, frame, features):
        """Holdout PR-AUC of a new demo model trained on these features."""
        # Only this comparison's own scratch folder; an old model must not be compared against.
        shutil.rmtree(self.work_dir, ignore_errors=True)
        config = {"backup_dir": str(self.work_dir / "backups"),
                  "reports_dir": str(self.work_dir / "reports"),
                  "gating": {"max_p99_latency_ms": 1000},
                  "lightgbm_params": {"n_estimators": self.trees, "learning_rate": 0.05, "num_leaves": 31,
                                      "random_state": 42, "verbose": -1}}
        outcome = retrain_pipeline(frame[KEYS + features], config,
                                   override_model_path=self.work_dir / "model.joblib")
        return outcome.challenger_metrics.pr_auc

    def run(self, progress=lambda text: None):
        """Fill `results` one window at a time, so the page can show them as they arrive."""
        self.results = []
        progress("Reading payments")
        data = pd.read_csv(self.data_file, usecols=COLUMNS, nrows=self.rows)
        data = data.sort_values("TransactionDT").reset_index(drop=True)
        progress(f"Building card history for {len(data):,} payments")
        data = add_history_features(data)
        block = len(data) // 10
        for number, (label, first, last) in enumerate(WINDOWS, 1):
            progress(f"Training window {number} of {len(WINDOWS)}: without and with card history")
            window = data.iloc[first * block: len(data) if last == 10 else last * block]
            without = self._score(window, FEATURES)
            with_history = self._score(window, FEATURES + HISTORY_FEATURES)
            self.results.append({"window": label, "payments": len(window), "without": without,
                                 "with": with_history, "change": with_history - without})
        return self.results

    def summary(self):
        """None until every window is done."""
        if len(self.results) < len(WINDOWS):
            return None
        better = sum(row["change"] > 0 for row in self.results)
        return {"better": better, "total": len(self.results), "helps": better > len(self.results) / 2}
