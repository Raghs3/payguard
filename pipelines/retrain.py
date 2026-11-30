"""PayGuard Champion-Challenger automated retraining pipeline.

Workflow:
1. Ingest historical and newly labeled transaction data.
2. Maintain strict temporal ordering (oldest -> train, newest -> validation).
3. Train candidate LightGBM model with configured hyperparameters.
4. Champion-Challenger Gate:
   - Evaluate both incumbent model and candidate model on identical holdout validation data.
   - Require candidate to outperform incumbent PR-AUC by configured threshold or restore degraded performance.
   - Verify inference latency satisfies production SLA (< 10ms).
5. If gate passes: backup current champion and atomically promote challenger to production.
   If gate fails: reject challenger and retain champion (prevent model regression).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.models.model_package import (
    PayGuardPreprocessor,
    load_model_package,
    save_model_package,
)
from src.monitoring.metrics import calculate_precision_at_k

logger = logging.getLogger("payguard.retraining")
CONFIG_PATH = Path("configs/retraining.json")
TARGET = "isFraud"
TIME_COL = "TransactionDT"
ID_COL = "TransactionID"


@dataclass
class ModelMetrics:
    pr_auc: float
    roc_auc: float
    precision_at_k: float
    latency_p99_ms: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class RetrainingOutcome:
    timestamp: str
    promoted: bool
    reason: str
    challenger_metrics: ModelMetrics
    champion_metrics: ModelMetrics | None
    model_path: str
    backup_path: str | None = None
    manifest_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "promoted": self.promoted,
            "reason": self.reason,
            "challenger_metrics": self.challenger_metrics.to_dict(),
            "champion_metrics": self.champion_metrics.to_dict() if self.champion_metrics else None,
            "model_path": self.model_path,
            "backup_path": self.backup_path,
            "manifest_path": self.manifest_path,
        }


def load_training_data(raw_dir: str | Path) -> pd.DataFrame | None:
    """Read the labelled transactions, joined with identity data when present."""
    raw_dir = Path(raw_dir)
    txn_file = raw_dir / "train_transaction.csv"
    if not txn_file.exists():
        return None
    df = pd.read_csv(txn_file)
    id_file = raw_dir / "train_identity.csv"
    if id_file.exists():
        df = df.merge(pd.read_csv(id_file), on=ID_COL, how="left")
    return df


def make_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract features X and labels y, converting text columns to categorical."""
    y = df[TARGET]
    ignored = [c for c in (TARGET, ID_COL, TIME_COL) if c in df.columns]
    X = df.drop(columns=ignored).copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category")
    return X, y


def evaluate_model(
    model: Any,
    preprocessor: PayGuardPreprocessor,
    raw_val_df: pd.DataFrame,
    y_val: pd.Series,
    k_fraction: float = 0.01,
) -> ModelMetrics:
    """Evaluate a model on raw validation transactions, tracking PR-AUC, ROC-AUC, and latency."""
    X_encoded = preprocessor.transform_transactions(raw_val_df)

    latencies: list[float] = []
    # Benchmark latency on a sample
    sample_size = min(100, len(X_encoded))
    for i in range(sample_size):
        row = X_encoded.iloc[[i]]
        t0 = time.perf_counter()
        _ = model.predict_proba(row)
        latencies.append((time.perf_counter() - t0) * 1000)

    p99_lat = float(np.percentile(latencies, 99)) if latencies else 0.0

    scores = model.predict_proba(X_encoded)[:, 1]
    y_true = np.asarray(y_val)

    pr_auc = float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.5
    prec_at_k = calculate_precision_at_k(y_true, scores, k_fraction=k_fraction)

    return ModelMetrics(
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        precision_at_k=prec_at_k,
        latency_p99_ms=p99_lat,
    )


def retrain_pipeline(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    incumbent_package: dict[str, Any] | None = None,
    override_model_path: str | Path | None = None,
) -> RetrainingOutcome:
    """Run champion-challenger retraining pipeline."""
    cfg = config or json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    now_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    timestamp = datetime.now(timezone.utc).isoformat()

    # 1. Temporal split
    df_sorted = df.sort_values(TIME_COL).reset_index(drop=True)
    holdout_frac = float(cfg.get("holdout_fraction", 0.2))
    cut = int(len(df_sorted) * (1 - holdout_frac))
    train_df, val_df = df_sorted.iloc[:cut], df_sorted.iloc[cut:]

    X_train_raw, y_train = make_features_and_target(train_df)
    _, y_val = make_features_and_target(val_df)

    # 2. Fit Preprocessor
    preprocessor = PayGuardPreprocessor.fit(X_train_raw)
    X_train_encoded = preprocessor.transform(X_train_raw)

    # 3. Train Challenger Model
    lgb_params = dict(cfg.get("lightgbm_params", {}))
    # Class weighting
    pos_count = max((y_train == 1).sum(), 1)
    neg_count = (y_train == 0).sum()
    scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0

    challenger = LGBMClassifier(scale_pos_weight=scale_pos_weight, **lgb_params)
    challenger.fit(X_train_encoded, y_train)

    # 4. Evaluate Challenger
    k_fraction = float(cfg.get("precision_at_k_fraction", 0.01))
    challenger_metrics = evaluate_model(
        model=challenger,
        preprocessor=preprocessor,
        raw_val_df=val_df,
        y_val=y_val,
        k_fraction=k_fraction,
    )

    # 5. Evaluate Incumbent Champion (if exists)
    target_model_path = Path(override_model_path or cfg.get("model_path", "models/payguard-lightgbm.joblib"))
    champion_metrics: ModelMetrics | None = None
    champion_package = incumbent_package

    champion_exists = champion_package is not None or target_model_path.exists()

    if champion_package is None and target_model_path.exists():
        try:
            champion_package = load_model_package(target_model_path)
        except Exception as exc:
            logger.warning("Could not load incumbent model from %s: %s", target_model_path, exc)

    if champion_package is not None:
        try:
            champion_metrics = evaluate_model(
                model=champion_package["model"],
                preprocessor=champion_package["preprocessor"],
                raw_val_df=val_df,
                y_val=y_val,
                k_fraction=k_fraction,
            )
        except Exception as exc:
            logger.warning("Error evaluating incumbent model: %s", exc)

    # 6. Champion-Challenger Gating Decision
    gating_cfg = cfg.get("gating", {})
    min_improvement = float(gating_cfg.get("min_pr_auc_improvement", 0.005))
    min_acceptable = float(gating_cfg.get("min_acceptable_pr_auc", 0.50))
    max_latency = float(gating_cfg.get("max_p99_latency_ms", 10.0))

    promoted = False
    decision_reason = ""

    if challenger_metrics.latency_p99_ms > max_latency:
        decision_reason = (
            f"REJECTED: Challenger latency ({challenger_metrics.latency_p99_ms:.2f}ms) "
            f"exceeds production SLA ({max_latency}ms)."
        )
    elif champion_exists and champion_metrics is None:
        # Never replace a model that could not be compared against.
        decision_reason = (
            "REJECTED: Existing champion could not be loaded or evaluated on this data, "
            "so the challenger cannot be compared with it."
        )
    elif champion_metrics is None:
        # First model deployment
        promoted = True
        decision_reason = f"PROMOTED: Initial baseline deployment (PR-AUC: {challenger_metrics.pr_auc:.4f})."
    else:
        pr_delta = challenger_metrics.pr_auc - champion_metrics.pr_auc
        if champion_metrics.pr_auc < min_acceptable and challenger_metrics.pr_auc >= min_acceptable:
            promoted = True
            decision_reason = (
                f"PROMOTED: Incumbent PR-AUC degraded to {champion_metrics.pr_auc:.4f} (< {min_acceptable}); "
                f"Challenger restored performance to {challenger_metrics.pr_auc:.4f}."
            )
        elif pr_delta >= min_improvement:
            promoted = True
            decision_reason = (
                f"PROMOTED: Challenger PR-AUC ({challenger_metrics.pr_auc:.4f}) outperforms "
                f"Champion ({champion_metrics.pr_auc:.4f}) by delta {pr_delta:+.4f} (>= {min_improvement})."
            )
        else:
            promoted = False
            decision_reason = (
                f"REJECTED: Challenger PR-AUC ({challenger_metrics.pr_auc:.4f}) did not achieve "
                f"required improvement over Champion ({champion_metrics.pr_auc:.4f}, delta {pr_delta:+.4f} < {min_improvement})."
            )

    # 7. Model Promotion and Backup
    backup_path_str: str | None = None
    if promoted:
        target_model_path.parent.mkdir(parents=True, exist_ok=True)
        # Create backup if incumbent file exists
        if target_model_path.exists():
            backup_dir = Path(cfg.get("backup_dir", "models/backups"))
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup_file = backup_dir / f"{target_model_path.stem}_{now_str}{target_model_path.suffix}"
            shutil.copy2(target_model_path, backup_file)
            backup_path_str = str(backup_file)

        # Write beside the target, then swap in one step, so a failed write
        # leaves the champion in place.
        staged_path = target_model_path.with_name(f"{target_model_path.name}.{now_str}.tmp")
        save_model_package(staged_path, challenger, preprocessor)
        os.replace(staged_path, target_model_path)
        logger.info("Promoted new model to %s", target_model_path)

    # 8. Write Audit Manifest
    reports_dir = Path(cfg.get("reports_dir", "reports/retraining"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = reports_dir / f"retraining_manifest_{now_str}.json"

    outcome = RetrainingOutcome(
        timestamp=timestamp,
        promoted=promoted,
        reason=decision_reason,
        challenger_metrics=challenger_metrics,
        champion_metrics=champion_metrics,
        model_path=str(target_model_path),
        backup_path=backup_path_str,
        manifest_path=str(manifest_file),
    )

    manifest_file.write_text(json.dumps(outcome.to_dict(), indent=2), encoding="utf-8")
    return outcome


def main():
    parser = argparse.ArgumentParser(description="PayGuard Automated Retraining Pipeline")
    parser.add_argument("--config", default=str(CONFIG_PATH), help="Path to retraining config")
    parser.add_argument("--data", default="data/raw", help="Path to raw or processed transaction data")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    df = load_training_data(args.data)
    if df is None:
        print(f"Dataset not found at {args.data}. Run with demo or simulated data.")
        return

    outcome = retrain_pipeline(df, cfg)
    print("\n" + "=" * 60)
    print("RETRAINING PIPELINE EXECUTION SUMMARY")
    print("=" * 60)
    print(f"Status:   {'PROMOTED' if outcome.promoted else 'REJECTED'}")
    print(f"Reason:   {outcome.reason}")
    print(f"Metrics:  PR-AUC = {outcome.challenger_metrics.pr_auc:.4f}, ROC-AUC = {outcome.challenger_metrics.roc_auc:.4f}")
    if outcome.champion_metrics:
        print(f"Champion: PR-AUC = {outcome.champion_metrics.pr_auc:.4f}, ROC-AUC = {outcome.champion_metrics.roc_auc:.4f}")
    print(f"Manifest: {outcome.manifest_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
