"""PayGuard: End-to-end demo of drift monitoring and champion-challenger retraining.

Run from repository root:
    python demo_monitoring_retraining.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipelines.retrain import retrain_pipeline
from src.monitoring.service import MonitoringService


def generate_demo_dataset(n: int = 1200, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_fraud = (rng.random(n) < 0.05).astype(int)

    # In case of drift, simulate an attack / macro shift in amounts and card patterns
    amt_loc = 150.0 if drift else 50.0
    amt_scale = 100.0 if drift else 30.0

    product_probs = [0.2, 0.4, 0.2, 0.2] if drift else [0.7, 0.15, 0.1, 0.05]

    return pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": np.arange(n) * 60,
        "TransactionAmt": rng.normal(loc=amt_loc, scale=amt_scale, size=n).clip(1.0, 5000.0) + is_fraud * 200,
        "ProductCD": rng.choice(["W", "C", "H", "R"], size=n, p=product_probs),
        "card1": rng.integers(1000, 9999, size=n),
        "card4": rng.choice(["visa", "mastercard", "discover"], size=n, p=[0.6, 0.35, 0.05]),
        "card6": rng.choice(["debit", "credit"], size=n, p=[0.75, 0.25]),
        "isFraud": is_fraud,
    })


def main():
    print("=" * 70)
    print("  PAYGUARD: REAL-TIME DRIFT MONITORING & RETRAINING PIPELINE DEMO")
    print("=" * 70)

    # Step 1: Initialize reference baseline dataset
    print("\n[Step 1/5] Initializing reference baseline data (1,200 transactions)...")
    ref_df = generate_demo_dataset(n=1200, seed=42, drift=False)
    print(f"  Reference data shape: {ref_df.shape}")
    print(f"  Reference mean amount: ${ref_df['TransactionAmt'].mean():.2f}")
    print(f"  Reference fraud rate:  {ref_df['isFraud'].mean():.2%}")

    # Step 2: Initialize Monitoring Service
    print("\n[Step 2/5] Initializing PayGuard Monitoring Service...")
    reports_dir = Path("reports/monitoring")
    reports_dir.mkdir(parents=True, exist_ok=True)

    service = MonitoringService(
        reference_data=ref_df,
        config={
            "window_size": 1000,
            "drift_thresholds": {
                "psi_warning": 0.1,
                "psi_critical": 0.25,
                "ks_p_value_threshold": 0.05,
                "dataset_drift_share_threshold": 0.20,
                "missing_rate_increase_threshold": 0.15,
                "alert_rate_multiplier_threshold": 2.0,
                "pr_auc_drop_threshold": 0.05,
            },
            "features_to_monitor": ["TransactionAmt", "ProductCD", "card1", "card4", "card6"],
            "reports_dir": str(reports_dir),
            "fraud_score_threshold": 0.5,
            "top_k_fraction": 0.01,
        },
    )
    print("  Monitoring service active with PSI, KS-test, and Earth Mover's Distance detectors.")

    # Step 3: Simulate streaming transactions under production drift / attack
    print("\n[Step 3/5] Simulating live stream under feature drift / fraud surge...")
    current_stream = generate_demo_dataset(n=1000, seed=999, drift=True)
    simulated_scores = np.where(
        current_stream["isFraud"] == 1,
        np.random.beta(a=8, b=2, size=len(current_stream)),
        np.random.beta(a=2, b=10, size=len(current_stream)),
    )

    for i, row in current_stream.iterrows():
        service.log_inference(row.to_dict(), score=float(simulated_scores[i]))
        if i % 2 == 0:  # delayed ground truth labels arrive for 50% of transactions
            service.log_ground_truth(row["TransactionID"], is_fraud=int(row["isFraud"]), score=float(simulated_scores[i]))

    data_rep, pred_rep, perf_rep = service.run_drift_analysis(
        current_data=current_stream,
        current_scores=simulated_scores,
        current_labels=current_stream["isFraud"].values,
    )

    print("\n  >> DRIFT MONITORING RESULTS <<")
    print(f"  Feature Data Drift:     {'DRIFT DETECTED' if data_rep.is_drifted else 'STABLE'}")
    print(f"  Features Drifted Share: {data_rep.drifted_features_share:.1%} ({data_rep.drifted_features_count}/{data_rep.total_features_count})")
    print(f"  Prediction Score Drift: {'DRIFT DETECTED' if pred_rep.is_drifted else 'STABLE'} (PSI: {pred_rep.score_psi:.3f})")
    print(f"  Current Alert Rate:     {pred_rep.cur_alert_rate:.2%} (Baseline: {pred_rep.ref_alert_rate:.2%})")
    print(f"  Model PR-AUC:           {perf_rep.cur_pr_auc:.3f} (Baseline: {perf_rep.ref_pr_auc:.3f})")

    # Export dashboard
    paths = service.export_reports(data_rep, pred_rep, perf_rep, output_dir=reports_dir)
    print(f"  Generated HTML Dashboard: {paths['html']}")
    print(f"  Generated JSON Metrics:   {paths['json']}")

    # Step 4: Evaluate automated retraining trigger
    print("\n[Step 4/5] Evaluating automated retraining trigger...")
    should_retrain, reasons = service.should_trigger_retraining(data_rep, pred_rep, perf_rep)
    print(f"  Retraining Trigger Activated: {should_retrain}")
    for idx, r in enumerate(reasons, 1):
        print(f"    Reason {idx}: {r}")

    # Step 5: Execute Champion-Challenger Retraining Pipeline
    print("\n[Step 5/5] Executing Champion-Challenger Retraining Pipeline...")
    retrain_cfg = {
        "holdout_fraction": 0.2,
        "precision_at_k_fraction": 0.01,
        "random_state": 42,
        "model_path": "models/payguard-lightgbm-demo.joblib",
        "backup_dir": "models/backups",
        "reports_dir": "reports/retraining",
        "gating": {
            "min_pr_auc_improvement": 0.005,
            "min_acceptable_pr_auc": 0.40,
            "max_p99_latency_ms": 10.0,
        },
        "lightgbm_params": {
            "n_estimators": 50,
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 31,
            "verbose": -1,
            "random_state": 42,
        },
    }

    combined_df = pd.concat([ref_df, current_stream], ignore_index=True)
    outcome = retrain_pipeline(combined_df, retrain_cfg, override_model_path="models/payguard-lightgbm-demo.joblib")

    print("\n  >> CHAMPION-CHALLENGER GATING OUTCOME <<")
    print(f"  Decision:         {'PROMOTED TO PRODUCTION' if outcome.promoted else 'REJECTED (RETAIN CHAMPION)'}")
    print(f"  Reason:           {outcome.reason}")
    print(f"  Challenger PR-AUC:{outcome.challenger_metrics.pr_auc:.4f}")
    print(f"  Challenger ROC-AUC:{outcome.challenger_metrics.roc_auc:.4f}")
    print(f"  Inference Latency:{outcome.challenger_metrics.latency_p99_ms:.2f} ms (p99)")
    if outcome.backup_path:
        print(f"  Incumbent Backup: {outcome.backup_path}")
    print(f"  Audit Manifest:   {outcome.manifest_path}")

    print("\n" + "=" * 70)
    print("  DEMO COMPLETE: Monitoring & Retraining Pipeline successfully verified!")
    print("=" * 70)


if __name__ == "__main__":
    main()
