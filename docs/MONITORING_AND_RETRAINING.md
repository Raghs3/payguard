# PayGuard: Real-Time Drift Monitoring & Automated Retraining Pipeline

**Module Owner:** Nikeeta Pande (Teammate D)  
**Primary Directories:** `src/monitoring/`, `pipelines/`, `configs/`  
**Associated Branch:** `feature/monitoring-retraining`  
**Status:** Library, retraining pipeline and DAG definition built and tested.

## Current limits

- Monitoring is not connected to the Kafka topics. It runs on data frames passed to it.
- `demo_monitoring_retraining.py` uses synthetic data and synthetic scores, so its metrics (for example PR-AUC 1.000) say nothing about the real model.
- The DAG loads in Airflow 2.10.4, but Docker Compose does not run Airflow and no DAG run has been executed.
- A promoted model is used only after the API is restarted. Rollback is manual: copy a file from `models/backups/` over the model.
- PSI reports no drift when one value makes up more than about 90% of the reference data.

---

## 1. Executive Summary

In financial fraud detection systems, transaction patterns undergo rapid structural changes due to evolving fraudster tactics, promotional campaigns, macroeconomic shocks, and seasonal spending shifts. Operating a static model in production inevitably leads to silent accuracy decay and heightened vulnerability to fraud attacks.

PayGuard's **Monitoring & Retraining Subsystem** implements an autonomous MLOps feedback loop:
1. **Real-Time Data Drift Detection:** Statistical monitoring (PSI, KS-Test, Earth Mover's Distance, Chi-Square) across input features and missing-value surges.
2. **Prediction & Alert Rate Monitoring:** Tracking score distribution shifts and alert rate surges (alert storms vs. silent drops).
3. **Delayed Ground Truth & Performance Tracking:** Rolling PR-AUC, ROC-AUC, and Precision@1% tracking as chargebacks and analyst confirmations arrive.
4. **Automated Champion-Challenger Retraining:** Automated LightGBM retraining with strict time-series splitting, feature preprocessor alignment, and performance gating ($\Delta \text{PR-AUC} \ge \epsilon$ and latency SLA $< 10\text{ ms}$).
5. **Rollback & Regression Prevention:** Automatic model backup and atomic replacement only upon gate approval.
6. **Airflow Orchestration:** Ready-to-deploy Apache Airflow / AWS MWAA DAG definition (`pipelines/retraining_dag.py`).

---

## 2. Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Serving & Ingestion
        A["Transaction Stream<br><i>payguard.txn.raw.v1</i>"] --> B["FastAPI Inference<br><i>/predict</i>"]
        B --> C["Scores & Alerts<br><i>payguard.txn.scores.v1</i>"]
        D["Chargeback / Labels<br><i>payguard.txn.labels.v1</i>"]
    end

    subgraph Monitoring Engine ["src/monitoring/"]
        C --> M1["Sliding Window Buffer<br>(Inference & Scores)"]
        D --> M2["Ground Truth Buffer"]
        M1 & M2 --> M3{"Drift Detection Engine"}
        M3 -->|Continuous / Categorical| M4["PSI + KS-Test + Chi-Square"]
        M3 -->|Efficacy Decay| M5["Rolling PR-AUC Tracking"]
        M4 & M5 --> M6["Dashboard & Metrics Report<br>(HTML & JSON)"]
    end

    subgraph Orchestration & Retraining ["pipelines/"]
        M6 -->|Drift Alert Triggered| R1["Airflow Retraining DAG<br><i>pipelines/retraining_dag.py</i>"]
        R1 --> R2["Temporal Data Split<br>(No Future Leakage)"]
        R2 --> R3["Train Challenger Model<br>(LightGBM)"]
        R3 --> R4{"Champion-Challenger Gate<br>ΔPR-AUC ≥ 0.005 & Latency < 10ms"}
        R4 -->|Passed| R5["Atomic Model Promotion & Backup<br><i>models/payguard-lightgbm.joblib</i>"]
        R4 -->|Failed| R6["Reject Challenger & Retain Incumbent<br>(Prevent Regression)"]
    end
```

---

## 3. Drift Detection Methodology

### 3.1 Population Stability Index (PSI)
Used to measure shifts in population distributions over time:
$$\text{PSI} = \sum_{i=1}^{k} \left( P_i - Q_i \right) \times \ln\left(\frac{P_i}{Q_i}\right)$$
- $\text{PSI} < 0.10$: **Stable** — No action needed.
- $0.10 \le \text{PSI} < 0.25$: **Moderate Drift** — Warning alert; increase monitoring frequency.
- $\text{PSI} \ge 0.25$: **Significant Drift** — Critical alert; triggers automated retraining pipeline.

### 3.2 Kolmogorov-Smirnov Test (KS-Test)
Two-sample KS-test evaluated on continuous numerical variables (`TransactionAmt`, `card1`, `dist1`, etc.):
- Rejection of null hypothesis ($p < 0.05$) combined with PSI indicates statistically confirmed distributional shift.

### 3.3 Chi-Square Goodness-of-Fit Test
Evaluated on categorical features (`ProductCD`, `card4`, `card6`):
- Flags significant frequency reallocations or surges in new category values.

### 3.4 Missing Value Surge Detection
Surges in missing value percentages ($> 15\%$ increase from reference) flag upstream pipeline degradations or feature store failures.

---

## 4. Retraining & Champion-Challenger Gate

The retraining pipeline (`pipelines/retrain.py`) strictly enforces MLOps production best practices:

1. **Temporal Split (Zero Leakage):** Oldest $(1 - \text{holdout})$ fraction used for training, newest $\text{holdout}$ fraction reserved for evaluation.
2. **Preprocessing Consistency:** Leverages `PayGuardPreprocessor` to guarantee categorical code alignment and unknown category missing-value handling.
3. **Champion-Challenger Gating Criteria:**
   - **Performance Criteria:** Challenger must beat Champion PR-AUC by at least $\Delta \ge 0.005$ (or restore performance if champion degraded below $0.50$).
   - **Latency SLA Criteria:** 99th percentile inference latency across validation set must be $< 10\text{ ms}$.
4. **Atomic Promotion & Backup:**
   - Existing model is automatically copied to `models/backups/payguard-lightgbm_<timestamp>.joblib`.
   - Challenger model package is saved atomically to `models/payguard-lightgbm.joblib`.
   - Comprehensive audit manifest saved to `reports/retraining/retraining_manifest_<timestamp>.json`.

---

## 5. File Structure of Deliverables

```
configs/
├── monitoring.json                  # Monitoring windows, drift thresholds, and feature targets
└── retraining.json                  # Retraining hyperparameters, gating criteria, and backup paths

src/monitoring/
├── __init__.py                      # Package exports
├── metrics.py                       # Core mathematical implementations (PSI, KS, Chi2, PR-AUC, Precision@k)
├── drift_detector.py                # DataDriftDetector, PredictionDriftDetector, PerformanceDriftDetector
├── evidently_runner.py              # Evidently AI wrapper + native standalone HTML dashboard generator
└── service.py                       # Streaming buffer manager & unified monitoring coordinator

pipelines/
├── __init__.py                      # Package exports
├── retrain.py                       # Standalone & CLI-runnable champion-challenger retraining pipeline
└── retraining_dag.py                # Apache Airflow DAG definition (AWS MWAA & Airflow 2.x compatible)

tests/
├── test_monitoring.py               # Drift detectors, metrics and report export
└── test_retraining.py               # Gating, regression prevention and DAG structure

demo_monitoring_retraining.py        # Runnable end-to-end demonstration script
```

---

## 6. How to Run & Verify

### 1. Run Automated Unit & Integration Tests
```bash
python -m pytest tests/test_monitoring.py tests/test_retraining.py -v
```

### 2. Run the full test suite
```bash
python -m pytest tests -q
```

### 3. Run Live End-to-End Demo
Simulate production feature drift, alert storms, HTML dashboard generation, and champion-challenger promotion:
```bash
python demo_monitoring_retraining.py
```

### 4. Retrain on the real dataset
Replaces `models/payguard-lightgbm.joblib` (after a backup) only if the challenger passes the gate:
```bash
python -m pipelines.retrain
```

### 5. Inspect Generated Artifacts
- Interactive HTML Dashboard: `reports/monitoring/monitoring_dashboard.html`
- JSON Monitoring Report: `reports/monitoring/latest_monitoring_report.json`
- Retraining Audit Manifest: `reports/retraining/retraining_manifest_<timestamp>.json`
