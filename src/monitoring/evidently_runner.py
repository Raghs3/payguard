"""Evidently integration and rich interactive HTML drift dashboard generation."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("payguard.monitoring")


def generate_html_report(
    data_drift_report: dict[str, Any] | None,
    pred_drift_report: dict[str, Any] | None,
    perf_drift_report: dict[str, Any] | None,
    output_path: str | Path,
) -> Path:
    """Generate a responsive, standalone HTML monitoring dashboard."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Status pills
    data_status = "DRIFT DETECTED" if (data_drift_report and data_drift_report.get("is_drifted")) else "STABLE"
    data_badge_color = "#e53e3e" if data_status == "DRIFT DETECTED" else "#38a169"

    pred_status = "DRIFT DETECTED" if (pred_drift_report and pred_drift_report.get("is_drifted")) else "STABLE"
    pred_badge_color = "#e53e3e" if pred_status == "DRIFT DETECTED" else "#38a169"

    perf_status = "DEGRADED" if (perf_drift_report and perf_drift_report.get("is_degraded")) else "OPTIMAL"
    perf_badge_color = "#e53e3e" if perf_status == "DEGRADED" else "#38a169"

    # Feature rows
    feature_rows = ""
    if data_drift_report and "features" in data_drift_report:
        for feat, info in data_drift_report["features"].items():
            drifted = info.get("is_drifted", False)
            badge = "<span class='badge badge-red'>DRIFT</span>" if drifted else "<span class='badge badge-green'>PASS</span>"
            psi_val = f"{info.get('psi', 0.0):.4f}"
            p_val = f"{info.get('p_value'):.4f}" if info.get("p_value") is not None else "N/A"
            feat_type = info.get("feature_type", "unknown")
            ref_miss = f"{info.get('ref_missing_pct', 0.0):.1%}"
            cur_miss = f"{info.get('cur_missing_pct', 0.0):.1%}"

            feature_rows += f"""
            <tr>
              <td><strong>{feat}</strong></td>
              <td><span class='type-tag'>{feat_type}</span></td>
              <td>{badge}</td>
              <td><code>{psi_val}</code></td>
              <td><code>{p_val}</code></td>
              <td>{ref_miss} &rarr; {cur_miss}</td>
            </tr>
            """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>PayGuard | Real-Time Monitoring & Drift Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: #0f172a;
      color: #f8fafc;
      margin: 0;
      padding: 24px;
    }}
    .container {{
      max-width: 1200px;
      margin: 0 auto;
    }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid #334155;
      padding-bottom: 16px;
      margin-bottom: 24px;
    }}
    .title {{
      font-size: 24px;
      font-weight: 700;
      color: #38bdf8;
    }}
    .timestamp {{
      color: #94a3b8;
      font-size: 14px;
    }}
    .cards-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    .card {{
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 20px;
    }}
    .card-title {{
      font-size: 14px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #94a3b8;
      margin-bottom: 8px;
    }}
    .metric-value {{
      font-size: 32px;
      font-weight: 700;
      margin-bottom: 8px;
    }}
    .badge {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 9999px;
      font-size: 12px;
      font-weight: 600;
    }}
    .badge-green {{ background: rgba(56, 161, 105, 0.2); color: #4ade80; border: 1px solid #22c55e; }}
    .badge-red {{ background: rgba(229, 62, 62, 0.2); color: #f87171; border: 1px solid #ef4444; }}
    .badge-blue {{ background: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid #0284c7; }}
    .type-tag {{ font-size: 11px; background: #334155; padding: 2px 6px; border-radius: 4px; color: #cbd5e1; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 16px;
      background: #1e293b;
      border-radius: 8px;
      overflow: hidden;
      border: 1px solid #334155;
    }}
    th, td {{
      padding: 12px 16px;
      text-align: left;
      border-bottom: 1px solid #334155;
    }}
    th {{
      background: #0f172a;
      font-size: 13px;
      text-transform: uppercase;
      color: #94a3b8;
      letter-spacing: 0.05em;
    }}
    tr:hover {{
      background: #273549;
    }}
    .recommendation-box {{
      background: #1e293b;
      border-left: 4px solid #38bdf8;
      padding: 16px 20px;
      border-radius: 4px;
      margin-bottom: 24px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <div class="title">PayGuard Monitoring Dashboard</div>
        <div class="timestamp">Evaluation Timestamp: {data_drift_report.get('timestamp') if data_drift_report else 'Live Run'}</div>
      </div>
      <div>
        <span class="badge badge-blue">Real-Time MLOps Stream</span>
      </div>
    </div>

    <div class="cards-grid">
      <!-- Data Drift Card -->
      <div class="card">
        <div class="card-title">Feature Data Drift</div>
        <div class="metric-value">
          <span style="color: {data_badge_color};">{data_status}</span>
        </div>
        <div>
          Share Drifted: <strong>{data_drift_report.get('drifted_features_share', 0.0):.1%}</strong>
          ({data_drift_report.get('drifted_features_count', 0)}/{data_drift_report.get('total_features_count', 0)} features)
        </div>
      </div>

      <!-- Prediction Drift Card -->
      <div class="card">
        <div class="card-title">Prediction Distribution</div>
        <div class="metric-value">
          <span style="color: {pred_badge_color};">{pred_status}</span>
        </div>
        <div>
          Alert Rate: <strong>{pred_drift_report.get('cur_alert_rate', 0.0):.2%}</strong>
          (Baseline: {pred_drift_report.get('ref_alert_rate', 0.0):.2%}, PSI: {pred_drift_report.get('score_psi', 0.0):.3f})
        </div>
      </div>

      <!-- Performance Card -->
      <div class="card">
        <div class="card-title">Model Efficacy (PR-AUC)</div>
        <div class="metric-value">
          <span style="color: {perf_badge_color};">{perf_status}</span>
        </div>
        <div>
          Current PR-AUC: <strong>{perf_drift_report.get('cur_pr_auc', 0.0):.3f}</strong>
          (Baseline: {perf_drift_report.get('ref_pr_auc', 0.0):.3f}, Samples: {perf_drift_report.get('sample_size', 0):,})
        </div>
      </div>
    </div>

    <div class="recommendation-box">
      <strong>Action Recommended:</strong> {data_drift_report.get('recommendation', 'Continue standard operations.') if data_drift_report else 'No alerts active.'}
    </div>

    <h2>Feature Drift Breakdown</h2>
    <table>
      <thead>
        <tr>
          <th>Feature Name</th>
          <th>Type</th>
          <th>Status</th>
          <th>PSI Score</th>
          <th>p-value</th>
          <th>Missingness (Ref &rarr; Cur)</th>
        </tr>
      </thead>
      <tbody>
        {feature_rows}
      </tbody>
    </table>
  </div>
</body>
</html>
"""
    output_path.write_text(html_content, encoding="utf-8")
    return output_path


def run_evidently_report_if_available(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    output_html_path: str | Path,
) -> bool:
    """Run Evidently Report if installed in the environment."""
    try:
        from evidently.report import Report  # type: ignore
        from evidently.metric_preset import DataDriftPreset, TargetDriftPreset  # type: ignore

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_data, current_data=current_data)
        output_path = Path(output_html_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(output_path))
        logger.info("Evidently HTML report generated successfully at %s", output_path)
        return True
    except (ImportError, Exception) as exc:
        logger.debug("Evidently not available or failed (%s); using native PayGuard HTML reporter", exc)
        return False
