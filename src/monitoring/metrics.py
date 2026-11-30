"""Statistical metrics and calculations for drift and model performance monitoring."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def calculate_psi(
    reference: Sequence[Any] | np.ndarray | pd.Series,
    current: Sequence[Any] | np.ndarray | pd.Series,
    num_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Calculate the Population Stability Index (PSI) between reference and current distributions.

    Rules of thumb:
      PSI < 0.10: No significant shift (stable).
      0.10 <= PSI < 0.25: Moderate shift (warning).
      PSI >= 0.25: Significant shift (drift / action required).
    """
    ref = pd.Series(reference).dropna()
    cur = pd.Series(current).dropna()

    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    # Continuous numerical values
    if pd.api.types.is_numeric_dtype(ref) and pd.api.types.is_numeric_dtype(cur):
        # Determine quantile bins based on reference data
        quantiles = np.linspace(0, 1, num_bins + 1)
        try:
            bins = np.percentile(ref, quantiles * 100)
            bins = np.unique(bins)
            if len(bins) < 2:
                # Constant or near-constant series
                return 0.0
            bins[0] = -np.inf
            bins[-1] = np.inf
        except Exception:
            return 0.0

        ref_counts = pd.cut(ref, bins=bins).value_counts().sort_index().values
        cur_counts = pd.cut(cur, bins=bins).value_counts().sort_index().values

        ref_pct = np.maximum(ref_counts / len(ref), eps)
        cur_pct = np.maximum(cur_counts / len(cur), eps)

        psi_val = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
        return float(max(0.0, psi_val))

    # Categorical values
    ref_cats = ref.value_counts(normalize=True)
    cur_cats = cur.value_counts(normalize=True)
    all_cats = set(ref_cats.index).union(set(cur_cats.index))

    psi_val = 0.0
    for cat in all_cats:
        r_pct = max(ref_cats.get(cat, 0.0), eps)
        c_pct = max(cur_cats.get(cat, 0.0), eps)
        psi_val += (c_pct - r_pct) * math.log(c_pct / r_pct)

    return float(max(0.0, psi_val))


def calculate_ks_test(
    reference: Sequence[float] | np.ndarray | pd.Series,
    current: Sequence[float] | np.ndarray | pd.Series,
) -> tuple[float, float]:
    """Perform two-sample Kolmogorov-Smirnov test on numerical features.

    Returns (ks_statistic, p_value).
    A small p-value (e.g., < 0.05) indicates that the two samples come from different distributions.
    """
    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    cur = pd.Series(current).dropna().to_numpy(dtype=float)
    if len(ref) < 2 or len(cur) < 2:
        return 0.0, 1.0

    res = stats.ks_2samp(ref, cur)
    return float(res.statistic), float(res.pvalue)


def calculate_wasserstein_distance(
    reference: Sequence[float] | np.ndarray | pd.Series,
    current: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """Compute Earth Mover's Distance (Wasserstein distance) between two 1D distributions."""
    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    cur = pd.Series(current).dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    return float(stats.wasserstein_distance(ref, cur))


def calculate_categorical_chi2(
    reference: Sequence[Any] | pd.Series,
    current: Sequence[Any] | pd.Series,
) -> tuple[float, float]:
    """Compute Chi-square goodness-of-fit test comparing current category frequencies to reference probabilities.

    Returns (chi2_statistic, p_value).
    """
    ref = pd.Series(reference).dropna()
    cur = pd.Series(current).dropna()
    if len(ref) == 0 or len(cur) == 0:
        return 0.0, 1.0

    ref_counts = ref.value_counts()
    cur_counts = cur.value_counts()
    categories = sorted(set(ref_counts.index).union(set(cur_counts.index)))

    if len(categories) < 2:
        return 0.0, 1.0

    ref_probs = np.array([ref_counts.get(c, 1e-4) for c in categories], dtype=float)
    ref_probs /= ref_probs.sum()

    cur_observed = np.array([cur_counts.get(c, 0.0) for c in categories], dtype=float)
    expected = ref_probs * len(cur)

    # Avoid zero expected
    expected = np.maximum(expected, 1e-4)

    chi2, p_val = stats.chisquare(f_obs=cur_observed, f_exp=expected)
    return float(chi2), float(p_val)


def calculate_precision_at_k(y_true: Sequence[int], scores: Sequence[float], k_fraction: float = 0.01) -> float:
    """Of the top k% highest-scored transactions, calculate the share that are real fraud."""
    scores_arr = np.asarray(scores)
    y_true_arr = np.asarray(y_true)
    if len(scores_arr) == 0 or len(y_true_arr) == 0:
        return 0.0
    k = max(1, int(len(scores_arr) * k_fraction))
    top_indices = np.argsort(scores_arr)[::-1][:k]
    return float(y_true_arr[top_indices].mean())


def evaluate_classification_performance(
    y_true: Sequence[int],
    scores: Sequence[float],
    threshold: float = 0.5,
    k_fraction: float = 0.01,
) -> dict[str, float]:
    """Calculate key fraud classification metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    scores_arr = np.asarray(scores, dtype=float)

    if len(y_true_arr) == 0 or len(scores_arr) == 0:
        return {
            "pr_auc": 0.0,
            "roc_auc": 0.0,
            "precision_at_k": 0.0,
            "fraud_rate": 0.0,
            "detection_rate": 0.0,
            "false_positive_rate": 0.0,
        }

    unique_classes = np.unique(y_true_arr)
    has_both_classes = len(unique_classes) > 1

    pr_auc = float(average_precision_score(y_true_arr, scores_arr)) if has_both_classes else 0.0
    roc_auc = float(roc_auc_score(y_true_arr, scores_arr)) if has_both_classes else 0.5
    prec_at_k = calculate_precision_at_k(y_true_arr, scores_arr, k_fraction)

    preds = (scores_arr >= threshold).astype(int)
    if has_both_classes:
        tn, fp, fn, tp = confusion_matrix(y_true_arr, preds, labels=[0, 1]).ravel()
        detection_rate = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        false_positive_rate = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    else:
        detection_rate = float((preds == 1).mean())
        false_positive_rate = 0.0

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision_at_k": prec_at_k,
        "fraud_rate": float(y_true_arr.mean()),
        "detection_rate": detection_rate,
        "false_positive_rate": false_positive_rate,
    }
