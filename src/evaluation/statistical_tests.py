"""Paired statistical tests and bootstrap confidence intervals for model comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import wilcoxon


def paired_mae_comparison(
    w_true: np.ndarray,
    w_pred_a: np.ndarray,
    w_pred_b: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare per-observation MAE of Model A vs Model B on identical test rows.

    Returns:
        Dictionary with mean MAE difference (A - B), 95% bootstrap CI,
        and Wilcoxon signed-rank p-value.
    """
    err_a = np.mean(np.abs(w_true - w_pred_a), axis=1)
    err_b = np.mean(np.abs(w_true - w_pred_b), axis=1)
    diff = err_a - err_b

    rng = np.random.default_rng(seed)
    n = len(diff)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = float(np.mean(diff[idx]))

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    if np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        _, p_val = wilcoxon(err_a, err_b)

    return {
        "mean_mae_a": float(np.mean(err_a)),
        "mean_mae_b": float(np.mean(err_b)),
        "mean_diff_a_minus_b": float(np.mean(diff)),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "wilcoxon_p_value": float(p_val),
    }
