"""Automated tests for evaluation metrics and statistical tests."""

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_reconstruction
from src.evaluation.statistical_tests import paired_mae_comparison


def test_evaluate_reconstruction_metrics() -> None:
    rng = np.random.default_rng(123)
    w_true = pd.DataFrame(
        {
            "num1": rng.normal(10.0, 2.0, size=100),
            "num2": rng.uniform(0.0, 1.0, size=100),
            "bin1": rng.integers(0, 2, size=100),
        }
    )
    w_pred = w_true.copy()
    w_pred["num1"] = w_true["num1"] + rng.normal(0.0, 0.5, size=100)

    res = evaluate_reconstruction(w_true, w_pred, w_pred, ["num1", "num2"], ["bin1"])
    overall = res["overall"]
    assert overall["mse"] > 0.0
    assert overall["r2"] > 0.5
    assert overall["binary_f1"] == 1.0
    assert np.isfinite(overall["wasserstein_distance"])
    assert np.isfinite(overall["ks_statistic"])


def test_paired_mae_comparison() -> None:
    rng = np.random.default_rng(123)
    w_true = rng.normal(size=(50, 4))
    pred_a = w_true + rng.normal(0.0, 0.1, size=(50, 4))
    pred_b = w_true + rng.normal(0.0, 1.0, size=(50, 4))

    stats = paired_mae_comparison(w_true, pred_a, pred_b, n_bootstrap=100)
    assert stats["mean_diff_a_minus_b"] < 0.0
    assert stats["wilcoxon_p_value"] < 0.01
