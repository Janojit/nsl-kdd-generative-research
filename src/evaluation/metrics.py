"""Reconstruction and distributional evaluation metrics for generated W features."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def compute_numerical_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_names: list[str],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute MSE, RMSE, MAE, R2, and MAPE (where non-zero) for numerical features."""
    per_feature: dict[str, dict[str, float]] = {}
    mses, rmses, maes, r2s = [], [], [], []

    for idx, name in enumerate(feature_names):
        yt = y_true[:, idx].astype(np.float64)
        yp = y_pred[:, idx].astype(np.float64)
        mse = float(mean_squared_error(yt, yp))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(yt, yp))
        # R2 is undefined if true variance is 0 (e.g., num_outbound_cmds is constant 0 in NSL-KDD)
        r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-12 else float("nan")

        nonzero_mask = np.abs(yt) > 1e-8
        mape = (
            float(np.mean(np.abs((yt[nonzero_mask] - yp[nonzero_mask]) / yt[nonzero_mask])) * 100.0)
            if np.any(nonzero_mask)
            else float("nan")
        )

        per_feature[name] = {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "mape": mape,
        }
        mses.append(mse)
        rmses.append(rmse)
        maes.append(mae)
        if np.isfinite(r2):
            r2s.append(r2)

    overall = {
        "mse": float(np.mean(mses)) if mses else float("nan"),
        "rmse": float(np.mean(rmses)) if rmses else float("nan"),
        "mae": float(np.mean(maes)) if maes else float("nan"),
        "r2": float(np.mean(r2s)) if r2s else float("nan"),
    }
    return overall, per_feature


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred_prob: np.ndarray,
    feature_names: list[str],
    threshold: float = 0.5,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute Accuracy, Precision, Recall, F1, and ROC-AUC for binary features."""
    per_feature: dict[str, dict[str, float]] = {}
    accs, precs, recs, f1s, aucs = [], [], [], [], []

    for idx, name in enumerate(feature_names):
        yt = y_true[:, idx].astype(int)
        yp_prob = np.clip(y_pred_prob[:, idx].astype(np.float64), 0.0, 1.0)
        yp = (yp_prob >= threshold).astype(int)

        acc = float(accuracy_score(yt, yp))
        prec = float(precision_score(yt, yp, zero_division=0))
        rec = float(recall_score(yt, yp, zero_division=0))
        f1 = float(f1_score(yt, yp, zero_division=0))
        auc = float(roc_auc_score(yt, yp_prob)) if len(np.unique(yt)) > 1 else float("nan")

        per_feature[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": auc,
        }
        accs.append(acc)
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        if np.isfinite(auc):
            aucs.append(auc)

    overall = {
        "binary_accuracy": float(np.mean(accs)) if accs else float("nan"),
        "binary_precision": float(np.mean(precs)) if precs else float("nan"),
        "binary_recall": float(np.mean(recs)) if recs else float("nan"),
        "binary_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "binary_roc_auc": float(np.mean(aucs)) if aucs else float("nan"),
    }
    return overall, per_feature


def compute_distributional_metrics(
    w_true_df: pd.DataFrame,
    w_gen_df: pd.DataFrame,
    bins: int = 30,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute Wasserstein distance, KS statistic, JSD, mean/var diffs, and corr similarity."""
    per_feature: dict[str, dict[str, float]] = {}
    w_dists, ks_stats, jsds, mean_diffs, var_diffs = [], [], [], [], []

    for col in w_true_df.columns:
        yt = w_true_df[col].to_numpy(dtype=np.float64)
        yg = w_gen_df[col].to_numpy(dtype=np.float64)

        w_dist = float(wasserstein_distance(yt, yg))
        ks_res = ks_2samp(yt, yg)
        ks_stat = float(ks_res.statistic)

        # Histogram-based Jensen-Shannon divergence
        lo = min(yt.min(), yg.min())
        hi = max(yt.max(), yg.max())
        if hi - lo < 1e-12:
            jsd = 0.0
        else:
            edges = np.linspace(lo, hi, bins + 1)
            p_hist, _ = np.histogram(yt, bins=edges, density=False)
            q_hist, _ = np.histogram(yg, bins=edges, density=False)
            p_prob = (p_hist + 1e-12) / (p_hist.sum() + 1e-12 * bins)
            q_prob = (q_hist + 1e-12) / (q_hist.sum() + 1e-12 * bins)
            jsd = float(jensenshannon(p_prob, q_prob))

        m_diff = float(abs(np.mean(yt) - np.mean(yg)))
        v_diff = float(abs(np.var(yt) - np.var(yg)))

        per_feature[col] = {
            "wasserstein_distance": w_dist,
            "ks_statistic": ks_stat,
            "js_divergence": jsd,
            "mean_diff": m_diff,
            "var_diff": v_diff,
        }
        w_dists.append(w_dist)
        ks_stats.append(ks_stat)
        if np.isfinite(jsd):
            jsds.append(jsd)
        mean_diffs.append(m_diff)
        var_diffs.append(v_diff)

    # Correlation matrix Frobenius similarity (ignoring constant columns)
    corr_true = w_true_df.corr().fillna(0.0).to_numpy()
    corr_gen = w_gen_df.corr().fillna(0.0).to_numpy()
    corr_frob = float(np.linalg.norm(corr_true - corr_gen, ord="fro") / max(corr_true.shape[0], 1))

    overall = {
        "wasserstein_distance": float(np.mean(w_dists)),
        "ks_statistic": float(np.mean(ks_stats)),
        "js_divergence": float(np.mean(jsds)) if jsds else float("nan"),
        "mean_diff": float(np.mean(mean_diffs)),
        "var_diff": float(np.mean(var_diffs)),
        "corr_matrix_frobenius_diff": corr_frob,
    }
    return overall, per_feature


def evaluate_reconstruction(
    w_true_df: pd.DataFrame,
    w_pred_df: pd.DataFrame,
    w_pred_probs_df: pd.DataFrame | None,
    w_numerical: list[str],
    w_binary: list[str],
) -> dict[str, Any]:
    """Compute all reconstruction and distributional metrics on original-scale W DataFrames."""
    num_overall, num_per = compute_numerical_metrics(
        w_true_df[w_numerical].to_numpy(),
        w_pred_df[w_numerical].to_numpy(),
        w_numerical,
    )
    prob_source = w_pred_probs_df if w_pred_probs_df is not None else w_pred_df
    bin_overall, bin_per = compute_binary_metrics(
        w_true_df[w_binary].to_numpy(),
        prob_source[w_binary].to_numpy(),
        w_binary,
    )
    dist_overall, dist_per = compute_distributional_metrics(w_true_df, w_pred_df)

    return {
        "overall": {**num_overall, **bin_overall, **dist_overall},
        "per_feature_numerical": num_per,
        "per_feature_binary": bin_per,
        "per_feature_distributional": dist_per,
    }
