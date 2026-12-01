"""Full evaluation pipeline for all generative models and baselines.

Run via:
    uv run python -m src.evaluation.evaluate
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.data.preprocessing import TabularPreprocessor
from src.evaluation.metrics import evaluate_reconstruction
from src.evaluation.statistical_tests import paired_mae_comparison
from src.evaluation.visualization import (
    plot_correlation_heatmaps,
    plot_distribution_and_scatter,
    plot_downstream_ids,
    plot_model_comparison,
)
from src.inference.predict import (
    AVAILABLE_MODEL_NAMES,
    MODEL_DISPLAY_NAMES,
    is_model_available,
    load_trained_model,
)
from src.utils.config import load_all_configs, resolve_path
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)

STOCHASTIC_MODELS = {"vae", "gan", "wgan", "unet_diffusion", "stable_diffusion"}


def _evaluate_downstream_classifier(
    x_train_feat: np.ndarray,
    y_train: np.ndarray,
    x_test_feat: np.ndarray,
    y_test: np.ndarray,
    n_estimators: int,
    max_depth: int,
    seed: int,
) -> dict[str, float]:
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(x_train_feat, y_train)
    y_pred = clf.predict(x_test_feat)
    y_prob = clf.predict_proba(x_test_feat)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }


def evaluate_all() -> dict[str, Any]:
    """Run reconstruction, distributional, sampling, and downstream IDS evaluation."""
    cfgs = load_all_configs()
    data_cfg = cfgs["data"]
    train_cfg = cfgs["training"]
    models_cfg = cfgs["models"]

    profile_name = train_cfg["active_profile"]
    profile = train_cfg["profiles"][profile_name]
    seed = train_cfg["general"]["seed"]
    set_seed(seed)

    processed_dir = resolve_path(data_cfg["outputs"]["processed_dir"])
    train_dir = resolve_path(data_cfg["outputs"]["train_dir"])
    test_dir = resolve_path(data_cfg["outputs"]["test_dir"])
    ckpt_dir = resolve_path(train_cfg["general"]["checkpoints_dir"])
    exp_dir = resolve_path(train_cfg["general"]["experiments_dir"])
    results_dir = exp_dir / "results"
    metrics_dir = exp_dir / "metrics"
    plots_dir = exp_dir / "plots"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = TabularPreprocessor.load(resolve_path(data_cfg["outputs"]["preprocessor_path"]))
    x_train = np.load(processed_dir / "X_train.npy")
    w_train = np.load(processed_dir / "W_train.npy")
    x_test = np.load(processed_dir / "X_test.npy")
    w_test_df = pd.read_csv(test_dir / "W_test.csv")

    meta_train = pd.read_csv(train_dir / "metadata_train.csv")
    meta_test = pd.read_csv(test_dir / "metadata_test.csv")
    y_train = meta_train["attack_binary"].to_numpy()
    y_test = meta_test["attack_binary"].to_numpy()

    ds_cfg = models_cfg["models"]["baselines"]["downstream_classifier"]
    n_samples = profile["diffusion_eval_samples"]

    comparison_rows: list[dict[str, Any]] = []
    per_feature_all: dict[str, Any] = {}
    w_gen_for_plots: dict[str, pd.DataFrame] = {}
    generated_test_arrays: dict[str, np.ndarray] = {}
    downstream_rows: list[dict[str, Any]] = []

    # Downstream: X only and X + actual W
    logger.info("Evaluating downstream IDS: X only...")
    ds_x_only = _evaluate_downstream_classifier(
        x_train, y_train, x_test, y_test, ds_cfg["n_estimators"], ds_cfg["max_depth"], seed
    )
    downstream_rows.append({"feature_set": "X only", **ds_x_only})

    logger.info("Evaluating downstream IDS: X + actual W...")
    ds_x_actual_w = _evaluate_downstream_classifier(
        np.hstack([x_train, w_train]),
        y_train,
        np.hstack([x_test, preprocessor.transform_W(w_test_df)]),
        y_test,
        ds_cfg["n_estimators"],
        ds_cfg["max_depth"],
        seed,
    )
    downstream_rows.append({"feature_set": "X + actual W", **ds_x_actual_w})

    # Evaluate every available model
    for model_name in AVAILABLE_MODEL_NAMES:
        if not is_model_available(model_name, ckpt_dir):
            logger.warning("Skipping %s (checkpoint not found).", model_name)
            continue

        logger.info("Evaluating model: %s", model_name)
        model = load_trained_model(model_name, ckpt_dir, device_pref=train_cfg["general"]["device"])

        # Training time from metadata if available
        train_time = float("nan")
        meta_path = ckpt_dir / model_name / "training_metadata.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                train_time = float(json.load(f).get("training_time", float("nan")))
        elif hasattr(model, "training_time"):
            train_time = float(getattr(model, "training_time", float("nan")))

        # Single-draw generation for distributional fidelity & inference timing
        t0 = time.perf_counter()
        w_gen_single = model.generate(x_test, num_samples=1)
        inf_time = time.perf_counter() - t0

        # Multi-sample conditional evaluation for stochastic models
        sampling_std = 0.0
        coverage_90 = float("nan")
        if model_name in STOCHASTIC_MODELS and n_samples > 1:
            w_samples = model.generate(x_test, num_samples=n_samples)
            # Compute sampling std and 90% interval coverage in original scale
            sample_dfs = [preprocessor.inverse_transform_W(w_samples[s], threshold_binary=False) for s in range(n_samples)]
            stacked = np.stack([df.to_numpy() for df in sample_dfs], axis=0)
            sampling_std = float(np.mean(np.std(stacked, axis=0)))
            lo = np.percentile(stacked, 5, axis=0)
            hi = np.percentile(stacked, 95, axis=0)
            w_true_np = w_test_df.to_numpy()
            coverage_90 = float(np.mean((w_true_np >= lo) & (w_true_np <= hi)))
            w_gen_agg = np.mean(w_samples, axis=0)
        else:
            w_gen_agg = w_gen_single

        w_pred_df = preprocessor.inverse_transform_W(w_gen_agg, threshold_binary=True)
        w_prob_df = preprocessor.inverse_transform_W(w_gen_agg, threshold_binary=False)
        w_dist_df = preprocessor.inverse_transform_W(w_gen_single, threshold_binary=True)

        metrics = evaluate_reconstruction(
            w_true_df=w_test_df,
            w_pred_df=w_pred_df,
            w_pred_probs_df=w_prob_df,
            w_numerical=preprocessor.w_numerical,
            w_binary=preprocessor.w_binary,
        )
        # Use single-draw for distributional metrics if stochastic (avoids mean-collapse bias)
        if model_name in STOCHASTIC_MODELS:
            dist_metrics = evaluate_reconstruction(
                w_true_df=w_test_df,
                w_pred_df=w_dist_df,
                w_pred_probs_df=None,
                w_numerical=preprocessor.w_numerical,
                w_binary=preprocessor.w_binary,
            )
            for k in (
                "wasserstein_distance",
                "ks_statistic",
                "js_divergence",
                "mean_diff",
                "var_diff",
                "corr_matrix_frobenius_diff",
            ):
                metrics["overall"][k] = dist_metrics["overall"][k]

        row = {
            "model": model_name,
            "display_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
            **metrics["overall"],
            "sampling_std": sampling_std,
            "interval_coverage_90": coverage_90,
            "training_time": train_time,
            "inference_time": inf_time,
        }
        comparison_rows.append(row)
        per_feature_all[model_name] = {
            "numerical": metrics["per_feature_numerical"],
            "binary": metrics["per_feature_binary"],
            "distributional": metrics["per_feature_distributional"],
        }
        w_gen_for_plots[model_name] = w_dist_df
        generated_test_arrays[model_name] = w_pred_df.to_numpy()

        # Downstream IDS: train on (X_train + generated W_train), test on (X_test + generated W_test)
        if model_name not in ("baseline_mean", "baseline_median"):
            logger.info("Evaluating downstream IDS for %s...", model_name)
            w_gen_train = model.generate(x_train, num_samples=1)
            ds_res = _evaluate_downstream_classifier(
                np.hstack([x_train, w_gen_train]),
                y_train,
                np.hstack([x_test, w_gen_agg]),
                y_test,
                ds_cfg["n_estimators"],
                ds_cfg["max_depth"],
                seed,
            )
            downstream_rows.append({"feature_set": f"X + {MODEL_DISPLAY_NAMES.get(model_name, model_name)}", **ds_res})

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(results_dir / "model_comparison.csv", index=False)

    downstream_df = pd.DataFrame(downstream_rows)
    downstream_df.to_csv(results_dir / "downstream_ids_comparison.csv", index=False)

    # Paired statistical tests against Random Forest baseline (if available)
    stat_tests: dict[str, Any] = {}
    if "baseline_random_forest" in generated_test_arrays:
        w_true_np = w_test_df.to_numpy()
        ref = generated_test_arrays["baseline_random_forest"]
        for m_name, pred_arr in generated_test_arrays.items():
            if m_name != "baseline_random_forest":
                stat_tests[f"{m_name}_vs_random_forest"] = paired_mae_comparison(w_true_np, pred_arr, ref)

    # Save JSON summaries for UI
    summary_payload = {
        "model_comparison": comparison_rows,
        "downstream_ids": downstream_rows,
        "statistical_tests": stat_tests,
    }
    with (results_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    with (metrics_dir / "per_feature_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(per_feature_all, f, indent=2)

    # Generate plots
    plot_model_comparison(comparison_df, plots_dir)
    plot_downstream_ids(downstream_df, plots_dir)
    gen_subset = {k: v for k, v in w_gen_for_plots.items() if k in STOCHASTIC_MODELS}
    if gen_subset:
        plot_correlation_heatmaps(w_test_df, gen_subset, plots_dir)
        plot_distribution_and_scatter(
            w_test_df,
            gen_subset,
            ["count", "srv_count", "serror_rate", "same_srv_rate", "dst_host_srv_count"],
            plots_dir,
        )

    logger.info("Evaluation pipeline complete. Results saved to %s", results_dir)
    return summary_payload


if __name__ == "__main__":
    evaluate_all()
