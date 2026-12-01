"""Train and validate baseline models (Mean, Median, Random Forest, Multi-output MLP, X-only IDS).

Run via:
    uv run python -m src.training.train_baselines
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

from src.data.dataset import create_train_val_loaders
from src.data.preprocessing import TabularPreprocessor
from src.evaluation.metrics import evaluate_reconstruction
from src.models.baselines import (
    MeanMedianBaseline,
    MultiOutputMLPBaseline,
    RandomForestBaseline,
)
from src.utils.config import load_all_configs, resolve_path
from src.utils.logger import get_logger
from src.utils.seed import get_device, set_seed

logger = get_logger(__name__)


def evaluate_x_only_ids(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_estimators: int = 100,
    max_depth: int = 20,
    seed: int = 42,
) -> dict[str, float]:
    """Train and evaluate the X-only downstream intrusion detection classifier."""
    t0 = time.perf_counter()
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(x_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = clf.predict(x_test)
    y_prob = clf.predict_proba(x_test)[:, 1]
    inf_time = time.perf_counter() - t1

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "training_time": train_time,
        "inference_time": inf_time,
    }


def run_baselines() -> dict[str, Any]:
    """Train and evaluate all Phase 3 baselines on the preprocessed NSL-KDD99 split."""
    cfgs = load_all_configs()
    data_cfg = cfgs["data"]
    train_cfg = cfgs["training"]
    models_cfg = cfgs["models"]

    profile_name = train_cfg["active_profile"]
    profile = train_cfg["profiles"][profile_name]
    seed = train_cfg["general"]["seed"]
    set_seed(seed)
    device = get_device(train_cfg["general"]["device"])

    processed_dir = resolve_path(data_cfg["outputs"]["processed_dir"])
    train_dir = resolve_path(data_cfg["outputs"]["train_dir"])
    test_dir = resolve_path(data_cfg["outputs"]["test_dir"])
    ckpt_root = resolve_path(train_cfg["general"]["checkpoints_dir"])
    exp_dir = resolve_path(train_cfg["general"]["experiments_dir"]) / "results"
    exp_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = TabularPreprocessor.load(resolve_path(data_cfg["outputs"]["preprocessor_path"]))
    x_train = np.load(processed_dir / "X_train.npy")
    w_train = np.load(processed_dir / "W_train.npy")
    x_test = np.load(processed_dir / "X_test.npy")
    w_test_df = pd.read_csv(test_dir / "W_test.csv")

    meta_train = pd.read_csv(train_dir / "metadata_train.csv")
    meta_test = pd.read_csv(test_dir / "metadata_test.csv")

    train_loader, val_loader, _, _ = create_train_val_loaders(
        x_train=x_train,
        w_train=w_train,
        validation_split=data_cfg["preprocessing"]["validation_split"],
        batch_size=profile["batch_size"],
        seed=seed,
        num_workers=train_cfg["general"]["num_workers"],
        pin_memory=False,
    )

    baseline_results: dict[str, Any] = {}

    # 1. Mean & Median Imputation Baselines
    for strat in ("mean", "median"):
        name = f"baseline_{strat}"
        model = MeanMedianBaseline(preprocessor.w_num_dim, preprocessor.w_bin_dim, strategy=strat)
        model.train(train_loader)
        t0 = time.perf_counter()
        w_gen = model.generate(x_test)
        inf_time = time.perf_counter() - t0
        model.save(ckpt_root / name)

        w_pred_df = preprocessor.inverse_transform_W(w_gen, threshold_binary=True)
        w_prob_df = preprocessor.inverse_transform_W(w_gen, threshold_binary=False)
        metrics = evaluate_reconstruction(
            w_test_df, w_pred_df, w_prob_df, preprocessor.w_numerical, preprocessor.w_binary
        )
        metrics["overall"]["training_time"] = model.training_time
        metrics["overall"]["inference_time"] = inf_time
        baseline_results[name] = metrics["overall"]
        logger.info("%s -> RMSE=%.4f, MAE=%.4f, R2=%.4f, BinF1=%.4f", name, metrics["overall"]["rmse"], metrics["overall"]["mae"], metrics["overall"]["r2"], metrics["overall"]["binary_f1"])

    # 2. Random Forest Baseline
    rf_cfg = models_cfg["models"]["baselines"]["random_forest"]
    rf_model = RandomForestBaseline(
        w_num_dim=preprocessor.w_num_dim,
        w_bin_dim=preprocessor.w_bin_dim,
        n_estimators=rf_cfg["n_estimators"],
        max_depth=rf_cfg["max_depth"],
        n_jobs=rf_cfg["n_jobs"],
        seed=seed,
    )
    rf_model.train((x_train, w_train))
    t0 = time.perf_counter()
    w_gen_rf = rf_model.generate(x_test)
    inf_time_rf = time.perf_counter() - t0
    rf_model.save(ckpt_root / "baseline_random_forest")

    w_pred_rf = preprocessor.inverse_transform_W(w_gen_rf, threshold_binary=True)
    w_prob_rf = preprocessor.inverse_transform_W(w_gen_rf, threshold_binary=False)
    rf_metrics = evaluate_reconstruction(
        w_test_df, w_pred_rf, w_prob_rf, preprocessor.w_numerical, preprocessor.w_binary
    )
    rf_metrics["overall"]["training_time"] = rf_model.training_time
    rf_metrics["overall"]["inference_time"] = inf_time_rf
    baseline_results["baseline_random_forest"] = rf_metrics["overall"]
    logger.info("baseline_random_forest -> RMSE=%.4f, MAE=%.4f, R2=%.4f, BinF1=%.4f", rf_metrics["overall"]["rmse"], rf_metrics["overall"]["mae"], rf_metrics["overall"]["r2"], rf_metrics["overall"]["binary_f1"])

    # 3. Multi-output MLP Baseline
    mlp_cfg = models_cfg["models"]["baselines"]["mlp"]
    mlp_opt = train_cfg["optimizers"]["mlp_baseline"]
    mlp_model = MultiOutputMLPBaseline(
        x_dim=preprocessor.x_dim,
        w_num_dim=preprocessor.w_num_dim,
        w_bin_dim=preprocessor.w_bin_dim,
        hidden_dims=mlp_cfg["hidden_dims"],
        dropout=mlp_cfg["dropout"],
        lr=mlp_opt["lr"],
        weight_decay=mlp_opt["weight_decay"],
        epochs=profile["epochs"],
        patience=profile["early_stopping_patience"],
        device=device,
    )
    mlp_model.train(train_loader, val_loader)
    t0 = time.perf_counter()
    w_gen_mlp = mlp_model.generate(x_test)
    inf_time_mlp = time.perf_counter() - t0
    mlp_model.save(ckpt_root / "baseline_mlp")

    w_pred_mlp = preprocessor.inverse_transform_W(w_gen_mlp, threshold_binary=True)
    w_prob_mlp = preprocessor.inverse_transform_W(w_gen_mlp, threshold_binary=False)
    mlp_metrics = evaluate_reconstruction(
        w_test_df, w_pred_mlp, w_prob_mlp, preprocessor.w_numerical, preprocessor.w_binary
    )
    mlp_metrics["overall"]["training_time"] = mlp_model.training_time
    mlp_metrics["overall"]["inference_time"] = inf_time_mlp
    baseline_results["baseline_mlp"] = mlp_metrics["overall"]
    logger.info("baseline_mlp -> RMSE=%.4f, MAE=%.4f, R2=%.4f, BinF1=%.4f", mlp_metrics["overall"]["rmse"], mlp_metrics["overall"]["mae"], mlp_metrics["overall"]["r2"], mlp_metrics["overall"]["binary_f1"])

    # 4. X-only Intrusion Detection Classifier
    ds_cfg = models_cfg["models"]["baselines"]["downstream_classifier"]
    x_only_ids = evaluate_x_only_ids(
        x_train=x_train,
        y_train=meta_train["attack_binary"].to_numpy(),
        x_test=x_test,
        y_test=meta_test["attack_binary"].to_numpy(),
        n_estimators=ds_cfg["n_estimators"],
        max_depth=ds_cfg["max_depth"],
        seed=seed,
    )
    logger.info("X-only IDS -> Acc=%.4f, F1=%.4f, AUC=%.4f", x_only_ids["accuracy"], x_only_ids["f1"], x_only_ids["roc_auc"])

    summary = {"reconstruction_baselines": baseline_results, "x_only_ids": x_only_ids}
    with (exp_dir / "baseline_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    run_baselines()
