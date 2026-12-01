"""Evaluation visualization utilities saving publication-ready charts to experiments/plots/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_model_comparison(comparison_df: pd.DataFrame, out_dir: str | Path) -> None:
    """Generate bar charts comparing models across RMSE, MAE, Binary F1, and Wasserstein."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("mae", "Mean Absolute Error (Lower is Better)"),
        ("rmse", "Root Mean Squared Error (Lower is Better)"),
        ("binary_f1", "Binary Feature F1-Score (Higher is Better)"),
        ("wasserstein_distance", "Mean Wasserstein Distance (Lower is Better)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (col, title) in zip(axes.flat, metrics):
        if col in comparison_df.columns:
            sub = comparison_df[["model", col]].dropna()
            ax.barh(sub["model"], sub[col], color="steelblue")
            ax.set_title(title)
            ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "model_comparison_metrics.png", dpi=150)
    plt.close(fig)


def plot_downstream_ids(ids_df: pd.DataFrame, out_dir: str | Path) -> None:
    """Generate bar chart comparing downstream intrusion detection performance."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(ids_df))
    w = 0.25
    ax.bar(x - w, ids_df["accuracy"], width=w, label="Accuracy")
    ax.bar(x, ids_df["f1"], width=w, label="F1-Score")
    ax.bar(x + w, ids_df["roc_auc"], width=w, label="ROC-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(ids_df["feature_set"], rotation=25, ha="right")
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Downstream Intrusion Detection Performance (NSL-KDD Test+)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "downstream_ids_comparison.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmaps(
    w_true_df: pd.DataFrame,
    w_gen_dict: dict[str, pd.DataFrame],
    out_dir: str | Path,
) -> None:
    """Save correlation heatmap comparison between actual W and generated W."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Select top 15 features with highest variance in true W for readable heatmaps
    top_cols = w_true_df.var().sort_values(ascending=False).head(15).index.tolist()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(w_true_df[top_cols].corr().fillna(0.0), cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Actual W Correlation Matrix (Top 15 Variance Features)")
    fig.tight_layout()
    fig.savefig(out / "corr_actual_W.png", dpi=150)
    plt.close(fig)

    for model_name, gen_df in w_gen_dict.items():
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(gen_df[top_cols].corr().fillna(0.0), cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
        ax.set_title(f"{model_name} Generated W Correlation Matrix")
        fig.tight_layout()
        fig.savefig(out / f"corr_{model_name}_W.png", dpi=150)
        plt.close(fig)


def plot_distribution_and_scatter(
    w_true_df: pd.DataFrame,
    w_gen_dict: dict[str, pd.DataFrame],
    features: list[str],
    out_dir: str | Path,
) -> None:
    """Save actual vs generated distribution and scatter plots for selected features."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for feat in features:
        if feat not in w_true_df.columns:
            continue
        fig, ax = plt.subplots(figsize=(9, 4.5))
        sns.kdeplot(w_true_df[feat], label="Actual W", linewidth=2.0, color="black", ax=ax, warn_singular=False)
        for model_name, gen_df in w_gen_dict.items():
            if np.var(gen_df[feat]) > 1e-10:
                sns.kdeplot(gen_df[feat], label=model_name, alpha=0.8, ax=ax, warn_singular=False)
        ax.set_title(f"Distribution Comparison: {feat}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"dist_{feat}.png", dpi=150)
        plt.close(fig)
