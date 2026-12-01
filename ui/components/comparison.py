"""Model Comparison page component."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.utils.config import resolve_path


def _fmt_val(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "N/A"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def render_model_comparison() -> None:
    """Render Model Comparison tables, interactive charts, and feature-level analysis."""
    st.header("Model Comparison")

    comp_path = resolve_path("experiments/results/model_comparison.csv")
    ds_path = resolve_path("experiments/results/downstream_ids_comparison.csv")
    per_feat_path = resolve_path("experiments/metrics/per_feature_metrics.json")

    if not comp_path.exists():
        st.warning(
            "Evaluation results not found (`experiments/results/model_comparison.csv`). "
            "Run `uv run python -m src.evaluation.evaluate` after training models."
        )
        return

    comp_df = pd.read_csv(comp_path)
    st.subheader("Reconstruction & Distributional Metrics")
    st.caption("Unavailable metrics (e.g., deterministic sampling std) are shown as `N/A`, distinct from `0.0000`.")

    display_cols = [
        "display_name",
        "mse",
        "rmse",
        "mae",
        "r2",
        "binary_f1",
        "binary_roc_auc",
        "wasserstein_distance",
        "ks_statistic",
        "js_divergence",
        "corr_matrix_frobenius_diff",
        "sampling_std",
        "interval_coverage_90",
        "training_time",
        "inference_time",
    ]
    avail_cols = [c for c in display_cols if c in comp_df.columns]
    formatted_df = comp_df[avail_cols].copy()
    for c in avail_cols:
        if c != "display_name":
            formatted_df[c] = formatted_df[c].apply(_fmt_val)
    st.dataframe(formatted_df, use_container_width=True, hide_index=True)

    # Interactive metric bar chart
    metric_options = [c for c in ["mae", "rmse", "r2", "binary_f1", "wasserstein_distance", "ks_statistic", "training_time", "inference_time"] if c in comp_df.columns]
    selected_metric = st.selectbox("Select metric to visualize", metric_options, index=0)
    chart_df = comp_df[["display_name", selected_metric]].dropna()
    fig = px.bar(
        chart_df,
        x=selected_metric,
        y="display_name",
        orientation="h",
        title=f"Model Comparison: {selected_metric}",
        labels={"display_name": "Model", selected_metric: selected_metric},
    )
    st.plotly_chart(fig, use_container_width=True)

    # Downstream Intrusion Detection Results
    if ds_path.exists():
        st.subheader("Downstream Intrusion Detection Evaluation (NSL-KDD Test+)")
        ds_df = pd.read_csv(ds_path)
        st.dataframe(ds_df, use_container_width=True, hide_index=True)
        fig_ds = px.bar(
            ds_df.melt(id_vars="feature_set", value_vars=["accuracy", "f1", "roc_auc"]),
            x="feature_set",
            y="value",
            color="variable",
            barmode="group",
            title="Downstream Classifier Performance",
        )
        st.plotly_chart(fig_ds, use_container_width=True)

    # Per-feature comparison
    if per_feat_path.exists():
        st.subheader("Feature-Wise Performance Comparison")
        with per_feat_path.open("r", encoding="utf-8") as f:
            per_feat = json.load(f)

        first_model = next(iter(per_feat.keys()), None)
        if first_model:
            all_feats = list(per_feat[first_model]["distributional"].keys())
            feat = st.selectbox("Select W feature", all_feats)
            rows = []
            for m_name, m_data in per_feat.items():
                row = {"model": m_name}
                if feat in m_data.get("numerical", {}):
                    row.update(m_data["numerical"][feat])
                if feat in m_data.get("binary", {}):
                    row.update(m_data["binary"][feat])
                if feat in m_data.get("distributional", {}):
                    row.update(m_data["distributional"][feat])
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
