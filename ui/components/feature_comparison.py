"""Actual W vs Generated W comparison page component."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.inference.predict import (
    AVAILABLE_MODEL_NAMES,
    MODEL_DISPLAY_NAMES,
    is_model_available,
    predict_from_raw_X,
)
from src.utils.config import resolve_path


def render_actual_vs_generated() -> None:
    """Compare held-out test observations (Actual W) against generated W across models."""
    st.header("Actual W vs Generated W (Held-Out Test Set)")

    x_test_path = resolve_path("data/test/X_test.csv")
    w_test_path = resolve_path("data/test/W_test.csv")
    meta_test_path = resolve_path("data/test/metadata_test.csv")

    if not (x_test_path.exists() and w_test_path.exists()):
        st.warning("Test split not found. Run `uv run python -m src.data.feature_split` first.")
        return

    x_test_df = pd.read_csv(x_test_path)
    w_test_df = pd.read_csv(w_test_path)
    meta_df = pd.read_csv(meta_test_path) if meta_test_path.exists() else None

    col1, col2 = st.columns([1, 2])
    with col1:
        obs_idx = st.number_input(
            "Select Test Observation Index",
            min_value=0,
            max_value=len(x_test_df) - 1,
            value=0,
            step=1,
        )
    with col2:
        selected_models = st.multiselect(
            "Select Model(s) to Compare",
            options=AVAILABLE_MODEL_NAMES,
            default=[m for m in ["vae", "unet_diffusion", "baseline_random_forest"] if is_model_available(m)][:2],
            format_func=lambda m: MODEL_DISPLAY_NAMES.get(m, m),
        )

    st.subheader(f"Input Observation X (Index {obs_idx})")
    if meta_df is not None:
        st.caption(f"Ground-truth class: `{meta_df.iloc[obs_idx]['class']}` (Note: hidden from generators)")
    st.dataframe(x_test_df.iloc[[obs_idx]], use_container_width=True, hide_index=True)

    if not selected_models:
        return

    actual_row = w_test_df.iloc[obs_idx]
    comparison_table = pd.DataFrame({"Feature": actual_row.index, "Actual W": actual_row.values})

    for m_name in selected_models:
        if not is_model_available(m_name):
            st.error(f"Checkpoint missing for {MODEL_DISPLAY_NAMES.get(m_name, m_name)}.")
            continue
        res = predict_from_raw_X(m_name, x_test_df.iloc[[obs_idx]], num_samples=1)
        gen_vals = res["mean_df"].iloc[0].values
        label = MODEL_DISPLAY_NAMES.get(m_name, m_name)
        comparison_table[f"{label} (Gen)"] = np.round(gen_vals, 4)
        comparison_table[f"{label} (AbsErr)"] = np.round(np.abs(actual_row.values - gen_vals), 4)

    st.subheader("Feature-Wise Comparison Table")
    st.dataframe(comparison_table, use_container_width=True, hide_index=True)

    # Error summary & scatter plot for first selected available model
    avail_selected = [m for m in selected_models if is_model_available(m)]
    if avail_selected:
        first_label = MODEL_DISPLAY_NAMES.get(avail_selected[0], avail_selected[0])
        fig = px.scatter(
            comparison_table,
            x="Actual W",
            y=f"{first_label} (Gen)",
            hover_name="Feature",
            title=f"Actual vs Generated W ({first_label}, Observation {obs_idx})",
        )
        st.plotly_chart(fig, use_container_width=True)
