"""Sampling Interface & Experiment Visualizations page component."""

from __future__ import annotations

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


def render_sampling_and_visualizations() -> None:
    """Render stochastic multi-sample W generation and saved experiment plots."""
    st.header("Stochastic Sampling & Visualizations")

    x_test_path = resolve_path("data/test/X_test.csv")
    w_test_path = resolve_path("data/test/W_test.csv")
    if x_test_path.exists() and w_test_path.exists():
        x_test_df = pd.read_csv(x_test_path)
        w_test_df = pd.read_csv(w_test_path)

        stochastic_opts = [m for m in ["vae", "gan", "wgan", "unet_diffusion", "stable_diffusion"] if is_model_available(m)]
        if stochastic_opts:
            col1, col2, col3 = st.columns(3)
            with col1:
                m_name = st.selectbox(
                    "Generative Model",
                    options=stochastic_opts,
                    format_func=lambda m: MODEL_DISPLAY_NAMES.get(m, m),
                )
            with col2:
                obs_idx = st.number_input("Test Observation Index", 0, len(x_test_df) - 1, 0)
            with col3:
                n_samples = st.slider("Samples to Draw", 5, 50, 15)

            if st.button("Draw Samples"):
                res = predict_from_raw_X(m_name, x_test_df.iloc[[obs_idx]], num_samples=n_samples)
                samples_df = pd.concat(
                    [df.assign(Sample=i + 1) for i, df in enumerate(res["samples"])],
                    ignore_index=True,
                )
                st.subheader("Generated Samples Table")
                st.dataframe(samples_df, use_container_width=True, hide_index=True)

                summary_df = pd.DataFrame(
                    {
                        "Feature": res["mean_df"].columns,
                        "Actual W": w_test_df.iloc[obs_idx].values,
                        "Mean Generated W": res["mean_df"].iloc[0].values,
                        "Std Dev": res["std_df"].iloc[0].values,
                    }
                )
                st.subheader("Sample Summary Statistics")
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

                feat_to_plot = st.selectbox("Visualize sample distribution for feature", res["mean_df"].columns)
                fig = px.histogram(
                    samples_df,
                    x=feat_to_plot,
                    nbins=20,
                    title=f"Distribution of {n_samples} Generated Samples for '{feat_to_plot}'",
                )
                fig.add_vline(
                    x=float(w_test_df.iloc[obs_idx][feat_to_plot]),
                    line_dash="dash",
                    line_color="red",
                    annotation_text="Actual W",
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No trained stochastic generative models found yet.")

    # Saved plots gallery
    plots_dir = resolve_path("experiments/plots")
    if plots_dir.exists():
        imgs = sorted(plots_dir.glob("*.png"))
        if imgs:
            st.subheader("Saved Experiment Plots")
            for img_path in imgs:
                st.image(str(img_path), caption=img_path.name, use_container_width=True)
