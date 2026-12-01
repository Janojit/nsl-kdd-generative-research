"""Interactive Prediction page component."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from src.inference.predict import (
    AVAILABLE_MODEL_NAMES,
    MODEL_DISPLAY_NAMES,
    is_model_available,
    predict_from_raw_X,
)
from src.utils.config import resolve_path


def _load_categories(x_train_path: str = "data/train/X_train.csv") -> dict[str, list[str]]:
    p = resolve_path(x_train_path)
    if not p.exists():
        return {"protocol_type": ["tcp", "udp", "icmp"], "service": ["http", "ftp_data", "private", "smtp"], "flag": ["SF", "S0", "REJ"]}
    df = pd.read_csv(p, usecols=["protocol_type", "service", "flag"])
    return {col: sorted(df[col].astype(str).unique().tolist()) for col in df.columns}


def render_interactive_prediction() -> None:
    """Render dynamic X input form and multi-model W generation."""
    st.header("Interactive Prediction (X → Generated W)")
    st.info(
        "Manually entered X values do not have ground-truth actual W. "
        "To compare against ground-truth W, use the **Actual vs Generated W** page."
    )

    mapping_path = resolve_path("data/feature_mapping.json")
    if not mapping_path.exists():
        st.error("`data/feature_mapping.json` not found. Run `uv run python -m src.data.feature_split` first.")
        return

    with mapping_path.open("r", encoding="utf-8") as f:
        feature_mapping: dict[str, Any] = json.load(f)

    categories = _load_categories()

    selected_models = st.multiselect(
        "Select model(s) for inference",
        options=AVAILABLE_MODEL_NAMES,
        default=[m for m in ["vae", "unet_diffusion"] if is_model_available(m)] or [AVAILABLE_MODEL_NAMES[0]],
        format_func=lambda m: f"{MODEL_DISPLAY_NAMES.get(m, m)} {'(Ready)' if is_model_available(m) else '(Missing)'}",
    )
    num_samples = st.slider("Number of stochastic samples (for uncertainty)", min_value=1, max_value=20, value=5)

    with st.form("interactive_x_form"):
        st.subheader("Input Inexpensive Features (X)")
        cols = st.columns(3)
        user_inputs: dict[str, Any] = {}
        for idx, feat in enumerate(feature_mapping["X"]):
            col = cols[idx % 3]
            name = feat["name"]
            ftype = feat["type"]
            with col:
                if ftype == "categorical":
                    opts = categories.get(name, ["other"])
                    user_inputs[name] = st.selectbox(name, options=opts, help=feat["reason"])
                elif ftype == "binary":
                    user_inputs[name] = int(st.selectbox(name, options=[0, 1], help=feat["reason"]))
                else:
                    default_val = 100.0 if "bytes" in name else 0.0
                    user_inputs[name] = float(
                        st.number_input(name, min_value=0.0, value=default_val, step=1.0, help=feat["reason"])
                    )
        submitted = st.form_submit_button("Generate Expensive Features (W)")

    if submitted:
        if not selected_models:
            st.warning("Please select at least one model.")
            return
        x_df = pd.DataFrame([user_inputs])
        for m_name in selected_models:
            if not is_model_available(m_name):
                st.error(f"Checkpoint for **{MODEL_DISPLAY_NAMES.get(m_name, m_name)}** is missing. Train it first.")
                continue
            res = predict_from_raw_X(m_name, x_df, num_samples=num_samples)
            st.subheader(f"Generated W — {MODEL_DISPLAY_NAMES.get(m_name, m_name)}")
            out_df = pd.DataFrame(
                {
                    "Feature": res["mean_df"].columns,
                    "Generated Mean": res["mean_df"].iloc[0].values,
                    "Sampling Std": res["std_df"].iloc[0].values,
                }
            )
            st.dataframe(out_df, use_container_width=True, hide_index=True)
