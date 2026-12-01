"""Streamlit Interactive Dashboard for NSL-KDD99 Expensive Feature Reconstruction.

Run via:
    uv run streamlit run ui/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure repository root is on sys.path when launched via `streamlit run ui/app.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.inference.predict import AVAILABLE_MODEL_NAMES, MODEL_DISPLAY_NAMES, is_model_available
from src.utils.config import resolve_path
from ui.components.comparison import render_model_comparison
from ui.components.feature_comparison import render_actual_vs_generated
from ui.components.prediction import render_interactive_prediction
from ui.components.visualizations import render_sampling_and_visualizations

st.set_page_config(
    page_title="NSL-KDD99 Generative Feature Reconstruction",
    layout="wide",
)


def render_overview() -> None:
    st.header("Dashboard Overview")
    st.markdown(
        "**Research Question:** Given inexpensive network connection features (**X**), "
        "can conditional generative models accurately reconstruct expensive features (**W**)?"
    )

    prep_meta_path = resolve_path("data/preprocessing_metadata.json")
    mapping_path = resolve_path("data/feature_mapping.json")
    eval_summary_path = resolve_path("experiments/results/evaluation_summary.json")

    if prep_meta_path.exists() and mapping_path.exists():
        with prep_meta_path.open("r", encoding="utf-8") as f:
            prep_meta = json.load(f)
        with mapping_path.open("r", encoding="utf-8") as f:
            mapping = json.load(f)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Training Observations", f"{prep_meta['train_summary']['num_rows']:,}")
        c2.metric("Testing Observations", f"{prep_meta['test_summary']['num_rows']:,}")
        c3.metric("Inexpensive X Features", len(mapping["X"]))
        c4.metric("Expensive W Features", len(mapping["W"]))
    else:
        st.warning("Dataset has not been prepared yet. Run `uv run python -m src.data.feature_split`.")

    st.subheader("Model Availability & Experiment Status")
    status_rows = [
        {
            "Model Key": m,
            "Architecture": MODEL_DISPLAY_NAMES.get(m, m),
            "Checkpoint Status": "Trained" if is_model_available(m) else "Not Trained",
        }
        for m in AVAILABLE_MODEL_NAMES
    ]
    st.dataframe(status_rows, use_container_width=True, hide_index=True)

    if eval_summary_path.exists():
        st.success("Evaluation pipeline results are available (`experiments/results/evaluation_summary.json`).")
    else:
        st.info("Evaluation results not yet generated. Run `uv run python -m src.evaluation.evaluate`.")


def main() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Section",
        [
            "Dashboard Overview",
            "Model Comparison",
            "Interactive Prediction",
            "Actual vs Generated W",
            "Sampling & Visualizations",
        ],
    )

    if page == "Dashboard Overview":
        render_overview()
    elif page == "Model Comparison":
        render_model_comparison()
    elif page == "Interactive Prediction":
        render_interactive_prediction()
    elif page == "Actual vs Generated W":
        render_actual_vs_generated()
    elif page == "Sampling & Visualizations":
        render_sampling_and_visualizations()


if __name__ == "__main__":
    main()
