"""A Streamlit walkthrough of the Phase 2 connection experiments."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.data.feature_split import EXCLUDED, W_FEATURES, X_FEATURES, read_json
from src.evaluation.evaluate import is_current_final
from src.inference.predict import AVAILABLE_MODEL_NAMES, MODEL_DISPLAY_NAMES, is_model_available, run_paths
from ui.components.comparison import read_csv, render_calibration, render_model_comparison
from ui.components.feature_comparison import render_actual_vs_generated
from ui.components.guide import INPUT_HELP, feature_name, split_name
from ui.components.prediction import render_interactive_prediction
from ui.components.visualizations import render_sampling_and_visualizations

st.set_page_config(page_title="Network Connection Lab", layout="wide")

PAGE_NAMES = {
    "Overview": "Start here",
    "Actual vs generated W": "Explore a real connection",
    "Model comparison": "Compare models",
    "Calibration": "Understand model reliability",
    "Interactive inference": "Try your own connection",
    "Sampling and distributions": "Explore generated samples",
}


def navigate(section):
    st.session_state["section"] = section


def render_highlights(root, split_count):
    path = root / "results/model_comparison.csv"
    if not path.exists():
        return
    results = read_csv(path, path.stat().st_mtime_ns)
    results = results[(results.predictor_type == "stochastic") & (results.n_completed == split_count)]
    energy = results[results.metric == "energy_score"].dropna(subset=["mean"])
    rank = results[results.metric == "pit_ks"].dropna(subset=["mean"])
    if energy.empty or rank.empty:
        return
    if not all(frame.model.nunique() >= 2 for frame in (energy, rank)):
        return
    energy_best = energy.loc[energy["mean"].idxmin()]
    rank_best = rank.loc[rank["mean"].idxmin()]
    st.subheader("What the experiment found")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Lowest error across all 32 measurements together**")
            st.write(f"{MODEL_DISPLAY_NAMES[energy_best.model]} scored {energy_best['mean']:.3f} on joint forecast error. "
                     "This score accounts for how close the generated combinations were to the recorded ones.")
    with right:
        with st.container(border=True):
            st.markdown("**Most evenly spread ranks across connections**")
            st.write(f"{MODEL_DISPLAY_NAMES[rank_best.model]} had the smallest gap from evenly spread ranks "
                     f"({rank_best['mean']:.4f}). This checks whether recorded values tend to land in particular "
                     "parts of the generated ranges.")
    st.caption("These checks answer different questions. Read them alongside interval width and group-level results.")


def render_overview():
    st.title("Estimating network measurements")
    st.write("Can five basic connection details and a known normal-or-attack label help us estimate "
             "32 measurements that may be harder to collect?")
    with st.container(border=True):
        a, b, c = st.columns(3)
        a.markdown("**What we know**")
        a.write("Five inputs (X), including connection duration and protocol, plus a known label (Y).")
        b.markdown("**What the model generates**")
        b.write("Possible values for 32 other measurements (W). Each draw is one complete set of values for the same connection.")
        c.markdown("**How we check it**")
        c.write("We compare the generated values with real measurements from connections reserved for testing.")
    left, right = st.columns(2)
    left.button("Explore a real connection", type="primary", on_click=navigate, args=("Actual vs generated W",))
    right.button("Compare model results", on_click=navigate, args=("Model comparison",))
    st.caption("These estimates can help researchers decide where to collect real measurements in a future study. "
               "The cost categories are research assumptions.")

    pool = ROOT / "data/phase2/pool_manifest.json"
    if not pool.exists():
        st.info("Experiment results will appear after the data and test splits are prepared.")
    else:
        manifest = read_json(pool)
        rows, status = [], []
        root = run_paths(manifest["split_ids"][0])[2]
        for split in manifest["split_ids"]:
            split_dir, _, _ = run_paths(split)
            if not (split_dir / "manifest.json").exists():
                continue
            report = read_json(split_dir / "manifest.json")
            part = report["partitions"]
            rows.append({"Split": split_name(split), "Seed": report["seed"], "Training": part["train"]["n_rows"],
                         "Validation": part["val"]["n_rows"], "Test": part["test"]["n_rows"]})
            for model in AVAILABLE_MODEL_NAMES:
                artifact = root / "manifests" / split / f"{model}.json"
                state = "Waiting for training"
                if is_current_final(root, split, model):
                    state = "Evaluation complete"
                elif artifact.exists():
                    state = "Evaluation incomplete"
                elif is_model_available(model, split):
                    state = "Trained"
                status.append({"Split": split_name(split), "Model": MODEL_DISPLAY_NAMES[model], "Status": state})
        render_highlights(root, len(manifest["split_ids"]))
        st.subheader("Experiment at a glance")
        a, b, c = st.columns(3)
        a.metric("Connections in the dataset", f"{sum(manifest['source_counts'].values()):,}")
        b.metric("Prepared test splits", len(rows))
        planned = len(manifest["split_ids"]) * len(AVAILABLE_MODEL_NAMES)
        c.metric("Completed evaluations", f"{sum(row['Status'] == 'Evaluation complete' for row in status)} / {planned}")
        st.caption("Each split uses separate connections for training, model selection and testing. "
                   "A connection can appear in more than one test split, so results across splits are related.")
        with st.expander("See split sizes and model status"):
            st.write("The model learns from training connections. Validation helps choose model settings. "
                     "The test connections are reserved for measuring how well the chosen model works.")
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            if status:
                st.dataframe(pd.DataFrame(status).pivot(index="Model", columns="Split", values="Status"))

    with st.expander("See all inputs and measured features"):
        st.markdown("**Five inputs (X)**")
        for name in X_FEATURES:
            st.write(f"**{feature_name(name)}** ({name}). {INPUT_HELP[name]}")
        st.write("**Known label (Y)**. Normal is encoded as 0 and attack as 1. The label is supplied before generating values.")
        st.markdown("**32 measurements (W)**")
        st.dataframe(pd.DataFrame({"Measurement": [feature_name(name) for name in W_FEATURES],
                                   "Dataset field": W_FEATURES}), hide_index=True)
        st.write("The experiment leaves out " + ", ".join(EXCLUDED) + ".")


def main():
    st.sidebar.title("Network Connection Lab")
    section = st.sidebar.radio("Explore the experiment", list(PAGE_NAMES), format_func=PAGE_NAMES.get, key="section")
    {
        "Overview": render_overview,
        "Actual vs generated W": render_actual_vs_generated,
        "Model comparison": render_model_comparison,
        "Calibration": render_calibration,
        "Interactive inference": render_interactive_prediction,
        "Sampling and distributions": render_sampling_and_visualizations,
    }[section]()


if __name__ == "__main__":
    main()
