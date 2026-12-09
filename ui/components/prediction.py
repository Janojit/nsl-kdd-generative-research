"""Interactive Phase 2 inference and shared artifact selection."""

import numpy as np
import pandas as pd
import streamlit as st

from src.data.feature_split import W_FEATURES, X_FEATURES
from src.inference.predict import (
    AVAILABLE_MODEL_NAMES, MODEL_DISPLAY_NAMES, POINT_MODELS, is_model_available, load_trained_model, predict,
    resolve_selection, run_paths,
)
from ui.components.guide import INPUT_HELP, LABEL_NAMES, feature_name, split_name


@st.cache_resource
def load_for_ui(name, split, run_token):
    return load_trained_model(name, split)


def available_splits():
    try:
        return resolve_selection(["all"])
    except FileNotFoundError:
        st.info("Test splits appear after the experiment data has been prepared.")
        return []


def available_stochastic_models(split):
    return [m for m in AVAILABLE_MODEL_NAMES if m not in POINT_MODELS and is_model_available(m, split)]


def select_artifact(key):
    splits = available_splits()
    if not splits:
        return None, None
    a, b = st.columns(2)
    split = a.selectbox("Training and test split", splits, format_func=split_name, key=f"{key}_split",
                        help="Each split has its own fitted version of each model.")
    options = available_stochastic_models(split)
    if not options:
        st.info("Sampling will be available when a model finishes training for this split.")
        return split, None
    model = b.selectbox("Model", options, format_func=MODEL_DISPLAY_NAMES.get, key=f"{key}_model")
    return split, model


def run_inference(model, split, x, y, draws, seed):
    _, model_path, evaluation = run_paths(split)
    manifest = evaluation / "manifests" / split / f"{model}.json"
    token = ((model_path / model / "run.json").stat().st_mtime_ns,
             manifest.stat().st_mtime_ns if manifest.exists() else 0)
    loaded = load_for_ui(model, split, token)
    return predict(loaded, x, y, draws, seed=seed)[0]


def input_form(key):
    with st.form(key, border=True):
        st.markdown("**Enter the details you already know**")
        a, b, c = st.columns(3)
        duration = a.number_input("Connection duration (seconds)", min_value=0, step=1, help=INPUT_HELP["duration"])
        protocol = b.selectbox("Network protocol", ["tcp", "udp", "icmp"], format_func=str.upper,
                               help=INPUT_HELP["protocol_type"])
        land = c.selectbox("Same source and destination?", [0, 1], format_func={0: "No", 1: "Yes"}.get,
                           help=INPUT_HELP["land"])
        wrong = a.number_input("Wrong fragment count", min_value=0, step=1, help=INPUT_HELP["wrong_fragment"])
        urgent = b.number_input("Urgent packet count", min_value=0, step=1, help=INPUT_HELP["urgent"])
        label = c.selectbox("Known connection label", [0, 1], format_func=LABEL_NAMES.get,
                            help="Supply the label the model should assume when generating measurements.")
        with st.expander("Sampling settings"):
            draws = st.number_input("Number of generated examples", min_value=1, max_value=2000, value=100,
                                    help="Each example contains all 32 measurements for the same connection.")
            seed = st.number_input("Random seed", min_value=0, value=42,
                                   help="Use the same seed and inputs to reproduce the same draws.")
        generate = st.form_submit_button("Generate possible measurements", type="primary")
    x = pd.DataFrame([[duration, protocol, land, wrong, urgent]], columns=X_FEATURES)
    return x, [label], int(draws), int(seed), generate


def generated_table(samples):
    return pd.DataFrame({
        "feature": W_FEATURES, "mean": samples.mean(axis=0), "median": np.median(samples, axis=0),
        "sd": samples.std(axis=0), "lower_90": np.quantile(samples, 0.05, axis=0),
        "upper_90": np.quantile(samples, 0.95, axis=0),
    })


def display_summary(table):
    """Give generated and held-out table columns the same names."""
    display = table.copy()
    display.insert(1, "Measurement name", table.feature.map(feature_name))
    return display.rename(columns={
        "feature": "Dataset field", "mean": "Generated average", "median": "Generated median",
        "sd": "Standard deviation", "lower_90": "90% range starts", "upper_90": "90% range ends",
        "actual": "Recorded value", "covered": "In the 90% range?", "randomized_rank": "Randomized rank",
        "pit": "Rank on a 0–1 scale",
    })


def manual_samples(key):
    split, model = select_artifact(key)
    if model is None:
        return None
    x, y, draws, seed, generate = input_form(f"{key}_form")
    cache_key = f"{key}_generated_examples"
    if generate:
        try:
            with st.spinner("Generating possible values for the 32 measurements"):
                samples = run_inference(model, split, x, y, draws, seed)
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            st.session_state.pop(cache_key, None)
            st.error(f"Sampling could not finish. {error}")
        else:
            st.session_state[cache_key] = (split, model, y[0], samples)
    saved = st.session_state.get(cache_key)
    if saved and saved[:2] == (split, model):
        samples = saved[3]
        st.caption(f"{MODEL_DISPLAY_NAMES[model]} · {split_name(split)} · "
                   f"Known label {LABEL_NAMES[saved[2]]} · {len(samples):,} generated examples")
        return samples
    return None


def render_interactive_prediction():
    st.header("Try your own connection")
    st.write("Enter five connection details and the known label. The model will generate possible values for "
             "the other 32 measurements. The results describe your scenario, which has no recorded measurements to compare.")
    samples = manual_samples("inference")
    if samples is not None:
        st.subheader("Your generated ranges")
        st.caption("The median is the middle generated value. The 90% range spans the 5th to the 95th percentile. "
                   "For a yes-or-no flag, the generated average is the estimated chance of a yes.")
        st.dataframe(display_summary(generated_table(samples)), hide_index=True,
                     column_order=["Measurement name", "Generated median", "90% range starts", "90% range ends",
                                   "Generated average", "Standard deviation", "Dataset field"])
        with st.expander("See every generated example"):
            st.caption("Each row is one complete generated example. Read values across a row together.")
            st.dataframe(pd.DataFrame(samples, columns=W_FEATURES).rename(columns=feature_name))
