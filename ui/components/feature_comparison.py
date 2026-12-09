"""Explain an observed measurement alongside generated values for the same connection."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data.feature_split import RATES, W_FEATURES, read_partition
from src.evaluation.calibration import randomized_pit
from src.inference.predict import MODEL_DISPLAY_NAMES, run_paths
from ui.components.guide import LABEL_NAMES, feature_name, split_name
from ui.components.prediction import (
    available_splits, available_stochastic_models, display_summary, generated_table, run_inference,
)

BAR_COLORS = ["#18718b", "#6756a5", "#2d8458", "#9a698f", "#377cb7", "#757c42"]


@st.cache_data
def heldout(split, token):
    return read_partition(run_paths(split)[0], "test")


def render_actual_vs_generated():
    st.header("Explore a real connection")
    st.write("Pick a connection that was reserved for testing. The model gets its five inputs and known label. "
             "The chart then compares its generated values with what was actually recorded.")
    splits = available_splits()
    if not splits:
        return
    left, middle, right = st.columns(3)
    split = left.selectbox("Test split", splits, format_func=split_name)
    options = available_stochastic_models(split)
    if not options:
        st.info("This test split is waiting for a trained model.")
        return
    x, y, w, _ = heldout(split, (run_paths(split)[0] / "manifest.json").stat().st_mtime_ns)
    row = middle.number_input("Connection number", min_value=1, value=1, max_value=len(x),
                              help="Choose any row from this split’s test set.") - 1
    n = right.number_input("Generated examples per model", min_value=1, max_value=2000, value=100)
    models = st.multiselect("Compare models on the same connection", options, default=options[:1],
                            format_func=MODEL_DISPLAY_NAMES.get)
    feature = st.selectbox("Measurement to look at first", W_FEATURES, index=W_FEATURES.index("count"),
                           format_func=feature_name)
    st.markdown(f"**Known label: {LABEL_NAMES[y[row]]}**")
    with st.expander("See the five inputs for this connection"):
        st.caption(f"Dataset row {x.index[row]}")
        st.dataframe(x.iloc[[row]].rename(columns=feature_name), hide_index=True)
    selection = (split, row, tuple(models), n)
    cache_key = "heldout_comparison"
    if st.button("Compare generated and recorded values", type="primary", disabled=not models):
        try:
            with st.spinner("Generating examples for the selected connection"):
                comparison = {model: run_inference(model, split, x.iloc[[row]], y[row:row + 1], int(n), 42)
                              for model in models}
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            st.session_state.pop(cache_key, None)
            st.error(f"The comparison could not finish. {error}")
        else:
            st.session_state[cache_key] = selection, comparison
    saved = st.session_state.get(cache_key)
    if not saved or selection != saved[0]:
        st.caption("Use the compare button to see the generated ranges and the recorded value on one chart.")
        return

    actual = w.iloc[row].to_numpy(dtype=np.float32)
    j = W_FEATURES.index(feature)
    st.subheader(feature_name(feature))
    st.write(f"The recorded value was **{actual[j]:.4g}**. The vertical line marks it on the chart. "
             "The bars show how often the model generated values near it.")
    if feature in RATES:
        st.caption("This measurement is a fraction from 0 to 1. For example, 0.25 represents 25%.")
    fig = go.Figure()
    headline = []
    tables = {}
    for (name, samples), color in zip(saved[1].items(), BAR_COLORS):
        _, _, rank, pit = randomized_pit(samples[None], actual[None], np.random.default_rng(61031))
        table = generated_table(samples)
        table = table.assign(actual=actual, covered=table.lower_90.le(actual) & table.upper_90.ge(actual),
                             randomized_rank=rank[0], pit=pit[0])
        tables[name] = table
        selected = table.iloc[j]
        headline.append({"Model": MODEL_DISPLAY_NAMES[name], "Recorded": float(actual[j]),
                         "Generated median": selected["median"], "90% range starts": selected.lower_90,
                         "90% range ends": selected.upper_90,
                         "Recorded value in range?": "Yes" if selected.covered else "No"})
        fig.add_histogram(x=samples[:, j], name=MODEL_DISPLAY_NAMES[name], opacity=0.62, histnorm="probability",
                          marker_color=color, hovertemplate="%{x}<br>%{y:.1%} of draws<extra>%{fullData.name}</extra>")
    fig.add_vline(x=float(actual[j]), annotation_text="Recorded value", line_color="#bc5726", line_dash="dash")
    observed = float(actual[j])
    lo = min(observed, *(values[:, j].min() for values in saved[1].values()))
    hi = max(observed, *(values[:, j].max() for values in saved[1].values()))
    padding = max(0.08 * (hi - lo), 0.01 if feature in RATES else 0.5)
    fig.update_xaxes(range=[lo - padding, hi + padding])
    fig.update_layout(barmode="overlay", xaxis_title=feature_name(feature), yaxis_title="Share of generated examples",
                      yaxis_tickformat=".0%", bargap=0.07, margin={"t": 30, "b": 60})
    st.plotly_chart(fig)
    st.dataframe(pd.DataFrame(headline), hide_index=True)
    st.caption("The 90% range shows the middle 90% of generated values. This comparison is one connection. "
               "Use model reliability to see how often the ranges contain real values across many connections.")
    with st.expander("Compare all 32 measurements and see their ranks"):
        st.caption("The rank shows where each real value landed among the generated values. Ties are broken at random.")
        for name, table in tables.items():
            st.markdown(f"**{MODEL_DISPLAY_NAMES[name]}**")
            st.dataframe(display_summary(table), hide_index=True,
                         column_order=["Measurement name", "Recorded value", "Generated median", "90% range starts",
                                       "90% range ends", "In the 90% range?", "Randomized rank", "Rank on a 0–1 scale",
                                       "Generated average", "Standard deviation", "Dataset field"])
