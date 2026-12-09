"""Show what individual and joint draws look like."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data.feature_split import W_FEATURES
from ui.components.guide import feature_name
from ui.components.prediction import manual_samples


def render_sampling_and_visualizations():
    st.header("Explore generated samples")
    st.write("Each generated example contains all 32 measurements for the same connection. "
             "Look at one measurement’s range, then look at two together to see which values the model generates as a pair.")
    samples = manual_samples("distributions")
    if samples is None:
        return
    frame = pd.DataFrame(samples, columns=W_FEATURES)
    a, b = st.columns(2)
    first = a.selectbox("Measurement to inspect", W_FEATURES, index=W_FEATURES.index("count"),
                        format_func=feature_name)
    others = [name for name in W_FEATURES if name != first]
    second = b.selectbox("Second measurement for the pair", others, index=others.index("srv_count") if
                         "srv_count" in others else others.index("count"), format_func=feature_name)
    st.subheader("How often does each value appear?")
    histogram = px.histogram(frame, x=first, histnorm="probability", labels={first: feature_name(first)},
                             color_discrete_sequence=["#18718b"])
    histogram.update_yaxes(title="Share of generated examples", tickformat=".0%")
    st.plotly_chart(histogram)
    st.subheader("Which values appear together?")
    pairs = frame.groupby([first, second], as_index=False).size().rename(columns={"size": "Examples at this point"})
    scatter = px.scatter(pairs, x=first, y=second, size="Examples at this point",
                         labels={first: feature_name(first), second: feature_name(second)}, opacity=0.7,
                         color_discrete_sequence=["#18718b"])
    st.plotly_chart(scatter)
    st.caption("Each point represents a pair of generated values. Larger points mean more examples contain the same pair.")
    with st.expander("See every generated example"):
        st.dataframe(frame.rename(columns=feature_name))
