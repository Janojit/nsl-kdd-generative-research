"""Explain and visualize test scores and model reliability."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data.feature_split import BINARY, W_FEATURES, read_json, read_partition
from src.evaluation.calibration import uniform_distances
from src.evaluation.evaluate import categories, is_current_final
from src.inference.predict import AVAILABLE_MODEL_NAMES, MODEL_DISPLAY_NAMES, load_preprocessor, run_paths
from src.utils.config import resolve_path
from ui.components.guide import METRICS, MODEL_HELP, PERCENT_METRICS, feature_name, group_name, split_name
from ui.components.prediction import available_splits

ROOT = resolve_path("experiments/phase2")
PRIMARY = {
    "energy_score", "crps", "crps_normalized", "pit_ks", "pit_w1", "brier", "coverage90",
    "coverage90_error", "coverage90_abs_error", "width90_mean", "width90_median",
    "width90_normalized", "interval_score90", "interval_score90_normalized",
}
ACROSS_SPLITS = "Across all test splits"
SUMMARY = "Summary across measurements"
BLUE = "#18718b"
REFERENCE = "#767486"


@st.cache_data
def read_csv(path: Path, token):
    return pd.read_csv(path)


def comparison_plot(table, label, metric, split):
    value = "mean" if split == ACROSS_SPLITS else split
    table = table.dropna(subset=[value]).sort_values(value, ascending=False)
    if table.empty:
        return
    percent = metric in PERCENT_METRICS
    fig = go.Figure(go.Scatter(
        x=table[value], y=table["Model"], mode="markers",
        marker={"color": BLUE, "size": 10},
        error_x={"type": "data", "array": table["std"], "color": BLUE} if split == ACROSS_SPLITS else None,
        hovertemplate="%{y}<br>Score %{x:.2%}<extra></extra>" if percent else "%{y}<br>Score %{x:.4g}<extra></extra>",
    ))
    if metric == "coverage90":
        fig.add_vline(x=0.90, line_dash="dash", line_color=REFERENCE, annotation_text="90% target")
    fig.update_layout(height=max(255, 35 * len(table) + 90), margin={"t": 24, "b": 55, "l": 12, "r": 24},
                      xaxis={"title": label, "tickformat": ".0%" if percent else None},
                      yaxis={"automargin": True})
    st.plotly_chart(fig)


def render_model_comparison():
    st.header("Compare models")
    st.write("Choose what you want to learn about the forecasts. Use joint forecast error to compare all "
             "32 measurements together, or choose one measurement to see where the models do well or struggle.")
    path = ROOT / "results/aggregated_metrics.csv"
    if not path.exists():
        st.info("Comparison scores appear after the first completed test evaluation.")
        return
    frame = read_csv(path, path.stat().st_mtime_ns)
    splits = available_splits()
    a, b, c = st.columns(3)
    split = a.selectbox("Test split", [ACROSS_SPLITS, *splits],
                        format_func=lambda value: value if value == ACROSS_SPLITS else split_name(value))
    if split == ACROSS_SPLITS:
        view = frame[~frame.class_group.str.contains(r"duration=\(", regex=True)]
    else:
        view = frame[frame[split].notna()]
    order = {"overall": 0, "normal": 1, "attack": 2, "class_balanced": 3}
    groups = sorted(view.class_group.unique(), key=lambda name: (order.get(name, 4), name))
    if not groups:
        st.info("Scores are pending for this test split.")
        return
    group = b.selectbox("Connections to include", groups, format_func=group_name)
    feature = c.selectbox("Measurement", [SUMMARY, *W_FEATURES], format_func=feature_name)
    mask = view.feature.str.startswith("__") if feature == SUMMARY else view.feature.eq(feature)
    table = view[mask & view.class_group.eq(group)].copy()
    if split == ACROSS_SPLITS:
        st.caption("Each point averages the test splits. The bars show how much the score varies between splits "
                   "(one standard deviation either side). A connection can appear in more than one test split. "
                   "Choose a single split to compare duration groups with that split’s cutoffs.")

    distribution = table.metric.isin(PRIMARY) & table.predictor_type.eq("stochastic")
    sections = {
        "Generated ranges": table[distribution],
        "Single estimates and pooled checks": table[~distribution],
    }
    choices = [label for label, rows in sections.items() if not rows.empty]
    if not choices:
        st.info("No scores are available for this measurement and group.")
        return
    section = st.radio("What would you like to compare?", choices, horizontal=True)
    scores = sections[section]
    if section == "Single estimates and pooled checks":
        st.caption("Single estimates are one value per connection. For a generator, this is the mean of its draws. "
                   "Pooled checks combine values across connections and compare the overall shapes.")
    available_metrics = scores.metric.unique()
    ordered = [name for name in METRICS if name in available_metrics]
    metric = st.selectbox("Score to display", ordered, format_func=lambda name: METRICS[name][0])
    label, explanation = METRICS[metric]
    st.info(explanation)
    selected = scores[scores.metric.eq(metric)].copy()
    selected["Model"] = selected.model.map(MODEL_DISPLAY_NAMES)
    selected["Output"] = selected.predictor_type.map({"stochastic": "Generated range", "point": "Single estimate"})
    if split == ACROSS_SPLITS:
        matched = selected[selected.n_completed.eq(len(splits))]
        chart_rows = matched if splits else selected.iloc[:0]
        if len(chart_rows) != len(selected):
            st.caption("The chart includes models with a score on every selected split. "
                       "The table also shows partial results and how many splits contributed.")
        columns = ["Model", "Output", "mean", "std", "n_completed", *splits]
        names = {"mean": "Mean score", "std": "Split standard deviation", "n_completed": "Splits with a score"}
        names.update({value: split_name(value) for value in splits})
    else:
        chart_rows = selected
        columns = ["Model", "Output", split]
        names = {split: "Score"}
    comparison_plot(chart_rows, label, metric, split)
    details = selected[columns].rename(columns=names)
    if metric in PERCENT_METRICS:
        for column in details.select_dtypes(include="number"):
            if column != "Splits with a score":
                details[column] = details[column].map(lambda value: f"{value:.2%}" if pd.notna(value) else None)
    with st.expander("Read the exact scores", expanded=chart_rows.empty):
        st.dataframe(details, hide_index=True)
    with st.expander("How the models make their estimates"):
        for model in selected.model:
            st.write(f"**{MODEL_DISPLAY_NAMES[model]}**. {MODEL_HELP[model]}")
    status = ROOT / "results/evaluation_summary.json"
    if status.exists():
        runs = pd.DataFrame(read_json(status)["runs"])
        pending = runs[runs.status.ne("complete")]
        if len(pending):
            with st.expander(f"{len(pending)} evaluations pending"):
                st.dataframe(pending, hide_index=True)


def plot_curve(title, x, y, *, x_title, y_title, reference, kind="scatter", x_percent=False, hover_counts=None):
    fig = go.Figure()
    if kind == "bar":
        fig.add_bar(x=x, y=y, width=0.085, name="Test results", marker_color=BLUE,
                    customdata=hover_counts, hovertemplate="%{y:.1%} · %{customdata} connections<extra></extra>")
        fig.add_scatter(x=[0, 1], y=[1 / len(x)] * 2, mode="lines", name="Even spread",
                        line={"dash": "dash", "color": REFERENCE})
    else:
        fig.add_scatter(x=x, y=y, mode="lines+markers" if len(x) <= 20 else "lines", name="Test results",
                        line={"color": BLUE}, customdata=hover_counts,
                        hovertemplate="%{y:.1%} · %{customdata} connections<extra></extra>" if hover_counts else None)
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name=reference,
                        line={"dash": "dash", "color": REFERENCE})
    fig.update_layout(title=title, height=365, margin={"t": 54, "b": 46},
                      xaxis={"title": x_title, "range": [0, 1], "tickformat": ".0%" if x_percent else None},
                      yaxis={"title": y_title, "tickformat": ".0%"})
    st.plotly_chart(fig)


def render_calibration():
    st.header("Understand model reliability")
    st.write("For every test connection, we check where the real measurement falls among the generated values. "
             "A reliable range should account for low, middle, and high observations in the right proportions.")
    splits = available_splits()
    if not splits:
        return
    a, b, c, d = st.columns(4)
    split = a.selectbox("Test split", splits, format_func=split_name)
    available = [name for name in AVAILABLE_MODEL_NAMES if is_current_final(ROOT, split, name)
                 and (ROOT / "metrics" / split / name / "row_summaries.npz").exists()
                 and read_json(ROOT / "manifests" / split / f"{name}.json")["n_draws"] >= 100]
    if not available:
        st.info("Reliability charts appear after a model’s test evaluation finishes.")
        return
    model = b.selectbox("Model", available, format_func=MODEL_DISPLAY_NAMES.get)
    feature = c.selectbox("Measurement", W_FEATURES, index=W_FEATURES.index("count"), format_func=feature_name)
    split_path, _, _ = run_paths(split)
    prep, _ = load_preprocessor(split_path)
    x, y, w, _ = read_partition(split_path, "test")
    groups = categories(y, x, prep.duration_cuts)
    group = d.selectbox("Connections to include", list(groups), format_func=group_name)
    keep = groups[group]
    n = int(keep.sum())
    if n == 0:
        st.info("This group contains no test connections.")
        return
    if n < 100:
        st.caption("This group has fewer than 100 connections, so its charts can vary substantially.")
    if feature in prep.constant_values:
        st.caption("Every training row had the same value for this measurement. Breaking ties at random can make "
                   "its rank chart appear even.")
    j = W_FEATURES.index(feature)
    path = ROOT / "metrics" / split / model / "row_summaries.npz"
    with np.load(path) as rows:
        if not np.array_equal(rows["row_id"], x.index.to_numpy()):
            st.error("The saved evaluation rows could not be matched to this test split.")
            return
        pit = rows["pit"][keep, j]
        means = rows["mean"][keep, j]
        coverage = [rows[f"covered{v}"][keep, j].mean() for v in (50, 80, 90)]
        mean_width = float(rows["width90"][keep, j].mean())
    a, b, c = st.columns(3)
    a.metric("Test connections", f"{n:,}")
    b.metric("Inside the 90% interval", f"{coverage[-1]:.1%}", help="The target is 90%.")
    c.metric("Average 90% interval width", f"{mean_width:.3g}", help="Width uses the measurement’s original units.")
    st.caption("Read coverage together with width. A very wide interval can contain many real values "
               "while giving little precision. Counts and flags can naturally exceed the target when values tie.")

    left, right = st.columns(2)
    hist, edges = np.histogram(pit, bins=10, range=(0, 1))
    with left:
        plot_curve("Where the real values land", (edges[:-1] + edges[1:]) / 2, hist / n,
                   reference="Even spread", kind="bar", x_title="Rank among generated values (low to high)",
                   y_title="Share of test connections", hover_counts=hist)
        st.caption("Bars near the dashed line mean ranks are spread evenly. Tall bars at both ends suggest "
                   "the generated ranges may be too narrow. Ties are broken at random.")
    with right:
        plot_curve("How often the ranges contain the real values", [0.50, 0.80, 0.90], coverage,
                   reference="On target", x_title="Target coverage", y_title="Measured coverage", x_percent=True)
        st.caption("A point below the diagonal means the range missed more real values than expected. "
                   "A point above means it contained more.")

    if feature in BINARY:
        actual = w[feature].to_numpy()[keep]
        bins = np.minimum((means * 10).astype(int), 9)
        x_plot, y_plot, counts = [], [], []
        for bin_id in np.unique(bins):
            mask = bins == bin_id
            x_plot.append(means[mask].mean())
            y_plot.append(actual[mask].mean())
            counts.append(int(mask.sum()))
        plot_curve("Do the estimated chances match the observed rates?", x_plot, y_plot,
                   reference="On target", x_title="Estimated chance of a yes",
                   y_title="Observed share of yes values", x_percent=True, hover_counts=counts)
        st.caption("For example, among connections assigned a 20% chance, roughly one in five should be a yes.")

    with st.expander("Technical view of the rank distribution (PIT)"):
        grid = np.linspace(0, 1, 101)
        plot_curve("Cumulative share of randomized ranks", grid, np.searchsorted(np.sort(pit), grid, side="right") / n,
                   reference="Even spread", x_title="Rank among generated values", y_title="Cumulative share")
        ks, _ = uniform_distances(pit)
        st.caption(f"The largest gap from the even-spread line is {ks:.4f} (PIT KS). "
                   "Agreement here is one check. Use the model comparison page to judge the 32 measurements jointly.")
