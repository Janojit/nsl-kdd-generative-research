"""Static Phase 2 figures generated from saved evaluation summaries."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.feature_split import W_FEATURES


def plot_calibration(curves, path: Path):
    """Render the overall PIT histogram and empirical CDF for every W feature."""
    if curves.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    overall = curves[curves.class_group == "overall"]
    fig, axes = plt.subplots(8, 4, figsize=(14, 17), sharex=True, layout="constrained")
    for ax, feature in zip(axes.flat, W_FEATURES):
        bins = overall[(overall.feature == feature) & (overall.curve == "pit_histogram")]
        ax.bar(bins.x, bins.y, width=0.86 / len(bins), color="#17617c")
        ax.axhline(1 / len(bins), color="#2d3436", linestyle="--", linewidth=0.8)
        ax.set_title(feature, fontsize=8)
        ax.set_xlim(0, 1)
    fig.suptitle("Randomized PIT histograms · overall")
    fig.supxlabel("Randomized PIT")
    fig.supylabel("Frequency proportion")
    fig.savefig(path.with_name("pit_histograms.png"), dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(8, 4, figsize=(14, 17), sharex=True, sharey=True, layout="constrained")
    for ax, feature in zip(axes.flat, W_FEATURES):
        cdf = overall[(overall.feature == feature) & (overall.curve == "pit_cdf")]
        ax.plot(cdf.x, cdf.y, color="#17617c")
        ax.plot([0, 1], [0, 1], color="#2d3436", linestyle="--", linewidth=0.8)
        ax.set_title(feature, fontsize=8)
    fig.suptitle("Randomized PIT empirical CDFs · overall")
    fig.supxlabel("Randomized PIT")
    fig.supylabel("Cumulative proportion")
    fig.savefig(path.with_name("pit_cdfs.png"), dpi=130)
    plt.close(fig)


def plot_marginals(actual, generated, grid, path: Path):
    names = ["count", "logged_in", "same_srv_rate", "dst_host_srv_count"]
    fig, axes = plt.subplots(3, 4, figsize=(12, 7), layout="constrained")
    for row, (group, axis_row) in enumerate(zip(("Overall", "Normal", "Attack"), axes)):
        for name, ax in zip(names, axis_row):
            j = W_FEATURES.index(name)
            observed = actual[row, j]
            draws = generated[row, j]
            support = np.flatnonzero(observed + draws)
            ax.step(support / grid[j], np.cumsum(observed[support]) / observed.sum(), where="post", label="Observed")
            ax.step(support / grid[j], np.cumsum(draws[support]) / draws.sum(), where="post", label="Generated")
            ax.set_title(f"{group} · {name}", fontsize=9)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Pooled feature CDFs")
    fig.savefig(path.with_name("marginal_cdfs.png"), dpi=130)
    plt.close(fig)
