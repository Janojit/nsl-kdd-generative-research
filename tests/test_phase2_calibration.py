"""Conditional calibration estimators, evaluation gate, and split aggregation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.calibration import (
    brier_score, empirical_crps, energy_pairs, energy_score, interval_statistics, randomized_pit,
    row_statistics, uniform_distances,
)
from src.evaluation.evaluate import aggregate_metrics, categories, evaluate_run


def test_ranks_with_no_partial_and_all_ties():
    draws = np.array([[0, 1, 2], [0, 1, 1], [1, 1, 1]], dtype=float)[..., None]
    obs = np.array([[1.5], [1], [1]])
    l, e, r, u = randomized_pit(draws, obs, np.random.default_rng(2))
    assert l.ravel().tolist() == [2, 1, 0]
    assert e.ravel().tolist() == [0, 2, 3]
    assert np.all((r >= l) & (r <= l+e))
    assert np.all(np.floor(4*u) == r)
    assert uniform_distances(np.array([0.5])) == (0.5, 0.25)


@pytest.mark.parametrize("discrete", [False, True])
def test_synthetic_calibration_and_miscalibration(discrete):
    rng = np.random.default_rng(42)
    ensemble = rng.normal(size=(5000, 100, 1))
    observed = rng.normal(size=(5000, 1))
    if discrete:
        ensemble, observed = ensemble.round(), observed.round()
    u = randomized_pit(ensemble, observed, rng)[-1]
    assert uniform_distances(u)[0][0] < 0.03
    biased = randomized_pit(ensemble + 2, observed, rng)[-1]
    underdispersed = randomized_pit(ensemble * 0.15, observed, rng)[-1]
    assert uniform_distances(biased)[0][0] > 0.2
    assert uniform_distances(underdispersed)[0][0] > 0.12


def test_proper_scores_and_chunked_equivalence():
    samples = np.array([[[0.0], [2.0]]])
    observed = np.array([[1.0]])
    assert empirical_crps(samples, observed).item() == 0.5
    assert energy_score(samples, observed, np.array([1.0])).item() == 0.5
    coverage, width, score = interval_statistics(np.array([0.0]), np.array([1.0]), np.array([2.0]))
    assert not coverage.item() and width.item() == 1 and score.item() == pytest.approx(21)
    probability = np.array([0, 0, 1, 1]).mean()
    assert brier_score(np.array([probability, 0]), np.array([1, 0])) == 0.125
    rng = np.random.default_rng(4)
    draws, obs, scale = rng.normal(size=(20, 10, 3)), rng.normal(size=(20, 3)), np.ones(3)
    pairs = energy_pairs(10, 8, 3)
    full = row_statistics(draws, obs, scale, pairs, rng)
    blocks = [row_statistics(draws[a:b], obs[a:b], scale, pairs, rng) for a, b in ((0, 4), (4, 20))]
    for metric in ("L", "E", "mean", "crps", "energy", "covered90", "width90", "interval_score90"):
        assert np.allclose(full[metric], np.concatenate([block[metric] for block in blocks]))


def test_reject_small_final_and_aggregate_missing():
    with pytest.raises(ValueError, match="at least 100"):
        evaluate_run("vae", "split_01", {}, 99)
    y = np.array([0, 1, 1, 0])
    x = pd.DataFrame({"duration": [0, 0, 1, 2], "protocol_type": ["tcp", "udp", "tcp", "udp"]})
    groups = categories(y, x, [1])
    assert groups["normal"].sum() + groups["attack"].sum() == groups["overall"].sum()
    splits = [f"split_{i:02d}" for i in range(1, 6)]
    metrics = pd.DataFrame([
        {"model": model, "class_group": "overall", "feature": "hot", "metric": "r2",
         "predictor_type": "stochastic", "split_id": split, "value": i}
        for model in ("vae", "gan") for i, split in enumerate(splits) if model == "vae" or i < 2
    ])
    table = aggregate_metrics(metrics, splits).set_index("model")
    assert table.loc["vae", "mean"] == 2 and table.loc["vae", "n_completed"] == 5
    assert table.loc["vae", "std"] == pytest.approx(np.std(np.arange(5), ddof=1))
    assert table.loc["gan", "n_completed"] == 2 and np.isnan(table.loc["gan", "split_05"])
    code = Path("ui/app.py").read_text()
    assert "downstream_classifier" not in code
