"""Finite-ensemble scores and descriptive conditional calibration diagnostics."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

COVERAGE_LEVELS = {50: (0.25, 0.75), 80: (0.10, 0.90), 90: (0.05, 0.95)}


def randomized_pit(samples, observed, rng):
    lower = (samples < observed[:, None]).sum(axis=1)
    equal = (samples == observed[:, None]).sum(axis=1)
    rank = lower + rng.integers(0, equal + 1)
    pit = (rank + rng.random(rank.shape)) / (samples.shape[1] + 1)
    return lower, equal, rank, pit


@lru_cache(maxsize=12)
def crps_weights(m):
    return (2 * np.arange(m, dtype=np.float64) + 1 - m) / m**2


def empirical_crps(samples, observed, *, sorted_samples=None):
    draws = np.sort(samples, axis=1) if sorted_samples is None else sorted_samples
    if draws.shape[1] == 1:
        return np.abs(draws[:, 0] - observed)
    dispersion = np.einsum("imj,m->ij", draws, crps_weights(draws.shape[1]), optimize=False)
    return np.abs(draws - observed[:, None]).mean(axis=1, dtype=np.float64) - dispersion


def uniform_distances(pit):
    """Exact KS and W1 distances from the empirical CDF to Uniform(0,1)."""
    values = np.sort(pit, axis=0)
    n = len(values)
    left = (np.arange(n) / n).reshape((-1,) + (1,) * (values.ndim - 1))
    right = left + 1 / n
    ks = np.maximum((right - values).max(axis=0), (values - left).max(axis=0))
    interior = (values >= left) & (values <= right)
    w1 = np.where(interior, ((values - left)**2 + (right - values)**2) / 2,
                  np.abs(values - (left + right) / 2) / n).sum(axis=0)
    return ks, w1


def interval_statistics(lower, upper, observed, nominal=0.90):
    covered = (lower <= observed) & (observed <= upper)
    width = upper - lower
    penalty = np.maximum(lower - observed, 0) + np.maximum(observed - upper, 0)
    return covered, width, width + penalty * (2 / (1 - nominal))


def brier_score(probability, observed):
    """Binary event score averaged over connections."""
    return np.square(probability - observed).mean(axis=0, dtype=np.float64)


def energy_pairs(draws, count, seed):
    """Sample ordered distinct draw indices with replacement, shared across models."""
    rng = np.random.default_rng(seed)
    first = rng.integers(draws, size=count)
    second = (first + rng.integers(1, draws, size=count)) % draws
    return first, second


def energy_score(samples, observed, scale, pairs=None):
    valid = scale > 0
    if not valid.any():
        return np.full(len(samples), np.nan)
    scaled = samples[..., valid] / scale[valid]
    truth = observed[:, None, valid] / scale[valid]
    first_term = np.linalg.norm(scaled - truth, axis=-1).mean(axis=1)
    m = samples.shape[1]
    if m == 1:
        return first_term
    if pairs is None:
        diff = scaled[:, :, None, :] - scaled[:, None, :, :]
        return first_term - 0.5 * np.linalg.norm(diff, axis=-1).mean(axis=(1, 2))
    i, j = pairs
    pair_term = np.linalg.norm(scaled[:, i] - scaled[:, j], axis=-1).mean(axis=1)
    return first_term - 0.5 * ((m - 1) / m) * pair_term


def row_statistics(samples, observed, scale, pairs, pit_rng):
    """All row scores in raw units except the train-standardized energy score."""
    lower, equal, rank, pit = randomized_pit(samples, observed, pit_rng)
    sorted_samples = np.sort(samples, axis=1)
    quantiles = sorted({q for endpoints in COVERAGE_LEVELS.values() for q in endpoints} | {0.5})
    bounds = dict(zip(quantiles, np.quantile(sorted_samples, quantiles, axis=1, method="linear")))
    result = {
        "L": lower.astype(np.int32), "E": equal.astype(np.int32), "R": rank.astype(np.int32), "pit": pit,
        "mean": samples.mean(axis=1, dtype=np.float64).astype(np.float32),
        "sd": samples.std(axis=1).astype(np.float32), "median": bounds[0.5].astype(np.float32),
        "crps": empirical_crps(samples, observed, sorted_samples=sorted_samples).astype(np.float32),
        "energy": energy_score(samples, observed, scale, pairs).astype(np.float32),
        "lower90": bounds[0.05].astype(np.float32), "upper90": bounds[0.95].astype(np.float32),
    }
    for nominal, (lo, hi) in COVERAGE_LEVELS.items():
        covered, width, score = interval_statistics(bounds[lo], bounds[hi], observed, nominal / 100)
        result[f"covered{nominal}"] = covered
        if nominal == 90:
            result["width90"] = width.astype(np.float32)
            result["interval_score90"] = score.astype(np.float32)
    return result
