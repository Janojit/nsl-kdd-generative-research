"""Evaluate complete Phase 2 holdouts and aggregate matched split metrics."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import os
import time

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

from src.data.feature_split import BINARY, RATES, W_FEATURES, fingerprint, read_json, read_partition, write_json
from src.evaluation.calibration import (
    COVERAGE_LEVELS, brier_score, energy_pairs, energy_score, row_statistics, uniform_distances,
)
from src.inference.predict import (
    AVAILABLE_MODEL_NAMES, POINT_MODELS, is_model_available, load_trained_model, resolve_selection, run_paths,
)
from src.utils.config import load_yaml_config

CLASSES = ("overall", "normal", "attack")
PIT_POINTS = np.linspace(0, 1, 101)
BINARY_MASK = np.isin(W_FEATURES, BINARY)
RATE_MASK = np.isin(W_FEATURES, RATES)
GRID = np.where(RATE_MASK, 100, 1)


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def categories(y, x, cuts):
    duration = x.duration.to_numpy()
    levels = {"overall": np.ones(len(y), dtype=bool), "normal": y == 0, "attack": y == 1}
    strata = {f"protocol={p}": x.protocol_type.to_numpy() == p for p in sorted(x.protocol_type.unique())}
    strata["duration=0"] = duration == 0
    bounds = [0, *cuts, np.inf]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        strata[f"duration=({lo:g},{hi:g}]"] = (duration > lo) & (duration <= hi)
    levels.update(strata)
    levels.update({f"{group}/{name}": mask & levels[group] for name, mask in strata.items()
                   for group in ("normal", "attack")})
    return levels


def is_current_final(root, split_id, model, target_draws=None):
    path = root / "manifests" / split_id / f"{model}.json"
    if not path.exists() or not is_model_available(model, split_id):
        return False
    record = read_json(path)
    split_path, model_path, _ = run_paths(split_id)
    training = read_json(model_path / model / "run.json")
    split = read_json(split_path / "manifest.json")
    return (record["status"] == "complete" and not record["pilot"]
            and record["n_test_rows"] == split["partitions"]["test"]["n_rows"]
            and (model in POINT_MODELS or record["n_draws"] >= 100)
            and (target_draws is None or model in POINT_MODELS or record["n_draws"] == target_draws)
            and record["training"] == training and record["preprocessor_hash"] == split["preprocessor_hash"])


def benchmark_sampler(model, split_path, cfg):
    x, y, w, _ = read_partition(split_path, "val")
    count = min(len(x), cfg["diffusion_validation_rows"])
    ids = np.random.default_rng(cfg["sampling_seed"]).choice(len(x), count, replace=False)
    c = model.preprocessor.condition(x.iloc[ids], y[ids])
    truth = w.iloc[ids].to_numpy(dtype=np.float32)
    draw_count = cfg["diffusion_validation_draws"]
    pairs = energy_pairs(draw_count, cfg["energy_pairs"], cfg["pair_seed"])
    candidates = [("ddpm", model.model.num_timesteps)] + [
        ("ddim", step) for step in cfg["diffusion_ddim_candidates"] if 1 < step < model.model.num_timesteps
    ]
    results = []
    for method, steps in candidates:
        model.model.sampling_method = method
        if method == "ddim":
            model.model.ddim_steps = steps
        started = time.perf_counter()
        samples, _ = model.sample(c, draw_count, cfg["sampling_seed"], cfg["draw_chunk"], cfg["inference_batch"])
        score = float(energy_score(samples, truth, model.preprocessor.raw_scale, pairs).mean())
        results.append({"method": method, "steps": steps, "seconds": time.perf_counter() - started,
                        "energy_score": score, "n_rows": count, "n_draws": draw_count})
    # Pick the fastest candidate within 5% of the best validation score.
    limit = 1.05 * min(record["energy_score"] for record in results)
    chosen = min((record for record in results if record["energy_score"] <= limit), key=lambda row: row["seconds"])
    model.model.sampling_method = chosen["method"]
    if chosen["method"] == "ddim":
        model.model.ddim_steps = chosen["steps"]
    return chosen, results


def marginal_chunk(samples, y, size):
    """Exact histograms on the documented count/rate support and Pearson sufficient statistics."""
    codes = np.rint(samples * GRID).astype(np.int32)
    hist = np.zeros((3, len(W_FEATURES), size), dtype=np.int64)
    moments = np.zeros((3, len(W_FEATURES) + 1, len(W_FEATURES) + 1), dtype=np.float64)
    for i, label in enumerate((None, 0, 1)):
        mask = slice(None) if label is None else y == label
        subset = codes[mask].reshape(-1, len(W_FEATURES))
        x = np.empty((len(subset), len(W_FEATURES) + 1), dtype=np.float64)
        x[:, 0] = 1
        x[:, 1:] = subset / GRID
        for j in range(len(W_FEATURES)):
            hist[i, j] = np.bincount(subset[:, j], minlength=size)
        moments[i] = x.T @ x
    return hist, moments


def correlation(moments):
    n = moments[0, 0]
    cov = moments[1:, 1:] / n - np.outer(moments[0, 1:] / n, moments[0, 1:] / n)
    sd = np.sqrt(np.maximum(cov.diagonal(), 0))
    norms = np.outer(sd, sd)
    return np.divide(cov, norms, out=np.full_like(cov, np.nan), where=norms > 0)


def marginal_metrics(actual, generated):
    a = actual / actual.sum(axis=1, keepdims=True)
    g = generated / generated.sum(axis=1, keepdims=True)
    diff = np.abs(np.cumsum(a - g, axis=1))
    support = np.arange(a.shape[1]) / GRID[:, None]
    ma, mg = (a * support).sum(axis=1), (g * support).sum(axis=1)
    return {
        "marginal_ks": diff.max(axis=1),
        "marginal_w1": diff[:, :-1].sum(axis=1) / GRID,
        "marginal_actual_mean": ma, "marginal_generated_mean": mg,
        "marginal_actual_variance": (a * (support - ma[:, None]) ** 2).sum(axis=1),
        "marginal_generated_variance": (g * (support - mg[:, None]) ** 2).sum(axis=1),
    }


def describe_rows(rows, observed, x, y, prep, generated, gen_moments, cfg, stochastic):
    levels = categories(y, x, prep.duration_cuts)
    constant = prep.raw_scale == 0
    data, curves, corr = [], [], []
    if stochastic:
        actual, act_moments = marginal_chunk(observed[:, None], y, generated.shape[-1])
    for group, keep in levels.items():
        n = int(keep.sum())
        sparse = n < cfg["sparse_group_size"]
        if n == 0 or (not stochastic and group not in CLASSES):
            continue
        point = rows["mean"][keep]
        truth = observed[keep]

        def row(feature, metric, value, train_constant=False):
            data.append({"class_group": group, "feature": feature, "metric": metric,
                         "value": float(value), "n_rows": n, "train_constant": bool(train_constant),
                         "sparse": bool(sparse)})

        squared = (point - truth) ** 2
        mse = squared.mean(axis=0, dtype=np.float64)
        variance = truth.var(axis=0, dtype=np.float64)
        r2 = 1 - np.divide(mse, variance, out=np.full_like(mse, np.nan), where=variance > 0)
        scores = {"rmse": np.sqrt(mse), "mae": np.abs(point-truth).mean(axis=0), "mse": mse, "r2": r2}
        brier = np.full(len(W_FEATURES), np.nan)
        brier[BINARY_MASK] = brier_score(point[:, BINARY_MASK], truth[:, BINARY_MASK])
        scores["brier"] = brier
        if stochastic:
            pit = rows["pit"][keep]
            pit_ks, pit_w1 = uniform_distances(pit)
            coverage = rows["covered90"][keep].mean(axis=0)
            crps = np.where(BINARY_MASK, np.nan, rows["crps"][keep].mean(axis=0))
            denom = np.where(constant, np.nan, prep.raw_scale)
            scores.update({
                "pit_ks": pit_ks, "pit_w1": pit_w1, "crps": crps, "crps_normalized": crps / denom,
                "coverage90": coverage, "coverage90_error": coverage - 0.90,
                "coverage90_abs_error": np.abs(coverage - 0.90),
                "width90_mean": rows["width90"][keep].mean(axis=0),
                "width90_normalized": rows["width90"][keep].mean(axis=0) / denom,
                "width90_median": np.median(rows["width90"][keep], axis=0),
                "interval_score90": rows["interval_score90"][keep].mean(axis=0),
                "interval_score90_normalized": rows["interval_score90"][keep].mean(axis=0) / denom,
            })
            group_coverage = {level: rows[f"covered{level}"][keep].mean(axis=0) for level in COVERAGE_LEVELS}
            row("__joint__", "energy_score", rows["energy"][keep].mean())
            if group in CLASSES:
                k = CLASSES.index(group)
                scores.update(marginal_metrics(actual[k], generated[k]))
                a, g = correlation(act_moments[k]), correlation(gen_moments[k])
                diff = np.abs(a - g)[np.triu_indices(len(W_FEATURES), k=1)]
                if np.isfinite(diff).any():
                    row("__joint__", "marginal_correlation_mae", np.nanmean(diff))
                for j, l in combinations(range(len(W_FEATURES)), 2):
                    corr.append((group, W_FEATURES[j], W_FEATURES[l], a[j, l], g[j, l], n))
        for metric, values in scores.items():
            for j, name in enumerate(W_FEATURES):
                if (metric in ("crps", "crps_normalized") and BINARY_MASK[j]) or (metric == "brier" and not BINARY_MASK[j]):
                    continue
                row(name, metric, values[j], constant[j])
            applicable = ~constant & np.isfinite(values)
            if applicable.any() and metric not in ("mse", "mae", "rmse", "width90_mean", "width90_median",
                                                     "interval_score90", "crps", "marginal_w1"):
                if not metric.startswith("marginal_") or metric == "marginal_ks":
                    row("__macro__", metric, values[applicable].mean())
        if stochastic:
            for j, name in enumerate(W_FEATURES):
                if group not in CLASSES:
                    continue  # Stratum-specific scores and PIT arrays remain available.
                hist, edges = np.histogram(pit[:, j], bins=cfg["histogram_bins"], range=(0, 1))
                cdf = np.searchsorted(np.sort(pit[:, j]), PIT_POINTS, side="right") / n
                curves.extend((group, name, "pit_histogram", t, count/n, count)
                              for t, count in zip((edges[:-1] + edges[1:]) / 2, hist))
                curves.extend((group, name, "pit_cdf", t, v, n) for t, v in zip(PIT_POINTS, cdf))
                curves.extend((group, name, "coverage", level/100, coverage[j], n)
                              for level, coverage in group_coverage.items())
                if BINARY_MASK[j]:
                    bins = np.minimum((point[:, j] * cfg["reliability_bins"]).astype(int), cfg["reliability_bins"] - 1)
                    for bin_id in np.unique(bins):
                        mask = bins == bin_id
                        curves.append((group, name, "reliability", point[mask, j].mean(), truth[mask, j].mean(), int(mask.sum())))
    metrics = pd.DataFrame(data)
    normal_attack = metrics[metrics.class_group.isin(("normal", "attack"))]
    balanced = normal_attack.groupby(["feature", "metric"], as_index=False).agg(
        value=("value", "mean"), n_defined=("value", "count"), n_rows=("n_rows", "sum"),
        train_constant=("train_constant", "first"), sparse=("sparse", "max"),
    )
    balanced.loc[balanced.n_defined != 2, "value"] = np.nan
    balanced["class_group"] = "class_balanced"
    metrics = pd.concat([metrics, balanced.drop(columns="n_defined")], ignore_index=True)
    return (metrics, pd.DataFrame(curves, columns=["class_group", "feature", "curve", "x", "y", "count"]),
            pd.DataFrame(corr, columns=["class_group", "feature_a", "feature_b", "actual", "generated", "n_rows"]))


def evaluate_run(name, split_id, cfg, num_samples, pilot=False, resume=False, device="auto"):
    if num_samples < 1 or (not pilot and num_samples < 100):
        raise ValueError("Final stochastic evaluation requires at least 100 draws per row.")
    started = time.perf_counter()
    split_path, _, root = run_paths(split_id, pilot)
    plan_path = root / "manifests" / split_id / f"{name}.json"
    out = root / "metrics" / split_id / name
    loaded = load_trained_model(name, split_id, device, pilot, evaluated_sampler=False)
    prep = loaded.preprocessor
    x, y, w, _ = read_partition(split_path, "test")
    if pilot:
        x, y, w = x.iloc[:128], y[:128], w.iloc[:128]
    observed = w.to_numpy(dtype=np.float32)
    c = prep.condition(x, y)
    m = num_samples if loaded.stochastic else 1
    identity = {
        "version": "phase2", "model": name, "split_id": split_id, "pilot": pilot,
        "n_test_rows": len(x), "test_rows": fingerprint(x.index.tolist()), "n_draws": m,
        "parameters": cfg, "training": loaded.run, "preprocessor_hash": loaded.run["preprocessor_hash"],
        "device": str(loaded.device),
    }
    key = fingerprint(identity)
    previous = read_json(plan_path) if resume and plan_path.exists() else {}
    if (previous.get("identity") == key and previous.get("status") == ("pilot" if pilot else "complete")
            and (out / "metrics.csv").exists()):
        print(f"Already evaluated {split_id} {name}", flush=True)
        return
    sampler = {}
    if name in ("unet_diffusion", "stable_diffusion"):
        if previous.get("identity") == key and previous.get("sampler"):
            sampler = previous["sampler"]
            loaded.model.sampling_method = sampler["selected"]["method"]
            if loaded.model.sampling_method == "ddim":
                loaded.model.ddim_steps = sampler["selected"]["steps"]
        elif pilot:
            sampler = {"selected": {"method": loaded.model.sampling_method, "steps": loaded.model.ddim_steps}}
        else:
            chosen, tested = benchmark_sampler(loaded, split_path, cfg)
            sampler = {"selected": chosen, "validation_benchmarks": tested}
    plan = {**identity, "identity": key, "sampler": sampler, "status": "running"}
    write_json(plan_path, plan)
    chunks = out / "chunks" / key[:16]
    chunks.mkdir(parents=True, exist_ok=True)
    pairs = energy_pairs(m, cfg["energy_pairs"], cfg["pair_seed"]) if m > 1 else None
    # The support size uses held-out observed extrema only for the diagnostic histogram.
    bound = max(int(np.rint(observed * GRID).max()),
                max(round(prep.w_train_maxs.get(name, 1) * grid) for name, grid in zip(W_FEATURES, GRID)))
    size = bound + 1
    hist = np.zeros((3, len(W_FEATURES), size), dtype=np.int64)
    gen_moments = np.zeros((3, len(W_FEATURES) + 1, len(W_FEATURES) + 1), dtype=np.float64)
    invalid = np.zeros(len(W_FEATURES), dtype=np.int64)
    row_blocks = []
    for start in range(0, len(x), cfg["connection_chunk"]):
        end = min(start + cfg["connection_chunk"], len(x))
        path = chunks / f"{start:07}.npz"
        if not resume or not path.exists():
            samples, invalid_count = loaded.sample(c[start:end], m, [cfg["sampling_seed"], start],
                                                   cfg["draw_chunk"], cfg["inference_batch"])
            if loaded.stochastic:
                result = row_statistics(samples, observed[start:end], prep.raw_scale, pairs,
                                        np.random.default_rng([cfg["pit_seed"], start]))
                block_hist, block_moments = marginal_chunk(samples, y[start:end], size)
                # Keep only nonzero histogram entries on disk.
                coordinates = np.nonzero(block_hist)
                result.update(hist_coordinates=np.stack(coordinates), hist_counts=block_hist[coordinates],
                              moments=block_moments)
            else:
                result = {"mean": samples[:, 0]}
            save_npz(path, **result, invalid=invalid_count)
        with np.load(path) as contents:
            part = dict(contents)
        invalid += part.pop("invalid")
        if loaded.stochastic:
            hist[tuple(part.pop("hist_coordinates"))] += part.pop("hist_counts")
            gen_moments += part.pop("moments")
        row_blocks.append(part)
    rows = {key: np.concatenate([part[key] for part in row_blocks]) for key in row_blocks[0]}
    save_npz(out / "row_summaries.npz", **rows, row_id=x.index.to_numpy(dtype=str))
    metrics, curves, correlations = describe_rows(rows, observed, x, y, prep, hist, gen_moments, cfg, loaded.stochastic)
    metrics = metrics.assign(model=name, split_id=split_id, n_draws=m, status="pilot" if pilot else "complete",
                             available=metrics.value.notna(),
                             predictor_type="stochastic" if loaded.stochastic else "point")
    metrics.to_csv(out / "metrics.csv", index=False)
    curves.to_csv(out / "curves.csv", index=False)
    correlations.to_csv(out / "correlations.csv", index=False)
    if loaded.stochastic:
        act_hist, _ = marginal_chunk(observed[:, None], y, size)
        save_npz(out / "marginal_histograms.npz", actual=act_hist, generated=hist, grid=GRID)
        if not pilot:
            from src.evaluation.phase2_plots import plot_calibration, plot_marginals

            plot = root / "plots" / split_id / name / "calibration.png"
            plot_calibration(curves, plot)
            plot_marginals(act_hist, hist, GRID, plot)
    plan.update(status="pilot" if pilot else "complete", runtime_seconds=time.perf_counter() - started,
                invalid_before_projection=dict(zip(W_FEATURES, invalid.tolist())))
    write_json(plan_path, plan)
    print(f"Evaluated {split_id} {name}: {len(x):,} rows × {m} in {plan['runtime_seconds']:.1f}s", flush=True)


def aggregate_metrics(metrics, split_ids):
    columns = ["model", "class_group", "feature", "metric", "predictor_type"]
    wide = metrics.pivot(index=columns, columns="split_id", values="value").reindex(columns=split_ids)
    wide["mean"] = wide[split_ids].mean(axis=1)
    wide["std"] = wide[split_ids].std(axis=1, ddof=1)
    wide["n_completed"] = wide[split_ids].count(axis=1)
    return wide.reset_index()


def aggregate(root: Path, split_ids, target_draws=100):
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".aggregate.lock"):
        _aggregate(root, split_ids, target_draws)


def _aggregate(root: Path, split_ids, target_draws):
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    models = []
    status = []
    for split in split_ids:
        _, model_root, _ = run_paths(split)
        for model in AVAILABLE_MODEL_NAMES:
            path = root / "metrics" / split / model / "metrics.csv"
            complete = path.exists() and is_current_final(root, split, model, target_draws)
            if complete:
                frame = pd.read_csv(path)
                frame["available"] = frame.value.notna()
                models.append(frame)
            run_file = model_root / model / "run.json"
            training_status = read_json(run_file)["status"] if run_file.exists() else "pending"
            history = model_root / model / "training_history.json"
            loss_path = root / "plots" / split / model / "training_loss.png"
            if (training_status == "trained" and history.exists()
                    and (not loss_path.exists() or history.stat().st_mtime > loss_path.stat().st_mtime)):
                from src.training.trainer import save_loss_plot

                save_loss_plot(read_json(history), f"{split} · {model} training", loss_path)
            status.append({"split_id": split, "model": model, "status": "complete" if complete else "pending",
                           "trained": training_status == "trained", "training_status": training_status})
    write_json(results / "evaluation_summary.json",
               {"version": "phase2", "split_ids": split_ids, "n_draws": target_draws, "runs": status})
    if not models:
        return
    metrics = pd.concat(models, ignore_index=True)
    metrics.to_csv(results / "per_feature_metrics.csv", index=False)
    split_metrics = metrics[metrics.feature.str.startswith("__")]
    split_metrics.to_csv(results / "per_split_metrics.csv", index=False)
    aggregates = aggregate_metrics(metrics, split_ids)
    aggregates.to_csv(results / "aggregated_metrics.csv", index=False)
    summary = aggregates[aggregates.feature.str.startswith("__")]
    summary[summary.class_group == "overall"].to_csv(results / "model_comparison.csv", index=False)
    summary[summary.class_group.isin(("normal", "attack", "class_balanced"))].to_csv(
        results / "classwise_comparison.csv", index=False)
    keys = ["split_id", "class_group", "feature", "metric", "n_draws"]
    empirical = split_metrics[split_metrics.model == "baseline_empirical"][keys + ["value"]]
    matched = split_metrics[(split_metrics.model != "baseline_empirical") & (split_metrics.predictor_type == "stochastic")]
    matched = matched.merge(empirical, on=keys, suffixes=("", "_empirical"))
    matched["paired_difference"] = matched.value - matched.value_empirical
    matched.to_csv(results / "paired_differences.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["phase2"], default="phase2")
    parser.add_argument("--splits", nargs="+", default=["all"])
    parser.add_argument("--models", nargs="+", choices=AVAILABLE_MODEL_NAMES, default=AVAILABLE_MODEL_NAMES)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-aggregation", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    settings = load_yaml_config("configs/training.yaml")["phase2"]
    cfg = settings["evaluation"].copy()
    batch_overrides = cfg.pop("inference_batch_overrides", {})
    n = args.num_samples if args.num_samples is not None else (8 if args.pilot else cfg["num_samples"])
    if n < (1 if args.pilot else 100):
        parser.error("Final evaluation uses at least 100 draws; --pilot uses isolated artifacts.")
    if args.aggregate_only:
        if args.pilot:
            parser.error("Pilot results cannot enter final aggregation.")
        ids = resolve_selection(["all"])
        aggregate(run_paths(ids[0])[2], ids, n)
        return
    torch.set_num_threads(settings["cpu_threads"])
    split_ids = resolve_selection(args.splits)
    if args.pilot and args.splits == ["all"]:
        split_ids = split_ids[:1]
    for model in args.models:
        for split in split_ids:
            if is_model_available(model, split, args.pilot):
                _, _, root = run_paths(split, args.pilot)
                locks = root / "manifests" / split
                locks.mkdir(parents=True, exist_ok=True)
                with FileLock(locks / f".{model}.lock"):
                    run_cfg = {**cfg, "inference_batch": batch_overrides.get(model, cfg["inference_batch"])}
                    evaluate_run(model, split, run_cfg, n, args.pilot, args.resume, args.device)
            else:
                print(f"Pending training: {split} {model}")
        if not args.pilot and not args.skip_aggregation:
            aggregate(run_paths(split_ids[0])[2], resolve_selection(["all"]), n)


if __name__ == "__main__":
    main()
