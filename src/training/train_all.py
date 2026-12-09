"""Train fresh Phase 2 models on the prepared inner training partitions."""

from __future__ import annotations

import argparse
import platform
import time

import joblib
import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import DataLoader

from src.data.dataset import TabularConditionalDataset
from src.data.feature_split import read_json, read_partition, sha256, write_json
from src.inference.predict import (
    AVAILABLE_MODEL_NAMES, POINT_MODELS, binding, build_model, load_preprocessor,
    resolve_selection, run_paths,
)
from src.utils.config import load_yaml_config, resolve_path
from src.utils.seed import get_device, set_seed

VALIDATION = {
    "vae": "Reconstruction MSE plus binary BCE and fixed-weight KL",
    "gan": "Two-draw energy score in model units",
    "wgan": "Two-draw energy score in model units",
    "unet_diffusion": "Noise-prediction MSE",
    "stable_diffusion": "Autoencoder reconstruction, then latent noise-prediction MSE",
    "baseline_mlp": "Numeric MSE plus binary BCE",
}
PILOT_ROWS = 1536


def constructor_config(name, prep, profile_name, profile, models_cfg, train_cfg, seed, pilot):
    dims = {"x_dim": prep.x_dim + 1, "w_num_dim": prep.w_num_dim, "w_bin_dim": prep.w_bin_dim}
    optimizer = train_cfg["optimizers"]
    common = {"epochs": profile["epochs"]}
    early = {"patience": profile["early_stopping_patience"]}
    clip = {"grad_clip": profile["gradient_clip_norm"]}
    if name == "baseline_empirical":
        return {}
    if name in ("baseline_mean", "baseline_median"):
        return {"w_num_dim": prep.w_num_dim, "w_bin_dim": prep.w_bin_dim, "strategy": name[9:]}
    if name == "baseline_random_forest":
        options = models_cfg["models"]["baselines"]["random_forest"].copy()
        if pilot:
            options["n_estimators"] = 3
        return {**{k: v for k, v in dims.items() if k != "x_dim"}, **options, "seed": seed}
    if name == "baseline_mlp":
        return {**dims, **models_cfg["models"]["baselines"]["mlp"], **optimizer["mlp_baseline"], **common, **early}
    architecture = models_cfg["models"][name][profile_name].copy()
    cfg = {**dims, **architecture, **optimizer[name], **common}
    if name == "vae":
        cfg.update(early, **clip, lr_patience=profile["lr_scheduler_patience"], lr_factor=profile["lr_scheduler_factor"])
    elif name == "gan":
        cfg.update(clip)
    elif name == "wgan":
        cfg.pop("dropout", None)
    elif name == "unet_diffusion":
        cfg.update(early, **clip)
    elif name == "stable_diffusion":
        cfg.update(early, **clip)
        cfg["ae_epochs"] = cfg.pop("autoencoder_epochs")
        cfg["ae_lr"] = cfg.pop("autoencoder_lr")
    if name in ("unet_diffusion", "stable_diffusion") and pilot:
        cfg.update(num_timesteps=8, ddim_steps=4, sampling_method="ddim")
        if name == "stable_diffusion":
            cfg["ae_epochs"] = 1
    return cfg


def loaders(split_path, prep, batch_size, seed, pilot, workers, pin):
    datasets = []
    for partition in ("train", "val"):
        x, y, w, _ = read_partition(split_path, partition)
        arrays = tuple(np.load(split_path / "processed" / f"{kind}_{partition}.npy") for kind in ("C", "W"))
        if (not np.array_equal(arrays[0], prep.condition(x, y))
                or not np.array_equal(arrays[1], prep.transform_W(w))):
            raise ValueError(f"Processed arrays do not align with {partition} in {split_path}")
        if pilot:
            arrays = tuple(array[:PILOT_ROWS] for array in arrays)
            w = w.iloc[:PILOT_ROWS]
        datasets.append((TabularConditionalDataset(*arrays), w.to_numpy(dtype=np.float32)))
    train, raw_train = datasets[0]
    val, _ = datasets[1]
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=pin,
                   generator=torch.Generator().manual_seed(seed), drop_last=len(train) % batch_size == 1),
        DataLoader(val, batch_size=batch_size, num_workers=workers, pin_memory=pin),
        raw_train,
    )


def train_run(name, split_id, profile_name, training_cfg, models_cfg, *, epochs=None, batch_size=None,
              autoencoder_epochs=None, pilot=False, resume=False, device_pref=None):
    split_path, model_root, _ = run_paths(split_id, pilot)
    prep, split = load_preprocessor(split_path)
    destination = model_root / name
    general = training_cfg["general"]
    profile = training_cfg["profiles"][profile_name].copy()
    if pilot:
        profile.update(epochs=1, batch_size=256)
    if epochs is not None:
        profile["epochs"] = epochs
    if batch_size is not None:
        profile["batch_size"] = batch_size
    seed = int(general["seed"]) + split["seed"]
    device = get_device(device_pref or general["device"])
    config = constructor_config(name, prep, profile_name, profile, models_cfg, training_cfg, seed, pilot)
    if autoencoder_epochs is not None and name == "stable_diffusion":
        config["ae_epochs"] = autoencoder_epochs
    run = {
        **binding(split), "model": name, "profile": profile_name, "seed": seed, "pilot": pilot,
        "configuration": config, "preprocessor": str((split_path / "processed/preprocessor.joblib").relative_to(resolve_path("."))),
        "batch_size": profile["batch_size"], "validation_objective": VALIDATION.get(name),
        "class": "point" if name in POINT_MODELS else "stochastic",
    }
    if pilot:
        run["row_limit_per_partition"] = PILOT_ROWS
    manifest = destination / "run.json"
    if resume and manifest.exists():
        saved = read_json(manifest)
        if all(saved.get(key) == value for key, value in run.items()) and saved.get("status") == "trained":
            if all((destination / file).exists() and sha256(destination / file) == digest
                   for file, digest in saved["artifact_hashes"].items()):
                print(f"Already trained {split_id} {name}", flush=True)
                return
    destination.mkdir(parents=True, exist_ok=True)
    write_json(manifest, {**run, "status": "training"})
    set_seed(seed)
    started = time.perf_counter()
    try:
        train, val, raw_train = loaders(split_path, prep, profile["batch_size"], seed, pilot,
                                        general["num_workers"], general["pin_memory"] and device.type == "cuda")
        model = build_model(name, config, device)
        if name == "baseline_empirical":
            y = train.dataset.x[:, -1].numpy()
            joblib.dump({int(c): raw_train[y == c] for c in (0, 1)}, destination / "model.joblib", compress=3)
        elif name in ("baseline_mean", "baseline_median"):
            model.train(train)
            model.save(destination)
        elif name == "baseline_random_forest":
            model.train((train.dataset.x.numpy(), train.dataset.w.numpy()))
            model.save(destination)
        else:
            model.train(train, val)
            model.save(destination)
        paths = [p for p in destination.iterdir() if p.suffix in (".pt", ".joblib")]
        run.update(
            status="trained", runtime_seconds=time.perf_counter() - started,
            hardware={"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      "gpu_vram_bytes": torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None,
                      "pytorch": str(torch.__version__), "cuda": torch.version.cuda, "os": platform.platform(),
                      "cpu_threads": torch.get_num_threads()},
            artifact_hashes={p.name: sha256(p) for p in paths},
        )
        write_json(manifest, run)
        print(f"Trained {split_id} {name} in {run['runtime_seconds']:.1f}s", flush=True)
    except Exception as error:
        write_json(manifest, {**run, "status": "failed", "error": repr(error), "runtime_seconds": time.perf_counter() - started})
        raise


def main(default_models=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["phase2"], default="phase2")
    parser.add_argument("--splits", nargs="+", default=["all"])
    parser.add_argument("--models", nargs="+", choices=AVAILABLE_MODEL_NAMES, default=default_models or AVAILABLE_MODEL_NAMES)
    parser.add_argument("--profile", choices=["lightweight", "full"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--autoencoder-epochs", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_size is not None and args.batch_size < 2:
        parser.error("--batch-size must be at least two")
    if args.autoencoder_epochs is not None and args.autoencoder_epochs < 1:
        parser.error("--autoencoder-epochs must be positive")
    training = load_yaml_config("configs/training.yaml")
    models = load_yaml_config("configs/models.yaml")
    torch.set_num_threads(training["phase2"]["cpu_threads"])
    splits = resolve_selection(args.splits)
    if args.pilot and args.splits == ["all"]:
        splits = splits[:1]
    for name in args.models:
        for split in splits:
            _, model_root, _ = run_paths(split, args.pilot)
            model_root.mkdir(parents=True, exist_ok=True)
            with FileLock(model_root / f".{name}.lock"):
                train_run(name, split, args.profile or training["active_profile"], training, models,
                          epochs=args.epochs, batch_size=args.batch_size, autoencoder_epochs=args.autoencoder_epochs,
                          pilot=args.pilot, resume=args.resume, device_pref=args.device)


if __name__ == "__main__":
    main()
