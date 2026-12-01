"""Shared training utilities: data loading, device setup, and loss curve plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import create_train_val_loaders
from src.data.preprocessing import TabularPreprocessor
from src.utils.config import load_all_configs, resolve_path
from src.utils.seed import get_device, set_seed


def prepare_training_context(
    seed_override: int | None = None,
) -> dict[str, Any]:
    """Load configs, preprocessor, arrays, DataLoaders, and compute device."""
    cfgs = load_all_configs()
    data_cfg = cfgs["data"]
    train_cfg = cfgs["training"]
    models_cfg = cfgs["models"]

    profile_name = train_cfg["active_profile"]
    profile = train_cfg["profiles"][profile_name]
    seed = seed_override if seed_override is not None else train_cfg["general"]["seed"]
    set_seed(seed)
    device = get_device(train_cfg["general"]["device"])

    processed_dir = resolve_path(data_cfg["outputs"]["processed_dir"])
    preprocessor = TabularPreprocessor.load(resolve_path(data_cfg["outputs"]["preprocessor_path"]))
    x_train = np.load(processed_dir / "X_train.npy")
    w_train = np.load(processed_dir / "W_train.npy")
    x_test = np.load(processed_dir / "X_test.npy")
    w_test = np.load(processed_dir / "W_test.npy")

    train_loader, val_loader, train_idx, val_idx = create_train_val_loaders(
        x_train=x_train,
        w_train=w_train,
        validation_split=data_cfg["preprocessing"]["validation_split"],
        batch_size=profile["batch_size"],
        seed=seed,
        num_workers=train_cfg["general"]["num_workers"],
        pin_memory=bool(train_cfg["general"]["pin_memory"] and device.type == "cuda"),
    )

    return {
        "cfgs": cfgs,
        "data_cfg": data_cfg,
        "train_cfg": train_cfg,
        "models_cfg": models_cfg,
        "profile_name": profile_name,
        "profile": profile,
        "seed": seed,
        "device": device,
        "preprocessor": preprocessor,
        "x_train": x_train,
        "w_train": w_train,
        "x_test": x_test,
        "w_test": w_test,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "checkpoints_dir": resolve_path(train_cfg["general"]["checkpoints_dir"]),
        "experiments_dir": resolve_path(train_cfg["general"]["experiments_dir"]),
    }


def save_loss_plot(history: dict[str, list[float]], title: str, out_path: str | Path) -> Path:
    """Save a training/validation loss curve plot to disk."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, values in history.items():
        if values:
            ax.plot(range(1, len(values) + 1), values, label=key)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
