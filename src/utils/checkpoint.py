"""Checkpoint saving and loading helpers."""

import json
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    model_dir: str | Path,
    filename: str,
    state: dict[str, Any],
    model_config: dict[str, Any] | None = None,
    training_metadata: dict[str, Any] | None = None,
    history: dict[str, list[float]] | None = None,
) -> Path:
    """Save a PyTorch model checkpoint and associated metadata.

    Args:
        model_dir: Target directory for the model artifacts.
        filename: Checkpoint filename (e.g., ``best.pt`` or ``final.pt``).
        state: Dictionary containing model weights and optimizer state.
        model_config: Optional model architecture configuration to persist as JSON.
        training_metadata: Optional training metadata (epochs, seed, device, etc.).
        history: Optional training/validation loss history.

    Returns:
        Path to the saved checkpoint file.
    """
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir / filename
    torch.save(state, ckpt_path)

    if model_config is not None:
        with (out_dir / "model_config.json").open("w", encoding="utf-8") as f:
            json.dump(model_config, f, indent=2)

    if training_metadata is not None:
        with (out_dir / "training_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(training_metadata, f, indent=2)

    if history is not None:
        with (out_dir / "training_history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    return ckpt_path


def load_checkpoint(ckpt_path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a saved PyTorch checkpoint.

    Args:
        ckpt_path: Path to the ``.pt`` checkpoint file.
        map_location: Target device for tensor deserialization.

    Returns:
        Loaded checkpoint dictionary.
    """
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)
