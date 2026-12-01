"""Configuration loading utilities."""

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the root directory of the repository."""
    return Path(__file__).resolve().parents[2]


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary.

    Args:
        path: Path to the YAML file, either absolute or relative to project root.

    Returns:
        Parsed YAML configuration dictionary.
    """
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = get_project_root() / config_path
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_all_configs(
    data_cfg_path: str | Path = "configs/data.yaml",
    training_cfg_path: str | Path = "configs/training.yaml",
    models_cfg_path: str | Path = "configs/models.yaml",
) -> dict[str, dict[str, Any]]:
    """Load data, training, and models YAML configurations.

    Args:
        data_cfg_path: Path to data configuration YAML.
        training_cfg_path: Path to training configuration YAML.
        models_cfg_path: Path to models configuration YAML.

    Returns:
        Dictionary with keys ``data``, ``training``, and ``models``.
    """
    return {
        "data": load_yaml_config(data_cfg_path),
        "training": load_yaml_config(training_cfg_path),
        "models": load_yaml_config(models_cfg_path),
    }


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root if not already absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    return get_project_root() / p
