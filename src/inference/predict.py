"""Inference module for loading trained models and generating W from X without retraining."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocessing import TabularPreprocessor
from src.models.base import BaseConditionalGenerator
from src.models.baselines import (
    MeanMedianBaseline,
    MultiOutputMLPBaseline,
    RandomForestBaseline,
)
from src.models.gan import ConditionalGAN
from src.models.stable_diffusion import StableTabularLatentDiffusion
from src.models.unet_diffusion import UNetConditionalDiffusion
from src.models.vae import ConditionalVAE
from src.models.wgan import ConditionalWGANGP
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_all_configs, resolve_path
from src.utils.seed import get_device

AVAILABLE_MODEL_NAMES: list[str] = [
    "vae",
    "gan",
    "wgan",
    "unet_diffusion",
    "stable_diffusion",
    "baseline_random_forest",
    "baseline_mlp",
    "baseline_mean",
    "baseline_median",
]

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "vae": "Conditional VAE",
    "gan": "Conditional GAN",
    "wgan": "Conditional WGAN-GP",
    "unet_diffusion": "U-Net Conditional Diffusion",
    "stable_diffusion": "Latent Diffusion (SD-Inspired)",
    "baseline_random_forest": "Baseline: Random Forest",
    "baseline_mlp": "Baseline: Multi-Output MLP",
    "baseline_mean": "Baseline: Mean Imputation",
    "baseline_median": "Baseline: Median Imputation",
}


def is_model_available(model_name: str, checkpoints_dir: str | Path | None = None) -> bool:
    """Check whether a trained checkpoint exists on disk for ``model_name``."""
    base = Path(checkpoints_dir) if checkpoints_dir else resolve_path("models")
    model_dir = base / model_name
    return (model_dir / "best.pt").exists() or (model_dir / "model.joblib").exists()


def load_trained_model(
    model_name: str,
    checkpoints_dir: str | Path | None = None,
    device_pref: str = "auto",
) -> BaseConditionalGenerator:
    """Load a trained model from disk without retraining."""
    base = Path(checkpoints_dir) if checkpoints_dir else resolve_path("models")
    model_dir = base / model_name
    if not is_model_available(model_name, base):
        raise FileNotFoundError(
            f"Checkpoint for '{model_name}' not found in {model_dir}. "
            f"Please train the model first."
        )

    device = get_device(device_pref)

    if model_name in ("baseline_mean", "baseline_median"):
        return MeanMedianBaseline(0, 0).load(model_dir)
    if model_name == "baseline_random_forest":
        return RandomForestBaseline(0, 0).load(model_dir)

    ckpt = load_checkpoint(model_dir / "best.pt", map_location=device)
    import json
    with (model_dir / "model_config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    if model_name == "baseline_mlp":
        m = MultiOutputMLPBaseline(
            x_dim=cfg["x_dim"],
            w_num_dim=cfg["w_num_dim"],
            w_bin_dim=cfg["w_bin_dim"],
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
            device=device,
        )
        return m.load(model_dir)

    if model_name == "vae":
        m = ConditionalVAE(
            x_dim=cfg["x_dim"],
            w_num_dim=cfg["w_num_dim"],
            w_bin_dim=cfg["w_bin_dim"],
            latent_dim=cfg["latent_dim"],
            encoder_dims=cfg["encoder_dims"],
            decoder_dims=cfg["decoder_dims"],
            dropout=cfg["dropout"],
            device=device,
        )
        return m.load(model_dir)

    if model_name == "gan":
        m = ConditionalGAN(
            x_dim=cfg["x_dim"],
            w_num_dim=cfg["w_num_dim"],
            w_bin_dim=cfg["w_bin_dim"],
            noise_dim=cfg["noise_dim"],
            generator_dims=cfg["generator_dims"],
            discriminator_dims=cfg["discriminator_dims"],
            dropout=cfg["dropout"],
            device=device,
        )
        return m.load(model_dir)

    if model_name == "wgan":
        m = ConditionalWGANGP(
            x_dim=cfg["x_dim"],
            w_num_dim=cfg["w_num_dim"],
            w_bin_dim=cfg["w_bin_dim"],
            noise_dim=cfg["noise_dim"],
            generator_dims=cfg["generator_dims"],
            critic_dims=cfg["critic_dims"],
            device=device,
        )
        return m.load(model_dir)

    if model_name == "unet_diffusion":
        m = UNetConditionalDiffusion(
            x_dim=cfg["x_dim"],
            w_num_dim=cfg["w_num_dim"],
            w_bin_dim=cfg["w_bin_dim"],
            num_timesteps=cfg["num_timesteps"],
            beta_schedule=cfg["beta_schedule"],
            time_embed_dim=cfg["time_embed_dim"],
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
            sampling_method=cfg["sampling_method"],
            ddim_steps=cfg["ddim_steps"],
            device=device,
        )
        return m.load(model_dir)

    if model_name == "stable_diffusion":
        m = StableTabularLatentDiffusion(
            x_dim=cfg["x_dim"],
            w_num_dim=cfg["w_num_dim"],
            w_bin_dim=cfg["w_bin_dim"],
            latent_dim=cfg["latent_dim"],
            ae_encoder_dims=cfg["ae_encoder_dims"],
            ae_decoder_dims=cfg["ae_decoder_dims"],
            num_timesteps=cfg["num_timesteps"],
            beta_schedule=cfg["beta_schedule"],
            time_embed_dim=cfg["time_embed_dim"],
            denoiser_dims=cfg["denoiser_dims"],
            dropout=cfg["dropout"],
            sampling_method=cfg["sampling_method"],
            ddim_steps=cfg["ddim_steps"],
            device=device,
        )
        return m.load(model_dir)

    raise ValueError(f"Unknown model name: {model_name}")


def predict_from_raw_X(
    model_name: str,
    x_df: pd.DataFrame,
    num_samples: int = 1,
    preprocessor: TabularPreprocessor | None = None,
) -> dict[str, Any]:
    """Run end-to-end inference from raw X DataFrame to original-scale W DataFrames.

    Returns:
        Dictionary containing:
            - ``mean_df``: DataFrame of mean generated W (original scale, binary thresholded)
            - ``std_df``: DataFrame of feature-wise std across samples (zeros if num_samples==1)
            - ``prob_df``: DataFrame with unthresholded binary probabilities
            - ``samples``: List of DataFrames (one per sample) in original scale
    """
    if preprocessor is None:
        cfgs = load_all_configs()
        preprocessor = TabularPreprocessor.load(resolve_path(cfgs["data"]["outputs"]["preprocessor_path"]))

    model = load_trained_model(model_name)
    x_arr = preprocessor.transform_X(x_df)
    gen = model.generate(x_arr, num_samples=num_samples)

    if num_samples == 1:
        mean_df = preprocessor.inverse_transform_W(gen, threshold_binary=True)
        prob_df = preprocessor.inverse_transform_W(gen, threshold_binary=False)
        std_df = pd.DataFrame(np.zeros_like(mean_df.to_numpy()), columns=mean_df.columns)
        return {"mean_df": mean_df, "std_df": std_df, "prob_df": prob_df, "samples": [mean_df]}

    # gen shape: (num_samples, N, w_dim)
    sample_dfs = [preprocessor.inverse_transform_W(gen[s], threshold_binary=True) for s in range(num_samples)]
    stacked = np.stack([df.to_numpy() for df in sample_dfs], axis=0)
    mean_arr_raw = np.mean(gen, axis=0)
    mean_df = preprocessor.inverse_transform_W(mean_arr_raw, threshold_binary=True)
    prob_df = preprocessor.inverse_transform_W(mean_arr_raw, threshold_binary=False)
    std_df = pd.DataFrame(np.std(stacked, axis=0), columns=mean_df.columns)
    return {"mean_df": mean_df, "std_df": std_df, "prob_df": prob_df, "samples": sample_dfs}
