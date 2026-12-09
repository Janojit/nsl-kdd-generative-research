"""Load matched Phase 2 artifacts and generate raw W from five X values and known Y."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.data.feature_split import fingerprint, read_json, sha256
from src.data.preprocessing import ConditionalPreprocessor
from src.models.baselines import MeanMedianBaseline, MultiOutputMLPBaseline, RandomForestBaseline
from src.models.gan import ConditionalGAN
from src.models.stable_diffusion import StableTabularLatentDiffusion
from src.models.unet_diffusion import UNetConditionalDiffusion
from src.models.vae import ConditionalVAE
from src.models.wgan import ConditionalWGANGP
from src.utils.config import resolve_path
from src.utils.seed import get_device

GENERATORS = {
    "vae": ConditionalVAE,
    "gan": ConditionalGAN,
    "wgan": ConditionalWGANGP,
    "unet_diffusion": UNetConditionalDiffusion,
    "stable_diffusion": StableTabularLatentDiffusion,
}
POINT_MODELS = {
    "baseline_mean": MeanMedianBaseline,
    "baseline_median": MeanMedianBaseline,
    "baseline_random_forest": RandomForestBaseline,
    "baseline_mlp": MultiOutputMLPBaseline,
}
AVAILABLE_MODEL_NAMES = [*GENERATORS, "baseline_empirical", *POINT_MODELS]
MODEL_DISPLAY_NAMES = dict(zip(AVAILABLE_MODEL_NAMES, [
    "Conditional VAE", "Conditional GAN", "Conditional WGAN-GP", "U-Net diffusion",
    "Tabular latent diffusion", "Empirical class-conditional sampler", "Mean (point)",
    "Median (point)", "Random forest (point)", "MLP (point)",
]))


def resolve_selection(selection):
    path = resolve_path("data/phase2/pool_manifest.json")
    ids = read_json(path)["split_ids"]
    if selection == ["all"]:
        return ids
    chosen = [f"split_{int(value):02}" if value.isdigit() else value for value in selection]
    if len(set(chosen)) != len(chosen) or set(chosen) - set(ids):
        raise ValueError(f"Choose distinct IDs from {ids}.")
    return chosen


def run_paths(split_id, pilot=False):
    if not split_id.startswith("split_") or not split_id[6:].isdigit():
        raise ValueError(f"Invalid split ID: {split_id}")
    namespace = "phase2_pilot" if pilot else "phase2"
    return (resolve_path("data/phase2") / split_id, resolve_path("models") / namespace / split_id,
            resolve_path("experiments") / namespace)


def binding(split):
    fields = ("experiment", "split_id", "identity", "schema_fingerprint", "preprocessor_hash")
    return {**{field: split[field] for field in fields},
            "train_rows": split["partitions"]["train"]["row_id_fingerprint"]}


def load_preprocessor(split_path):
    split = read_json(split_path / "manifest.json")
    path = split_path / "processed/preprocessor.joblib"
    if split["experiment"] != "phase2" or split["split_id"] != split_path.name or sha256(path) != split["preprocessor_hash"]:
        raise ValueError("Preprocessor does not belong to this Phase 2 split.")
    prep = ConditionalPreprocessor.load(path)
    if not isinstance(prep, ConditionalPreprocessor) or fingerprint(prep.get_metadata()) != split["schema_fingerprint"]:
        raise ValueError("Incompatible conditioning schema.")
    return prep, split


def build_model(name, config, device):
    if name in GENERATORS:
        return GENERATORS[name](**config, device=device)
    if name == "baseline_mlp":
        return POINT_MODELS[name](**config, device=device)
    if name in POINT_MODELS:
        return POINT_MODELS[name](**config)
    if name == "baseline_empirical":
        return None
    raise ValueError(f"Unknown model {name}")


def is_model_available(name, split_id, pilot=False):
    _, model_root, _ = run_paths(split_id, pilot)
    manifest = model_root / name / "run.json"
    return manifest.exists() and read_json(manifest).get("status") == "trained"


@dataclass
class LoadedModel:
    name: str
    model: object
    preprocessor: ConditionalPreprocessor
    run: dict
    device: torch.device

    @property
    def stochastic(self):
        return self.name not in POINT_MODELS

    @torch.inference_mode()
    def sample(self, condition, num_samples, seed, draw_chunk=100, inference_batch=8192):
        """Sample from preprocessed C with independent latent and projection RNG streams."""
        if num_samples < 1 or min(draw_chunk, inference_batch) < 1:
            raise ValueError("Sample count and batch sizes must be positive.")
        if condition.ndim != 2 or not len(condition) or condition.shape[1] != self.preprocessor.x_dim + 1:
            raise ValueError("Expected a nonempty C with the fitted conditioning dimension.")
        if not np.isfinite(condition).all() or not np.isin(condition[:, -1], [0, 1]).all():
            raise ValueError("C requires finite features and a binary Y column.")
        if not self.stochastic:
            if num_samples != 1:
                raise ValueError("Point predictors return one estimate.")
            values, invalid = self.preprocessor.decode(self.model.generate(condition), None)
            return values[:, None], invalid.sum(axis=0, dtype=np.int64)
        noise_seed, project_seed = np.random.SeedSequence(seed).generate_state(2, dtype=np.uint64)
        rng = np.random.default_rng(int(project_seed))
        if self.name == "baseline_empirical":
            draws = np.empty((len(condition), num_samples, self.preprocessor.w_dim), dtype=np.float32)
            for label, rows in self.model.items():
                mask = condition[:, -1] == label
                draws[mask] = rows[rng.integers(len(rows), size=(int(mask.sum()), num_samples))]
            return draws, np.zeros(draws.shape[-1], dtype=np.int64)
        generator = torch.Generator(device=self.device).manual_seed(int(noise_seed))
        outputs = np.empty((len(condition), num_samples, self.preprocessor.w_dim), dtype=np.float32)
        invalid_counts = np.zeros(outputs.shape[-1], dtype=np.int64)
        for start in range(0, num_samples, draw_chunk):
            count = min(draw_chunk, num_samples - start)
            repeated = np.repeat(condition, count, axis=0)
            raw = self.model.generate(repeated, batch_size=inference_batch, generator=generator)
            values, invalid = self.preprocessor.decode(raw, rng, binary_probabilities=self.name != "unet_diffusion")
            outputs[:, start:start + count] = values.reshape(len(condition), count, -1)
            invalid_counts += invalid.sum(axis=0)
        return outputs, invalid_counts


def load_trained_model(model_name, split_id, device_pref="auto", pilot=False, checkpoint="best", evaluated_sampler=True):
    if model_name not in AVAILABLE_MODEL_NAMES or checkpoint not in ("best", "final"):
        raise ValueError("Unknown model or checkpoint variant.")
    split_path, model_root, experiment_root = run_paths(split_id, pilot)
    prep, split = load_preprocessor(split_path)
    root = model_root / model_name
    if not (root / "run.json").exists():
        raise FileNotFoundError(f"No Phase 2 run manifest at {root}")
    run = read_json(root / "run.json")
    if (run.get("status") != "trained" or bool(run.get("pilot")) != pilot or run.get("model") != model_name
            or any(run.get(key) != value for key, value in binding(split).items())):
        raise ValueError("Incompatible checkpoint experiment, split, preprocessing or conditioning schema.")
    file = "model.joblib" if "model.joblib" in run["artifact_hashes"] else f"{checkpoint}.pt"
    path = root / file
    if file not in run["artifact_hashes"] or sha256(path) != run["artifact_hashes"][file]:
        raise ValueError("Checkpoint is missing or differs from the Phase 2 manifest.")
    device = get_device(device_pref)
    model = build_model(model_name, run["configuration"], device)
    model = joblib.load(path) if model_name == "baseline_empirical" else model.load(path)
    evaluation = experiment_root / "manifests" / split_id / f"{model_name}.json"
    if evaluated_sampler and checkpoint == "best" and hasattr(model, "sampling_method") and evaluation.exists():
        record = read_json(evaluation)
        sampler = record.get("sampler", {}).get("selected")
        if sampler and record.get("training") == run and record["status"] in ("complete", "pilot"):
            model.sampling_method = sampler["method"]
            if sampler["method"] == "ddim":
                model.ddim_steps = sampler["steps"]
    return LoadedModel(model_name, model, prep, run, device)


def predict(model: LoadedModel, x: pd.DataFrame, y, num_samples=100, *, seed=42, connection_chunk=512, draw_chunk=100):
    """Joint raw-scale draws of shape (connections, draws, 32)."""
    if connection_chunk < 1 or len(x) < 1:
        raise ValueError("Pass at least one connection and a positive connection chunk size.")
    condition = model.preprocessor.condition(x, np.asarray(y))
    return np.concatenate([
        model.sample(condition[start:start + connection_chunk], num_samples,
                     [seed, start], draw_chunk=draw_chunk)[0]
        for start in range(0, len(x), connection_chunk)
    ])
