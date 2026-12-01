"""Automated tests for all 5 conditional generative models: forward, train, generate, save/load."""

from pathlib import Path

import numpy as np

from src.data.dataset import create_train_val_loaders
from src.models.gan import ConditionalGAN
from src.models.stable_diffusion import StableTabularLatentDiffusion
from src.models.unet_diffusion import UNetConditionalDiffusion
from src.models.vae import ConditionalVAE
from src.models.wgan import ConditionalWGANGP


def _make_synthetic_batch(n: int = 48, x_dim: int = 16, w_num: int = 6, w_bin: int = 2):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(n, x_dim)).astype(np.float32)
    w_n = rng.normal(size=(n, w_num)).astype(np.float32)
    w_b = rng.integers(0, 2, size=(n, w_bin)).astype(np.float32)
    w = np.hstack([w_n, w_b])
    tl, vl, _, _ = create_train_val_loaders(x, w, validation_split=0.25, batch_size=16, seed=7)
    return x, w, tl, vl


def _assert_model_contract(model, x: np.ndarray, w_dim: int, tmp_path: Path) -> None:
    gen1 = model.generate(x[:10], num_samples=1)
    assert gen1.shape == (10, w_dim)
    assert np.all(np.isfinite(gen1))

    gen3 = model.generate(x[:10], num_samples=3)
    assert gen3.shape == (3, 10, w_dim)
    assert np.all(np.isfinite(gen3))

    ckpt_dir = tmp_path / "ckpt"
    model.save(ckpt_dir)
    model.load(ckpt_dir)
    gen_loaded = model.generate(x[:10], num_samples=1)
    assert gen_loaded.shape == (10, w_dim)
    assert np.all(np.isfinite(gen_loaded))


def test_cvae_contract(tmp_path: Path) -> None:
    x, _, tl, vl = _make_synthetic_batch()
    m = ConditionalVAE(x_dim=16, w_num_dim=6, w_bin_dim=2, latent_dim=4, encoder_dims=[16], decoder_dims=[16], epochs=2)
    m.train(tl, vl)
    _assert_model_contract(m, x, 8, tmp_path)


def test_cgan_contract(tmp_path: Path) -> None:
    x, _, tl, vl = _make_synthetic_batch()
    m = ConditionalGAN(x_dim=16, w_num_dim=6, w_bin_dim=2, noise_dim=8, generator_dims=[16], discriminator_dims=[16], epochs=2)
    m.train(tl, vl)
    _assert_model_contract(m, x, 8, tmp_path)


def test_wgan_contract(tmp_path: Path) -> None:
    x, _, tl, vl = _make_synthetic_batch()
    m = ConditionalWGANGP(x_dim=16, w_num_dim=6, w_bin_dim=2, noise_dim=8, generator_dims=[16], critic_dims=[16], critic_iterations=2, epochs=2)
    m.train(tl, vl)
    _assert_model_contract(m, x, 8, tmp_path)


def test_unet_diffusion_contract(tmp_path: Path) -> None:
    x, _, tl, vl = _make_synthetic_batch()
    m = UNetConditionalDiffusion(x_dim=16, w_num_dim=6, w_bin_dim=2, num_timesteps=10, time_embed_dim=8, hidden_dims=[16], sampling_method="ddim", ddim_steps=5, epochs=2)
    m.train(tl, vl)
    _assert_model_contract(m, x, 8, tmp_path)


def test_stable_diffusion_contract(tmp_path: Path) -> None:
    x, _, tl, vl = _make_synthetic_batch()
    m = StableTabularLatentDiffusion(x_dim=16, w_num_dim=6, w_bin_dim=2, latent_dim=4, ae_encoder_dims=[16], ae_decoder_dims=[16], num_timesteps=10, time_embed_dim=8, denoiser_dims=[16], sampling_method="ddim", ddim_steps=5, ae_epochs=2, epochs=2)
    m.train(tl, vl)
    _assert_model_contract(m, x, 8, tmp_path)
