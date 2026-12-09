"""Stable Diffusion-Inspired Conditional Tabular Latent Diffusion Model.

Note:
    This is a Stable Diffusion-inspired tabular latent diffusion architecture,
    NOT a pretrained image Stable Diffusion implementation, and requires no
    external pretrained weights.

Pipeline:
    1. Autoencoder: W -> Encoder -> z_w -> Decoder -> W_hat
    2. Conditional Latent Diffusion: (z_t, t, X) -> eps_pred
    3. Inference: Sample z_T ~ N(0, I) -> Denoise conditioned on X -> Decode(z_0) -> W
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.base import BaseConditionalGenerator
from src.models.unet_diffusion import (
    DiffusionSchedule,
    SinusoidalTimeEmbedding,
    _TabularUNetBlock,
)
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.logger import get_logger

logger = get_logger(__name__)


class _TabularAutoencoder(nn.Module):
    """Compresses W into a compact normalized latent space z and reconstructs W."""

    def __init__(
        self,
        w_num_dim: int,
        w_bin_dim: int,
        latent_dim: int,
        encoder_dims: list[int],
        decoder_dims: list[int],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        w_dim = w_num_dim + w_bin_dim
        self.w_num_dim = w_num_dim
        self.w_bin_dim = w_bin_dim

        enc_layers: list[nn.Module] = []
        in_d = w_dim
        for h in encoder_dims:
            enc_layers.extend([nn.Linear(in_d, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)])
            in_d = h
        enc_layers.extend([nn.Linear(in_d, latent_dim), nn.LayerNorm(latent_dim)])
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: list[nn.Module] = []
        in_d = latent_dim
        for h in decoder_dims:
            dec_layers.extend([nn.Linear(in_d, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)])
            in_d = h
        self.decoder = nn.Sequential(*dec_layers)
        self.num_head = nn.Linear(in_d, w_num_dim) if w_num_dim > 0 else None
        self.bin_head = nn.Linear(in_d, w_bin_dim) if w_bin_dim > 0 else None

    def encode(self, w: torch.Tensor) -> torch.Tensor:
        return self.encoder(w)

    def decode(self, z: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        h = self.decoder(z)
        num_out = self.num_head(h) if self.num_head is not None else None
        bin_logits = self.bin_head(h) if self.bin_head is not None else None
        return num_out, bin_logits


class _LatentDenoiser(nn.Module):
    """Conditional denoising network operating in the learned latent space z."""

    def __init__(
        self,
        latent_dim: int,
        x_dim: int,
        time_embed_dim: int = 32,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        dims = hidden_dims or [128, 64]
        self.time_mlp = SinusoidalTimeEmbedding(time_embed_dim)
        self.x_proj = nn.Sequential(nn.Linear(x_dim, time_embed_dim), nn.SiLU())
        cond_dim = time_embed_dim * 2

        self.in_proj = nn.Linear(latent_dim, dims[0])
        self.blocks = nn.ModuleList()
        in_d = dims[0]
        for d in dims:
            self.blocks.append(_TabularUNetBlock(in_d, d, cond_dim, dropout))
            in_d = d
        self.out_proj = nn.Linear(in_d, latent_dim)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        cond_emb = torch.cat([self.time_mlp(t), self.x_proj(x)], dim=-1)
        h = self.in_proj(z_t)
        for blk in self.blocks:
            h = blk(h, cond_emb)
        return self.out_proj(h)


class StableTabularLatentDiffusion(BaseConditionalGenerator):
    """Stable Diffusion-inspired Conditional Tabular Latent Diffusion Model."""

    def __init__(
        self,
        x_dim: int,
        w_num_dim: int,
        w_bin_dim: int,
        latent_dim: int = 16,
        ae_encoder_dims: list[int] | None = None,
        ae_decoder_dims: list[int] | None = None,
        num_timesteps: int = 100,
        beta_schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        time_embed_dim: int = 32,
        denoiser_dims: list[int] | None = None,
        dropout: float = 0.1,
        sampling_method: str = "ddpm",
        ddim_steps: int = 25,
        ae_epochs: int = 30,
        ae_lr: float = 1e-3,
        diffusion_lr: float = 1e-3,
        weight_decay: float = 1e-5,
        epochs: int = 40,
        patience: int = 8,
        grad_clip: float = 1.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.x_dim = x_dim
        self.w_num_dim = w_num_dim
        self.w_bin_dim = w_bin_dim
        self.w_dim = w_num_dim + w_bin_dim
        self.latent_dim = latent_dim
        self.ae_encoder_dims = ae_encoder_dims or [64, 32]
        self.ae_decoder_dims = ae_decoder_dims or [32, 64]
        self.num_timesteps = num_timesteps
        self.beta_schedule = beta_schedule
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.time_embed_dim = time_embed_dim
        self.denoiser_dims = denoiser_dims or [128, 64]
        self.dropout = dropout
        self.sampling_method = sampling_method
        self.ddim_steps = ddim_steps
        self.ae_epochs = ae_epochs
        self.ae_lr = ae_lr
        self.diffusion_lr = diffusion_lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.device = torch.device(device)

        self.autoencoder = _TabularAutoencoder(
            w_num_dim=w_num_dim,
            w_bin_dim=w_bin_dim,
            latent_dim=latent_dim,
            encoder_dims=self.ae_encoder_dims,
            decoder_dims=self.ae_decoder_dims,
            dropout=dropout,
        ).to(self.device)
        self.schedule = DiffusionSchedule(num_timesteps, beta_schedule, beta_start, beta_end, self.device)
        self.denoiser = _LatentDenoiser(
            latent_dim=latent_dim,
            x_dim=x_dim,
            time_embed_dim=time_embed_dim,
            hidden_dims=self.denoiser_dims,
            dropout=dropout,
        ).to(self.device)

        self.history: dict[str, list[float]] = {
            "ae_train_loss": [],
            "ae_val_loss": [],
            "train_loss": [],
            "val_loss": [],
        }
        self.training_time: float = 0.0

    def _ae_loss(
        self, num_out: torch.Tensor | None, bin_logits: torch.Tensor | None, w: torch.Tensor
    ) -> torch.Tensor:
        loss = torch.tensor(0.0, device=w.device)
        if num_out is not None and self.w_num_dim > 0:
            loss = loss + nn.functional.mse_loss(num_out, w[:, : self.w_num_dim])
        if bin_logits is not None and self.w_bin_dim > 0:
            loss = loss + nn.functional.binary_cross_entropy_with_logits(bin_logits, w[:, self.w_num_dim :])
        return loss

    def train(self, train_loader: DataLoader, validation_loader: DataLoader) -> dict[str, list[float]]:
        t0 = time.perf_counter()

        # Stage 1: Train Tabular Autoencoder on W
        ae_opt = torch.optim.AdamW(self.autoencoder.parameters(), lr=self.ae_lr, weight_decay=self.weight_decay)
        best_ae_val = float("inf")
        best_ae_state: dict[str, Any] | None = None

        for epoch in range(1, self.ae_epochs + 1):
            self.autoencoder.train()
            t_losses = []
            for _, w_b in train_loader:
                w_b = w_b.to(self.device)
                ae_opt.zero_grad()
                z = self.autoencoder.encode(w_b)
                num_out, bin_logits = self.autoencoder.decode(z)
                loss = self._ae_loss(num_out, bin_logits, w_b)
                loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.autoencoder.parameters(), self.grad_clip)
                ae_opt.step()
                t_losses.append(loss.item())

            self.autoencoder.eval()
            v_losses = []
            with torch.no_grad():
                for _, w_b in validation_loader:
                    w_b = w_b.to(self.device)
                    z = self.autoencoder.encode(w_b)
                    num_out, bin_logits = self.autoencoder.decode(z)
                    v_losses.append(self._ae_loss(num_out, bin_logits, w_b).item())

            mt, mv = float(np.mean(t_losses)), float(np.mean(v_losses))
            self.history["ae_train_loss"].append(mt)
            self.history["ae_val_loss"].append(mv)
            if mv < best_ae_val:
                best_ae_val = mv
                best_ae_state = {k: v.cpu().clone() for k, v in self.autoencoder.state_dict().items()}

            if epoch % 5 == 0 or epoch == 1:
                logger.info("LatentDiff AE Epoch %02d/%02d | train=%.4f | val=%.4f", epoch, self.ae_epochs, mt, mv)

        if best_ae_state is not None:
            self.autoencoder.load_state_dict(best_ae_state)
        self.autoencoder.eval()

        # Stage 2: Train Conditional Latent Diffusion
        diff_opt = torch.optim.AdamW(self.denoiser.parameters(), lr=self.diffusion_lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(diff_opt, mode="min", factor=0.5, patience=4)

        best_val = float("inf")
        best_diff_state: dict[str, Any] | None = None
        wait = 0

        for epoch in range(1, self.epochs + 1):
            self.denoiser.train()
            t_losses = []
            for x_b, w_b in train_loader:
                x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                with torch.no_grad():
                    z0 = self.autoencoder.encode(w_b)
                t = torch.randint(0, self.num_timesteps, (x_b.shape[0],), device=self.device)
                noise = torch.randn_like(z0)
                z_noisy = self.schedule.q_sample(z0, t, noise)

                diff_opt.zero_grad()
                eps_pred = self.denoiser(z_noisy, t, x_b)
                loss = nn.functional.mse_loss(eps_pred, noise)
                loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.denoiser.parameters(), self.grad_clip)
                diff_opt.step()
                t_losses.append(loss.item())

            self.denoiser.eval()
            v_losses = []
            with torch.no_grad():
                for x_b, w_b in validation_loader:
                    x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                    z0 = self.autoencoder.encode(w_b)
                    t = torch.randint(0, self.num_timesteps, (x_b.shape[0],), device=self.device)
                    noise = torch.randn_like(z0)
                    z_noisy = self.schedule.q_sample(z0, t, noise)
                    eps_pred = self.denoiser(z_noisy, t, x_b)
                    v_losses.append(nn.functional.mse_loss(eps_pred, noise).item())

            mt, mv = float(np.mean(t_losses)), float(np.mean(v_losses))
            scheduler.step(mv)
            self.history["train_loss"].append(mt)
            self.history["val_loss"].append(mv)

            if epoch % 5 == 0 or epoch == 1:
                logger.info("LatentDiff Diffusion Epoch %02d/%02d | train=%.4f | val=%.4f", epoch, self.epochs, mt, mv)

            if mv < best_val:
                best_val = mv
                best_diff_state = {k: v.cpu().clone() for k, v in self.denoiser.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    logger.info("LatentDiff early stopping at epoch %d", epoch)
                    break

        self.final_diff_state = {k: v.cpu().clone() for k, v in self.denoiser.state_dict().items()}
        if best_diff_state is not None:
            self.denoiser.load_state_dict(best_diff_state)

        self.training_time = time.perf_counter() - t0
        return self.history

    @torch.no_grad()
    def generate(self, X: np.ndarray, num_samples: int = 1, batch_size: int = 2048, generator: torch.Generator | None = None) -> np.ndarray:
        self.autoencoder.eval()
        self.denoiser.eval()
        x_tensor = torch.as_tensor(X, dtype=torch.float32)
        n = x_tensor.shape[0]
        all_samples: list[np.ndarray] = []

        for _ in range(num_samples):
            outs = []
            for start in range(0, n, batch_size):
                xb = x_tensor[start : start + batch_size].to(self.device)
                shape = (xb.shape[0], self.latent_dim)
                if self.sampling_method == "ddim":
                    z_gen = self.schedule.sample_ddim(self.denoiser, shape, xb, self.ddim_steps, generator)
                else:
                    z_gen = self.schedule.sample_ddpm(self.denoiser, shape, xb, generator)
                num_out, bin_logits = self.autoencoder.decode(z_gen)
                parts = []
                if num_out is not None:
                    parts.append(num_out.cpu().numpy())
                if bin_logits is not None:
                    parts.append(torch.sigmoid(bin_logits).cpu().numpy())
                outs.append(np.hstack(parts))
            all_samples.append(np.vstack(outs).astype(np.float32))

        if num_samples == 1:
            return all_samples[0]
        return np.stack(all_samples, axis=0)

    def _model_config(self) -> dict[str, Any]:
        return {
            "model_type": "stable_diffusion",
            "x_dim": self.x_dim,
            "w_num_dim": self.w_num_dim,
            "w_bin_dim": self.w_bin_dim,
            "latent_dim": self.latent_dim,
            "ae_encoder_dims": self.ae_encoder_dims,
            "ae_decoder_dims": self.ae_decoder_dims,
            "num_timesteps": self.num_timesteps,
            "beta_schedule": self.beta_schedule,
            "time_embed_dim": self.time_embed_dim,
            "denoiser_dims": self.denoiser_dims,
            "dropout": self.dropout,
            "sampling_method": self.sampling_method,
            "ddim_steps": self.ddim_steps,
        }

    def save(self, path: str | Path) -> Path:
        out_dir = Path(path)
        best_path = save_checkpoint(
            model_dir=out_dir,
            filename="best.pt",
            state={
                "autoencoder_state_dict": self.autoencoder.state_dict(),
                "denoiser_state_dict": self.denoiser.state_dict(),
            },
            model_config=self._model_config(),
            training_metadata={
                "training_time": self.training_time,
                "epochs_trained": len(self.history["train_loss"]),
                "device": str(self.device),
            },
            history=self.history,
        )
        if hasattr(self, "final_diff_state"):
            save_checkpoint(
                model_dir=out_dir,
                filename="final.pt",
                state={
                    "autoencoder_state_dict": self.autoencoder.state_dict(),
                    "denoiser_state_dict": self.final_diff_state,
                },
            )
        return best_path

    def load(self, path: str | Path) -> "StableTabularLatentDiffusion":
        in_path = Path(path)
        if in_path.is_dir():
            in_path = in_path / "best.pt"
        ckpt = load_checkpoint(in_path, map_location=self.device)
        self.autoencoder.load_state_dict(ckpt["autoencoder_state_dict"])
        self.denoiser.load_state_dict(ckpt["denoiser_state_dict"])
        self.autoencoder.to(self.device)
        self.denoiser.to(self.device)
        self.schedule.to(self.device)
        return self
