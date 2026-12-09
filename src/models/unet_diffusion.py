"""U-Net-based Conditional Tabular Diffusion Model (DDPM / DDIM) for P(W | C), where C contains X and Y."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.base import BaseConditionalGenerator
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal timestep embedding followed by a 2-layer MLP."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.SiLU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.embed_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)


class DiffusionSchedule:
    """Precomputed DDPM/DDIM noise schedule tensors."""

    def __init__(
        self,
        num_timesteps: int = 100,
        beta_schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_timesteps = num_timesteps
        self.device = torch.device(device)

        if beta_schedule == "cosine":
            steps = num_timesteps + 1
            s = 0.008
            x = torch.linspace(0, num_timesteps, steps, dtype=torch.float64)
            alphas_cumprod = torch.cos(((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clamp(betas, 0.0001, 0.999).float()
        elif beta_schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule}")

        self.betas = betas.to(self.device)
        self.alphas = (1.0 - self.betas).to(self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(self.device)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod).to(self.device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod).to(self.device)

    def to(self, device: torch.device) -> "DiffusionSchedule":
        self.device = device
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        return self

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        s1 = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        s2 = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        return s1 * x0 + s2 * noise

    @torch.no_grad()
    def sample_ddpm(
        self,
        denoiser: nn.Module,
        shape: tuple[int, int],
        cond: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        x = torch.randn(shape, device=self.device, generator=generator)
        for step in reversed(range(self.num_timesteps)):
            t = torch.full((shape[0],), step, device=self.device, dtype=torch.long)
            eps_pred = denoiser(x, t, cond)
            alpha = self.alphas[step]
            alpha_bar = self.alphas_cumprod[step]
            beta = self.betas[step]
            mean = (1.0 / torch.sqrt(alpha)) * (
                x - ((1.0 - alpha) / torch.sqrt(1.0 - alpha_bar)) * eps_pred
            )
            if step > 0:
                x = mean + torch.sqrt(beta) * torch.randn(x.shape, device=x.device, generator=generator)
            else:
                x = mean
        return x

    @torch.no_grad()
    def sample_ddim(
        self,
        denoiser: nn.Module,
        shape: tuple[int, int],
        cond: torch.Tensor,
        ddim_steps: int = 25,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        step_indices = np.linspace(0, self.num_timesteps - 1, ddim_steps, dtype=int)[::-1]
        x = torch.randn(shape, device=self.device, generator=generator)
        for i, step in enumerate(step_indices):
            t = torch.full((shape[0],), int(step), device=self.device, dtype=torch.long)
            eps_pred = denoiser(x, t, cond)
            alpha_bar = self.alphas_cumprod[step]
            x0_pred = (x - torch.sqrt(1.0 - alpha_bar) * eps_pred) / torch.sqrt(alpha_bar)
            if i + 1 < len(step_indices):
                prev_step = step_indices[i + 1]
                alpha_bar_prev = self.alphas_cumprod[prev_step]
                x = torch.sqrt(alpha_bar_prev) * x0_pred + torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
            else:
                x = x0_pred
        return x


class _TabularUNetBlock(nn.Module):
    """Residual fully-connected block with time + conditioning injection."""

    def __init__(self, in_dim: int, out_dim: int, cond_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.fc1 = nn.Linear(in_dim + cond_dim, out_dim)
        self.norm1 = nn.LayerNorm(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        res = self.proj(h)
        out = self.act(self.norm1(self.fc1(torch.cat([h, cond_emb], dim=-1))))
        out = self.drop(out)
        out = self.norm2(self.fc2(out))
        return self.act(out + res)


class _TabularConditionalUNet(nn.Module):
    """Tabular U-Net with encoder down-path, bottleneck, and skip-connected up-path."""

    def __init__(
        self,
        w_dim: int,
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

        self.in_proj = nn.Linear(w_dim, dims[0])
        self.down_blocks = nn.ModuleList()
        in_d = dims[0]
        for d in dims:
            self.down_blocks.append(_TabularUNetBlock(in_d, d, cond_dim, dropout))
            in_d = d

        self.bottleneck = _TabularUNetBlock(in_d, in_d, cond_dim, dropout)

        self.up_blocks = nn.ModuleList()
        for d in reversed(dims):
            self.up_blocks.append(_TabularUNetBlock(in_d + d, d, cond_dim, dropout))
            in_d = d

        self.out_proj = nn.Linear(in_d, w_dim)

    def forward(self, w_t: torch.Tensor, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        cond_emb = torch.cat([self.time_mlp(t), self.x_proj(x)], dim=-1)
        h = self.in_proj(w_t)
        skips: list[torch.Tensor] = []
        for blk in self.down_blocks:
            h = blk(h, cond_emb)
            skips.append(h)
        h = self.bottleneck(h, cond_emb)
        for blk, skip in zip(self.up_blocks, reversed(skips)):
            h = blk(torch.cat([h, skip], dim=-1), cond_emb)
        return self.out_proj(h)


class UNetConditionalDiffusion(BaseConditionalGenerator):
    """U-Net-based Conditional Tabular Diffusion Model."""

    def __init__(
        self,
        x_dim: int,
        w_num_dim: int,
        w_bin_dim: int,
        num_timesteps: int = 100,
        beta_schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        time_embed_dim: int = 32,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
        sampling_method: str = "ddpm",
        ddim_steps: int = 25,
        lr: float = 1e-3,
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
        self.num_timesteps = num_timesteps
        self.beta_schedule = beta_schedule
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.time_embed_dim = time_embed_dim
        self.hidden_dims = hidden_dims or [128, 64]
        self.dropout = dropout
        self.sampling_method = sampling_method
        self.ddim_steps = ddim_steps
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.device = torch.device(device)

        self.schedule = DiffusionSchedule(num_timesteps, beta_schedule, beta_start, beta_end, self.device)
        self.denoiser = _TabularConditionalUNet(
            w_dim=self.w_dim,
            x_dim=x_dim,
            time_embed_dim=time_embed_dim,
            hidden_dims=self.hidden_dims,
            dropout=dropout,
        ).to(self.device)

        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        self.training_time: float = 0.0

    def train(self, train_loader: DataLoader, validation_loader: DataLoader) -> dict[str, list[float]]:
        t0 = time.perf_counter()
        optimizer = torch.optim.AdamW(self.denoiser.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

        best_val = float("inf")
        best_state: dict[str, Any] | None = None
        wait = 0

        for epoch in range(1, self.epochs + 1):
            self.denoiser.train()
            t_losses = []
            for x_b, w_b in train_loader:
                x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                t = torch.randint(0, self.num_timesteps, (x_b.shape[0],), device=self.device)
                noise = torch.randn_like(w_b)
                w_noisy = self.schedule.q_sample(w_b, t, noise)

                optimizer.zero_grad()
                eps_pred = self.denoiser(w_noisy, t, x_b)
                loss = nn.functional.mse_loss(eps_pred, noise)
                loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.denoiser.parameters(), self.grad_clip)
                optimizer.step()
                t_losses.append(loss.item())

            self.denoiser.eval()
            v_losses = []
            with torch.no_grad():
                for x_b, w_b in validation_loader:
                    x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                    t = torch.randint(0, self.num_timesteps, (x_b.shape[0],), device=self.device)
                    noise = torch.randn_like(w_b)
                    w_noisy = self.schedule.q_sample(w_b, t, noise)
                    eps_pred = self.denoiser(w_noisy, t, x_b)
                    v_losses.append(nn.functional.mse_loss(eps_pred, noise).item())

            mean_t = float(np.mean(t_losses))
            mean_v = float(np.mean(v_losses))
            scheduler.step(mean_v)
            self.history["train_loss"].append(mean_t)
            self.history["val_loss"].append(mean_v)

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "UNet-Diffusion Epoch %02d/%02d | train=%.4f | val=%.4f",
                    epoch, self.epochs, mean_t, mean_v,
                )

            if mean_v < best_val:
                best_val = mean_v
                best_state = {k: v.cpu().clone() for k, v in self.denoiser.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    logger.info("UNet-Diffusion early stopping at epoch %d", epoch)
                    break

        self.final_state = {k: v.cpu().clone() for k, v in self.denoiser.state_dict().items()}
        if best_state is not None:
            self.denoiser.load_state_dict(best_state)
        self.training_time = time.perf_counter() - t0
        return self.history

    @torch.no_grad()
    def generate(self, X: np.ndarray, num_samples: int = 1, batch_size: int = 2048, generator: torch.Generator | None = None) -> np.ndarray:
        self.denoiser.eval()
        x_tensor = torch.as_tensor(X, dtype=torch.float32)
        n = x_tensor.shape[0]
        all_samples: list[np.ndarray] = []

        for _ in range(num_samples):
            outs = []
            for start in range(0, n, batch_size):
                xb = x_tensor[start : start + batch_size].to(self.device)
                shape = (xb.shape[0], self.w_dim)
                if self.sampling_method == "ddim":
                    w_gen = self.schedule.sample_ddim(self.denoiser, shape, xb, self.ddim_steps, generator)
                else:
                    w_gen = self.schedule.sample_ddpm(self.denoiser, shape, xb, generator)
                outs.append(w_gen.cpu().numpy())
            all_samples.append(np.vstack(outs).astype(np.float32))

        if num_samples == 1:
            return all_samples[0]
        return np.stack(all_samples, axis=0)

    def _model_config(self) -> dict[str, Any]:
        return {
            "model_type": "unet_diffusion",
            "x_dim": self.x_dim,
            "w_num_dim": self.w_num_dim,
            "w_bin_dim": self.w_bin_dim,
            "num_timesteps": self.num_timesteps,
            "beta_schedule": self.beta_schedule,
            "time_embed_dim": self.time_embed_dim,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "sampling_method": self.sampling_method,
            "ddim_steps": self.ddim_steps,
        }

    def save(self, path: str | Path) -> Path:
        out_dir = Path(path)
        best_path = save_checkpoint(
            model_dir=out_dir,
            filename="best.pt",
            state={"model_state_dict": self.denoiser.state_dict()},
            model_config=self._model_config(),
            training_metadata={
                "training_time": self.training_time,
                "epochs_trained": len(self.history["train_loss"]),
                "device": str(self.device),
            },
            history=self.history,
        )
        if hasattr(self, "final_state"):
            save_checkpoint(
                model_dir=out_dir,
                filename="final.pt",
                state={"model_state_dict": self.final_state},
            )
        return best_path

    def load(self, path: str | Path) -> "UNetConditionalDiffusion":
        in_path = Path(path)
        if in_path.is_dir():
            in_path = in_path / "best.pt"
        ckpt = load_checkpoint(in_path, map_location=self.device)
        self.denoiser.load_state_dict(ckpt["model_state_dict"])
        self.denoiser.to(self.device)
        self.schedule.to(self.device)
        return self
