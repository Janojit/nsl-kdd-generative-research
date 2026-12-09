"""Conditional GAN (CGAN) for P(W | C), where C contains X and Y generation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.base import BaseConditionalGenerator, validation_energy
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.logger import get_logger

logger = get_logger(__name__)


class _Generator(nn.Module):
    def __init__(
        self,
        x_dim: int,
        noise_dim: int,
        w_num_dim: int,
        w_bin_dim: int,
        hidden_dims: list[int],
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = x_dim + noise_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_d, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.2), nn.Dropout(dropout)])
            in_d = h
        self.net = nn.Sequential(*layers)
        self.num_head = nn.Linear(in_d, w_num_dim) if w_num_dim > 0 else None
        self.bin_head = nn.Linear(in_d, w_bin_dim) if w_bin_dim > 0 else None

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = self.net(torch.cat([x, z], dim=-1))
        parts = []
        if self.num_head is not None:
            parts.append(self.num_head(h))
        if self.bin_head is not None:
            parts.append(torch.sigmoid(self.bin_head(h)))
        return torch.cat(parts, dim=-1)


class _Discriminator(nn.Module):
    def __init__(self, x_dim: int, w_dim: int, hidden_dims: list[int], dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = x_dim + w_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_d, h), nn.LeakyReLU(0.2), nn.Dropout(dropout)])
            in_d = h
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(in_d, 1)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(torch.cat([x, w], dim=-1))
        return self.head(feat), feat


class ConditionalGAN(BaseConditionalGenerator):
    """Conditional GAN with label smoothing and feature matching to mitigate mode collapse."""

    def __init__(
        self,
        x_dim: int,
        w_num_dim: int,
        w_bin_dim: int,
        noise_dim: int = 32,
        generator_dims: list[int] | None = None,
        discriminator_dims: list[int] | None = None,
        dropout: float = 0.2,
        lr_g: float = 2e-4,
        lr_d: float = 2e-4,
        betas: tuple[float, float] = (0.5, 0.999),
        label_smoothing: float = 0.1,
        feature_matching_weight: float = 1.0,
        epochs: int = 40,
        grad_clip: float = 1.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.x_dim = x_dim
        self.w_num_dim = w_num_dim
        self.w_bin_dim = w_bin_dim
        self.w_dim = w_num_dim + w_bin_dim
        self.noise_dim = noise_dim
        self.generator_dims = generator_dims or [128, 128]
        self.discriminator_dims = discriminator_dims or [128, 64]
        self.dropout = dropout
        self.lr_g = lr_g
        self.lr_d = lr_d
        self.betas = tuple(betas)
        self.label_smoothing = label_smoothing
        self.feature_matching_weight = feature_matching_weight
        self.epochs = epochs
        self.grad_clip = grad_clip
        self.device = torch.device(device)

        self.G = _Generator(x_dim, noise_dim, w_num_dim, w_bin_dim, self.generator_dims, dropout).to(self.device)
        self.D = _Discriminator(x_dim, self.w_dim, self.discriminator_dims, dropout).to(self.device)

        self.history: dict[str, list[float]] = {
            "d_loss": [],
            "g_loss": [],
            "val_energy": [],
        }
        self.training_time: float = 0.0

    def train(self, train_loader: DataLoader, validation_loader: DataLoader) -> dict[str, list[float]]:
        t0 = time.perf_counter()
        opt_g = torch.optim.Adam(self.G.parameters(), lr=self.lr_g, betas=self.betas)
        opt_d = torch.optim.Adam(self.D.parameters(), lr=self.lr_d, betas=self.betas)
        bce = nn.BCEWithLogitsLoss()

        best_val_energy = float("inf")
        best_g_state: dict[str, Any] | None = None
        best_d_state: dict[str, Any] | None = None

        for epoch in range(1, self.epochs + 1):
            self.G.train()
            self.D.train()
            d_losses, g_losses = [], []

            for x_b, w_b in train_loader:
                x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                bsz = x_b.shape[0]
                real_lbl = torch.full((bsz, 1), 1.0 - self.label_smoothing, device=self.device)
                fake_lbl = torch.zeros((bsz, 1), device=self.device)

                # 1. Update Discriminator
                opt_d.zero_grad()
                z = torch.randn(bsz, self.noise_dim, device=self.device)
                w_fake = self.G(x_b, z).detach()
                d_real_logits, _ = self.D(x_b, w_b)
                d_fake_logits, _ = self.D(x_b, w_fake)
                d_loss = 0.5 * (bce(d_real_logits, real_lbl) + bce(d_fake_logits, fake_lbl))
                d_loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.D.parameters(), self.grad_clip)
                opt_d.step()

                # 2. Update Generator
                opt_g.zero_grad()
                z = torch.randn(bsz, self.noise_dim, device=self.device)
                w_gen = self.G(x_b, z)
                d_gen_logits, feat_gen = self.D(x_b, w_gen)
                with torch.no_grad():
                    _, feat_real = self.D(x_b, w_b)
                adv_loss = bce(d_gen_logits, torch.ones((bsz, 1), device=self.device))
                fm_loss = nn.functional.mse_loss(feat_gen.mean(dim=0), feat_real.mean(dim=0))
                g_loss = adv_loss + self.feature_matching_weight * fm_loss
                g_loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.G.parameters(), self.grad_clip)
                opt_g.step()

                d_losses.append(d_loss.item())
                g_losses.append(g_loss.item())

            # Validation energy score in model units
            self.G.eval()
            val_scores = []
            with torch.no_grad():
                for x_b, w_b in validation_loader:
                    x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                    val_scores.append(validation_energy(self.G, x_b, w_b, self.noise_dim, self.w_num_dim).item())

            mean_d = float(np.mean(d_losses))
            mean_g = float(np.mean(g_losses))
            mean_val = float(np.mean(val_scores))
            self.history["d_loss"].append(mean_d)
            self.history["g_loss"].append(mean_g)
            self.history["val_energy"].append(mean_val)

            if mean_val < best_val_energy:
                best_val_energy = mean_val
                best_g_state = {k: v.cpu().clone() for k, v in self.G.state_dict().items()}
                best_d_state = {k: v.cpu().clone() for k, v in self.D.state_dict().items()}

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "CGAN Epoch %02d/%02d | D=%.4f | G=%.4f | val_energy=%.4f",
                    epoch, self.epochs, mean_d, mean_g, mean_val,
                )

        self.final_g_state = {k: v.cpu().clone() for k, v in self.G.state_dict().items()}
        self.final_d_state = {k: v.cpu().clone() for k, v in self.D.state_dict().items()}
        if best_g_state is not None and best_d_state is not None:
            self.G.load_state_dict(best_g_state)
            self.D.load_state_dict(best_d_state)

        self.training_time = time.perf_counter() - t0
        return self.history

    @torch.no_grad()
    def generate(self, X: np.ndarray, num_samples: int = 1, batch_size: int = 2048, generator: torch.Generator | None = None) -> np.ndarray:
        self.G.eval()
        x_tensor = torch.as_tensor(X, dtype=torch.float32)
        n = x_tensor.shape[0]
        all_samples: list[np.ndarray] = []

        for _ in range(num_samples):
            outs = []
            for start in range(0, n, batch_size):
                xb = x_tensor[start : start + batch_size].to(self.device)
                z = torch.randn(xb.shape[0], self.noise_dim, device=self.device, generator=generator)
                outs.append(self.G(xb, z).cpu().numpy())
            all_samples.append(np.vstack(outs).astype(np.float32))

        if num_samples == 1:
            return all_samples[0]
        return np.stack(all_samples, axis=0)

    def _model_config(self) -> dict[str, Any]:
        return {
            "model_type": "gan",
            "x_dim": self.x_dim,
            "w_num_dim": self.w_num_dim,
            "w_bin_dim": self.w_bin_dim,
            "noise_dim": self.noise_dim,
            "generator_dims": self.generator_dims,
            "discriminator_dims": self.discriminator_dims,
            "dropout": self.dropout,
        }

    def save(self, path: str | Path) -> Path:
        out_dir = Path(path)
        best_path = save_checkpoint(
            model_dir=out_dir,
            filename="best.pt",
            state={"G_state_dict": self.G.state_dict(), "D_state_dict": self.D.state_dict()},
            model_config=self._model_config(),
            training_metadata={
                "training_time": self.training_time,
                "epochs_trained": len(self.history["d_loss"]),
                "device": str(self.device),
            },
            history=self.history,
        )
        if hasattr(self, "final_g_state"):
            save_checkpoint(
                model_dir=out_dir,
                filename="final.pt",
                state={"G_state_dict": self.final_g_state, "D_state_dict": self.final_d_state},
            )
        return best_path

    def load(self, path: str | Path) -> "ConditionalGAN":
        in_path = Path(path)
        if in_path.is_dir():
            in_path = in_path / "best.pt"
        ckpt = load_checkpoint(in_path, map_location=self.device)
        self.G.load_state_dict(ckpt["G_state_dict"])
        self.D.load_state_dict(ckpt["D_state_dict"])
        self.G.to(self.device)
        self.D.to(self.device)
        return self
