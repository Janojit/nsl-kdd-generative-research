"""Conditional Variational Autoencoder (CVAE) for P(W | C), where C contains X and Y generation."""

from __future__ import annotations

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


class _CVAENet(nn.Module):
    """Encoder q(z | C, W) and Decoder p(W | C, z)."""

    def __init__(
        self,
        x_dim: int,
        w_num_dim: int,
        w_bin_dim: int,
        latent_dim: int,
        encoder_dims: list[int],
        decoder_dims: list[int],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.w_dim = w_num_dim + w_bin_dim
        self.w_num_dim = w_num_dim
        self.w_bin_dim = w_bin_dim
        self.latent_dim = latent_dim

        # Encoder: (X, W) -> mu, logvar
        enc_layers: list[nn.Module] = []
        in_d = x_dim + self.w_dim
        for h in encoder_dims:
            enc_layers.extend([nn.Linear(in_d, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.2), nn.Dropout(dropout)])
            in_d = h
        self.encoder = nn.Sequential(*enc_layers)
        self.fc_mu = nn.Linear(in_d, latent_dim)
        self.fc_logvar = nn.Linear(in_d, latent_dim)

        # Decoder: (X, z) -> W_num, W_bin_logits
        dec_layers: list[nn.Module] = []
        in_d = x_dim + latent_dim
        for h in decoder_dims:
            dec_layers.extend([nn.Linear(in_d, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.2), nn.Dropout(dropout)])
            in_d = h
        self.decoder = nn.Sequential(*dec_layers)
        self.num_head = nn.Linear(in_d, w_num_dim) if w_num_dim > 0 else None
        self.bin_head = nn.Linear(in_d, w_bin_dim) if w_bin_dim > 0 else None

    def encode(self, x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(torch.cat([x, w], dim=-1))
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10.0, 10.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, x: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        h = self.decoder(torch.cat([x, z], dim=-1))
        num_out = self.num_head(h) if self.num_head is not None else None
        bin_logits = self.bin_head(h) if self.bin_head is not None else None
        return num_out, bin_logits

    def forward(
        self, x: torch.Tensor, w: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, w)
        z = self.reparameterize(mu, logvar)
        num_out, bin_logits = self.decode(x, z)
        return num_out, bin_logits, mu, logvar


class ConditionalVAE(BaseConditionalGenerator):
    """Conditional Variational Autoencoder implementing BaseConditionalGenerator."""

    def __init__(
        self,
        x_dim: int,
        w_num_dim: int,
        w_bin_dim: int,
        latent_dim: int = 16,
        encoder_dims: list[int] | None = None,
        decoder_dims: list[int] | None = None,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        kl_weight: float = 0.5,
        kl_annealing_epochs: int = 10,
        epochs: int = 40,
        patience: int = 8,
        lr_patience: int = 4,
        lr_factor: float = 0.5,
        grad_clip: float = 1.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.x_dim = x_dim
        self.w_num_dim = w_num_dim
        self.w_bin_dim = w_bin_dim
        self.latent_dim = latent_dim
        self.encoder_dims = encoder_dims or [128, 64]
        self.decoder_dims = decoder_dims or [64, 128]
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.kl_weight = kl_weight
        self.kl_annealing_epochs = max(1, kl_annealing_epochs)
        self.epochs = epochs
        self.patience = patience
        self.lr_patience = lr_patience
        self.lr_factor = lr_factor
        self.grad_clip = grad_clip
        self.device = torch.device(device)

        self.net = _CVAENet(
            x_dim=x_dim,
            w_num_dim=w_num_dim,
            w_bin_dim=w_bin_dim,
            latent_dim=latent_dim,
            encoder_dims=self.encoder_dims,
            decoder_dims=self.decoder_dims,
            dropout=dropout,
        ).to(self.device)
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_recon": [],
            "train_kl": [],
        }
        self.training_time: float = 0.0

    def _loss_fn(
        self,
        num_out: torch.Tensor | None,
        bin_logits: torch.Tensor | None,
        w: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recon = torch.tensor(0.0, device=w.device)
        if num_out is not None and self.w_num_dim > 0:
            recon = recon + nn.functional.mse_loss(num_out, w[:, : self.w_num_dim], reduction="mean")
        if bin_logits is not None and self.w_bin_dim > 0:
            recon = recon + nn.functional.binary_cross_entropy_with_logits(
                bin_logits, w[:, self.w_num_dim :], reduction="mean"
            )
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        total = recon + beta * kl
        return total, recon, kl

    def train(self, train_loader: DataLoader, validation_loader: DataLoader) -> dict[str, list[float]]:
        t0 = time.perf_counter()
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=self.lr_factor, patience=self.lr_patience
        )

        best_val = float("inf")
        best_state: dict[str, Any] | None = None
        wait = 0

        for epoch in range(1, self.epochs + 1):
            beta = self.kl_weight * min(1.0, epoch / float(self.kl_annealing_epochs))
            self.net.train()
            t_tot, t_rec, t_kl = [], [], []
            for x_b, w_b in train_loader:
                x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                optimizer.zero_grad()
                num_out, bin_logits, mu, logvar = self.net(x_b, w_b)
                loss, rec, kl = self._loss_fn(num_out, bin_logits, w_b, mu, logvar, beta)
                loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
                optimizer.step()
                t_tot.append(loss.item())
                t_rec.append(rec.item())
                t_kl.append(kl.item())

            self.net.eval()
            v_tot = []
            with torch.no_grad():
                for x_b, w_b in validation_loader:
                    x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                    num_out, bin_logits, mu, logvar = self.net(x_b, w_b)
                    loss, _, _ = self._loss_fn(num_out, bin_logits, w_b, mu, logvar, self.kl_weight)
                    v_tot.append(loss.item())

            mean_t = float(np.mean(t_tot))
            mean_v = float(np.mean(v_tot))
            scheduler.step(mean_v)

            self.history["train_loss"].append(mean_t)
            self.history["val_loss"].append(mean_v)
            self.history["train_recon"].append(float(np.mean(t_rec)))
            self.history["train_kl"].append(float(np.mean(t_kl)))

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "CVAE Epoch %02d/%02d | train=%.4f (recon=%.4f, kl=%.4f) | val=%.4f",
                    epoch, self.epochs, mean_t, np.mean(t_rec), np.mean(t_kl), mean_v,
                )

            if mean_v < best_val:
                best_val = mean_v
                best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    logger.info("CVAE early stopping at epoch %d", epoch)
                    break

        self.final_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.training_time = time.perf_counter() - t0
        return self.history

    @torch.no_grad()
    def generate(self, X: np.ndarray, num_samples: int = 1, batch_size: int = 2048, generator: torch.Generator | None = None) -> np.ndarray:
        self.net.eval()
        x_tensor = torch.as_tensor(X, dtype=torch.float32)
        n = x_tensor.shape[0]
        all_samples: list[np.ndarray] = []

        for _ in range(num_samples):
            outs: list[np.ndarray] = []
            for start in range(0, n, batch_size):
                xb = x_tensor[start : start + batch_size].to(self.device)
                z = torch.randn(xb.shape[0], self.latent_dim, device=self.device, generator=generator)
                num_out, bin_logits = self.net.decode(xb, z)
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
            "model_type": "vae",
            "x_dim": self.x_dim,
            "w_num_dim": self.w_num_dim,
            "w_bin_dim": self.w_bin_dim,
            "latent_dim": self.latent_dim,
            "encoder_dims": self.encoder_dims,
            "decoder_dims": self.decoder_dims,
            "dropout": self.dropout,
        }

    def save(self, path: str | Path) -> Path:
        out_dir = Path(path)
        best_path = save_checkpoint(
            model_dir=out_dir,
            filename="best.pt",
            state={"model_state_dict": self.net.state_dict()},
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

    def load(self, path: str | Path) -> "ConditionalVAE":
        in_path = Path(path)
        if in_path.is_dir():
            in_path = in_path / "best.pt"
        ckpt = load_checkpoint(in_path, map_location=self.device)
        self.net.load_state_dict(ckpt["model_state_dict"])
        self.net.to(self.device)
        return self
