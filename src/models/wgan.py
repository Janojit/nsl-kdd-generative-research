"""Conditional Wasserstein GAN with Gradient Penalty (WGAN-GP) for P(W | C), where C contains X and Y generation."""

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


class _WGANGenerator(nn.Module):
    def __init__(
        self,
        x_dim: int,
        noise_dim: int,
        w_num_dim: int,
        w_bin_dim: int,
        hidden_dims: list[int],
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = x_dim + noise_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_d, h), nn.LayerNorm(h), nn.LeakyReLU(0.2)])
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


class _WGANCritic(nn.Module):
    """Wasserstein Critic D(X, W) -> real-valued score (no BatchNorm, no Sigmoid)."""

    def __init__(self, x_dim: int, w_dim: int, hidden_dims: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = x_dim + w_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_d, h), nn.LayerNorm(h), nn.LeakyReLU(0.2)])
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, w], dim=-1))


class ConditionalWGANGP(BaseConditionalGenerator):
    """Conditional WGAN-GP implementing BaseConditionalGenerator."""

    def __init__(
        self,
        x_dim: int,
        w_num_dim: int,
        w_bin_dim: int,
        noise_dim: int = 32,
        generator_dims: list[int] | None = None,
        critic_dims: list[int] | None = None,
        lr_g: float = 1e-4,
        lr_c: float = 1e-4,
        betas: tuple[float, float] = (0.0, 0.9),
        critic_iterations: int = 5,
        gradient_penalty_weight: float = 10.0,
        epochs: int = 40,
        device: torch.device | str = "cpu",
    ) -> None:
        self.x_dim = x_dim
        self.w_num_dim = w_num_dim
        self.w_bin_dim = w_bin_dim
        self.w_dim = w_num_dim + w_bin_dim
        self.noise_dim = noise_dim
        self.generator_dims = generator_dims or [128, 128]
        self.critic_dims = critic_dims or [128, 64]
        self.lr_g = lr_g
        self.lr_c = lr_c
        self.betas = tuple(betas)
        self.critic_iterations = critic_iterations
        self.gp_weight = gradient_penalty_weight
        self.epochs = epochs
        self.device = torch.device(device)

        self.G = _WGANGenerator(x_dim, noise_dim, w_num_dim, w_bin_dim, self.generator_dims).to(self.device)
        self.C = _WGANCritic(x_dim, self.w_dim, self.critic_dims).to(self.device)

        self.history: dict[str, list[float]] = {
            "critic_loss": [],
            "generator_loss": [],
            "wasserstein_est": [],
            "gradient_penalty": [],
            "val_energy": [],
        }
        self.training_time: float = 0.0

    def _gradient_penalty(self, x: torch.Tensor, w_real: torch.Tensor, w_fake: torch.Tensor) -> torch.Tensor:
        bsz = w_real.shape[0]
        alpha = torch.rand(bsz, 1, device=self.device)
        w_interp = (alpha * w_real + (1.0 - alpha) * w_fake).requires_grad_(True)
        c_interp = self.C(x, w_interp)
        grads = torch.autograd.grad(
            outputs=c_interp,
            inputs=w_interp,
            grad_outputs=torch.ones_like(c_interp),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        grad_norm = grads.view(bsz, -1).norm(2, dim=1)
        return ((grad_norm - 1.0) ** 2).mean()

    def train(self, train_loader: DataLoader, validation_loader: DataLoader) -> dict[str, list[float]]:
        t0 = time.perf_counter()
        opt_g = torch.optim.Adam(self.G.parameters(), lr=self.lr_g, betas=self.betas)
        opt_c = torch.optim.Adam(self.C.parameters(), lr=self.lr_c, betas=self.betas)

        best_val_energy = float("inf")
        best_g_state: dict[str, Any] | None = None
        best_c_state: dict[str, Any] | None = None
        critic_steps = 0

        for epoch in range(1, self.epochs + 1):
            self.G.train()
            self.C.train()
            c_losses, g_losses, w_ests, gps = [], [], [], []

            for x_b, w_b in train_loader:
                x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                bsz = x_b.shape[0]

                # Critic update
                opt_c.zero_grad()
                z = torch.randn(bsz, self.noise_dim, device=self.device)
                w_fake = self.G(x_b, z).detach()
                c_real = self.C(x_b, w_b).mean()
                c_fake = self.C(x_b, w_fake).mean()
                gp = self._gradient_penalty(x_b, w_b, w_fake)
                w_est = c_real - c_fake
                c_loss = -w_est + self.gp_weight * gp
                c_loss.backward()
                opt_c.step()
                critic_steps += 1

                c_losses.append(c_loss.item())
                w_ests.append(w_est.item())
                gps.append(gp.item())

                # Generator update every critic_iterations steps
                if critic_steps % self.critic_iterations == 0:
                    opt_g.zero_grad()
                    z = torch.randn(bsz, self.noise_dim, device=self.device)
                    w_gen = self.G(x_b, z)
                    g_loss = -self.C(x_b, w_gen).mean()
                    g_loss.backward()
                    opt_g.step()
                    g_losses.append(g_loss.item())

            self.G.eval()
            val_scores = []
            with torch.no_grad():
                for x_b, w_b in validation_loader:
                    x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                    val_scores.append(validation_energy(self.G, x_b, w_b, self.noise_dim, self.w_num_dim).item())

            mean_c = float(np.mean(c_losses))
            mean_g = float(np.mean(g_losses)) if g_losses else 0.0
            mean_w = float(np.mean(w_ests))
            mean_gp = float(np.mean(gps))
            mean_val = float(np.mean(val_scores))

            self.history["critic_loss"].append(mean_c)
            self.history["generator_loss"].append(mean_g)
            self.history["wasserstein_est"].append(mean_w)
            self.history["gradient_penalty"].append(mean_gp)
            self.history["val_energy"].append(mean_val)

            if mean_val < best_val_energy:
                best_val_energy = mean_val
                best_g_state = {k: v.cpu().clone() for k, v in self.G.state_dict().items()}
                best_c_state = {k: v.cpu().clone() for k, v in self.C.state_dict().items()}

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "WGAN-GP Epoch %02d/%02d | C=%.4f | G=%.4f | W_est=%.4f | GP=%.4f | val_energy=%.4f",
                    epoch, self.epochs, mean_c, mean_g, mean_w, mean_gp, mean_val,
                )

        self.final_g_state = {k: v.cpu().clone() for k, v in self.G.state_dict().items()}
        self.final_c_state = {k: v.cpu().clone() for k, v in self.C.state_dict().items()}
        if best_g_state is not None and best_c_state is not None:
            self.G.load_state_dict(best_g_state)
            self.C.load_state_dict(best_c_state)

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
            "model_type": "wgan",
            "x_dim": self.x_dim,
            "w_num_dim": self.w_num_dim,
            "w_bin_dim": self.w_bin_dim,
            "noise_dim": self.noise_dim,
            "generator_dims": self.generator_dims,
            "critic_dims": self.critic_dims,
        }

    def save(self, path: str | Path) -> Path:
        out_dir = Path(path)
        best_path = save_checkpoint(
            model_dir=out_dir,
            filename="best.pt",
            state={"G_state_dict": self.G.state_dict(), "C_state_dict": self.C.state_dict()},
            model_config=self._model_config(),
            training_metadata={
                "training_time": self.training_time,
                "epochs_trained": len(self.history["critic_loss"]),
                "device": str(self.device),
            },
            history=self.history,
        )
        if hasattr(self, "final_g_state"):
            save_checkpoint(
                model_dir=out_dir,
                filename="final.pt",
                state={"G_state_dict": self.final_g_state, "C_state_dict": self.final_c_state},
            )
        return best_path

    def load(self, path: str | Path) -> "ConditionalWGANGP":
        in_path = Path(path)
        if in_path.is_dir():
            in_path = in_path / "best.pt"
        ckpt = load_checkpoint(in_path, map_location=self.device)
        self.G.load_state_dict(ckpt["G_state_dict"])
        self.C.load_state_dict(ckpt["C_state_dict"])
        self.G.to(self.device)
        self.C.to(self.device)
        return self
