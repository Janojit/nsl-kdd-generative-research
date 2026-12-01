"""Baseline models for expensive feature (W) reconstruction and X-only IDS.

Implements Section 7.5 baselines:
1. Mean/Median imputation baseline (unconditional statistical baseline).
2. Random Forest multi-output regression/classification baseline.
3. Multi-output MLP baseline (PyTorch).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from torch.utils.data import DataLoader

from src.models.base import BaseConditionalGenerator
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.logger import get_logger

logger = get_logger(__name__)


class MeanMedianBaseline(BaseConditionalGenerator):
    """Predicts training mean (for numerical W) and mode/median (for binary W)."""

    def __init__(self, w_num_dim: int, w_bin_dim: int, strategy: str = "mean") -> None:
        self.w_num_dim = w_num_dim
        self.w_bin_dim = w_bin_dim
        self.strategy = strategy
        self.w_template: np.ndarray | None = None
        self.training_time: float = 0.0

    def train(self, train_loader: Any, validation_loader: Any = None) -> dict[str, list[float]]:
        t0 = time.perf_counter()
        if isinstance(train_loader, DataLoader):
            w_all = np.concatenate([w.numpy() for _, w in train_loader], axis=0)
        else:
            w_all = np.asarray(train_loader, dtype=np.float32)

        num_part = w_all[:, : self.w_num_dim]
        bin_part = w_all[:, self.w_num_dim :]

        if self.strategy == "median":
            num_stat = np.median(num_part, axis=0) if self.w_num_dim > 0 else np.empty(0, dtype=np.float32)
        else:
            num_stat = np.mean(num_part, axis=0) if self.w_num_dim > 0 else np.empty(0, dtype=np.float32)

        bin_stat = (
            (np.mean(bin_part, axis=0) >= 0.5).astype(np.float32)
            if self.w_bin_dim > 0
            else np.empty(0, dtype=np.float32)
        )
        self.w_template = np.concatenate([num_stat, bin_stat]).astype(np.float32)
        self.training_time = time.perf_counter() - t0
        return {"train_loss": [0.0], "val_loss": [0.0]}

    def generate(self, X: np.ndarray, num_samples: int = 1) -> np.ndarray:
        if self.w_template is None:
            raise RuntimeError("MeanMedianBaseline must be trained before calling generate.")
        n = X.shape[0]
        single = np.tile(self.w_template, (n, 1))
        if num_samples == 1:
            return single
        return np.repeat(single[None, :, :], num_samples, axis=0)

    def save(self, path: str | Path) -> Path:
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = out_dir / "model.joblib"
        joblib.dump(
            {
                "w_num_dim": self.w_num_dim,
                "w_bin_dim": self.w_bin_dim,
                "strategy": self.strategy,
                "w_template": self.w_template,
                "training_time": self.training_time,
            },
            artifact_path,
        )
        with (out_dir / "model_config.json").open("w", encoding="utf-8") as f:
            json.dump({"model": f"{self.strategy}_baseline", "w_num_dim": self.w_num_dim, "w_bin_dim": self.w_bin_dim}, f, indent=2)
        return artifact_path

    def load(self, path: str | Path) -> "MeanMedianBaseline":
        in_path = Path(path)
        if in_path.is_dir():
            in_path = in_path / "model.joblib"
        data = joblib.load(in_path)
        self.w_num_dim = data["w_num_dim"]
        self.w_bin_dim = data["w_bin_dim"]
        self.strategy = data["strategy"]
        self.w_template = data["w_template"]
        self.training_time = data.get("training_time", 0.0)
        return self


class RandomForestBaseline(BaseConditionalGenerator):
    """Random Forest baseline: Multi-output Regressor for numerical W + Classifier for binary W."""

    def __init__(
        self,
        w_num_dim: int,
        w_bin_dim: int,
        n_estimators: int = 50,
        max_depth: int | None = 16,
        n_jobs: int = -1,
        seed: int = 42,
    ) -> None:
        self.w_num_dim = w_num_dim
        self.w_bin_dim = w_bin_dim
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.n_jobs = n_jobs
        self.seed = seed

        self.regressor: RandomForestRegressor | None = None
        self.classifiers: list[RandomForestClassifier | float] = []
        self.training_time: float = 0.0

    def train(self, train_loader: Any, validation_loader: Any = None) -> dict[str, list[float]]:
        t0 = time.perf_counter()
        if isinstance(train_loader, tuple):
            x_train, w_train = train_loader
        else:
            xs, ws = zip(*[(x.numpy(), w.numpy()) for x, w in train_loader])
            x_train = np.concatenate(xs, axis=0)
            w_train = np.concatenate(ws, axis=0)

        if self.w_num_dim > 0:
            self.regressor = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                n_jobs=self.n_jobs,
                random_state=self.seed,
            )
            self.regressor.fit(x_train, w_train[:, : self.w_num_dim])

        self.classifiers = []
        for j in range(self.w_bin_dim):
            y_bin = w_train[:, self.w_num_dim + j].astype(int)
            unique_classes = np.unique(y_bin)
            if len(unique_classes) < 2:
                self.classifiers.append(float(unique_classes[0]))
            else:
                clf = RandomForestClassifier(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    n_jobs=self.n_jobs,
                    random_state=self.seed + j,
                )
                clf.fit(x_train, y_bin)
                self.classifiers.append(clf)

        self.training_time = time.perf_counter() - t0
        logger.info("RandomForestBaseline trained in %.2fs", self.training_time)
        return {"train_loss": [0.0], "val_loss": [0.0]}

    def generate(self, X: np.ndarray, num_samples: int = 1) -> np.ndarray:
        parts: list[np.ndarray] = []
        if self.w_num_dim > 0:
            if self.regressor is None:
                raise RuntimeError("RandomForestBaseline regressor is not trained.")
            parts.append(self.regressor.predict(X))

        for clf in self.classifiers:
            if isinstance(clf, float):
                parts.append(np.full((X.shape[0], 1), clf, dtype=np.float32))
            else:
                probs = clf.predict_proba(X)
                pos_idx = list(clf.classes_).index(1) if 1 in clf.classes_ else 0
                parts.append(probs[:, pos_idx : pos_idx + 1])

        out = np.hstack(parts).astype(np.float32)
        if num_samples == 1:
            return out
        return np.repeat(out[None, :, :], num_samples, axis=0)

    def save(self, path: str | Path) -> Path:
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = out_dir / "model.joblib"
        joblib.dump(
            {
                "w_num_dim": self.w_num_dim,
                "w_bin_dim": self.w_bin_dim,
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "regressor": self.regressor,
                "classifiers": self.classifiers,
                "training_time": self.training_time,
            },
            artifact_path,
        )
        return artifact_path

    def load(self, path: str | Path) -> "RandomForestBaseline":
        in_path = Path(path)
        if in_path.is_dir():
            in_path = in_path / "model.joblib"
        data = joblib.load(in_path)
        self.w_num_dim = data["w_num_dim"]
        self.w_bin_dim = data["w_bin_dim"]
        self.regressor = data["regressor"]
        self.classifiers = data["classifiers"]
        self.training_time = data.get("training_time", 0.0)
        return self


class _MLPNet(nn.Module):
    def __init__(self, x_dim: int, w_num_dim: int, w_bin_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = x_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.num_head = nn.Linear(in_dim, w_num_dim) if w_num_dim > 0 else None
        self.bin_head = nn.Linear(in_dim, w_bin_dim) if w_bin_dim > 0 else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        h = self.backbone(x)
        num_out = self.num_head(h) if self.num_head is not None else None
        bin_logits = self.bin_head(h) if self.bin_head is not None else None
        return num_out, bin_logits


class MultiOutputMLPBaseline(BaseConditionalGenerator):
    """Deterministic multi-output MLP baseline predicting W from X."""

    def __init__(
        self,
        x_dim: int,
        w_num_dim: int,
        w_bin_dim: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        epochs: int = 30,
        patience: int = 6,
        device: torch.device | str = "cpu",
    ) -> None:
        self.x_dim = x_dim
        self.w_num_dim = w_num_dim
        self.w_bin_dim = w_bin_dim
        self.hidden_dims = hidden_dims or [128, 64]
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience
        self.device = torch.device(device)

        self.net = _MLPNet(x_dim, w_num_dim, w_bin_dim, self.hidden_dims, dropout).to(self.device)
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        self.training_time: float = 0.0

    def _compute_loss(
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
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_val = float("inf")
        best_state = None
        wait = 0

        for epoch in range(1, self.epochs + 1):
            self.net.train()
            train_losses = []
            for x_b, w_b in train_loader:
                x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                optimizer.zero_grad()
                num_out, bin_logits = self.net(x_b)
                loss = self._compute_loss(num_out, bin_logits, w_b)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            self.net.eval()
            val_losses = []
            with torch.no_grad():
                for x_b, w_b in validation_loader:
                    x_b, w_b = x_b.to(self.device), w_b.to(self.device)
                    num_out, bin_logits = self.net(x_b)
                    val_losses.append(self._compute_loss(num_out, bin_logits, w_b).item())

            t_loss = float(np.mean(train_losses))
            v_loss = float(np.mean(val_losses))
            self.history["train_loss"].append(t_loss)
            self.history["val_loss"].append(v_loss)

            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    logger.info("MLP baseline early stopping at epoch %d", epoch)
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.training_time = time.perf_counter() - t0
        return self.history

    @torch.no_grad()
    def generate(self, X: np.ndarray, num_samples: int = 1) -> np.ndarray:
        self.net.eval()
        x_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        num_out, bin_logits = self.net(x_t)
        parts: list[np.ndarray] = []
        if num_out is not None:
            parts.append(num_out.cpu().numpy())
        if bin_logits is not None:
            parts.append(torch.sigmoid(bin_logits).cpu().numpy())
        out = np.hstack(parts).astype(np.float32)
        if num_samples == 1:
            return out
        return np.repeat(out[None, :, :], num_samples, axis=0)

    def save(self, path: str | Path) -> Path:
        return save_checkpoint(
            model_dir=path,
            filename="best.pt",
            state={"model_state_dict": self.net.state_dict()},
            model_config={
                "x_dim": self.x_dim,
                "w_num_dim": self.w_num_dim,
                "w_bin_dim": self.w_bin_dim,
                "hidden_dims": self.hidden_dims,
                "dropout": self.dropout,
            },
            training_metadata={"training_time": self.training_time},
            history=self.history,
        )

    def load(self, path: str | Path) -> "MultiOutputMLPBaseline":
        in_path = Path(path)
        if in_path.is_dir():
            in_path = in_path / "best.pt"
        ckpt = load_checkpoint(in_path, map_location=self.device)
        self.net.load_state_dict(ckpt["model_state_dict"])
        self.net.to(self.device)
        return self
