"""Base interface for all conditional generative models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch


class BaseConditionalGenerator(ABC):
    """Abstract base class for generators consuming the encoded conditioning matrix."""

    @abstractmethod
    def train(self, train_loader: Any, validation_loader: Any) -> dict[str, list[float]]:
        """Train the conditional generator using training and validation data loaders."""

    @abstractmethod
    def generate(self, X: np.ndarray, num_samples: int = 1) -> np.ndarray:
        """Generate W from the encoded conditioning matrix.

        Args:
            X: Encoded conditioning of shape ``(N, x_dim)``. Phase 2 includes known Y.
            num_samples: Number of samples per connection.
                If ``num_samples == 1``, returns shape ``(N, w_dim)``.
                If ``num_samples > 1``, returns shape ``(num_samples, N, w_dim)`` or
                aggregates if deterministic.

        Returns:
            Generated W in preprocessed space.
        """

    @abstractmethod
    def save(self, path: str | Path) -> Path:
        """Save model checkpoint and configuration to ``path``."""

    @abstractmethod
    def load(self, path: str | Path) -> "BaseConditionalGenerator":
        """Load model checkpoint and configuration from ``path``."""


def validation_energy(generator, condition, target, noise_dim, num_dim):
    """Two independent draws for an energy-score estimate in model units."""
    outputs = generator(
        condition.repeat(2, 1),
        torch.randn(2 * len(condition), noise_dim, device=condition.device),
    )
    outputs[:, num_dim:] = torch.bernoulli(outputs[:, num_dim:])
    first, second = outputs.chunk(2)
    return 0.5 * (
        (first - target).norm(dim=1) + (second - target).norm(dim=1)
        - (first - second).norm(dim=1)
    ).mean()
