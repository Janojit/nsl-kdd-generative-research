"""Base interface for all conditional generative models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class BaseConditionalGenerator(ABC):
    """Abstract base class defining the P(W | X) conditional generation interface."""

    @abstractmethod
    def train(self, train_loader: Any, validation_loader: Any) -> dict[str, list[float]]:
        """Train the conditional generator using training and validation data loaders."""

    @abstractmethod
    def generate(self, X: np.ndarray, num_samples: int = 1) -> np.ndarray:
        """Generate W conditioned on X.

        Args:
            X: Preprocessed input features of shape ``(N, x_dim)``.
            num_samples: Number of stochastic samples per X observation.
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
