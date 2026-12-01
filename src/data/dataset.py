"""PyTorch Dataset and DataLoader builders for conditional tabular generation."""

from typing import Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


class TabularConditionalDataset(Dataset):
    """PyTorch Dataset yielding ``(X, W)`` pairs for conditional generation."""

    def __init__(self, x_data: np.ndarray, w_data: np.ndarray) -> None:
        if len(x_data) != len(w_data):
            raise ValueError(f"X and W length mismatch: {len(x_data)} vs {len(w_data)}")
        self.x = torch.as_tensor(x_data, dtype=torch.float32)
        self.w = torch.as_tensor(w_data, dtype=torch.float32)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.w[idx]


def create_train_val_loaders(
    x_train: np.ndarray,
    w_train: np.ndarray,
    validation_split: float = 0.15,
    batch_size: int = 256,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader, np.ndarray, np.ndarray]:
    """Split training arrays into train/validation and build PyTorch DataLoaders.

    Note:
        Only training observations are used here; test data is never touched.

    Returns:
        ``(train_loader, val_loader, train_indices, val_indices)``
    """
    indices = np.arange(len(x_train))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=validation_split,
        random_state=seed,
        shuffle=True,
    )

    train_ds = torch.utils.data.TensorDataset(
        torch.as_tensor(x_train[train_idx], dtype=torch.float32),
        torch.as_tensor(w_train[train_idx], dtype=torch.float32),
    )
    val_ds = torch.utils.data.TensorDataset(
        torch.as_tensor(x_train[val_idx], dtype=torch.float32),
        torch.as_tensor(w_train[val_idx], dtype=torch.float32),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader, train_idx, val_idx
