"""
dataset.py — PyTorch Dataset wrapping the windowed interferometer data.

Each sample is a window of shape (1, T, 11) — treated as a single-channel
"image" with T rows (time) and 11 columns (chords).  The CNN sees this as
a 2-D spatial-temporal pattern.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from typing import Optional, List, Tuple
import config


class SnakeDataset(Dataset):
    """
    Parameters
    ----------
    X      : (N, T, 11) float32 — normalised window data
    labels : (N,)       int32   — 0/1 snake label
    params : (N, 4)     float32 — regression targets [A, f_Hz, phi, width]
             Can be None if regression is not used.
    augment : bool — apply random horizontal flip and additive Gaussian noise
    """

    def __init__(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        params: Optional[np.ndarray] = None,
        augment: bool = False,
    ):
        self.X       = torch.from_numpy(X)            # (N, T, 11)
        self.labels  = torch.from_numpy(labels.astype(np.float32))  # (N,)
        self.params  = (
            torch.from_numpy(params) if params is not None
            else torch.zeros(len(X), config.REGRESSION_DIM)
        )
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x     = self.X[idx].clone()      # (T, 11)
        label = self.labels[idx]
        param = self.params[idx].clone() # (4,)

        if self.augment:
            # ── Flip chord axis (left-right mirror of the plasma cross-section)
            if torch.rand(1).item() > 0.5:
                x = x.flip(dims=[1])   # flip across chord dim

            # ── Time-axis jitter: randomly shift the window ±8 samples
            shift = int((torch.rand(1).item() - 0.5) * 16)
            if shift > 0:
                x = torch.cat([x[shift:], x[:shift]], dim=0)
            elif shift < 0:
                x = torch.cat([x[shift:], x[:shift]], dim=0)

            # ── Gaussian noise (10% of std — stronger than before to prevent memorization)
            x = x + 0.10 * torch.randn_like(x)

            # ── Random amplitude scaling in [0.8, 1.2]
            scale = 0.8 + 0.4 * torch.rand(1).item()
            x = x * scale

        # Add channel dimension: (T, 11) → (1, T, 11)
        x = x.unsqueeze(0)
        return x, label, param


def make_split_mask(
    shot_indices: np.ndarray,
    shot_names: List[str],
    train_shot_names: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given per-window shot indices and the train/val shot name lists,
    return boolean masks for train and val windows.
    """
    train_set = set(train_shot_names)
    name_arr  = np.array([shot_names[i] for i in shot_indices])
    train_mask = np.array([n in train_set for n in name_arr])
    val_mask   = ~train_mask
    return train_mask, val_mask


def make_dataloaders(
    X: np.ndarray,
    labels: np.ndarray,
    params: np.ndarray,
    shot_indices: np.ndarray,
    shot_names: List[str],
    train_shot_names: List[str],
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader]:
    """Build train and validation DataLoaders with shot-level split."""

    train_mask, val_mask = make_split_mask(shot_indices, shot_names, train_shot_names)

    X_tr, y_tr, p_tr = X[train_mask], labels[train_mask], params[train_mask]
    X_va, y_va, p_va = X[val_mask],   labels[val_mask],   params[val_mask]

    print(f"Train: {len(X_tr)} windows  "
          f"({y_tr.sum()} snake = {y_tr.mean():.1%})")
    print(f"Val:   {len(X_va)} windows  "
          f"({y_va.sum()} snake = {y_va.mean():.1%})")

    train_ds = SnakeDataset(X_tr, y_tr, p_tr, augment=True)
    val_ds   = SnakeDataset(X_va, y_va, p_va, augment=False)

    # ── Weighted sampler to handle class imbalance ─────────────────────────
    n_pos = int(y_tr.sum())
    n_neg = len(y_tr) - n_pos
    if n_pos == 0 or n_neg == 0:
        sampler = None
        shuffle = True
    else:
        w_pos = len(y_tr) / (2 * n_pos)
        w_neg = len(y_tr) / (2 * n_neg)
        weights = np.where(y_tr == 1, w_pos, w_neg)
        sampler = WeightedRandomSampler(
            torch.from_numpy(weights).float(), num_samples=len(weights), replacement=True
        )
        shuffle = False   # sampler handles shuffling

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader
