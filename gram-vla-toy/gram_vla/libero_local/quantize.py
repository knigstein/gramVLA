"""Train-bound normalization, two-bin soft targets, and the constant-axis guard."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from gram_vla.data import bin_centers, soft_targets


def train_bounds(actions: np.ndarray, eps: float) -> dict:
    """q01/q99 on the train rows. A tiny span is a constant axis, not a grid."""
    low = np.quantile(actions, 0.01, axis=0)
    high = np.quantile(actions, 0.99, axis=0)
    span = high - low
    constant = span < eps
    return {
        "q01": low.astype(np.float64),
        "q99": high.astype(np.float64),
        "constant": constant.astype(bool),
    }


def encode(actions: np.ndarray, bounds: dict) -> tuple[np.ndarray, np.ndarray]:
    """Clip to the train quantiles and map the interior onto [-1, 1].

    Constant axes stay at 0 and are flagged. The returned clip error is the
    distance from the original command to the clipped command, in command units.
    """
    raw = np.asarray(actions, dtype=np.float64)
    low = bounds["q01"]
    high = bounds["q99"]
    clipped = np.clip(raw, low, high)
    span = np.maximum(high - low, 1e-12)
    encoded = 2.0 * (clipped - low) / span - 1.0
    encoded[:, bounds["constant"]] = 0.0
    error = np.abs(clipped - raw)
    return encoded.astype(np.float32), error.astype(np.float64)


def decode(encoded: np.ndarray, bounds: dict) -> np.ndarray:
    low = bounds["q01"]
    high = bounds["q99"]
    span = high - low
    decoded = (np.asarray(encoded, dtype=np.float64) + 1.0) * 0.5 * span + low
    decoded[:, bounds["constant"]] = low[bounds["constant"]]
    return decoded


def soft_batch(encoded: np.ndarray, n_bins: int) -> Tensor:
    centers = bin_centers(n_bins, -1.0, 1.0)
    values = torch.as_tensor(encoded, dtype=torch.float32)
    return soft_targets(values, centers)
