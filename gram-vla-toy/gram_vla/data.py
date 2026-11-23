"""Paired synthetic scenes, scene-level splits, bins and soft targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


def bin_centers(n_bins: int = 33, low: float = -1.0, high: float = 1.0) -> Tensor:
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    return torch.linspace(low, high, n_bins, dtype=torch.float32)


def soft_targets(actions: Tensor, centers: Tensor) -> Tensor:
    """Put mass on the two neighboring bins so the mean equals ``actions``.

    ``actions`` has shape (...,). The result has shape (..., n_bins) and sums
    to one along the last axis. Actions outside the outer centers are clamped,
    and the expectation then matches the clamped value. The generator below
    stays inside the bin range, so that clamp is idle in the experiment.
    """
    if centers.ndim != 1 or centers.numel() < 2:
        raise ValueError("centers must be a 1-D grid with at least two bins")
    delta = centers[1] - centers[0]
    pos = ((actions - centers[0]) / delta).clamp(0, centers.numel() - 1)
    lo = torch.floor(pos).to(dtype=torch.long)
    hi = torch.clamp(lo + 1, max=centers.numel() - 1)
    frac = (pos - lo.to(dtype=pos.dtype)).clamp(0, 1)
    frac = torch.where(hi == lo, torch.zeros_like(frac), frac)
    out = actions.new_zeros(*actions.shape, centers.numel())
    out.scatter_add_(-1, lo.unsqueeze(-1), (1.0 - frac).unsqueeze(-1))
    out.scatter_add_(-1, hi.unsqueeze(-1), frac.unsqueeze(-1))
    return out


def soft_nll(logits: Tensor, target: Tensor) -> Tensor:
    """Soft cross-entropy, averaged over batch elements and the two axes."""
    log_p = torch.log_softmax(logits, dim=-1)
    return -(target * log_p).sum(dim=-1).mean()


@dataclass
class Bundle:
    """Both instructions of each scene, stored as consecutive rows."""

    name: str
    xy: Tensor
    instr: Tensor
    action: Tensor
    soft: Tensor
    scene_id: Tensor

    def __len__(self) -> int:
        return int(self.xy.shape[0])


class ExampleDataset(Dataset):
    def __init__(self, bundle: Bundle):
        self.bundle = bundle

    def __len__(self) -> int:
        return len(self.bundle)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        bundle = self.bundle
        return {
            "xy": bundle.xy[index],
            "instr": bundle.instr[index],
            "action": bundle.action[index],
            "soft": bundle.soft[index],
            "scene_id": bundle.scene_id[index],
        }


def generate_bundles(
    n_train: int,
    n_val: int,
    n_cal: int,
    n_test: int,
    data_seed: int,
    kappa: float = 0.45,
    min_action_sep: float = 0.2,
    coord_low: float = -1.0,
    coord_high: float = 1.0,
    n_bins: int = 33,
    bin_low: float = -1.0,
    bin_high: float = 1.0,
) -> dict[str, Bundle]:
    """Sample scenes, drop ambiguous ones, then split by scene.

    Coordinates are drawn independently from ``[coord_low, coord_high]``.
    A scene is kept when ``||a*_A - a*_B||`` is at least ``min_action_sep``.
    Both instructions of a kept scene are written into the same split.
    """
    counts = {
        "train": n_train,
        "val": n_val,
        "calibration": n_cal,
        "test": n_test,
    }
    if min(counts.values()) < 1:
        raise ValueError("every split needs at least one scene")
    need = sum(counts.values())
    rng = np.random.default_rng(data_seed)
    xr_all, xa_all, xb_all = _sample_scenes(
        need, rng, kappa, min_action_sep, coord_low, coord_high
    )
    order = rng.permutation(need)
    xr_all, xa_all, xb_all = xr_all[order], xa_all[order], xb_all[order]
    centers = bin_centers(n_bins, bin_low, bin_high)

    bundles: dict[str, Bundle] = {}
    cursor = 0
    for name, count in counts.items():
        sl = slice(cursor, cursor + count)
        bundles[name] = _scenes_to_bundle(
            name,
            xr_all[sl],
            xa_all[sl],
            xb_all[sl],
            scene_offset=cursor,
            kappa=kappa,
            centers=centers,
        )
        cursor += count
    return bundles


def _sample_scenes(
    need: int,
    rng: np.random.Generator,
    kappa: float,
    min_action_sep: float,
    low: float,
    high: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xr_parts: list[np.ndarray] = []
    xa_parts: list[np.ndarray] = []
    xb_parts: list[np.ndarray] = []
    got = 0
    while got < need:
        draw = max(need * 2, 1024)
        xr = rng.uniform(low, high, size=(draw, 2))
        xa = rng.uniform(low, high, size=(draw, 2))
        xb = rng.uniform(low, high, size=(draw, 2))
        # a*_A - a*_B = kappa (x_A - x_B), so the threshold is a minimum
        # separation of the two target actions, not of the raw coordinates.
        separation = kappa * np.linalg.norm(xa - xb, axis=1)
        keep = separation >= min_action_sep
        xr_parts.append(xr[keep])
        xa_parts.append(xa[keep])
        xb_parts.append(xb[keep])
        got += int(keep.sum())
    return (
        np.concatenate(xr_parts, axis=0)[:need],
        np.concatenate(xa_parts, axis=0)[:need],
        np.concatenate(xb_parts, axis=0)[:need],
    )


def _scenes_to_bundle(
    name: str,
    xr: np.ndarray,
    xa: np.ndarray,
    xb: np.ndarray,
    scene_offset: int,
    kappa: float,
    centers: Tensor,
) -> Bundle:
    n_scenes = int(xr.shape[0])
    action_a = kappa * (xa - xr)
    action_b = kappa * (xb - xr)
    xy = np.zeros((2 * n_scenes, 4, 2), dtype=np.float32)
    xy[0::2, 0] = xr
    xy[0::2, 1] = xa
    xy[0::2, 2] = xb
    xy[1::2, 0] = xr
    xy[1::2, 1] = xa
    xy[1::2, 2] = xb
    action64 = np.zeros((2 * n_scenes, 2), dtype=np.float64)
    action64[0::2] = action_a
    action64[1::2] = action_b
    action = torch.from_numpy(action64.astype(np.float32))
    # Soft labels are built from the stored float32 actions, in float64, so
    # their expectation reproduces the tensor the loss and the metrics see.
    soft = soft_targets(action.double(), centers.double()).to(dtype=torch.float32)
    instr = torch.zeros(2 * n_scenes, dtype=torch.long)
    instr[1::2] = 1
    scene_id = torch.arange(scene_offset, scene_offset + n_scenes, dtype=torch.long)
    scene_id = scene_id.repeat_interleave(2)
    return Bundle(
        name=name,
        xy=torch.from_numpy(xy),
        instr=instr,
        action=action,
        soft=soft,
        scene_id=scene_id,
    )
