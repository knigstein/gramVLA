"""Paired synthetic scenes, scene-level splits, bins and soft targets."""

from __future__ import annotations

import math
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


def circular_soft_targets(actions: Tensor, centers: Tensor) -> Tensor:
    """Two neighboring bins on a circle, wrapping from the last bin to the first."""
    n_bins = int(centers.numel())
    step = centers[1] - centers[0]
    pos = torch.remainder((actions - centers[0]) / step, n_bins)
    lo = torch.floor(pos).to(dtype=torch.long) % n_bins
    hi = (lo + 1) % n_bins
    frac = (pos - torch.floor(pos)).clamp(0, 1)
    out = actions.new_zeros(*actions.shape, n_bins)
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
    mode_a: Tensor | None = None
    mode_b: Tensor | None = None
    heading: Tensor | None = None
    grip: Tensor | None = None

    def __len__(self) -> int:
        return int(self.xy.shape[0])


def ood_robot_q1_target_q3(bundle: Bundle) -> Tensor:
    """Rows whose robot is in quadrant I and whose instructed target is in quadrant III."""
    robot = bundle.xy[:, 0]
    target = torch.where((bundle.instr == 0).unsqueeze(-1), bundle.xy[:, 1], bundle.xy[:, 2])
    robot_q1 = (robot[:, 0] > 0) & (robot[:, 1] > 0)
    target_q3 = (target[:, 0] < 0) & (target[:, 1] < 0)
    return robot_q1 & target_q3


def ood_scene_ids(bundle: Bundle) -> set[int]:
    mask = ood_robot_q1_target_q3(bundle)
    return {int(bundle.scene_id[index]) for index in torch.where(mask)[0].tolist()}


def take_rows(bundle: Bundle, index: Tensor) -> Bundle:
    def _take(value: Tensor | None) -> Tensor | None:
        return None if value is None else value[index]

    return Bundle(
        name=bundle.name,
        xy=bundle.xy[index],
        instr=bundle.instr[index],
        action=bundle.action[index],
        soft=bundle.soft[index],
        scene_id=bundle.scene_id[index],
        mode_a=_take(bundle.mode_a),
        mode_b=_take(bundle.mode_b),
        heading=_take(bundle.heading),
        grip=_take(bundle.grip),
    )


def drop_ood_scenes(bundle: Bundle) -> Bundle:
    """Drop every row of a scene that contains the held-out quadrant combination."""
    blocked = ood_scene_ids(bundle)
    if not blocked:
        return bundle
    keep = [index for index in range(len(bundle)) if int(bundle.scene_id[index]) not in blocked]
    return take_rows(bundle, torch.tensor(keep, dtype=torch.long))


def keep_ood_scenes(bundle: Bundle) -> Bundle:
    blocked = ood_scene_ids(bundle)
    keep = [index for index in range(len(bundle)) if int(bundle.scene_id[index]) in blocked]
    if not keep:
        raise RuntimeError("the split has no robot-Q1 / target-Q3 scenes")
    return take_rows(bundle, torch.tensor(keep, dtype=torch.long))


class ExampleDataset(Dataset):
    def __init__(self, bundle: Bundle):
        self.bundle = bundle

    def __len__(self) -> int:
        return len(self.bundle)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        bundle = self.bundle
        item = {
            "xy": bundle.xy[index],
            "instr": bundle.instr[index],
            "action": bundle.action[index],
            "soft": bundle.soft[index],
            "scene_id": bundle.scene_id[index],
        }
        if bundle.heading is not None:
            item["heading"] = bundle.heading[index]
            item["grip"] = bundle.grip[index]
        return item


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
    task_mode: str = "point",
    p_any: float = 0.0,
    min_mode_sep: float | None = None,
    grip_radius: float = 0.3,
) -> dict[str, Bundle]:
    """Sample scenes, drop ambiguous ones, then split by scene.

    ``task_mode="bimodal"`` keeps scenes whose two target actions differ by
    at least ``min_mode_sep`` on every axis. A share ``p_any`` of those scenes
    is labeled with instruction 2, once for each mode, in random order. The
    other scenes keep the two unambiguous instructions.
    """
    if task_mode == "bimodal":
        if min_mode_sep is None:
            raise ValueError("bimodal scenes need min_mode_sep")
        return _generate_bimodal(
            n_train=n_train,
            n_val=n_val,
            n_cal=n_cal,
            n_test=n_test,
            data_seed=data_seed,
            kappa=kappa,
            min_mode_sep=float(min_mode_sep),
            p_any=float(p_any),
            coord_low=coord_low,
            coord_high=coord_high,
            n_bins=n_bins,
            bin_low=bin_low,
            bin_high=bin_high,
        )
    if task_mode == "axes":
        bundles = generate_bundles(
            n_train=n_train,
            n_val=n_val,
            n_cal=n_cal,
            n_test=n_test,
            data_seed=data_seed,
            kappa=kappa,
            min_action_sep=min_action_sep,
            coord_low=coord_low,
            coord_high=coord_high,
            n_bins=n_bins,
            bin_low=bin_low,
            bin_high=bin_high,
            task_mode="point",
        )
        _attach_heading_and_grip(bundles, float(grip_radius))
        return bundles
    if task_mode != "point":
        raise ValueError(f"unknown task_mode {task_mode!r}")
    # The point-task path below is the v1 generator. Its RNG stream stays put.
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


def _attach_heading_and_grip(bundles: dict[str, Bundle], grip_radius: float) -> None:
    """Heading is atan2(Δy, Δx) / π. Grip is 1 when the target is within the radius."""
    for bundle in bundles.values():
        robot = bundle.xy[:, 0]
        use_a = bundle.instr == 0
        target = torch.where(use_a.unsqueeze(-1), bundle.xy[:, 1], bundle.xy[:, 2])
        delta = target - robot
        bundle.heading = torch.atan2(delta[:, 1], delta[:, 0]) / math.pi
        bundle.grip = (delta.norm(dim=-1) < grip_radius).to(dtype=torch.float32)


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


def _generate_bimodal(
    n_train: int,
    n_val: int,
    n_cal: int,
    n_test: int,
    data_seed: int,
    kappa: float,
    min_mode_sep: float,
    p_any: float,
    coord_low: float,
    coord_high: float,
    n_bins: int,
    bin_low: float,
    bin_high: float,
) -> dict[str, Bundle]:
    counts = {"train": n_train, "val": n_val, "calibration": n_cal, "test": n_test}
    if min(counts.values()) < 1:
        raise ValueError("every split needs at least one scene")
    if not 0.0 < p_any < 1.0:
        raise ValueError("p_any must leave both unambiguous and any scenes")
    need = sum(counts.values())
    rng = np.random.default_rng(data_seed)
    xr_all, xa_all, xb_all = _sample_separated_axes(
        need, rng, kappa, min_mode_sep, coord_low, coord_high
    )
    order = rng.permutation(need)
    xr_all, xa_all, xb_all = xr_all[order], xa_all[order], xb_all[order]
    any_scene = rng.random(need) < p_any
    centers = bin_centers(n_bins, bin_low, bin_high)
    bundles: dict[str, Bundle] = {}
    cursor = 0
    for name, count in counts.items():
        sl = slice(cursor, cursor + count)
        bundles[name] = _bimodal_bundle(
            name,
            xr_all[sl],
            xa_all[sl],
            xb_all[sl],
            any_scene[sl],
            scene_offset=cursor,
            kappa=kappa,
            centers=centers,
            rng=rng,
        )
        cursor += count
    return bundles


def _sample_separated_axes(
    need: int,
    rng: np.random.Generator,
    kappa: float,
    min_mode_sep: float,
    low: float,
    high: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep scenes whose two actions differ by ``min_mode_sep`` on each axis."""
    xr_parts: list[np.ndarray] = []
    xa_parts: list[np.ndarray] = []
    xb_parts: list[np.ndarray] = []
    got = 0
    while got < need:
        draw = max(need * 4, 4096)
        xr = rng.uniform(low, high, size=(draw, 2))
        xa = rng.uniform(low, high, size=(draw, 2))
        xb = rng.uniform(low, high, size=(draw, 2))
        gap = np.abs(kappa * (xa - xb))
        keep = (gap[:, 0] >= min_mode_sep) & (gap[:, 1] >= min_mode_sep)
        xr_parts.append(xr[keep])
        xa_parts.append(xa[keep])
        xb_parts.append(xb[keep])
        got += int(keep.sum())
    return (
        np.concatenate(xr_parts, axis=0)[:need],
        np.concatenate(xa_parts, axis=0)[:need],
        np.concatenate(xb_parts, axis=0)[:need],
    )


def _bimodal_bundle(
    name: str,
    xr: np.ndarray,
    xa: np.ndarray,
    xb: np.ndarray,
    any_scene: np.ndarray,
    scene_offset: int,
    kappa: float,
    centers: Tensor,
    rng: np.random.Generator,
) -> Bundle:
    n_scenes = int(xr.shape[0])
    action_a = kappa * (xa - xr)
    action_b = kappa * (xb - xr)
    xy = np.zeros((2 * n_scenes, 4, 2), dtype=np.float32)
    action64 = np.zeros((2 * n_scenes, 2), dtype=np.float64)
    instr = np.zeros(2 * n_scenes, dtype=np.int64)
    for scene in range(n_scenes):
        left, right = 2 * scene, 2 * scene + 1
        xy[left, 0] = xy[right, 0] = xr[scene]
        xy[left, 1] = xy[right, 1] = xa[scene]
        xy[left, 2] = xy[right, 2] = xb[scene]
        first, second = action_a[scene], action_b[scene]
        if bool(any_scene[scene]):
            instr[left] = instr[right] = 2
            if bool(rng.random() < 0.5):
                first, second = second, first
        else:
            instr[right] = 1
        action64[left] = first
        action64[right] = second
    action = torch.from_numpy(action64.astype(np.float32))
    soft = soft_targets(action.double(), centers.double()).to(dtype=torch.float32)
    scene_id = torch.arange(scene_offset, scene_offset + n_scenes, dtype=torch.long)
    scene_id = scene_id.repeat_interleave(2)
    mode_a = torch.from_numpy(np.repeat(action_a.astype(np.float32), 2, axis=0))
    mode_b = torch.from_numpy(np.repeat(action_b.astype(np.float32), 2, axis=0))
    return Bundle(
        name=name,
        xy=torch.from_numpy(xy),
        instr=torch.from_numpy(instr),
        action=action,
        soft=soft,
        scene_id=scene_id,
        mode_a=mode_a,
        mode_b=mode_b,
    )
