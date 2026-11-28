"""One RGB resize for train and rollout. Dataset frames are never rotated."""

from __future__ import annotations

import numpy as np

IMAGE_SIZE = 128
SIM_CAMERA_TRANSFORMS = ("identity", "rotate_180")


class RolloutRefused(RuntimeError):
    """Rollout stays stopped until the sim camera rule is set."""


def require_sim_camera_transform(value: str | None) -> str:
    text = "" if value is None else str(value).strip()
    if text not in SIM_CAMERA_TRANSFORMS:
        raise RolloutRefused(
            "refuse-to-run: sim_camera_transform must be identity or rotate_180 "
            "before a rollout. The pilot does not choose the rotation."
        )
    return text


def resize_rgb(image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """uint8 RGB, HWC or CHW, to float32 CHW in [0, 1]. No rotation."""
    array = np.asarray(image)
    if array.ndim != 3 or array.dtype != np.uint8:
        raise ValueError("RGB frames enter resize as uint8 HWC or CHW")
    if array.shape[0] == 3 and array.shape[-1] != 3:
        hwc = np.transpose(array, (1, 2, 0))
    elif array.shape[-1] == 3:
        hwc = array
    else:
        raise ValueError(f"RGB frame shape {array.shape} is neither HWC nor CHW")
    if hwc.shape[0] != size or hwc.shape[1] != size:
        hwc = _resize_area(hwc, size)
    chw = np.transpose(np.ascontiguousarray(hwc), (2, 0, 1))
    return np.ascontiguousarray(chw.astype(np.float32) / np.float32(255.0))


def prepare_dataset_frame(image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Train frames. The stored MP4 orientation is left as decoded."""
    return resize_rgb(image, size)


def prepare_sim_frame(image: np.ndarray, transform: str | None, size: int = IMAGE_SIZE) -> np.ndarray:
    """Raw simulator frame. Rotation is applied only on this path."""
    chosen = require_sim_camera_transform(transform)
    hwc = _as_hwc(np.asarray(image))
    if chosen == "rotate_180":
        hwc = np.ascontiguousarray(np.rot90(hwc, 2))
    return resize_rgb(hwc, size)


def gripper_to_env(label) -> np.ndarray:
    """Map the stored 0/1 label to the raw simulator command 1 - 2 g."""
    values = np.asarray(label, dtype=np.float64)
    if np.any((np.abs(values) > 1e-6) & (np.abs(values - 1.0) > 1e-6)):
        raise ValueError("gripper env conversion expects the stored 0/1 label")
    return (1.0 - 2.0 * values).astype(np.float32)


def _as_hwc(array: np.ndarray) -> np.ndarray:
    if array.ndim != 3 or array.dtype != np.uint8:
        raise ValueError("simulator frames enter as uint8 HWC or CHW")
    if array.shape[-1] == 3:
        return array
    if array.shape[0] == 3:
        return np.transpose(array, (1, 2, 0))
    raise ValueError(f"simulator frame shape {array.shape} is not RGB")


def _resize_area(hwc: np.ndarray, size: int) -> np.ndarray:
    height, width, channels = hwc.shape
    if channels != 3:
        raise ValueError("expected 3 RGB channels")
    if height % size != 0 or width % size != 0:
        raise ValueError(f"cannot area-resize {height}x{width} to {size} without a new filter")
    factor_h = height // size
    factor_w = width // size
    blocks = hwc.reshape(size, factor_h, size, factor_w, 3).astype(np.float32)
    reduced = blocks.mean(axis=(1, 3))
    return np.clip(np.rint(reduced), 0, 255).astype(np.uint8)
