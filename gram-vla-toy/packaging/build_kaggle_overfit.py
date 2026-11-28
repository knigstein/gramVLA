"""Assemble dist/gramvla_kaggle_overfit.tar.gz from the checked smoke batch."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "packaging" / "gramvla_kaggle_overfit"
PREPARE = ROOT / "runs" / "libero_rgb_pilot" / "prepare"
REVISION = "e5907374380b8f96511957e6ba5582be52a1e179"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _validate_batch() -> dict:
    manifest = np.load(PREPARE / "manifest.npz", allow_pickle=True)
    smoke = np.load(PREPARE / "smoke" / "batch.npz", allow_pickle=True)
    rows = smoke["manifest_row"]
    if smoke["image"].shape != (32, 3, 128, 128):
        raise SystemExit(f"smoke image shape {smoke['image'].shape}")
    if not np.array_equal(smoke["action"], manifest["action"][rows]):
        raise SystemExit("smoke actions do not match the manifest")
    if not np.all(manifest["split"][rows] == "train"):
        raise SystemExit("smoke batch is not entirely train")
    tasks = manifest["task_index"][rows]
    grip = manifest["action"][rows, 6]
    episodes = sorted({int(value) for value in manifest["episode_id"][rows].tolist()})
    if set(tasks.tolist()) != {3, 7} or set(grip.tolist()) != {0.0, 1.0} or len(episodes) < 4:
        raise SystemExit("smoke batch is missing a task, a gripper label, or episode diversity")
    timestamps = manifest["video_timestamp"][rows]
    frames = manifest["video_frame_index"][rows]
    if float(np.max(np.abs(np.rint(timestamps * 20.0) - frames))) != 0.0:
        raise SystemExit("video timestamp does not land on the stored MP4 frame")
    ids = [f"{int(episode)}:{int(frame)}" for episode, frame in zip(manifest["episode_id"][rows], manifest["frame_index"][rows], strict=True)]
    return {
        "image": np.ascontiguousarray(smoke["image"]),
        "task_id": np.ascontiguousarray(smoke["task_id"]),
        "action": np.ascontiguousarray(smoke["action"]),
        "episode_id": np.ascontiguousarray(manifest["episode_id"][rows]),
        "frame_index": np.ascontiguousarray(manifest["frame_index"][rows]),
        "video_frame_index": np.ascontiguousarray(frames),
        "manifest_row": np.ascontiguousarray(rows),
        "ids": ids,
        "episodes": episodes,
        "task_counts": {str(task): int((tasks == task).sum()) for task in (3, 7)},
        "gripper_counts": {"0": int((grip == 0).sum()), "1": int((grip == 1).sum())},
        "video": sorted(set(manifest["video_path"][rows].tolist())),
    }


def stage(destination: Path, checks: dict) -> dict:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for name in ("run_overfit.py", "overfit_lib.py", "README_KAGGLE.md"):
        shutil.copy2(PACKAGE / name, destination / name)
    shutil.copytree(PACKAGE / "configs", destination / "configs")
    data = destination / "data"
    data.mkdir()
    batch = _validate_batch()
    np.savez(
        data / "smoke_batch.npz",
        image=batch["image"],
        task_id=batch["task_id"],
        action=batch["action"],
        episode_id=batch["episode_id"],
        frame_index=batch["frame_index"],
        video_frame_index=batch["video_frame_index"],
        manifest_row=batch["manifest_row"],
    )
    reloaded = np.load(data / "smoke_batch.npz", allow_pickle=False)
    if reloaded["image"].dtype != np.uint8:
        raise SystemExit("packed image is not uint8")
    sidecar = {
        "repo": "nvidia/LIBERO_LeRobot_v3",
        "revision": REVISION,
        "suite": "libero_object",
        "camera": "observation.images.image",
        "mp4_rotated": False,
        "sim_camera_transform": "unconfirmed",
        "gripper_label": "dataset 0/1",
        "split_seed": 42,
        "split": "35 train / 5 val / 5 test per task, reused",
        "n_frames": 32,
        "ids": batch["ids"],
        "episodes": batch["episodes"],
        "task_counts": batch["task_counts"],
        "gripper_counts": batch["gripper_counts"],
        "videos": batch["video"],
        "binding": "action, task_id, episode_id and frame_index match manifest rows; video_frame_index matches the MP4 timestamp",
    }
    (data / "smoke_batch_manifest.json").write_text(json.dumps(sidecar, indent=2))
    shutil.copy2(PREPARE / "action_stats.json", data / "action_stats.json")
    shutil.copy2(PREPARE / "splits.json", data / "splits.json")
    sys.path.insert(0, str(destination))
    import overfit_lib

    parameters = {
        "A": overfit_lib.build_policy("A", 1).parameter_report(),
        "C": overfit_lib.build_policy("C", 1).parameter_report(),
    }
    import numpy
    import torch

    manifest = {
        "name": "gramvla_kaggle_overfit",
        "status": "PENDING",
        "purpose": "fixed 32-frame overfit of heads A and C-r6",
        "dataset": sidecar,
        "hashes": {
            "data/smoke_batch.npz": _sha256(data / "smoke_batch.npz"),
            "data/action_stats.json": _sha256(data / "action_stats.json"),
            "data/splits.json": _sha256(data / "splits.json"),
            "configs/overfit.json": _sha256(destination / "configs" / "overfit.json"),
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": numpy.__version__,
            "dependencies": ["torch", "numpy"],
        },
        "parameters": parameters,
        "checks": checks,
        "not_run": [
            "400-step overfit",
            "CUDA",
            "Kaggle upload",
            "simulator rollout",
            "video or weight download",
        ],
    }
    cache = destination / "__pycache__"
    if cache.exists():
        shutil.rmtree(cache)
    (destination / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    raise SystemExit("call stage() from the acceptance script")
