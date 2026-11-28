"""Prepare-aware train, overfit, resume, and the rollout guard.

Full training stops when a pilot MP4 or the RGB cache is missing. It does
not download either. Overfit is limited to frames that are already decoded.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from gram_vla.libero_rgb.camera import (
    RolloutRefused,
    prepare_dataset_frame,
    require_sim_camera_transform,
)
from gram_vla.libero_rgb.policy import (
    N_AXES,
    RgbPolicy,
    evaluate_tensors,
    pilot_loss,
)
from gram_vla.libero_rgb.prepare import N_BINS

AXIS_NAMES = ("x", "y", "z", "axis_angle1", "axis_angle2", "axis_angle3")


def load_config(path: Path) -> dict:
    with Path(path).open("rb") as handle:
        cfg = tomllib.load(handle)
    cfg["config_path"] = str(path)
    return cfg


def needed_files(source: Path) -> list[dict]:
    """Exact local files the pilot reads. This does not download anything."""
    source = Path(source)
    relative = [
        "meta/info.json",
        "meta/tasks.parquet",
        "meta/episodes/chunk-000/file-000.parquet",
        "meta/episodes/chunk-000/file-001.parquet",
        "data/chunk-000/file-000.parquet",
        "data/chunk-000/file-001.parquet",
        "videos/observation.images.image/chunk-000/file-000.mp4",
        "videos/observation.images.image/chunk-000/file-001.mp4",
    ]
    rows = []
    for name in relative:
        path = source / name
        rows.append(
            {
                "path": str(path),
                "present": path.is_file() and path.stat().st_size > 0,
                "bytes": path.stat().st_size if path.is_file() else None,
            }
        )
    return rows


def print_needed_files(source: Path) -> list[dict]:
    rows = needed_files(source)
    print("needed_files")
    for row in rows:
        state = "present" if row["present"] else "missing"
        print(f"  {state} {row['path']} bytes={row['bytes']}")
    return rows


def centers_from_stats(stats: dict) -> Tensor:
    ordered = []
    by_name = {axis["name"]: axis for axis in stats["axes"]}
    for name in AXIS_NAMES:
        centers = by_name[name]["centers"]
        if len(centers) != N_BINS:
            raise ValueError(f"{name} has {len(centers)} centers")
        ordered.append(centers)
    tensor = torch.tensor(ordered, dtype=torch.float32)
    if tensor.shape != (N_AXES, N_BINS) or not torch.isfinite(tensor).all():
        raise ValueError("action centers are not a finite 6x33 grid")
    return tensor


def missing_videos(videos: dict) -> list[str]:
    return [item["path"] for item in videos["files"] if not item["present"]]


def cache_covers(cache_rows: np.ndarray, needed: np.ndarray) -> bool:
    have = set(int(row) for row in cache_rows.tolist())
    return all(int(row) in have for row in needed.tolist())


def model_images_from_uint8(images: np.ndarray) -> Tensor:
    """Apply the shared dataset resize to a uint8 NCHW or NHWC batch."""
    frames = []
    for image in images:
        frames.append(prepare_dataset_frame(np.asarray(image)))
    stacked = torch.from_numpy(np.stack(frames, axis=0))
    if stacked.shape[1:] != (3, 128, 128) or stacked.dtype != torch.float32:
        raise RuntimeError(f"model image batch is {tuple(stacked.shape)} {stacked.dtype}")
    return stacked


def build_policy(cfg: dict, head: str, seed: int) -> RgbPolicy:
    policy = RgbPolicy(
        head=head,
        width=int(cfg["width"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        rank=int(cfg["rank"]),
        n_bins=int(cfg["n_bins"]),
        seed=int(seed),
    )
    policy.float()
    return policy


def fit_steps(
    policy: RgbPolicy,
    image: Tensor,
    task_id: Tensor,
    action: Tensor,
    centers: Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    optimizer: torch.optim.Optimizer | None = None,
    start_step: int = 0,
) -> dict:
    """Train on an in-memory batch. Metrics are computed from this run only."""
    if image.shape[0] < 2:
        raise ValueError("overfit needs at least two frames")
    device = image.device
    policy.to(device)
    centers = centers.to(device)
    if optimizer is None:
        optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 17)
    history = []
    policy.train()
    for step in range(start_step, start_step + steps):
        choice = torch.randint(0, image.shape[0], (min(batch_size, image.shape[0]),), generator=generator)
        outputs = policy(image[choice], task_id[choice])
        losses = pilot_loss(outputs, action[choice], centers)
        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        optimizer.step()
        history.append(
            {
                "step": step + 1,
                "loss": float(losses["loss"].detach()),
                "ce": float(losses["ce"].detach()),
                "bce": float(losses["bce"].detach()),
            }
        )
    policy.eval()
    with torch.no_grad():
        metrics = evaluate_tensors(policy(image, task_id), action, centers)
    metrics["history"] = history
    metrics["steps_completed"] = start_step + steps
    return {"metrics": metrics, "optimizer": optimizer}


def save_checkpoint(path: Path, policy: RgbPolicy, optimizer: torch.optim.Optimizer, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "payload": payload,
        },
        path,
    )


def load_checkpoint(path: Path, policy: RgbPolicy, optimizer: torch.optim.Optimizer | None = None) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    policy.load_state_dict(blob["model"])
    if optimizer is not None:
        optimizer.load_state_dict(blob["optimizer"])
    return blob["payload"]


def _prepare_paths(cfg: dict) -> tuple[Path, Path]:
    return Path(cfg["prepare_dir"]), Path(cfg["source"])


def _load_tables(cfg: dict) -> tuple[np.lib.npyio.NpzFile, dict, dict]:
    prepare_dir, _source = _prepare_paths(cfg)
    manifest = np.load(prepare_dir / "manifest.npz", allow_pickle=True)
    stats = json.loads((prepare_dir / "action_stats.json").read_text())
    videos = json.loads((prepare_dir / "videos.json").read_text())
    return manifest, stats, videos


def run_overfit(cfg: dict, head: str, steps: int | None, batch_size: int | None) -> dict:
    print_needed_files(Path(cfg["source"]))
    manifest, stats, videos = _load_tables(cfg)
    missing = missing_videos(videos)
    if missing:
        print("full_train_blocked_missing_videos")
        for path in missing:
            print(f"  {path}")
    smoke = np.load(Path(cfg["prepare_dir"]) / "smoke" / "batch.npz", allow_pickle=True)
    image = model_images_from_uint8(smoke["image"]).to(cfg["device"])
    task_id = torch.as_tensor(smoke["task_id"], dtype=torch.long)
    action = torch.as_tensor(smoke["action"], dtype=torch.float32)
    policy = build_policy(cfg, head, int(cfg["seed"])).to(cfg["device"])
    report = policy.parameter_report()
    print("parameters", json.dumps(report))
    centers = centers_from_stats(stats).to(cfg["device"])
    trained = fit_steps(
        policy,
        image,
        task_id.to(cfg["device"]),
        action.to(cfg["device"]),
        centers,
        steps=int(cfg["overfit_steps"] if steps is None else steps),
        batch_size=int(cfg["overfit_batch_size"] if batch_size is None else batch_size),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        seed=int(cfg["seed"]),
    )
    out = Path(cfg["runs_dir"]) / f"overfit-{head}-seed{int(cfg['seed'])}"
    out.mkdir(parents=True, exist_ok=True)
    metrics = trained["metrics"]
    metrics["subset"] = "smoke frames already decoded from the local MP4"
    metrics["n_frames"] = int(image.shape[0])
    metrics["missing_videos"] = missing
    metrics["parameters"] = report
    metrics["selection"] = "mae_norm_argmax"
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "parameters.json").write_text(json.dumps(report, indent=2))
    save_checkpoint(
        out / "checkpoint.pt",
        policy,
        trained["optimizer"],
        {"step": metrics["steps_completed"], "head": head, "metrics": {key: metrics[key] for key in ("loss", "ce", "bce", "mae_norm_argmax")}},
    )
    print(json.dumps({"overfit_loss": metrics["history"][0]["loss"], "overfit_loss_last": metrics["history"][-1]["loss"], "mae_norm_argmax": metrics["mae_norm_argmax"]}))
    return metrics


def run_train(cfg: dict, head: str, resume_from: Path | None = None) -> dict:
    """Train on the full episode split. Missing video or cache stops the run."""
    print_needed_files(Path(cfg["source"]))
    manifest, stats, videos = _load_tables(cfg)
    missing = missing_videos(videos)
    if missing:
        print("refuse-to-run: pilot videos are incomplete")
        for path in missing:
            print(f"  {path}")
        raise SystemExit(2)
    train_rows = np.flatnonzero(manifest["split"] == "train")
    cache_path = Path(cfg["prepare_dir"]) / "frames.npz"
    if not cache_path.is_file():
        print("refuse-to-run: the full RGB cache is not built")
        raise SystemExit(2)
    cache = np.load(cache_path)
    if not cache_covers(cache["manifest_row"], train_rows):
        print("refuse-to-run: the RGB cache does not cover every train row")
        raise SystemExit(2)
    image = model_images_from_uint8(cache["image"])
    order = {int(row): index for index, row in enumerate(cache["manifest_row"].tolist())}
    train_index = [order[int(row)] for row in train_rows.tolist()]
    policy = build_policy(cfg, head, int(cfg["seed"])).to(cfg["device"])
    print("parameters", json.dumps(policy.parameter_report()))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    start = 0
    if resume_from is not None:
        payload = load_checkpoint(resume_from, policy, optimizer)
        start = int(payload["step"])
        if payload.get("head") != head:
            raise SystemExit(f"checkpoint head is {payload.get('head')}, command asked for {head}")
    trained = fit_steps(
        policy,
        image[train_index].to(cfg["device"]),
        torch.as_tensor(manifest["task_index"][train_rows], dtype=torch.long).to(cfg["device"]),
        torch.as_tensor(manifest["action"][train_rows], dtype=torch.float32).to(cfg["device"]),
        centers_from_stats(stats).to(cfg["device"]),
        steps=int(cfg["steps"]) - start,
        batch_size=int(cfg["batch_size"]),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        seed=int(cfg["seed"]),
        optimizer=optimizer,
        start_step=start,
    )
    out = Path(cfg["runs_dir"]) / f"{head}-seed{int(cfg['seed'])}"
    save_checkpoint(out / "checkpoint.pt", policy, trained["optimizer"], {"step": trained["metrics"]["steps_completed"], "head": head})
    (out / "metrics.json").write_text(json.dumps(trained["metrics"], indent=2))
    return trained["metrics"]


def run_inspect_batch(cfg: dict, head: str) -> dict:
    """One real smoke batch, after the shared resize, through one forward."""
    print_needed_files(Path(cfg["source"]))
    smoke_path = Path(cfg["prepare_dir"]) / "smoke" / "batch.npz"
    smoke = np.load(smoke_path, allow_pickle=True)
    image = model_images_from_uint8(smoke["image"])
    task_id = torch.as_tensor(smoke["task_id"], dtype=torch.long)
    action = torch.as_tensor(smoke["action"], dtype=torch.float32)
    policy = build_policy(cfg, head, int(cfg["seed"]))
    report = policy.parameter_report()
    print("parameters", json.dumps(report))
    policy.eval()
    with torch.no_grad():
        outputs = policy(image, task_id)
    if not torch.isfinite(outputs["logits"]).all() or not torch.isfinite(outputs["gripper_logit"]).all():
        raise RuntimeError("inspect batch produced a non-finite logit")
    payload = {
        "image_shape": list(image.shape),
        "image_dtype": str(image.dtype),
        "image_min": float(image.min()),
        "image_max": float(image.max()),
        "task_id_shape": list(task_id.shape),
        "action_shape": list(action.shape),
        "logits_shape": list(outputs["logits"].shape),
        "gripper_logit_shape": list(outputs["gripper_logit"].shape),
        "tasks": sorted({int(value) for value in task_id.tolist()}),
        "parameters": report,
        "finite": True,
    }
    print(json.dumps({key: payload[key] for key in ("image_shape", "task_id_shape", "action_shape", "logits_shape", "finite")}))
    return payload


def run_rollout(cfg: dict) -> None:
    print_needed_files(Path(cfg["source"]))
    require_sim_camera_transform(str(cfg.get("sim_camera_transform") or ""))
    raise RolloutRefused(
        "sim_camera_transform is set, and the raw OffScreenRenderEnv call is not part of this pilot run"
    )
