"""Build a stable LIBERO-Object table and an episode-level split."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from gram_vla.libero_local.contract import decide, gripper_report, position_alignment
from gram_vla.libero_local.quantize import decode, encode, train_bounds

COLUMNS = (
    "action",
    "observation.state",
    "episode_index",
    "frame_index",
    "task_index",
    "timestamp",
)


def _read_tasks(source: Path) -> dict[int, str]:
    table = pq.read_table(source / "meta" / "tasks.parquet")
    names = table.column("__index_level_0__").to_pylist()
    indexes = table.column("task_index").to_pylist()
    return {int(index): str(name) for index, name in zip(indexes, names, strict=True)}


def _read_episodes(source: Path) -> dict[int, dict]:
    path = source / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(path)
    rows = table.to_pydict()
    found = {}
    for i, episode_id in enumerate(rows["episode_index"]):
        found[int(episode_id)] = {
            "length": int(rows["length"][i]),
            "data_file": int(rows["data/file_index"][i]),
            "image_file": int(rows["videos/observation.images.image/file_index"][i]),
            "image_chunk": int(rows["videos/observation.images.image/chunk_index"][i]),
            "image_from": float(rows["videos/observation.images.image/from_timestamp"][i]),
        }
    return found


def _read_frames(source: Path) -> dict[str, np.ndarray]:
    files = sorted((source / "data" / "chunk-000").glob("file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no frame parquet files in {source}")
    parts = {name: [] for name in COLUMNS}
    for path in files:
        table = pq.read_table(path, columns=list(COLUMNS))
        data = table.to_pydict()
        for name in COLUMNS:
            parts[name].append(np.asarray(data[name]))
    stacked = {}
    for name, chunks in parts.items():
        if name in {"action", "observation.state"}:
            matrices = []
            for chunk in chunks:
                array = np.asarray(chunk)
                if array.dtype == object:
                    array = np.stack([np.asarray(row, dtype=np.float64) for row in array])
                matrices.append(np.asarray(array, dtype=np.float64).reshape(len(chunk), -1))
            stacked[name] = np.concatenate(matrices, axis=0)
            continue
        stacked[name] = np.concatenate([np.asarray(chunk).reshape(-1) for chunk in chunks], axis=0)
    return stacked


def _stratified_split(task: np.ndarray, episode: np.ndarray, cfg: dict) -> dict[int, str]:
    fractions = [float(value) for value in cfg["split_fractions"]]
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("split_fractions must be train, val, test and sum to 1")
    names = ("train", "val", "test")
    assignment = {}
    rng = np.random.default_rng(int(cfg["split_seed"]))
    for task_id in sorted(set(task.tolist())):
        episodes = np.unique(episode[task == task_id])
        episodes = np.array(sorted(int(item) for item in episodes))
        rng.shuffle(episodes)
        n = episodes.size
        if n < 3:
            raise ValueError(f"task {task_id} has {n} episodes; need at least 3")
        raw = [fraction * n for fraction in fractions]
        counts = [int(np.floor(value)) for value in raw]
        leftover = n - sum(counts)
        order = np.argsort([-(value - count) for value, count in zip(raw, counts)])
        for index in order[:leftover]:
            counts[int(index)] += 1
        if counts[1] == 0 or counts[2] == 0:
            raise ValueError(f"task {task_id} would leave val or test empty")
        cursor = 0
        for name, count in zip(names, counts, strict=True):
            for episode_id in episodes[cursor : cursor + count]:
                assignment[int(episode_id)] = name
            cursor += count
    return assignment


def image_ref(meta: dict, frame_index: int, fps: float) -> str:
    stamp = meta["image_from"] + frame_index / fps
    return (
        f"videos/observation.images.image/chunk-{meta['image_chunk']:03d}/"
        f"file-{meta['image_file']:03d}.mp4#{stamp:.4f}"
    )


def prepare(source: Path, out: Path, cfg: dict) -> dict:
    """Write the manifest. Training stays blocked until the contract is accepted."""
    source = Path(source)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((source / "meta" / "info.json").read_text())
    if info.get("codebase_version") != "v3.0" or float(info["fps"]) != float(cfg["fps"]):
        raise ValueError("source fps or codebase version does not match the locked config")
    tasks = _read_tasks(source)
    expected = {int(i): text for i, text in zip(cfg["task_ids"], cfg["instructions"], strict=True)}
    for task_id, text in expected.items():
        if tasks.get(task_id) != text:
            raise ValueError(f"task {task_id} instruction does not match the locked list")
    episodes = _read_episodes(source)
    frames = _read_frames(source)
    keep = np.isin(frames["task_index"], np.array(sorted(expected), dtype=np.int64))
    order = np.lexsort(
        (
            frames["frame_index"][keep],
            frames["episode_index"][keep],
            frames["task_index"][keep],
        )
    )
    selected = {name: frames[name][keep][order] for name in COLUMNS}
    n = int(selected["action"].shape[0])
    if selected["action"].shape[1] != 7 or selected["observation.state"].shape[1] != 8:
        raise ValueError("expected action 7 and state 8")
    alignment = position_alignment(
        selected["observation.state"],
        selected["action"],
        selected["episode_index"],
        selected["frame_index"],
    )
    gripper = gripper_report(
        selected["observation.state"],
        selected["action"],
        selected["episode_index"],
        selected["frame_index"],
        horizon=int(cfg["gripper_horizon"]),
    )
    verdict = decide(alignment, gripper, cfg)
    split = _stratified_split(selected["task_index"], selected["episode_index"], cfg)
    train_rows = np.array([split[int(ep)] == "train" for ep in selected["episode_index"]])
    bounds = train_bounds(selected["action"][train_rows, :6], float(cfg["constant_span"]))
    encoded, clip_error = encode(selected["action"][:, :6], bounds)
    reconstructed = decode(encoded, bounds)
    refs = [
        image_ref(episodes[int(ep)], int(frame), float(cfg["fps"]))
        for ep, frame in zip(selected["episode_index"], selected["frame_index"], strict=True)
    ]
    instructions = [expected[int(task)] for task in selected["task_index"]]
    manifest = {
        "repo": cfg["repo"],
        "revision": cfg["revision"],
        "suite": cfg["suite"],
        "camera": cfg["camera"],
        "fps": float(cfg["fps"]),
        "noop_filter": cfg["noop_filter"],
        "n_rows": n,
        "task_id": selected["task_index"].astype(np.int64),
        "episode_id": selected["episode_index"].astype(np.int64),
        "frame_id": selected["frame_index"].astype(np.int64),
        "instruction": np.array(instructions),
        "image_ref": np.array(refs),
        "action": selected["action"].astype(np.float32),
        "state": selected["observation.state"].astype(np.float32),
        "split": np.array([split[int(ep)] for ep in selected["episode_index"]]),
        "encoded": encoded,
        "clip_error": clip_error.astype(np.float32),
    }
    np.savez_compressed(out / "manifest.npz", **manifest)
    payload = {
        "status": verdict["status"],
        "verdict": verdict,
        "alignment": {
            "timing": alignment["timing"],
            "n_sharp": alignment["n_sharp"],
            "mse": alignment["mse"],
            "corr": alignment["corr"],
            "axis_corr": {
                name: {str(axis): value for axis, value in axes.items()}
                for name, axes in alignment["axis_corr"].items()
            },
        },
        "gripper": {
            **gripper,
            "opening_change": {
                str(sign): value for sign, value in gripper["opening_change"].items()
            },
        },
        "bounds": {
            "q01": bounds["q01"].tolist(),
            "q99": bounds["q99"].tolist(),
            "constant": bounds["constant"].tolist(),
        },
        "clip_fraction": (clip_error > 1e-8).mean(axis=0).tolist(),
        "encode_decode_mae": np.abs(reconstructed - selected["action"][:, :6]).mean(axis=0).tolist(),
        "split_counts": {
            name: int(sum(value == name for value in split.values()))
            for name in ("train", "val", "test")
        },
        "episodes": {str(key): value for key, value in sorted(split.items())},
        "n_rows": n,
        "action_sha256": hashlib.sha256(np.ascontiguousarray(manifest["action"]).tobytes()).hexdigest(),
    }
    (out / "contract.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload
