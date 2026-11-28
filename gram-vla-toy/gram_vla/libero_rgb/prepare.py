"""Manifest, episode split, and action grid for the LIBERO RGB pilot.

The seventh action component is kept as the stored gripper label. Mapping it
onto a raw simulator command is outside this stage.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = "nvidia/LIBERO_LeRobot_v3"
REVISION = "e5907374380b8f96511957e6ba5582be52a1e179"
SUITE = "libero_object"
CAMERA = "observation.images.image"
FPS = 20.0
SPLIT_SEED = 42
SPLIT_COUNTS = (35, 5, 5)
N_BINS = 33
CONSTANT_SPAN = 1.0e-4
SMOKE_EPISODES_PER_TASK = 4
SMOKE_FRAMES_PER_LABEL = 2
IMAGE_SIZE = 128

TASKS = {
    3: {
        "name": "orange_juice",
        "instruction": "pick up the orange juice and place it in the basket",
        "simulator_task_id": 9,
    },
    7: {
        "name": "ketchup",
        "instruction": "pick up the ketchup and place it in the basket",
        "simulator_task_id": 4,
    },
}
AXIS_NAMES = ("x", "y", "z", "axis_angle1", "axis_angle2", "axis_angle3")
SPLIT_NAMES = ("train", "val", "test")


class PrepareError(RuntimeError):
    """The source tables do not match the locked pilot contract."""


def video_path(chunk: int, file_index: int) -> str:
    """Path relative to the suite root. It comes from the episode, not the parquet shard."""
    return f"videos/{CAMERA}/chunk-{int(chunk):03d}/file-{int(file_index):03d}.mp4"


def video_timestamp(episode_offset: float, recorded_timestamp: float) -> float:
    """Position inside the MP4: episode offset plus the stored frame timestamp."""
    return float(episode_offset) + float(recorded_timestamp)


def split_one_task(episode_ids: list[int], seed: int = SPLIT_SEED, counts: tuple[int, int, int] = SPLIT_COUNTS) -> dict[str, list[int]]:
    """Shuffle one task's episodes and cut them into train, val, and test.

    The generator is created inside the call, so one task does not consume
    random numbers that belong to another task. The cut is 35/5/5 only when
    the task has exactly 45 episodes.
    """
    train_n, val_n, test_n = (int(value) for value in counts)
    expected = train_n + val_n + test_n
    ids = [int(episode_id) for episode_id in episode_ids]
    if len(ids) != len(set(ids)):
        raise PrepareError("episode ids repeat inside one task")
    if len(ids) != expected:
        raise PrepareError(
            f"expected {expected} episodes for a {train_n}/{val_n}/{test_n} split, found {len(ids)}"
        )
    order = np.array(sorted(ids), dtype=np.int64)
    np.random.default_rng(int(seed)).shuffle(order)
    cuts = (train_n, train_n + val_n, train_n + val_n + test_n)
    assigned = {
        "train": [int(episode_id) for episode_id in order[: cuts[0]]],
        "val": [int(episode_id) for episode_id in order[cuts[0] : cuts[1]]],
        "test": [int(episode_id) for episode_id in order[cuts[1] : cuts[2]]],
    }
    _reject_overlap(assigned)
    return assigned


def _reject_overlap(assigned: dict[str, list[int]]) -> None:
    seen: dict[int, str] = {}
    for name in SPLIT_NAMES:
        for episode_id in assigned[name]:
            previous = seen.get(int(episode_id))
            if previous is not None:
                raise PrepareError(f"episode {episode_id} is in both {previous} and {name}")
            seen[int(episode_id)] = name


def _read_info(source: Path) -> dict:
    info = json.loads((source / "meta" / "info.json").read_text())
    if info.get("codebase_version") != "v3.0":
        raise PrepareError(f"expected codebase v3.0, found {info.get('codebase_version')}")
    if float(info.get("fps", -1)) != FPS:
        raise PrepareError(f"expected fps {FPS}, found {info.get('fps')}")
    return info


def _parquet_pair(directory: Path, label: str) -> list[Path]:
    files = sorted(directory.glob("file-*.parquet"))
    names = [path.name for path in files]
    if names != ["file-000.parquet", "file-001.parquet"]:
        raise PrepareError(f"{label} must contain file-000.parquet and file-001.parquet, found {names}")
    return files


def _matrix(table, name: str, width: int) -> np.ndarray:
    column = table.column(name).combine_chunks()
    values = getattr(column, "values", None)
    if values is None:
        rows = [np.asarray(row, dtype=np.float64).reshape(-1) for row in column.to_pylist()]
        array = np.stack(rows, axis=0)
    else:
        array = np.asarray(values.to_numpy(), dtype=np.float64).reshape(table.num_rows, width)
    if array.shape != (table.num_rows, width):
        raise PrepareError(f"{name} has shape {array.shape}, expected {(table.num_rows, width)}")
    return array


def load_source(source: Path) -> dict:
    """Read both frame parquet files and both episode parquet files."""
    source = Path(source)
    info = _read_info(source)
    task_table = pq.read_table(source / "meta" / "tasks.parquet")
    task_text = {
        int(index): str(text)
        for index, text in zip(
            task_table.column("task_index").to_pylist(),
            task_table.column("__index_level_0__").to_pylist(),
            strict=True,
        )
    }
    for task_id, spec in TASKS.items():
        if task_text.get(task_id) != spec["instruction"]:
            raise PrepareError(
                f"task {task_id} text is {task_text.get(task_id)!r}, expected {spec['instruction']!r}"
            )

    episodes: dict[int, dict] = {}
    for path in _parquet_pair(source / "meta" / "episodes" / "chunk-000", "episode metadata"):
        columns = [
            "episode_index",
            "tasks",
            "length",
            "data/chunk_index",
            "data/file_index",
            "videos/observation.images.image/chunk_index",
            "videos/observation.images.image/file_index",
            "videos/observation.images.image/from_timestamp",
            "videos/observation.images.image/to_timestamp",
            "stats/task_index/min",
            "stats/task_index/max",
        ]
        table = pq.read_table(path, columns=columns)
        data = table.to_pydict()
        for i, episode_id in enumerate(data["episode_index"]):
            episode_id = int(episode_id)
            if episode_id in episodes:
                raise PrepareError(f"duplicate episode metadata for {episode_id}")
            episodes[episode_id] = {
                "tasks": [str(item) for item in data["tasks"][i]],
                "length": int(data["length"][i]),
                "data_chunk": int(data["data/chunk_index"][i]),
                "data_file": int(data["data/file_index"][i]),
                "video_chunk": int(data["videos/observation.images.image/chunk_index"][i]),
                "video_file": int(data["videos/observation.images.image/file_index"][i]),
                "from_timestamp": float(data["videos/observation.images.image/from_timestamp"][i]),
                "to_timestamp": float(data["videos/observation.images.image/to_timestamp"][i]),
                "stats_task_min": [int(item) for item in data["stats/task_index/min"][i]],
                "stats_task_max": [int(item) for item in data["stats/task_index/max"][i]],
                "meta_file": path.name,
            }
    if len(episodes) != int(info["total_episodes"]):
        raise PrepareError(
            f"episode metadata has {len(episodes)} rows, info.json says {info['total_episodes']}"
        )

    chunks = []
    for path in _parquet_pair(source / "data" / "chunk-000", "frame data"):
        file_index = int(path.stem.split("-")[1])
        table = pq.read_table(
            path,
            columns=["action", "timestamp", "frame_index", "episode_index", "task_index"],
        )
        chunks.append(
            {
                "data_file": file_index,
                "action": _matrix(table, "action", 7),
                "timestamp": np.asarray(table.column("timestamp").to_numpy(), dtype=np.float64),
                "frame_index": np.asarray(table.column("frame_index").to_numpy(), dtype=np.int64),
                "episode_index": np.asarray(table.column("episode_index").to_numpy(), dtype=np.int64),
                "task_index": np.asarray(table.column("task_index").to_numpy(), dtype=np.int64),
            }
        )
    return {"info": info, "task_text": task_text, "episodes": episodes, "chunks": chunks}


def _episode_rows(source: dict) -> dict[int, np.ndarray]:
    """Global row numbers of every frame, grouped by episode."""
    episode = np.concatenate([chunk["episode_index"] for chunk in source["chunks"]])
    groups: dict[int, list[int]] = {}
    for row, episode_id in enumerate(episode.tolist()):
        groups.setdefault(int(episode_id), []).append(row)
    return {episode_id: np.asarray(rows, dtype=np.int64) for episode_id, rows in groups.items()}


def assemble_manifest(source: dict) -> dict:
    """Keep tasks 3 and 7, one row per source frame, with the episode's own MP4."""
    episode = np.concatenate([chunk["episode_index"] for chunk in source["chunks"]])
    frame = np.concatenate([chunk["frame_index"] for chunk in source["chunks"]])
    task = np.concatenate([chunk["task_index"] for chunk in source["chunks"]])
    timestamp = np.concatenate([chunk["timestamp"] for chunk in source["chunks"]])
    action = np.concatenate([chunk["action"] for chunk in source["chunks"]], axis=0)
    data_file = np.concatenate(
        [np.full(chunk["episode_index"].shape[0], chunk["data_file"], dtype=np.int64) for chunk in source["chunks"]]
    )
    if action.shape[1:] != (7,):
        raise PrepareError(f"action shape is {action.shape}")
    if not np.isfinite(action).all() or not np.isfinite(timestamp).all():
        raise PrepareError("a frame action or timestamp is not finite")

    keys = episode.astype(np.int64) * np.int64(10_000_000) + frame.astype(np.int64)
    if keys.shape[0] != np.unique(keys).shape[0]:
        raise PrepareError("duplicate (episode_id, frame_index) in the frame parquet files")

    grouped = _episode_rows(source)
    selected: list[int] = []
    stats_disagreements = []
    for episode_id, meta in sorted(source["episodes"].items()):
        rows = grouped.get(episode_id)
        if rows is None:
            raise PrepareError(f"episode {episode_id} has metadata but no frames")
        order = rows[np.argsort(frame[rows], kind="mergesort")]
        frame_ids = frame[order]
        if frame_ids.shape[0] != meta["length"] or not np.array_equal(frame_ids, np.arange(meta["length"])):
            raise PrepareError(f"episode {episode_id} frames are not 0..{meta['length'] - 1}")
        task_ids = {int(value) for value in task[order].tolist()}
        if len(task_ids) != 1:
            raise PrepareError(f"episode {episode_id} mixes task indexes {sorted(task_ids)}")
        task_id = next(iter(task_ids))
        if task_id not in TASKS:
            continue
        instruction = TASKS[task_id]["instruction"]
        if meta["tasks"] != [instruction]:
            raise PrepareError(
                f"episode {episode_id} text {meta['tasks']!r} does not match task {task_id}"
            )
        if int(data_file[order[0]]) != meta["data_file"] or len(set(data_file[order].tolist())) != 1:
            raise PrepareError(f"episode {episode_id} frames do not match its data file index")
        recorded = timestamp[order]
        if float(np.max(np.abs(recorded - frame_ids / FPS))) > 1e-5:
            raise PrepareError(f"episode {episode_id} timestamp does not match frame_index / fps")
        stamps = meta["from_timestamp"] + recorded
        if abs(float(stamps[0]) - meta["from_timestamp"]) > 1e-6:
            raise PrepareError(f"episode {episode_id} does not start at its MP4 offset")
        if abs(float(stamps[-1] + 1.0 / FPS) - meta["to_timestamp"]) > 1e-5:
            raise PrepareError(f"episode {episode_id} does not end one frame before to_timestamp")
        expected_index = int(np.rint(meta["from_timestamp"] * FPS)) + frame_ids
        if not np.array_equal(expected_index, np.rint(stamps * FPS).astype(np.int64)):
            raise PrepareError(f"episode {episode_id} video frame index is not offset + frame_index")
        stats_pair = (meta["stats_task_min"], meta["stats_task_max"])
        if stats_pair != ([task_id], [task_id]):
            stats_disagreements.append(episode_id)
        selected.extend(int(row) for row in order.tolist())

    _verify_video_boundaries(source["episodes"])
    _verify_anchor_episodes(source["episodes"], task, episode)

    if not selected:
        raise PrepareError("no frames selected for tasks 3 and 7")
    rows = np.asarray(selected, dtype=np.int64)
    task_ids = task[rows]
    episode_ids = episode[rows]
    by_task = {}
    for task_id in TASKS:
        by_task[task_id] = sorted({int(value) for value in episode_ids[task_ids == task_id].tolist()})
    gripper = action[rows, 6]
    labels = sorted({float(value) for value in np.unique(gripper).tolist()})
    if labels != [0.0, 1.0]:
        raise PrepareError(f"gripper labels are {labels}, expected exactly 0 and 1")

    instructions = [TASKS[int(task_id)]["instruction"] for task_id in task_ids.tolist()]
    paths = []
    stamps = []
    video_frames = []
    for episode_id, frame_id, recorded in zip(episode_ids.tolist(), frame[rows].tolist(), timestamp[rows].tolist(), strict=True):
        meta = source["episodes"][int(episode_id)]
        paths.append(video_path(meta["video_chunk"], meta["video_file"]))
        stamp = video_timestamp(meta["from_timestamp"], recorded)
        stamps.append(stamp)
        video_frames.append(int(np.rint(stamp * FPS)))

    return {
        "episode_id": episode_ids.astype(np.int64),
        "frame_index": frame[rows].astype(np.int64),
        "task_index": task_ids.astype(np.int64),
        "instruction": np.asarray(instructions),
        "video_path": np.asarray(paths),
        "video_timestamp": np.asarray(stamps, dtype=np.float64),
        "video_frame_index": np.asarray(video_frames, dtype=np.int64),
        "action": np.ascontiguousarray(action[rows], dtype=np.float32),
        "episodes_by_task": by_task,
        "stats_disagreements": stats_disagreements,
        "data_file": data_file[rows].astype(np.int64),
    }


def _verify_anchor_episodes(episodes: dict[int, dict], task: np.ndarray, episode: np.ndarray) -> None:
    for episode_id, task_id, instruction in (
        (0, 3, TASKS[3]["instruction"]),
        (1, 7, TASKS[7]["instruction"]),
    ):
        meta = episodes.get(episode_id)
        if meta is None:
            raise PrepareError(f"anchor episode {episode_id} is missing")
        rows = episode == episode_id
        found = {int(value) for value in task[rows].tolist()}
        if found != {task_id} or meta["tasks"] != [instruction]:
            raise PrepareError(f"anchor episode {episode_id} is not task {task_id}")
    first, second = episodes[0], episodes[1]
    if first["video_file"] != second["video_file"] or first["video_chunk"] != second["video_chunk"]:
        raise PrepareError("episodes 0 and 1 are not in the same MP4")
    gap = second["from_timestamp"] - first["to_timestamp"]
    if abs(gap) > 1e-6:
        raise PrepareError(f"episodes 0 and 1 do not meet at the MP4 boundary, gap {gap}")
    if abs((first["to_timestamp"] - first["from_timestamp"]) * FPS - first["length"]) > 1e-4:
        raise PrepareError("episode 0 offset span is not its frame count")


def _verify_video_boundaries(episodes: dict[int, dict]) -> None:
    grouped: dict[tuple[int, int], list[dict]] = {}
    for episode_id, meta in episodes.items():
        key = (meta["video_chunk"], meta["video_file"])
        grouped.setdefault(key, []).append({"episode_id": episode_id, **meta})
    for key, group in grouped.items():
        group.sort(key=lambda item: (item["from_timestamp"], item["episode_id"]))
        for left, right in zip(group, group[1:]):
            gap = right["from_timestamp"] - left["to_timestamp"]
            if abs(gap) > 1e-6:
                raise PrepareError(
                    f"MP4 {key} episodes {left['episode_id']} and {right['episode_id']} leave a gap of {gap}"
                )
            if right["from_timestamp"] < left["from_timestamp"]:
                raise PrepareError(f"MP4 {key} timestamps go backwards")


def assign_splits(episodes_by_task: dict[int, list[int]], seed: int = SPLIT_SEED) -> dict[int, dict[str, list[int]]]:
    """Apply the locked 35/5/5 cut independently to each pilot task."""
    if set(episodes_by_task) != set(TASKS):
        raise PrepareError(f"expected tasks {sorted(TASKS)}, found {sorted(episodes_by_task)}")
    assigned = {}
    for task_id in sorted(TASKS):
        ids = episodes_by_task[task_id]
        if len(ids) != sum(SPLIT_COUNTS):
            raise PrepareError(
                f"task {task_id} has {len(ids)} episodes, expected {sum(SPLIT_COUNTS)}. "
                "The 35/5/5 split was not applied."
            )
        assigned[task_id] = split_one_task(ids, seed=seed, counts=SPLIT_COUNTS)
    flat: dict[int, str] = {}
    for task_id, splits in assigned.items():
        for name, episode_ids in splits.items():
            for episode_id in episode_ids:
                if episode_id in flat:
                    raise PrepareError(f"episode {episode_id} was assigned twice")
                flat[episode_id] = name
    if len(flat) != sum(SPLIT_COUNTS) * len(TASKS):
        raise PrepareError(f"expected 90 assigned episodes, found {len(flat)}")
    return assigned


def split_labels(episode_id: np.ndarray, assigned: dict[int, dict[str, list[int]]]) -> np.ndarray:
    lookup = {
        int(episode): name
        for splits in assigned.values()
        for name, episodes in splits.items()
        for episode in episodes
    }
    labels = []
    for episode in episode_id.tolist():
        try:
            labels.append(lookup[int(episode)])
        except KeyError as exc:
            raise PrepareError(f"episode {int(episode)} has no split") from exc
    return np.asarray(labels)


def _axis_kind(train: np.ndarray, low: float, high: float) -> str:
    span = high - low
    value_span = float(train.max() - train.min()) if train.size else 0.0
    if span >= CONSTANT_SPAN:
        return "active"
    if value_span < CONSTANT_SPAN:
        return "constant"
    return "rarely_active"


def _handling(kind: str) -> str:
    if kind == "active":
        return "33 uniform centers from the train q01 to the train q99"
    if kind == "constant":
        return "quantiles coincide and the train range is below 1e-4; all 33 centers sit on that value, with no division"
    return (
        "quantiles coincide while some train values lie outside them; "
        "the axis stays on the collapsed quantile and is not stretched to the rare values, with no division"
    )


def _clip_metrics(values: np.ndarray, low: float, high: float, centers: np.ndarray) -> dict:
    if values.size == 0:
        raise PrepareError("cannot score an empty split")
    clipped = np.clip(values, low, high)
    error = np.abs(clipped - values)
    distance = np.abs(clipped[:, None] - centers[None, :])
    nearest = centers[np.argmin(distance, axis=1)]
    return {
        "clip_fraction": float(np.mean(error > 1e-8)),
        "clip_mae": float(np.mean(error)),
        "nearest_bin_mae": float(np.mean(np.abs(nearest - clipped))),
    }


def action_statistics(action: np.ndarray, split: np.ndarray) -> dict:
    """Train quantiles and a 33-center grid for the six continuous components."""
    if action.ndim != 2 or action.shape[1] != 7:
        raise PrepareError(f"action must have shape (N, 7), found {action.shape}")
    if not np.isfinite(action).all():
        raise PrepareError("action contains a non-finite value")
    gripper = action[:, 6]
    labels = {float(value) for value in np.unique(gripper).tolist()}
    if not labels <= {0.0, 1.0}:
        raise PrepareError(f"gripper values leave {{0, 1}}: {sorted(labels)}")
    train = action[split == "train"]
    val = action[split == "val"]
    if train.shape[0] == 0 or val.shape[0] == 0:
        raise PrepareError("train or val has no frames")
    axes = []
    for axis, name in enumerate(AXIS_NAMES):
        column = train[:, axis]
        low = float(np.quantile(column, 0.01))
        high = float(np.quantile(column, 0.99))
        kind = _axis_kind(column, low, high)
        if kind == "active":
            centers = np.linspace(low, high, N_BINS, dtype=np.float64)
        else:
            centers = np.full(N_BINS, low, dtype=np.float64)
        if not np.isfinite(centers).all() or centers.shape != (N_BINS,):
            raise PrepareError(f"axis {name} produced a bad center grid")
        axes.append(
            {
                "axis": axis,
                "name": name,
                "q01": low,
                "q99": high,
                "span": high - low,
                "train_min": float(column.min()),
                "train_max": float(column.max()),
                "kind": kind,
                "handling": _handling(kind),
                "centers": centers.tolist(),
                "train": _clip_metrics(column, low, high, centers),
                "val": _clip_metrics(val[:, axis], low, high, centers),
            }
        )
    gripper_counts = {}
    for name in ("train", "val"):
        column = action[split == name, 6]
        gripper_counts[name] = {
            "0": int(np.sum(np.abs(column - 0.0) <= 1e-6)),
            "1": int(np.sum(np.abs(column - 1.0) <= 1e-6)),
        }
    return {
        "quantile": "linear",
        "quantile_rows": "train",
        "n_bins": N_BINS,
        "constant_span": CONSTANT_SPAN,
        "test_was_not_used": True,
        "axes": axes,
        "gripper_label_counts": gripper_counts,
    }


def revision_video_sizes(source: Path) -> dict[str, int] | None:
    """Sizes from the already downloaded revision tree. None means the tree is absent."""
    tree = Path(source).parent / ".cache" / "huggingface" / "trees" / f"{REVISION}.json"
    if not tree.exists():
        return None
    payload = json.loads(tree.read_text())
    files = payload["files"] if isinstance(payload, dict) and "files" in payload else payload
    sizes = {}
    prefix = f"{SUITE}/videos/{CAMERA}/"
    for path, meta in files.items():
        if path.startswith(prefix) and path.endswith(".mp4"):
            sizes[path[len(SUITE) + 1 :]] = int(meta["lfs_size"])
    if not sizes:
        raise PrepareError(f"revision tree {tree.name} has no {CAMERA} sizes")
    return sizes


def video_inventory(manifest: dict, source: Path) -> dict:
    """List the MP4 files the manifest points at. This does not download anything."""
    source = Path(source)
    published = revision_video_sizes(source) or {}
    grouped: dict[str, dict] = {}
    for path, episode_id, task_id in zip(
        manifest["video_path"].tolist(),
        manifest["episode_id"].tolist(),
        manifest["task_index"].tolist(),
        strict=True,
    ):
        slot = grouped.setdefault(
            str(path),
            {"path": str(path), "episodes": set(), "frames": 0, "tasks": set()},
        )
        slot["episodes"].add(int(episode_id))
        slot["tasks"].add(int(task_id))
        slot["frames"] += 1
    files = []
    missing_bytes = 0
    for path, slot in sorted(grouped.items()):
        local = source / path
        if published and path not in published:
            raise PrepareError(f"revision tree has no size for {path}")
        expected = published.get(path)
        exists = local.is_file() and local.stat().st_size > 0
        local_size = int(local.stat().st_size) if exists else 0
        if exists and expected is not None and local_size != expected:
            raise PrepareError(f"{path} is {local_size} bytes, revision lists {expected}")
        if not exists:
            missing_bytes += int(expected or 0)
        files.append(
            {
                "path": path,
                "episodes": sorted(slot["episodes"]),
                "n_episodes": len(slot["episodes"]),
                "n_frames": slot["frames"],
                "tasks": sorted(slot["tasks"]),
                "present": exists,
                "local_bytes": local_size if exists else None,
                "expected_bytes": expected,
            }
        )
    n_frames = int(manifest["action"].shape[0])
    cache_bytes = n_frames * IMAGE_SIZE * IMAGE_SIZE * 3
    present_frames = sum(item["n_frames"] for item in files if item["present"])
    return {
        "files": files,
        "missing_bytes": missing_bytes,
        "missing_bytes_known": all(item["expected_bytes"] is not None for item in files if not item["present"]),
        "full_cache_uint8_bytes": cache_bytes,
        "present_video_cache_uint8_bytes": present_frames * IMAGE_SIZE * IMAGE_SIZE * 3,
        "n_frames": n_frames,
        "download": "not started",
    }


def select_smoke(manifest: dict, present: set[str], limit: int = 32) -> dict:
    """Train frames from local videos: both tasks, several episodes, both gripper labels."""
    if limit < 16 or limit > 32:
        raise PrepareError("smoke limit must stay between 16 and 32")
    chosen: list[int] = []
    used_episodes: dict[int, list[int]] = {}
    for task_id in sorted(TASKS):
        mask = (manifest["split"] == "train") & (manifest["task_index"] == task_id)
        rows = np.flatnonzero(mask)
        if rows.size == 0:
            return {"ok": False, "reason": f"task {task_id} has no train rows", "rows": []}
        local = [int(row) for row in rows.tolist() if str(manifest["video_path"][row]) in present]
        if not local:
            return {"ok": False, "reason": f"task {task_id} has no train frames on a local MP4", "rows": []}
        by_episode: dict[int, list[int]] = {}
        for row in local:
            by_episode.setdefault(int(manifest["episode_id"][row]), []).append(row)
        both = []
        for episode_id, episode_rows in by_episode.items():
            labels = {float(manifest["action"][row, 6]) for row in episode_rows}
            if labels == {0.0, 1.0}:
                both.append(episode_id)
        if len(both) < 2:
            return {
                "ok": False,
                "reason": f"task {task_id} does not have two local train episodes with both gripper labels",
                "rows": [],
            }
        both.sort(key=lambda episode_id: _episode_sort_key(manifest, by_episode[episode_id]))
        picked = both[:SMOKE_EPISODES_PER_TASK]
        used_episodes[task_id] = picked
        for episode_id in picked:
            chosen.extend(_spread_labels(manifest, by_episode[episode_id]))
    unique = list(dict.fromkeys(chosen))
    if len(unique) > limit:
        unique = unique[:limit]
    labels = {float(manifest["action"][row, 6]) for row in unique}
    tasks = {int(manifest["task_index"][row]) for row in unique}
    if len(unique) < 16 or labels != {0.0, 1.0} or tasks != set(TASKS):
        return {
            "ok": False,
            "reason": f"smoke selection has {len(unique)} frames, tasks {sorted(tasks)}, labels {sorted(labels)}",
            "rows": [],
        }
    videos = {str(manifest["video_path"][row]) for row in unique}
    if not videos <= present:
        return {"ok": False, "reason": "smoke selection left the local videos", "rows": []}
    return {"ok": True, "reason": None, "rows": unique, "episodes": used_episodes}


def _episode_sort_key(manifest: dict, rows: list[int]) -> tuple:
    first = min(rows, key=lambda row: int(manifest["frame_index"][row]))
    return (
        str(manifest["video_path"][first]),
        float(manifest["video_timestamp"][first]),
        int(manifest["episode_id"][first]),
    )


def _spread(values: list[int], count: int) -> list[int]:
    ordered = sorted(set(values))
    if not ordered or count <= 0:
        return []
    if len(ordered) <= count:
        return ordered
    positions = np.linspace(0, len(ordered) - 1, count)
    picked = []
    for position in positions:
        value = ordered[int(np.rint(position))]
        if value not in picked:
            picked.append(value)
    return picked


def _spread_labels(manifest: dict, rows: list[int]) -> list[int]:
    picked = []
    for label in (0.0, 1.0):
        matching = [row for row in rows if abs(float(manifest["action"][row, 6]) - label) <= 1e-6]
        frames = _spread(matching, SMOKE_FRAMES_PER_LABEL)
        picked.extend(frames)
    return picked


def decode_rgb(video: Path, frame_indexes: list[int]) -> np.ndarray:
    """Decode exact frame indexes to 128x128 RGB without rotating the picture."""
    indexes = [int(frame) for frame in frame_indexes]
    if not indexes:
        raise PrepareError("no frames requested")
    order = sorted(set(indexes))
    expression = "+".join(f"eq(n,{frame})" for frame in order)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-v",
        "error",
        "-threads",
        "8",
        "-noautorotate",
        "-i",
        str(video),
        "-vf",
        f"select='{expression}',scale={IMAGE_SIZE}:{IMAGE_SIZE}:flags=area",
        "-fps_mode",
        "vfr",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    expected = len(order) * IMAGE_SIZE * IMAGE_SIZE * 3
    if completed.returncode != 0 or len(completed.stdout) != expected:
        detail = completed.stderr.decode("utf-8", errors="replace")[-500:]
        raise PrepareError(
            f"ffmpeg decoded {len(completed.stdout)} bytes from {video.name}, expected {expected}. {detail}"
        )
    frames = np.frombuffer(completed.stdout, dtype=np.uint8).reshape(len(order), IMAGE_SIZE, IMAGE_SIZE, 3)
    position = {frame: index for index, frame in enumerate(order)}
    return np.stack([frames[position[frame]] for frame in indexes], axis=0).copy()


def make_batch(images_nhwc: np.ndarray, task_id: np.ndarray, action: np.ndarray) -> dict[str, np.ndarray]:
    """One batch shared by the continuous head and the gripper head."""
    if images_nhwc.ndim != 4 or images_nhwc.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise PrepareError(f"images must be (B, {IMAGE_SIZE}, {IMAGE_SIZE}, 3)")
    image = np.ascontiguousarray(np.transpose(images_nhwc, (0, 3, 1, 2)))
    batch = {
        "image": image,
        "task_id": np.asarray(task_id, dtype=np.int64).reshape(-1),
        "action": np.ascontiguousarray(action, dtype=np.float32),
    }
    inspect_batch(batch)
    return batch


def inspect_batch(batch: dict[str, np.ndarray]) -> dict:
    """Check that both heads can read this same batch."""
    image = batch["image"]
    task_id = batch["task_id"]
    action = batch["action"]
    if image.ndim != 4 or image.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise PrepareError(f"image shape {getattr(image, 'shape', None)} is not [B,3,128,128]")
    batch_size = int(image.shape[0])
    if task_id.shape != (batch_size,) or action.shape != (batch_size, 7):
        raise PrepareError("task_id or action does not match the image batch")
    if image.dtype != np.uint8 or not np.isfinite(action).all():
        raise PrepareError("image must be uint8 and action must be finite")
    continuous = action[:, :6]
    gripper = action[:, 6]
    if continuous.shape != (batch_size, 6) or gripper.shape != (batch_size,):
        raise PrepareError("the two heads cannot slice the shared action")
    tasks = sorted({int(value) for value in task_id.tolist()})
    labels = sorted({float(value) for value in np.unique(np.round(gripper, 6)).tolist()})
    return {
        "ok": True,
        "batch_size": batch_size,
        "image_shape": list(image.shape),
        "image_dtype": str(image.dtype),
        "task_id_shape": list(task_id.shape),
        "action_shape": list(action.shape),
        "tasks": tasks,
        "gripper_labels": labels,
        "continuous_shape": list(continuous.shape),
        "gripper_shape": list(gripper.shape),
        "shared_batch": True,
    }


def _counts(manifest: dict) -> dict:
    counts = {}
    for task_id in TASKS:
        counts[str(task_id)] = {}
        for name in SPLIT_NAMES:
            mask = (manifest["task_index"] == task_id) & (manifest["split"] == name)
            episodes = sorted({int(value) for value in manifest["episode_id"][mask].tolist()})
            counts[str(task_id)][name] = {"episodes": len(episodes), "frames": int(mask.sum())}
    return counts


def _write_report(path: Path, summary: dict) -> None:
    lines = [
        "# Подготовка RGB-пилота",
        "",
        f"Источник `{REPO}` ревизии `{REVISION}`, съём `{SUITE}`, камера `{CAMERA}`.",
        "Седьмая компонента action сохранена как метка схвата 0/1.",
        "Обучение, Kaggle и MuJoCo не запускались.",
        "",
        "## Манифест",
        "",
        f"Кадров: {summary['n_frames']}. Эпизодов: {summary['n_episodes']}.",
        f"`stats/task_index` расходится с покадровым task_index у {summary['stats_disagreements']} эпизодов и для отбора не использовался.",
        "Текст эпизода сверен с `meta/tasks.parquet` по покадровому task_index.",
        "",
        "## Сплиты",
        "",
        f"seed {SPLIT_SEED}, независимо по задаче, {SPLIT_COUNTS[0]}/{SPLIT_COUNTS[1]}/{SPLIT_COUNTS[2]}.",
        "",
    ]
    for task_id, counts in summary["counts"].items():
        parts = ", ".join(f"{name} {item['episodes']} эп. / {item['frames']} кадров" for name, item in counts.items())
        lines.append(f"- задача {task_id}: {parts}")
    lines.extend(["", "## Видео", ""])
    for item in summary["videos"]["files"]:
        state = "есть" if item["present"] else "нет"
        lines.append(
            f"- `{item['path']}`: {state}, эпизодов {item['n_episodes']}, кадров {item['n_frames']}, "
            f"ожидаемый размер {item['expected_bytes']}"
        )
    lines.extend(
        [
            "",
            f"Недостающие файлы: {summary['videos']['missing_bytes']} байт. Ничего не скачивалось.",
            f"Полный кэш RGB uint8 128×128: {summary['videos']['full_cache_uint8_bytes']} байт.",
            f"Кэш только по уже лежащему видео: {summary['videos']['present_video_cache_uint8_bytes']} байт.",
            "",
            "## Действия",
            "",
            "Квантили q01/q99 и 33 центра считались только по train. Test на правила не влиял.",
            "",
        ]
    )
    for axis in summary["axes"]:
        lines.append(
            f"- {axis['name']}: {axis['kind']}, q01={axis['q01']:.6g}, q99={axis['q99']:.6g}. {axis['handling']}"
        )
        for name in ("train", "val"):
            metric = axis[name]
            lines.append(
                f"  {name}: клиппинг {metric['clip_fraction']:.6g}, "
                f"MAE обрезания {metric['clip_mae']:.6g}, MAE ближайшего бина {metric['nearest_bin_mae']:.6g}"
            )
    lines.extend(["", "## Привязка", "", summary["anchor_text"], "", "## Smoke", ""])
    smoke = summary["smoke"]
    if any(not item["present"] for item in summary["videos"]["files"]):
        lines.append("Эпизоды недостающего MP4 остаются в манифесте и в сплитах; пропущенные кадры не подменяются.")
    if smoke.get("ok"):
        lines.append(
            f"Сохранено {smoke['n_frames']} train-кадров, эпизоды {smoke['episodes']}, "
            f"задачи {smoke['tasks']}, метки схвата {smoke['gripper_labels']}."
        )
        lines.append("Картинка приведена к 128×128 без поворота: ffmpeg вызван с -noautorotate.")
        lines.append(f"inspect-batch: `{json.dumps(smoke['inspect'], ensure_ascii=False)}`")
    else:
        lines.append(f"Smoke не собран: {smoke.get('reason')}")
    lines.extend(
        [
            "",
            "## Повтор",
            "",
            "```bash",
            ".venv-libero-data/bin/python -m gram_vla.libero_rgb prepare --source data/libero_nvidia_v3/libero_object --out runs/libero_rgb_pilot/prepare",
            ".venv-libero-data/bin/python -m gram_vla.libero_rgb inspect --prepare runs/libero_rgb_pilot/prepare",
            ".venv/bin/python -m pytest -q tests/test_libero_rgb_prepare.py",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def _public_axes(stats: dict) -> list[dict]:
    published = []
    for axis in stats["axes"]:
        published.append({key: value for key, value in axis.items() if key != "centers"})
    return published


def write_tables(source: Path, out: Path, manifest: dict, assigned: dict, stats: dict, videos: dict, anchor_text: str) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    split = manifest["split"]
    payload = {
        "episode_id": manifest["episode_id"],
        "frame_index": manifest["frame_index"],
        "task_index": manifest["task_index"],
        "instruction": manifest["instruction"],
        "video_path": manifest["video_path"],
        "video_timestamp": manifest["video_timestamp"],
        "video_frame_index": manifest["video_frame_index"],
        "action": manifest["action"],
        "split": split,
    }
    np.savez_compressed(out / "manifest.npz", **payload)
    splits_payload = {
        "seed": SPLIT_SEED,
        "counts_per_task": {"train": SPLIT_COUNTS[0], "val": SPLIT_COUNTS[1], "test": SPLIT_COUNTS[2]},
        "tasks": {
            str(task_id): {name: episodes for name, episodes in splits.items()}
            for task_id, splits in assigned.items()
        },
    }
    (out / "splits.json").write_text(json.dumps(splits_payload, indent=2))
    stats_payload = dict(stats)
    (out / "action_stats.json").write_text(json.dumps(stats_payload, indent=2))
    video_payload = {
        "files": [
            {key: value for key, value in item.items() if key != "episodes"} | {"episode_ids": item["episodes"]}
            for item in videos["files"]
        ],
        "missing_bytes": videos["missing_bytes"],
        "full_cache_uint8_bytes": videos["full_cache_uint8_bytes"],
        "present_video_cache_uint8_bytes": videos["present_video_cache_uint8_bytes"],
        "download": "not started",
    }
    (out / "videos.json").write_text(json.dumps(video_payload, indent=2))
    summary = {
        "n_frames": int(manifest["action"].shape[0]),
        "n_episodes": len({int(value) for value in manifest["episode_id"].tolist()}),
        "stats_disagreements": len(manifest["stats_disagreements"]),
        "counts": _counts(manifest),
        "videos": videos,
        "axes": _public_axes(stats),
        "anchor_text": anchor_text,
        "smoke": {"ok": False, "reason": "not run"},
        "action_sha256": hashlib.sha256(np.ascontiguousarray(manifest["action"]).tobytes()).hexdigest(),
    }
    (out / "summary.json").write_text(json.dumps({**summary, "videos": video_payload}, indent=2))
    _write_report(out / "report.md", summary)
    return summary


def _anchor_text(manifest: dict) -> str:
    lines = []
    for episode_id in (0, 1):
        rows = np.flatnonzero(manifest["episode_id"] == episode_id)
        order = rows[np.argsort(manifest["frame_index"][rows], kind="mergesort")]
        first, last = int(order[0]), int(order[-1])
        lines.append(
            f"Эпизод {episode_id}: task {int(manifest['task_index'][first])}, "
            f"`{manifest['video_path'][first]}`, "
            f"первый timestamp {float(manifest['video_timestamp'][first]):.6f}, "
            f"последний {float(manifest['video_timestamp'][last]):.6f}, "
            f"кадры MP4 {int(manifest['video_frame_index'][first])}..{int(manifest['video_frame_index'][last])}."
        )
    next_rows = np.flatnonzero(manifest["episode_id"] == 1)
    next_first = int(next_rows[np.argmin(manifest["frame_index"][next_rows])])
    previous_rows = np.flatnonzero(manifest["episode_id"] == 0)
    previous_last = int(previous_rows[np.argmax(manifest["frame_index"][previous_rows])])
    previous_index = int(manifest["video_frame_index"][previous_last])
    next_index = int(manifest["video_frame_index"][next_first])
    lines.append(
        f"Стык 0→1: кадры MP4 {previous_index} и {next_index}, расстояние {next_index - previous_index} кадр."
    )
    return " ".join(lines)


def build_smoke(source: Path, out: Path, manifest: dict, videos: dict, limit: int = 32) -> dict:
    present = {item["path"] for item in videos["files"] if item["present"]}
    selection = select_smoke(manifest, present, limit=limit)
    if not selection["ok"]:
        return {"ok": False, "reason": selection["reason"]}
    rows = selection["rows"]
    by_video: dict[str, list[int]] = {}
    for row in rows:
        by_video.setdefault(str(manifest["video_path"][row]), []).append(row)
    images = np.empty((len(rows), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    position = {row: index for index, row in enumerate(rows)}
    for path, video_rows in by_video.items():
        decoded = decode_rgb(
            Path(source) / path,
            [int(manifest["video_frame_index"][row]) for row in video_rows],
        )
        for row, image in zip(video_rows, decoded, strict=True):
            images[position[row]] = image
    if len({image.tobytes() for image in images}) < 2:
        raise PrepareError("decoded smoke frames are identical, so the frame binding is not credible")
    batch = make_batch(images, manifest["task_index"][rows], manifest["action"][rows])
    for index, row in enumerate(rows):
        if not np.array_equal(batch["action"][index], manifest["action"][row]):
            raise PrepareError("smoke action does not match the manifest row")
        if int(batch["task_id"][index]) != int(manifest["task_index"][row]):
            raise PrepareError("smoke task_id does not match the manifest row")
    inspection = inspect_batch(batch)
    if set(inspection["tasks"]) != set(TASKS) or set(inspection["gripper_labels"]) != {0.0, 1.0}:
        raise PrepareError(
            f"smoke batch tasks {inspection['tasks']} labels {inspection['gripper_labels']} do not cover both heads"
        )
    smoke_dir = Path(out) / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    ids = [
        f"{int(manifest['episode_id'][row])}:{int(manifest['frame_index'][row])}"
        for row in rows
    ]
    np.savez_compressed(
        smoke_dir / "batch.npz",
        image=batch["image"],
        task_id=batch["task_id"],
        action=batch["action"],
        episode_id=manifest["episode_id"][rows],
        frame_index=manifest["frame_index"][rows],
        manifest_row=np.asarray(rows, dtype=np.int64),
        id=np.asarray(ids),
    )
    np.save(smoke_dir / "images_nhwc.npy", images)
    (smoke_dir / "ids.json").write_text(json.dumps({"ids": ids, "manifest_rows": rows}, indent=2))
    (smoke_dir / "inspect.json").write_text(json.dumps(inspection, indent=2))
    return {
        "ok": True,
        "reason": None,
        "n_frames": len(rows),
        "episodes": {
            str(task): [int(episode) for episode in episodes]
            for task, episodes in selection["episodes"].items()
        },
        "tasks": inspection["tasks"],
        "gripper_labels": inspection["gripper_labels"],
        "inspect": inspection,
        "ids": ids,
    }


def prepare(source: Path, out: Path, smoke_limit: int = 32) -> dict:
    loaded = load_source(source)
    manifest = assemble_manifest(loaded)
    assigned = assign_splits(manifest["episodes_by_task"], seed=SPLIT_SEED)
    manifest["split"] = split_labels(manifest["episode_id"], assigned)
    for task_id, splits in assigned.items():
        union = [episode for episodes in splits.values() for episode in episodes]
        if sorted(union) != sorted(manifest["episodes_by_task"][task_id]):
            raise PrepareError(f"task {task_id} split does not cover its episodes")
    stats = action_statistics(manifest["action"], manifest["split"])
    videos = video_inventory(manifest, source)
    anchor = _anchor_text(manifest)
    summary = write_tables(source, out, manifest, assigned, stats, videos, anchor)
    _print_plan(summary)
    try:
        smoke = build_smoke(source, out, manifest, videos, limit=smoke_limit)
    except PrepareError as exc:
        smoke = {"ok": False, "reason": str(exc)}
    summary["smoke"] = smoke
    _write_report(Path(out) / "report.md", summary)
    (Path(out) / "summary.json").write_text(json.dumps(_json_ready(summary), indent=2))
    return summary


def _json_ready(summary: dict) -> dict:
    videos = summary["videos"]
    files = []
    for item in videos["files"]:
        files.append({key: value for key, value in item.items() if key != "episodes"} | {"episode_ids": item["episodes"]})
    ready = dict(summary)
    ready["videos"] = {
        "files": files,
        "missing_bytes": videos["missing_bytes"],
        "full_cache_uint8_bytes": videos["full_cache_uint8_bytes"],
        "present_video_cache_uint8_bytes": videos["present_video_cache_uint8_bytes"],
        "download": "not started",
    }
    return ready


def _print_plan(summary: dict) -> None:
    print("episodes_and_frames")
    for task_id, counts in summary["counts"].items():
        rendered = {name: {"episodes": item["episodes"], "frames": item["frames"]} for name, item in counts.items()}
        print(f"  task {task_id}: {json.dumps(rendered)}")
    print("videos")
    for item in summary["videos"]["files"]:
        state = "present" if item["present"] else "missing"
        print(
            f"  {state} {item['path']} episodes={item['n_episodes']} frames={item['n_frames']} "
            f"expected_bytes={item['expected_bytes']} local_bytes={item['local_bytes']}"
        )
    print(f"missing_bytes {summary['videos']['missing_bytes']}")
    print(f"full_cache_uint8_bytes {summary['videos']['full_cache_uint8_bytes']}")
    print(f"present_video_cache_uint8_bytes {summary['videos']['present_video_cache_uint8_bytes']}")
    print("download not started")


def inspect_saved(prepare_dir: Path) -> dict:
    """Reload the smoke batch and check it against the manifest row by row."""
    prepare_dir = Path(prepare_dir)
    saved = np.load(prepare_dir / "smoke" / "batch.npz", allow_pickle=True)
    manifest = np.load(prepare_dir / "manifest.npz", allow_pickle=True)
    batch = {"image": saved["image"], "task_id": saved["task_id"], "action": saved["action"]}
    inspection = inspect_batch(batch)
    if set(inspection["tasks"]) != set(TASKS) or set(inspection["gripper_labels"]) != {0.0, 1.0}:
        raise PrepareError("saved batch does not carry both tasks and both gripper labels")
    for index, row in enumerate(saved["manifest_row"].tolist()):
        row = int(row)
        if not np.array_equal(saved["action"][index], manifest["action"][row]):
            raise PrepareError(f"batch row {index} action does not match manifest row {row}")
        if int(saved["task_id"][index]) != int(manifest["task_index"][row]):
            raise PrepareError(f"batch row {index} task does not match manifest row {row}")
        if int(saved["episode_id"][index]) != int(manifest["episode_id"][row]):
            raise PrepareError(f"batch row {index} episode does not match manifest row {row}")
        if int(saved["frame_index"][index]) != int(manifest["frame_index"][row]):
            raise PrepareError(f"batch row {index} frame does not match manifest row {row}")
        if str(manifest["split"][row]) != "train":
            raise PrepareError(f"batch row {index} is not a train frame")
    inspection["bound_to_manifest"] = True
    return inspection
