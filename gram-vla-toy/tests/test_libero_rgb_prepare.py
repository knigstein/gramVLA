"""Splits and frame-to-action binding for the LIBERO RGB pilot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gram_vla.libero_rgb.prepare import (
    FPS,
    REVISION,
    PrepareError,
    action_statistics,
    assemble_manifest,
    assign_splits,
    inspect_batch,
    load_source,
    revision_video_sizes,
    select_smoke,
    split_one_task,
    video_path,
)


def test_split_is_deterministic_disjoint_and_independent() -> None:
    orange = list(range(45))
    ketchup = list(range(100, 145))
    first = split_one_task(ketchup)
    split_one_task(orange)
    assert split_one_task(ketchup) == first
    assert split_one_task(list(reversed(orange))) == split_one_task(orange)
    assigned = assign_splits({3: orange, 7: ketchup})
    seen: set[int] = set()
    for task_id, splits in assigned.items():
        assert [len(splits[name]) for name in ("train", "val", "test")] == [35, 5, 5]
        parts = [set(splits[name]) for name in ("train", "val", "test")]
        assert parts[0].isdisjoint(parts[1])
        assert parts[0].isdisjoint(parts[2])
        assert parts[1].isdisjoint(parts[2])
        assert set.union(*parts) == set(orange if task_id == 3 else ketchup)
        assert seen.isdisjoint(set.union(*parts))
        seen.update(set.union(*parts))
    assert len(seen) == 90


def test_unexpected_episode_count_stops_the_split() -> None:
    with pytest.raises(PrepareError, match="was not applied"):
        assign_splits({3: list(range(44)), 7: list(range(100, 145))})


def _write_fixture(root: Path) -> None:
    meta = root / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps({"codebase_version": "v3.0", "fps": 20, "total_episodes": 3})
    )
    pq.write_table(
        pa.table(
            {
                "task_index": [1, 3, 7],
                "__index_level_0__": [
                    "ignore me",
                    "pick up the orange juice and place it in the basket",
                    "pick up the ketchup and place it in the basket",
                ],
            }
        ),
        meta / "tasks.parquet",
    )
    episodes = [
        {
            "episode_index": 0,
            "tasks": ["pick up the orange juice and place it in the basket"],
            "length": 4,
            "data_file": 0,
            "video_file": 1,
            "from_timestamp": 0.0,
            "to_timestamp": 0.2,
            "stats": [0],
        },
        {
            "episode_index": 1,
            "tasks": ["pick up the ketchup and place it in the basket"],
            "length": 4,
            "data_file": 1,
            "video_file": 1,
            "from_timestamp": 0.2,
            "to_timestamp": 0.4,
            "stats": [1],
        },
        {
            "episode_index": 2,
            "tasks": ["ignore me"],
            "length": 1,
            "data_file": 0,
            "video_file": 0,
            "from_timestamp": 0.0,
            "to_timestamp": 0.05,
            "stats": [1],
        },
    ]
    by_meta = {0: [episodes[0], episodes[2]], 1: [episodes[1]]}
    for file_index, rows in by_meta.items():
        pq.write_table(
            pa.table(
                {
                    "episode_index": [row["episode_index"] for row in rows],
                    "tasks": [row["tasks"] for row in rows],
                    "length": [row["length"] for row in rows],
                    "data/chunk_index": [0 for _ in rows],
                    "data/file_index": [row["data_file"] for row in rows],
                    "videos/observation.images.image/chunk_index": [0 for _ in rows],
                    "videos/observation.images.image/file_index": [row["video_file"] for row in rows],
                    "videos/observation.images.image/from_timestamp": [row["from_timestamp"] for row in rows],
                    "videos/observation.images.image/to_timestamp": [row["to_timestamp"] for row in rows],
                    "stats/task_index/min": [row["stats"] for row in rows],
                    "stats/task_index/max": [row["stats"] for row in rows],
                }
            ),
            meta / "episodes" / "chunk-000" / f"file-{file_index:03d}.parquet",
        )
    frames: dict[int, list[dict]] = {0: [], 1: []}
    for episode in episodes:
        for frame in range(episode["length"]):
            action = np.zeros(7, dtype=np.float32)
            action[0] = 0.1 * episode["episode_index"] + 0.01 * frame
            action[6] = float(frame % 2)
            frames[episode["data_file"]].append(
                {
                    "action": action.tolist(),
                    "timestamp": frame / FPS,
                    "frame_index": frame,
                    "episode_index": episode["episode_index"],
                    "task_index": {0: 3, 1: 7, 2: 1}[episode["episode_index"]],
                }
            )
    action_type = pa.list_(pa.float32(), 7)
    for file_index, rows in frames.items():
        pq.write_table(
            pa.table(
                {
                    "action": pa.array([row["action"] for row in rows], type=action_type),
                    "timestamp": pa.array([row["timestamp"] for row in rows], type=pa.float32()),
                    "frame_index": [row["frame_index"] for row in rows],
                    "episode_index": [row["episode_index"] for row in rows],
                    "task_index": [row["task_index"] for row in rows],
                }
            ),
            root / "data" / "chunk-000" / f"file-{file_index:03d}.parquet",
        )


def test_frame_is_bound_to_its_action_and_episode_video(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_fixture(source)
    manifest = assemble_manifest(load_source(source))
    assert manifest["action"].shape == (8, 7)
    assert set(manifest["task_index"].tolist()) == {3, 7}
    assert 2 not in set(manifest["episode_id"].tolist())
    assert 0 in manifest["stats_disagreements"]
    orange = np.flatnonzero(manifest["episode_id"] == 0)
    assert manifest["video_path"][orange[0]] == video_path(0, 1)
    assert "file-000.mp4" not in str(manifest["video_path"][orange[0]])
    for row in orange.tolist():
        frame = int(manifest["frame_index"][row])
        assert abs(float(manifest["video_timestamp"][row]) - frame / FPS) < 1e-6
        assert abs(float(manifest["action"][row, 0]) - 0.01 * frame) < 1e-6
        assert float(manifest["action"][row, 6]) == float(frame % 2)
        assert int(manifest["video_frame_index"][row]) == frame
    ketchup = np.flatnonzero((manifest["episode_id"] == 1) & (manifest["frame_index"] == 0))
    assert abs(float(manifest["video_timestamp"][ketchup[0]]) - 0.2) < 1e-6
    assert int(manifest["video_frame_index"][ketchup[0]]) == 4
    loaded = load_source(source)
    chunk = loaded["chunks"][0]
    chunk["frame_index"] = np.concatenate([chunk["frame_index"], chunk["frame_index"][:1]])
    chunk["episode_index"] = np.concatenate([chunk["episode_index"], chunk["episode_index"][:1]])
    chunk["task_index"] = np.concatenate([chunk["task_index"], chunk["task_index"][:1]])
    chunk["timestamp"] = np.concatenate([chunk["timestamp"], chunk["timestamp"][:1]])
    chunk["action"] = np.concatenate([chunk["action"], chunk["action"][:1]], axis=0)
    with pytest.raises(PrepareError, match="duplicate"):
        assemble_manifest(loaded)


def test_collapsed_quantiles_are_not_divided_and_test_does_not_move_them() -> None:
    n_train, n_val, n_test = 101, 20, 20
    action = np.zeros((n_train + n_val + n_test, 7), dtype=np.float64)
    action[:n_train, 0] = np.linspace(-0.4, 0.4, n_train)
    action[n_train:, 0] = 50.0
    action[:, 1] = 0.2
    action[50, 2] = 5.0
    action[:, 6] = np.resize(np.array([0.0, 1.0]), action.shape[0])
    split = np.array(["train"] * n_train + ["val"] * n_val + ["test"] * n_test)
    stats = action_statistics(action, split)
    by_name = {axis["name"]: axis for axis in stats["axes"]}
    assert stats["test_was_not_used"] is True
    assert "test" not in by_name["x"]
    assert by_name["x"]["kind"] == "active"
    assert abs(by_name["x"]["q99"] - float(np.quantile(action[:n_train, 0], 0.99))) < 1e-6
    assert abs(by_name["x"]["q99"]) < 1.0
    assert len(by_name["x"]["centers"]) == 33
    assert by_name["y"]["kind"] == "constant"
    assert np.allclose(by_name["y"]["centers"], 0.2)
    assert by_name["y"]["train"]["clip_mae"] == 0.0
    assert by_name["z"]["kind"] == "rarely_active"
    assert np.allclose(by_name["z"]["centers"], 0.0)
    assert by_name["z"]["train"]["clip_mae"] > 0.0
    assert by_name["z"]["train"]["nearest_bin_mae"] == 0.0
    assert np.isfinite([axis["q01"] for axis in stats["axes"]]).all()


def test_smoke_uses_only_local_train_frames() -> None:
    local = "videos/observation.images.image/chunk-000/file-000.mp4"
    missing = "videos/observation.images.image/chunk-000/file-001.mp4"
    rows = []
    for task_id, episodes, video in ((3, (10, 11), local), (7, (20, 21), local), (7, (22,), missing)):
        for episode_id in episodes:
            for frame_id in range(4):
                rows.append((episode_id, frame_id, task_id, video, float(frame_id % 2)))
    manifest = {
        "episode_id": np.array([row[0] for row in rows], dtype=np.int64),
        "frame_index": np.array([row[1] for row in rows], dtype=np.int64),
        "task_index": np.array([row[2] for row in rows], dtype=np.int64),
        "video_path": np.array([row[3] for row in rows]),
        "video_timestamp": np.array([row[1] / FPS for row in rows], dtype=np.float64),
        "split": np.array(["train"] * len(rows)),
        "action": np.zeros((len(rows), 7), dtype=np.float32),
    }
    manifest["action"][:, 6] = np.array([row[4] for row in rows], dtype=np.float32)
    selected = select_smoke(manifest, {local})
    assert selected["ok"]
    assert 22 not in {int(manifest["episode_id"][row]) for row in selected["rows"]}
    assert {int(manifest["task_index"][row]) for row in selected["rows"]} == {3, 7}
    assert {float(manifest["action"][row, 6]) for row in selected["rows"]} == {0.0, 1.0}
    assert all(manifest["split"][row] == "train" for row in selected["rows"])
    blocked = select_smoke(manifest, set())
    assert blocked["ok"] is False
    assert blocked["rows"] == []


def test_revision_tree_reads_sizes_from_the_files_object(tmp_path: Path) -> None:
    source = tmp_path / "libero_object"
    source.mkdir()
    tree = source.parent / ".cache" / "huggingface" / "trees"
    tree.mkdir(parents=True)
    (tree / f"{REVISION}.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "files": {
                    "libero_object/videos/observation.images.image/chunk-000/file-001.mp4": {"lfs_size": 75567975}
                },
            }
        )
    )
    sizes = revision_video_sizes(source)
    assert sizes is not None
    assert sizes["videos/observation.images.image/chunk-000/file-001.mp4"] == 75567975


def test_inspect_batch_shape_is_shared() -> None:
    images = np.zeros((4, 128, 128, 3), dtype=np.uint8)
    batch_image = np.transpose(images, (0, 3, 1, 2))
    report = inspect_batch(
        {
            "image": batch_image,
            "task_id": np.array([3, 7, 3, 7], dtype=np.int64),
            "action": np.zeros((4, 7), dtype=np.float32),
        }
    )
    assert report["image_shape"] == [4, 3, 128, 128]
    assert report["task_id_shape"] == [4]
    assert report["action_shape"] == [4, 7]
    assert report["shared_batch"] is True


def test_real_libero_object_pilot_tables() -> None:
    source = Path("data/libero_nvidia_v3/libero_object")
    if not (source / "meta" / "tasks.parquet").exists():
        pytest.skip("local LIBERO-Object tables are not in this checkout")
    manifest = assemble_manifest(load_source(source))
    assert {int(task): int((manifest["task_index"] == task).sum()) for task in (3, 7)} == {3: 6291, 7: 6919}
    assigned = assign_splits(manifest["episodes_by_task"])
    union: set[int] = set()
    for splits in assigned.values():
        parts = [set(splits[name]) for name in ("train", "val", "test")]
        assert [len(part) for part in parts] == [35, 5, 5]
        assert parts[0].isdisjoint(parts[1]) and parts[0].isdisjoint(parts[2]) and parts[1].isdisjoint(parts[2])
        union.update(*parts)
    assert len(union) == 90
    assert manifest["stats_disagreements"]
    assert set(manifest["stats_disagreements"]).issubset(set(manifest["episode_id"].tolist()))
    episode0 = np.flatnonzero(manifest["episode_id"] == 0)
    episode1 = np.flatnonzero(manifest["episode_id"] == 1)
    assert int(manifest["task_index"][episode0[0]]) == 3
    assert int(manifest["task_index"][episode1[0]]) == 7
    assert abs(float(manifest["video_timestamp"][episode0[0]])) < 1e-8
    assert int(manifest["video_frame_index"][episode0[-1]]) == 142
    assert abs(float(manifest["video_timestamp"][episode1[0]]) - 7.15) < 1e-6
    assert int(manifest["video_frame_index"][episode1[0]]) == 143
    mismatch = None
    loaded = load_source(source)
    for episode_id, meta in loaded["episodes"].items():
        if meta["data_file"] != meta["video_file"] and episode_id in union:
            mismatch = (episode_id, meta)
            break
    assert mismatch is not None
    episode_id, meta = mismatch
    row = int(np.flatnonzero(manifest["episode_id"] == episode_id)[0])
    assert manifest["video_path"][row] == video_path(meta["video_chunk"], meta["video_file"])
    assert not str(manifest["video_path"][row]).endswith(f"file-{meta['data_file']:03d}.mp4")
    assert set(np.unique(manifest["action"][:, 6]).tolist()) == {0.0, 1.0}
