"""Fixture checks for the LIBERO-Object local pipeline. No weights and no videos."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from gram_vla.libero_local.contract import decide, gripper_report, position_alignment
from gram_vla.libero_local.dataset import prepare
from gram_vla.libero_local.heads import MotorHead, init_paired
from gram_vla.libero_local.quantize import decode, encode, soft_batch, train_bounds
from gram_vla.libero_local.shards import existing_ids, load_aligned, write_shard
from gram_vla.model import fourier_codes
from gram_vla.data import bin_centers


def _cfg() -> dict:
    return {
        "repo": "fixture",
        "revision": "fixture",
        "suite": "libero_object",
        "fps": 10.0,
        "camera": "observation.images.image",
        "noop_filter": "none",
        "task_ids": [20],
        "instructions": ["pick the fixture"],
        "split_seed": 0,
        "split_fractions": [0.70, 0.15, 0.15],
        "constant_span": 1e-4,
        "align_min_corr": 0.5,
        "residual_gap": 0.10,
        "align_axis_min_corr": 0.3,
        "gripper_binary_fraction": 0.98,
        "gripper_opening_margin": 0.005,
        "gripper_horizon": 8,
    }


def _write_source(root: Path) -> None:
    meta = root / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 10.0}))
    pq.write_table(
        pa.table({"task_index": [20], "__index_level_0__": ["pick the fixture"]}),
        meta / "tasks.parquet",
    )
    length = 28
    episodes = []
    rows = {name: [] for name in ("action", "observation.state", "episode_index", "frame_index", "task_index", "timestamp")}
    for episode_id in range(6):
        episodes.append(
            {
                "episode_index": episode_id,
                "length": length,
                "data/file_index": episode_id // 3,
                "videos/observation.images.image/file_index": episode_id // 3,
                "videos/observation.images.image/chunk_index": 0,
                "videos/observation.images.image/from_timestamp": float(episode_id * length) / 10.0,
            }
        )
        position = np.zeros(3)
        opening = 0.08
        for frame in range(length):
            action = np.zeros(7, dtype=np.float32)
            action[0] = 0.02 + 0.002 * frame
            action[1] = -0.01 * ((frame % 5) - 2)
            action[2] = 0.005 * (1 if frame % 2 == 0 else -1)
            action[3] = 0.01 * np.sin(frame)
            if frame < 9:
                action[6] = 1.0
            elif frame < 17:
                action[6] = -1.0
            else:
                action[6] = 1.0
            state = np.zeros(8, dtype=np.float32)
            state[:3] = position
            state[6] = opening / 2
            state[7] = -opening / 2
            rows["action"].append(action.tolist())
            rows["observation.state"].append(state.tolist())
            rows["episode_index"].append(episode_id)
            rows["frame_index"].append(frame)
            rows["task_index"].append(20)
            rows["timestamp"].append(frame / 10.0)
            position = position + action[:3]
            if action[6] < 0:
                opening = max(0.0, opening - 0.002)
    episode_table = pa.table(
        {
            "episode_index": [row["episode_index"] for row in episodes],
            "length": [row["length"] for row in episodes],
            "dataset_from_index": [0] * 6,
            "dataset_to_index": [length] * 6,
            "data/chunk_index": [0] * 6,
            "data/file_index": [row["data/file_index"] for row in episodes],
            "videos/observation.images.image/chunk_index": [0] * 6,
            "videos/observation.images.image/file_index": [row["videos/observation.images.image/file_index"] for row in episodes],
            "videos/observation.images.image/from_timestamp": [row["videos/observation.images.image/from_timestamp"] for row in episodes],
            "videos/observation.images.image/to_timestamp": [0.0] * 6,
            "videos/observation.images.image2/chunk_index": [0] * 6,
            "videos/observation.images.image2/file_index": [0] * 6,
            "videos/observation.images.image2/from_timestamp": [0.0] * 6,
            "videos/observation.images.image2/to_timestamp": [0.0] * 6,
        }
    )
    pq.write_table(episode_table, meta / "episodes" / "chunk-000" / "file-000.parquet")
    for file_index, episode_ids in ((0, (0, 1, 2)), (1, (3, 4, 5))):
        keep = [i for i, episode in enumerate(rows["episode_index"]) if episode in episode_ids]
        table = pa.table(
            {
                "action": [rows["action"][i] for i in keep],
                "observation.state": [rows["observation.state"][i] for i in keep],
                "episode_index": [rows["episode_index"][i] for i in keep],
                "frame_index": [rows["frame_index"][i] for i in keep],
                "task_index": [rows["task_index"][i] for i in keep],
                "timestamp": [rows["timestamp"][i] for i in keep],
            }
        )
        pq.write_table(table, root / "data" / "chunk-000" / f"file-{file_index:03d}.parquet")


def test_prepare_splits_and_contract(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_source(source)
    payload = prepare(source, tmp_path / "out", _cfg())
    assert payload["status"] == "accepted"
    assert payload["verdict"]["timing"] == "same"
    assert payload["verdict"]["gripper_sign_is_close"] == -1.0
    manifest = np.load(tmp_path / "out" / "manifest.npz", allow_pickle=True)
    assert manifest["action"].shape == (168, 7)
    assert manifest["encoded"].shape == (168, 6)
    episodes = {}
    for episode, split in zip(manifest["episode_id"], manifest["split"], strict=True):
        episodes.setdefault(int(episode), set()).add(str(split))
    assert all(len(splits) == 1 for splits in episodes.values())
    assert {next(iter(splits)) for splits in episodes.values()} == {"train", "val", "test"}
    assert int(np.sum(manifest["split"] == "train")) + int(np.sum(manifest["split"] == "val")) + int(
        np.sum(manifest["split"] == "test")
    ) == 168


def test_shifted_command_is_blocked() -> None:
    delta = np.array([0.1, -0.4, 0.2, 0.7, -0.3, 0.5, 0.15, -0.6, 0.25, 0.45, -0.2])
    state = np.zeros((12, 8))
    state[1:, 0] = np.cumsum(delta)
    action = np.zeros((12, 7))
    action[:-1, 0] = delta
    # The stored command matches the previous transition, so lag +1 beats lag 0.
    late = np.zeros_like(action)
    late[1:] = action[:-1]
    late[:, 6] = 1
    episode = np.zeros(12, dtype=np.int64)
    frame = np.arange(12)
    alignment = position_alignment(state, late, episode, frame)
    assert alignment["timing"] == "previous"
    gripper = gripper_report(state, late, episode, frame, horizon=2)
    verdict = decide(
        alignment,
        gripper,
        {
            "align_min_corr": 0.5,
            "residual_gap": 0.10,
            "align_axis_min_corr": 0.3,
            "gripper_binary_fraction": 0.98,
            "gripper_opening_margin": 0.005,
        },
    )
    assert verdict["position_ok"]
    assert verdict["status"] == "blocked"


def test_soft_targets_and_clip() -> None:
    train = np.linspace(-0.5, 0.5, 40, dtype=np.float64)
    actions = np.stack([train, train[::-1]], axis=1)
    actions = np.concatenate([actions, np.array([[2.0, -2.0]])], axis=0)
    bounds = train_bounds(actions[:-1], eps=1e-4)
    encoded, error = encode(actions, bounds)
    soft = soft_batch(encoded, 33)
    assert torch.allclose(soft.sum(dim=-1), torch.ones(actions.shape[0], 2), atol=1e-5)
    restored = decode(encoded, bounds)
    assert error[20, 0] == 0
    assert error[-1, 0] > 0
    assert abs(restored[-1, 0] - bounds["q99"][0]) < 1e-6


def test_codes_parameters_and_checkpoint(tmp_path: Path) -> None:
    features = torch.randn(16, 8)
    smooth = fourier_codes(bin_centers(33), n_harmonics=3)
    c_head = MotorHead("C", 8, 6, 33, seed=1)
    s_head = MotorHead("S", 8, 6, 33, seed=1)
    r_head = MotorHead("R", 8, 6, 33, seed=1)
    assert torch.allclose(c_head.codes[0], smooth)
    assert not any(name.startswith("codes") for name, _ in c_head.named_parameters())
    assert s_head.trainable_parameter_count() == r_head.trainable_parameter_count()
    init_paired(c_head, features, 1, None)
    init_paired(s_head, features, 1, None)
    assert torch.allclose(c_head.proj[0].weight, s_head.proj[0].weight)
    target = init_paired(c_head, features, 1, None)
    init_paired(r_head, features, 1, target)
    path = tmp_path / "head.pt"
    torch.save(c_head.state_dict(), path)
    loaded = MotorHead("C", 8, 6, 33, seed=2)
    loaded.load_state_dict(torch.load(path, weights_only=True))
    assert torch.allclose(loaded.proj[0].weight, c_head.proj[0].weight)


def test_blocked_contract_refuses_training(tmp_path: Path) -> None:
    contract = tmp_path / "contract.json"
    contract.write_text('{"status": "blocked", "bounds": {"constant": [false, false, false, false, false, false]}}')
    cfg = {"contract_json": str(contract), "allow_fixture": True, "rank": 6, "n_bins": 33}
    try:
        from gram_vla.libero_local.train import train_one

        train_one(tmp_path / "missing.npz", tmp_path, tmp_path / "out", cfg, "C", 0, force=True)
    except RuntimeError as exc:
        assert "blocked" in str(exc)
        return
    raise AssertionError("blocked contract started training")


def test_shard_resume_and_order(tmp_path: Path) -> None:
    first = np.arange(8, dtype=np.float32).reshape(2, 4)
    write_shard(tmp_path, ["1:0", "1:1"], first, origin="fixture")
    assert existing_ids(tmp_path) == {"1:0", "1:1"}
    second = np.ones((1, 4), dtype=np.float32)
    write_shard(tmp_path, ["2:0"], second, origin="fixture")
    loaded, origin = load_aligned(tmp_path, ["2:0", "1:1", "1:0"])
    assert origin == "fixture"
    assert loaded.shape == (3, 4)
    assert np.allclose(loaded[2], first[0])
    manifest = json.loads(next(tmp_path.glob("shard-*.json")).read_text())
    manifest["sha256"] = "0" * 64
    next(tmp_path.glob("shard-*.json")).write_text(json.dumps(manifest))
    try:
        load_aligned(tmp_path, ["2:0"])
    except ValueError:
        return
    raise AssertionError("corrupt shard was accepted")
