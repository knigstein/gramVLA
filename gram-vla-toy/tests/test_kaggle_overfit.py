"""Shared init, frozen basis, and checkpoint resume for the Kaggle overfit package."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

PACKAGE = Path("packaging/gramvla_kaggle_overfit").resolve()
sys.path.insert(0, str(PACKAGE))

import overfit_lib  # noqa: E402


def _small(head: str, seed: int = 1) -> overfit_lib.RgbPolicy:
    return overfit_lib.build_policy(head, seed, width=32, n_layers=1, n_heads=4)


def test_shared_trunk_matches_after_a_poisoned_global_seed() -> None:
    torch.manual_seed(0)
    first = _small("A", seed=1)
    torch.manual_seed(99)
    second = _small("C", seed=1)
    assert overfit_lib.shared_equal(first, second)
    again = _small("A", seed=1)
    assert torch.equal(first.dense[0].weight, again.dense[0].weight)
    assert first.basis.requires_grad is False
    assert second.basis.shape == (33, 6)


def test_one_step_checks_gradients_and_resume(tmp_path: Path) -> None:
    image = torch.randint(0, 255, (4, 3, 128, 128), dtype=torch.uint8)
    task_id = np.array([3, 7, 3, 7], dtype=np.int64)
    action = np.zeros((4, 7), dtype=np.float32)
    action[:, 0] = np.array([-0.2, 0.1, 0.0, 0.4], dtype=np.float32)
    action[:, 6] = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32)
    batch = tmp_path / "batch.npz"
    np.savez(batch, image=image.numpy(), task_id=task_id, action=action)
    stats = {
        "axes": [
            {
                "name": name,
                "centers": np.linspace(-0.5, 0.5, 33).tolist(),
            }
            for name in overfit_lib.AXIS_NAMES
        ]
    }
    stats_path = tmp_path / "action_stats.json"
    stats_path.write_text(json.dumps(stats))
    out = tmp_path / "run"
    overfit_lib.train_fixed_batch(
        batch,
        "C",
        "cpu",
        steps=1,
        seed=1,
        out_dir=out,
        width=32,
        n_layers=1,
        n_heads=4,
        stats_path=stats_path,
    )
    loaded = np.load(batch, allow_pickle=False)
    assert loaded["image"].shape == (4, 3, 128, 128)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["grad_check"]["basis_fixed"] is True
    assert metrics["grad_check"]["cnn_grad_abs"] > 0.0
    assert metrics["grad_check"]["trunk_grad_abs"] > 0.0
    assert len(metrics["history"][0]["mae_argmax"]) == 6
    assert len(metrics["history"][0]["mae_nearest_admissible_bin"]) == 6
    resumed = tmp_path / "resume"
    overfit_lib.train_fixed_batch(
        batch,
        "C",
        "cpu",
        steps=1,
        seed=1,
        out_dir=resumed,
        resume=out / "latest.pt",
        width=32,
        n_layers=1,
        n_heads=4,
        stats_path=stats_path,
    )
    blob = torch.load(resumed / "latest.pt", map_location="cpu", weights_only=False)
    assert blob["step"] == 2
    verified = overfit_lib.verify_checkpoint(batch, resumed / "latest.pt", "cpu", stats_path=stats_path)
    assert verified["loaded"] is True
    assert verified["image_shape"] == [4, 3, 128, 128]
    assert verified["task_id_shape"] == [4]
    assert verified["action_shape"] == [4, 7]
