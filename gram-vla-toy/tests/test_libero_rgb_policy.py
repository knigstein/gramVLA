"""RGB pilot contract: frames, bins, frozen basis, gradients, checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from gram_vla.libero_rgb.camera import (
    RolloutRefused,
    gripper_to_env,
    prepare_dataset_frame,
    prepare_sim_frame,
    require_sim_camera_transform,
)
from gram_vla.libero_rgb.loop import fit_steps, load_checkpoint, save_checkpoint
from gram_vla.libero_rgb.policy import (
    RgbPolicy,
    axis_soft_targets,
    evaluate_tensors,
    pilot_loss,
)
from gram_vla.libero_rgb.prepare import assign_splits, video_timestamp


def _small(head: str) -> RgbPolicy:
    return RgbPolicy(head, width=32, n_layers=1, n_heads=4, seed=2)


def _batch(policy: RgbPolicy) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    image = torch.rand(4, 3, 128, 128)
    task_id = torch.tensor([3, 7, 3, 7])
    action = torch.zeros(4, 7)
    action[:, 0] = torch.tensor([-0.8, -0.2, 0.2, 0.9])
    action[:, 6] = torch.tensor([0.0, 1.0, 1.0, 0.0])
    centers = torch.linspace(-0.5, 0.5, 33).repeat(6, 1)
    return image, task_id, action, centers


def test_episode_ids_stay_inside_one_split() -> None:
    assigned = assign_splits({3: list(range(45)), 7: list(range(100, 145))}, seed=42)
    seen: dict[int, str] = {}
    for splits in assigned.values():
        for name, episodes in splits.items():
            assert len(episodes) == {"train": 35, "val": 5, "test": 5}[name]
            for episode_id in episodes:
                assert episode_id not in seen
                seen[episode_id] = name
    assert len(seen) == 90


def test_timestamp_steps_one_frame_across_an_mp4_boundary() -> None:
    fps = 20.0
    offset = 7.15
    previous_last = video_timestamp(0.0, 142 / fps)
    next_first = video_timestamp(offset, 0.0)
    assert abs((next_first - previous_last) * fps - 1.0) < 1e-6


def test_dataset_resize_is_unrotated_float() -> None:
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[0, 0] = 255
    dataset = prepare_dataset_frame(image)
    assert dataset.shape == (3, 128, 128)
    assert dataset.dtype == np.float32
    assert dataset.min() >= 0.0 and dataset.max() <= 1.0
    assert float(dataset[:, 0, 0].mean()) > float(dataset[:, -1, -1].mean())
    rotated = prepare_sim_frame(image, "rotate_180")
    assert float(rotated[:, -1, -1].mean()) > float(rotated[:, 0, 0].mean())
    plain = np.zeros((128, 128, 3), dtype=np.uint8)
    plain[0, 0] = 255
    kept = prepare_dataset_frame(plain)
    assert kept[0, 0, 0] == np.float32(1.0)
    assert kept[0, -1, -1] == np.float32(0.0)


def test_rollout_refuses_without_a_camera_rule() -> None:
    try:
        require_sim_camera_transform("")
    except RolloutRefused:
        return
    raise AssertionError("empty sim_camera_transform started a rollout")


def test_soft_targets_saturate_and_sum_to_one() -> None:
    centers = torch.linspace(-0.5, 0.5, 33)
    values = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    target = axis_soft_targets(values, centers)
    assert torch.allclose(target.sum(dim=-1), torch.ones(5))
    assert target[0, 0] == 1.0 and float(target[0, 1]) == 0.0
    assert target[-1, -1] == 1.0 and float(target[-1, -2]) == 0.0
    assert torch.isfinite(target).all()


def test_gripper_label_maps_to_the_raw_env_command() -> None:
    assert float(gripper_to_env(0.0)) == 1.0
    assert float(gripper_to_env(1.0)) == -1.0
    assert gripper_to_env([0.0, 1.0]).tolist() == [1.0, -1.0]


def test_forward_shapes_are_finite_and_c_basis_is_frozen() -> None:
    policy = _small("C")
    image, task_id, action, centers = _batch(policy)
    outputs = policy(image, task_id)
    assert outputs["logits"].shape == (4, 6, 33)
    assert outputs["gripper_logit"].shape == (4,)
    assert torch.isfinite(outputs["logits"]).all()
    assert torch.isfinite(outputs["gripper_logit"]).all()
    names = [name for name, _parameter in policy.named_parameters()]
    assert not any(name == "basis" or name.startswith("basis") for name in names)
    assert policy.basis.requires_grad is False
    metrics = evaluate_tensors(outputs, action, centers)
    assert metrics["selection"] == "mae_norm_argmax"
    assert len(metrics["mae_argmax"]) == 6
    assert len(metrics["mae_mean"]) == 6


def test_cnn_and_trunk_receive_gradients() -> None:
    policy = _small("C")
    image, task_id, action, centers = _batch(policy)
    loss = pilot_loss(policy(image, task_id), action, centers)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert float(policy.cnn[0].weight.grad.abs().sum()) > 0.0
    assert float(policy.blocks[0].mlp[0].weight.grad.abs().sum()) > 0.0
    assert policy.basis.grad is None


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    policy = _small("A")
    image, task_id, action, centers = _batch(policy)
    trained = fit_steps(policy, image, task_id, action, centers, steps=1, batch_size=2, lr=1e-3, weight_decay=0.0, seed=4)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, policy, trained["optimizer"], {"step": 1, "head": "A"})
    restored = _small("A")
    payload = load_checkpoint(path, restored)
    assert payload["step"] == 1
    for left, right in zip(policy.state_dict().values(), restored.state_dict().values(), strict=True):
        assert torch.equal(left, right)
