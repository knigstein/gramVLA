"""Token swaps, stacked transport error, and finite-difference agreement."""

import torch

from gram_vla.data import Bundle
from gram_vla.diagnose import (
    ALL_POSITIONS,
    global_norm_metrics,
    positional_and_ablation,
    replace_positions,
)
from gram_vla.model import TinyVLA


def _bundle(n_scenes: int = 4) -> Bundle:
    generator = torch.Generator().manual_seed(0)
    xy = torch.randn(2 * n_scenes, 4, 2, generator=generator)
    xy[1::2] = xy[0::2]
    instr = torch.zeros(2 * n_scenes, dtype=torch.long)
    instr[1::2] = 1
    action = torch.zeros(2 * n_scenes, 2)
    soft = torch.zeros(2 * n_scenes, 2, 33)
    soft[..., 0] = 1
    scene = torch.arange(n_scenes).repeat_interleave(2)
    return Bundle("toy", xy, instr, action, soft, scene)


def _model() -> TinyVLA:
    torch.manual_seed(0)
    model = TinyVLA(width=16, n_layers=4, n_heads=4, head="C", rank=6, n_bins=33, seed=0)
    model.double()
    model.eval()
    return model


def _double_bundle() -> Bundle:
    bundle = _bundle()
    bundle.xy = bundle.xy.double()
    bundle.action = bundle.action.double()
    return bundle


def test_stacked_relative_error_is_not_the_mean_of_ratios():
    measured = torch.tensor([[1.0, 0.0], [1.0, 0.0]]).numpy()
    predicted = torch.tensor([[1.0, 0.0], [0.0, 0.0]]).numpy()
    score = global_norm_metrics(measured, predicted)
    assert abs(score["relative_l2"] - 1.0 / (2.0 ** 0.5)) < 1e-8
    assert abs(score["rms"] - 1.0) < 1e-8


def test_full_swap_matches_the_donor_and_same_state_is_zero():
    model = _model()
    bundle = _double_bundle()
    report = positional_and_ablation(
        model,
        bundle,
        bundle.scene_id.unique().numpy(),
        eps=1e-5,
        device=torch.device("cpu"),
        batch_size=4,
        hidden_delta_floor=0.0,
    )
    assert report["joint_swap_max_abs_vs_donor"] < 1e-8
    assert report["same_state_max_abs"] < 1e-8
    assert abs(report["joint_swap_gap_fraction"] - 1.0) < 1e-6
    hidden = torch.randn(3, 4, 16, dtype=torch.float64)
    donor = torch.randn(3, 4, 16, dtype=torch.float64)
    replaced = replace_positions(hidden, donor, ALL_POSITIONS)
    torch.testing.assert_close(replaced, donor)


def test_position_vjp_matches_the_central_difference():
    model = _model()
    bundle = _double_bundle()
    report = positional_and_ablation(
        model,
        bundle,
        bundle.scene_id.unique().numpy(),
        eps=1e-5,
        device=torch.device("cpu"),
        batch_size=4,
        hidden_delta_floor=0.0,
    )
    for name in ("robot", "object_a", "object_b", "instruction"):
        gap = report["positions"][name]["fd_vjp_relative_l2"]
        assert gap is not None and gap < 1e-4, (name, gap)
