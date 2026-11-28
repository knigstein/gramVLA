"""Heading circle, grip codes, and the locked E3 labels."""

import math

import torch

from gram_vla.axes import (
    AxesVLA,
    angular_error,
    circle_centers,
    circle_codes,
    g1_status,
    g2_status,
)
from gram_vla.data import bin_centers, circular_soft_targets, generate_bundles
from gram_vla.model import fourier_codes


def _cfg(axis: str, geometry: str, rank: int) -> dict:
    cfg = {
        "width": 32,
        "n_layers": 2,
        "n_heads": 4,
        "n_bins": 33,
        "intervene_after": 1,
        "bin_low": -1.0,
        "bin_high": 1.0,
        "axis": axis,
        "n_instr": 2,
    }
    if axis == "heading":
        cfg["heading_geometry"] = geometry
        cfg["heading_rank"] = rank
    else:
        cfg["grip_geometry"] = geometry
        cfg["grip_rank"] = rank
        cfg["grip_bins"] = 2
    return cfg


def test_heading_and_grip_follow_the_instructed_target():
    bundles = generate_bundles(
        n_train=20,
        n_val=8,
        n_cal=4,
        n_test=8,
        data_seed=0,
        task_mode="axes",
        grip_radius=0.3,
    )
    bundle = bundles["train"]
    delta = torch.where(
        (bundle.instr == 0).unsqueeze(-1),
        bundle.xy[:, 1] - bundle.xy[:, 0],
        bundle.xy[:, 2] - bundle.xy[:, 0],
    )
    expected = torch.atan2(delta[:, 1], delta[:, 0]) / math.pi
    assert torch.allclose(bundle.heading, expected, atol=1e-6)
    assert torch.equal(bundle.grip, (delta.norm(dim=-1) < 0.3).to(dtype=torch.float32))


def test_circle_joins_the_endpoints_and_the_semicircle_keeps_them_apart():
    centers = circle_centers(33)
    codes = circle_codes(centers)
    adjacent = (codes[0] - codes[-1]).norm()
    opposite = (codes[0] - codes[16]).norm()
    assert adjacent < opposite
    semi = fourier_codes(bin_centers())[:, :2]
    assert (semi[0] - semi[-1]).norm() > (semi[0] - semi[16]).norm()
    soft = circular_soft_targets(centers[:4], centers)
    assert torch.allclose(soft.sum(-1), torch.ones(4), atol=1e-5)
    gap = angular_error(torch.tensor([0.95]), torch.tensor([-0.95]))
    assert torch.allclose(gap, torch.tensor([0.1]))


def test_planar_trunk_is_shared_and_antipodal_is_one_direction():
    torch.manual_seed(1)
    semi = AxesVLA(_cfg("heading", "semicircle", 2), seed=1)
    torch.manual_seed(1)
    circle = AxesVLA(_cfg("heading", "circle", 2), seed=1)
    for name, param in semi.named_parameters():
        assert torch.equal(param, dict(circle.named_parameters())[name])
    assert torch.equal(semi.extra_P, circle.extra_P)
    grip = AxesVLA(_cfg("grip", "antipodal", 1), seed=1)
    assert tuple(grip.extra_codes.shape) == (2, 1)
    assert torch.equal(grip.extra_codes[:, 0], torch.tensor([1.0, -1.0]))
    eye = torch.eye(grip.extra_P.shape[1])
    assert torch.allclose(grip.extra_P.T @ grip.extra_P, eye, atol=1e-5)


def test_e3_labels_follow_the_locked_rule():
    good = [
        {
            "error_wrap_semicircle": 0.4,
            "error_wrap_circle": 0.2,
            "error_out_semicircle": 0.1,
            "error_out_circle": 0.1,
        }
        for _ in range(10)
    ]
    assert g1_status(good) == "пройдена"
    bad = [dict(row, error_wrap_circle=0.39) for row in good]
    assert g1_status(bad) == "не пройдена"
    equivalent = [
        {
            "accuracy_antipodal": 0.90,
            "accuracy_orthogonal": 0.901,
            "ece_antipodal": 0.02,
            "ece_orthogonal": 0.025,
        }
        for _ in range(10)
    ]
    verdict = g2_status(equivalent)
    assert verdict["status"] == "пройдена"
    assert verdict["chosen"] == "antipodal"
    apart = [dict(row, accuracy_antipodal=0.80) for row in equivalent]
    assert g2_status(apart)["status"] == "не пройдена"
