"""Cross-token Hutchinson estimate, the OOD quadrant split, and the E4 label."""

import torch

from gram_vla.data import drop_ood_scenes, generate_bundles, ood_robot_q1_target_q3, ood_scene_ids
from gram_vla.level2 import cross_token_penalty, e4_status, ratio_from_probes
from gram_vla.model import TinyVLA


def test_hutchinson_ratio_matches_the_exact_cross_gram():
    generator = torch.Generator().manual_seed(0)
    weight_x = torch.randn(6, 5, generator=generator)
    weight_y = torch.randn(6, 5, generator=generator)
    cross = weight_x @ weight_y.T
    exact = float(cross.square().sum() / (weight_x.square().sum() * weight_y.square().sum()))
    estimates = []
    for draw in range(400):
        probes = torch.randint(0, 2, (4, 5), generator=torch.Generator().manual_seed(draw))
        probes = probes.float().mul_(2).sub_(1)
        responses_x = [(probe @ weight_x.T).unsqueeze(0) for probe in probes]
        responses_y = [(probe @ weight_y.T).unsqueeze(0) for probe in probes]
        ratio, _dx, _dy = ratio_from_probes(responses_x, responses_y)
        estimates.append(float(ratio))
    assert abs(sum(estimates) / len(estimates) - exact) < 0.05


def test_ood_scenes_leave_train_and_keep_both_instructions():
    bundles = generate_bundles(40, 16, 8, 16, data_seed=0)
    kept = drop_ood_scenes(bundles["train"])
    assert ood_scene_ids(kept) == set()
    assert len(kept) < len(bundles["train"])
    assert len(kept) % 2 == 0
    blocked = ood_scene_ids(bundles["train"])
    mask = ood_robot_q1_target_q3(bundles["train"])
    assert int(mask.sum()) > 0
    assert blocked


def test_cross_token_penalty_backward_reaches_the_tail():
    model = TinyVLA(width=16, n_layers=4, n_heads=4, head="C", rank=2, n_bins=33, seed=0)
    xy = torch.randn(4, 4, 2)
    instr = torch.zeros(4, dtype=torch.long)
    penalty = cross_token_penalty(model, xy, instr, n_probes=2, step=1)
    penalty.backward()
    tail = model.blocks[-1].mlp[-1].weight.grad
    assert tail is not None
    assert float(tail.abs().sum()) > 0


def test_e4_labels_follow_the_locked_rule():
    good = [
        {
            "test_0": 0.010,
            "test_pen": 0.0102,
            "ood_0": 0.020,
            "ood_pen": 0.016,
            "coupling_0": 0.50,
            "coupling_pen": 0.05,
            "wj_0": 1.0,
            "wj_pen": 1.2,
            "h_0": 4.0,
            "h_pen": 5.0,
            "h2_gain": 0.02,
        }
        for _ in range(10)
    ]
    assert e4_status(good)["status"] == "пройдена"
    weak = [dict(row, coupling_pen=0.40) for row in good]
    assert e4_status(weak)["status"] == "не пройдена"
    collapsed = [dict(row, wj_pen=0.1) for row in good]
    assert e4_status(collapsed)["status"] == "не интерпретируема"
