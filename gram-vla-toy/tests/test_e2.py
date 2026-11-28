"""Bimodal scenes, the shared-mode head, and the locked E2 labels."""

import torch

from gram_vla.bimodal import e2_status
from gram_vla.data import bin_centers, generate_bundles
from gram_vla.model import TinyVLA, fourier_codes


def _row(seed: int, coverage: float, spurious: float = 0.4) -> dict:
    return {
        "seed": seed,
        "coverage": coverage,
        "spurious_mode": spurious,
        "spurious_component": 0.01,
        "collapse_mean": 0.9,
        "nm_mae_component": 0.01,
        "det_mae_mean": 0.01,
    }


def _grid(coverage: float, spurious: float = 0.4) -> list[dict]:
    return [_row(seed, coverage, spurious) for seed in range(1, 11)]


def test_bimodal_scenes_keep_both_modes_and_a_per_axis_gap():
    bundles = generate_bundles(
        n_train=30,
        n_val=10,
        n_cal=8,
        n_test=12,
        data_seed=0,
        task_mode="bimodal",
        p_any=0.5,
        min_mode_sep=0.4,
    )
    any_scenes = 0
    plain_scenes = 0
    for bundle in bundles.values():
        gap = (bundle.mode_a[0::2] - bundle.mode_b[0::2]).abs()
        assert float(gap.min()) >= 0.4 - 1e-5
        for row in range(0, len(bundle), 2):
            assert int(bundle.scene_id[row]) == int(bundle.scene_id[row + 1])
            modes = {tuple(bundle.mode_a[row].tolist()), tuple(bundle.mode_b[row].tolist())}
            actions = {tuple(bundle.action[row].tolist()), tuple(bundle.action[row + 1].tolist())}
            assert actions == modes
            if int(bundle.instr[row]) == 2:
                assert int(bundle.instr[row + 1]) == 2
                any_scenes += 1
            else:
                assert int(bundle.instr[row]) == 0
                assert int(bundle.instr[row + 1]) == 1
                plain_scenes += 1
    assert any_scenes > 0
    assert plain_scenes > 0


def test_even_rank_uses_that_many_fourier_columns():
    centers = bin_centers()
    assert tuple(fourier_codes(centers).shape) == (33, 6)
    low = TinyVLA(width=32, n_layers=2, n_heads=4, head="C", rank=2, n_bins=33, seed=0)
    high = TinyVLA(width=32, n_layers=2, n_heads=4, head="C", rank=8, n_bins=33, seed=0)
    assert tuple(low.psi.shape) == (33, 2)
    assert tuple(high.psi.shape) == (33, 8)
    assert torch.allclose(low.psi, fourier_codes(centers, n_harmonics=1))
    assert torch.allclose(high.psi, fourier_codes(centers, n_harmonics=4))


def test_mixture_head_trains_only_the_component_logits():
    torch.manual_seed(1)
    smooth = TinyVLA(width=32, n_layers=2, n_heads=4, head="C", rank=2, n_bins=33, seed=1, n_instr=3)
    torch.manual_seed(1)
    mixture = TinyVLA(width=32, n_layers=2, n_heads=4, head="M", rank=2, n_bins=33, seed=1, n_instr=3)
    shared = dict(smooth.named_parameters())
    for name, param in shared.items():
        assert torch.equal(param, dict(mixture.named_parameters())[name])
    assert set(dict(mixture.named_parameters())) - set(shared) == {"G"}
    eye = torch.eye(mixture.P_mix.shape[1])
    assert torch.allclose(mixture.P_mix.T @ mixture.P_mix, eye, atol=1e-5)
    soft = torch.zeros(4, 2, 33)
    soft[:, :, 0] = 1
    loss = mixture.mixture_nll(torch.randn(4, 4, 2), torch.randint(0, 3, (4,)), soft)
    loss.backward()
    assert mixture.G.grad is not None
    assert mixture.P_mix.requires_grad is False


def test_e2_labels_follow_the_locked_rule():
    main = {
        "C-r2": _grid(0.05),
        "C-r4": _grid(0.95, 0.45),
        "C-r6": _grid(0.95),
        "C-r8": _grid(0.95),
        "A-r6": _grid(0.95),
        "M-c2": _grid(0.95, 0.01),
    }
    sweep = {
        ("C-r4", 0.2): _grid(0.2)[:3],
        ("C-r4", 0.8): _grid(0.95)[:3],
    }
    verdict = e2_status(main, sweep)
    assert verdict["P1"] == "пройдена"
    assert verdict["P2"] == "не интерпретируема"
    assert verdict["P3"] == "пройдена"
    assert verdict["P4"] == "пройдена"
    assert verdict["M"] == "пройдена"
    main["C-r2"] = _grid(0.5)
    assert e2_status(main, sweep)["P1"] == "не пройдена"
