"""Capacity, Gram and locality of the smooth and permuted heads."""

import json
from pathlib import Path

import torch

from gram_vla.evaluate import load_checkpoint
from gram_vla.expressivity import fit_floor
from gram_vla.model import TinyVLA, build_model, fourier_codes, locality_stats
from gram_vla.data import bin_centers
from gram_vla.train import load_config


def _build(head: str, seed: int = 0, width: int = 32) -> TinyVLA:
    torch.manual_seed(seed)
    return TinyVLA(
        width=width,
        n_layers=4,
        n_heads=4,
        head=head,
        rank=6,
        n_bins=33,
        seed=seed,
    )


def _trainable(model: TinyVLA) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def test_matched_rank_two_preserves_the_historical_fourier_scale(tmp_path):
    config_path = Path(__file__).resolve().parents[1] / "configs" / "v2_matched.toml"
    cfg = {**load_config(config_path), "rank": 2}
    historical = build_model(cfg, seed=cfg["seed"])
    expected = fourier_codes(historical.centers, n_harmonics=3)[:, :2]
    assert torch.equal(historical.factor_codes()[0], expected)

    # Older config.json files did not record the normalization setting.
    cfg.pop("legacy_rank2_code_scale")
    current = build_model(cfg, seed=cfg["seed"])
    assert current.psi.shape == (33, 2)
    assert torch.allclose(current.psi.norm(dim=1), torch.ones(33))
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.save(historical.state_dict(), tmp_path / "checkpoint.pt")
    restored, _ = load_checkpoint(tmp_path, torch.device("cpu"))
    assert torch.equal(restored.factor_codes()[0], expected)


def test_paired_heads_share_trunk_capacity_and_basis():
    smooth = _build("C")
    permuted = _build("B")
    dense = _build("A")
    assert _trainable(smooth) == _trainable(permuted)
    assert _trainable(dense) > _trainable(smooth)
    dense_params = dict(dense.named_parameters())
    for name, param in smooth.named_parameters():
        assert name in dense_params
        assert torch.equal(param, dense_params[name])
        assert torch.equal(param, dict(permuted.named_parameters())[name])
    assert torch.equal(smooth.P_x, permuted.P_x)
    assert torch.equal(smooth.P_y, permuted.P_y)
    assert torch.equal(smooth.perm, permuted.perm)
    eye = torch.eye(smooth.rank)
    assert torch.allclose(smooth.P_x.T @ smooth.P_x, eye, atol=1e-5)
    assert torch.allclose(smooth.P_y.T @ smooth.P_y, eye, atol=1e-5)
    assert torch.allclose(smooth.P_x.T @ smooth.P_y, torch.zeros_like(eye), atol=1e-5)


def test_output_grams_are_a_bin_permutation_and_axes_are_orthogonal():
    smooth = _build("C", seed=1)
    permuted = _build("B", seed=1)
    hidden = torch.randn(4, smooth.width)
    logits_b = permuted.logits_from_hidden(hidden)
    logits_c = smooth.logits_from_hidden(hidden)
    perm = permuted.perm
    assert not torch.equal(perm, torch.arange(perm.numel()))
    assert torch.allclose(logits_b, logits_c[:, :, perm], atol=1e-5)
    grams_b = permuted.output_grams()
    grams_c = smooth.output_grams()
    for key in ("xx", "yy"):
        assert torch.allclose(grams_b[key], grams_c[key][perm][:, perm], atol=1e-5)
    assert torch.allclose(grams_b["xy"], torch.zeros_like(grams_b["xy"]), atol=1e-4)
    assert torch.allclose(grams_c["xy"], torch.zeros_like(grams_c["xy"]), atol=1e-4)


def test_learnable_codes_match_capacity_and_smooth_init():
    frozen = _build("C")
    smooth = _build("S")
    random_head = _build("R")
    assert _trainable(smooth) == _trainable(random_head)
    assert _trainable(smooth) > _trainable(frozen)
    for name, param in frozen.named_parameters():
        assert torch.equal(param, dict(smooth.named_parameters())[name])
        assert torch.equal(param, dict(random_head.named_parameters())[name])
    hidden = torch.randn(3, frozen.width)
    assert torch.allclose(
        smooth.logits_from_hidden(hidden),
        frozen.logits_from_hidden(hidden),
        atol=1e-5,
    )
    assert not torch.allclose(
        random_head.logits_from_hidden(hidden),
        frozen.logits_from_hidden(hidden),
        atol=1e-4,
    )
    assert smooth.code_drift() == 0.0


def test_fixed_floor_recovers_a_realizable_smooth_target():
    centers = bin_centers()
    codes = fourier_codes(centers)[:, :6]
    latent = torch.randn(24, 2, 6)
    logits = torch.einsum("nar,br->nab", latent, codes)
    soft = torch.softmax(logits, dim=-1)
    action = (soft * centers).sum(dim=-1)
    floor = fit_floor(soft, action, centers, rank=6, learnable=False, steps=250, lr=0.08, seed=0)
    assert floor["mae"] < 0.03, floor


def test_smooth_codes_are_local_and_the_permutation_breaks_that():
    for seed in (0, 1, 2):
        model = _build("C", seed=seed)
        smooth = locality_stats(model.psi)
        scrambled = locality_stats(model.psi[model.perm])
        assert smooth["adj_mean"] < smooth["far_mean"], smooth
        assert smooth["corr"] > scrambled["corr"], (seed, smooth, scrambled)
        assert scrambled["adj_far_ratio"] > smooth["adj_far_ratio"], (seed, smooth, scrambled)
