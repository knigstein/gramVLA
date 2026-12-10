"""Identity of the Jacobian split, one recorded v2 pair, and closed-form trunk scores."""

from pathlib import Path

import numpy as np
import pytest
import torch

from gram_vla.decomp import (
    alignment_ratio,
    assert_output_dir,
    effective_weights,
    evaluate_checkpoint,
    norm_contract,
    split_identity,
    trunk_dir_rel,
    trunk_frob_rel,
    trunk_jacobian,
)
from gram_vla.diagnose import _bundles_from, central_at_position
from gram_vla.evaluate import load_checkpoint, select_scene_ids
from gram_vla.matched import _gain
from gram_vla.model import INSTR, TinyVLA


def test_output_dir_stays_inside_v4(tmp_path: Path):
    with_v2 = tmp_path / "runs" / "v2" / "decomp"
    try:
        assert_output_dir(with_v2)
    except RuntimeError:
        pass
    else:
        raise AssertionError("v2 was accepted as an output directory")
    allowed = tmp_path / "runs" / "v4" / "decomp"
    allowed.mkdir(parents=True)
    assert assert_output_dir(allowed) == allowed.resolve()


def test_readout_is_linear_and_unnormalized():
    model = TinyVLA(width=8, n_layers=2, n_heads=4, head="A", rank=2, n_bins=33, seed=1, intervene_after=1)
    contract = norm_contract(model)
    assert contract["final_norm"] == "identity"
    assert contract["block_eps"] == 1e-5
    assert contract["block_elementwise_affine"] is True
    hidden = torch.randn(3, 4, 8)
    final = model.forward_tail(hidden)[:, INSTR, :]
    weight_x, weight_y = effective_weights(model)
    logits = model.logits_from_hidden(final)
    manual = torch.stack((final @ weight_x.T, final @ weight_y.T), dim=1)
    assert torch.allclose(logits, manual, atol=1e-6)


def test_split_matches_the_derivative_and_the_finite_difference():
    torch.manual_seed(0)
    model = TinyVLA(width=8, n_layers=2, n_heads=4, head="C", rank=2, n_bins=33, seed=0, intervene_after=1)
    model.eval()
    hidden = torch.randn(4, 4, 8)
    direction = torch.randn(4, 8)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    jacobian = trunk_jacobian(model, hidden).detach().double().numpy()
    other = torch.randn(6, 4, 8)
    jacobian_bar = trunk_jacobian(model, other).detach().double().mean(dim=0).numpy()
    _probs, _action, sensitivity, _final = _sensitivity(model, hidden)
    split = split_identity(
        jacobian,
        jacobian_bar,
        sensitivity.detach().double().numpy(),
        direction.detach().double().numpy(),
    )
    residual = split["D"] - (split["D_hat"] + split["E_fluct"] + split["E_rad"])
    assert float(np.max(np.abs(residual))) < 1e-5
    assert float(np.max(np.abs(split["E_rad"]))) == 0.0
    finite = central_at_position(model, hidden, INSTR, direction, 0.03)
    gap = float(np.max(np.abs(finite.detach().numpy() - split["D"])))
    assert gap < 5e-3


def _sensitivity(model, hidden):
    from gram_vla.decomp import _sensitivity as sensitivity

    return sensitivity(model, hidden)


def test_trunk_and_alignment_match_a_linear_map():
    width = 2
    jacobian_bar = np.eye(width)
    amplitude = 0.3
    deviation = np.zeros((width, width))
    deviation[0, 1] = amplitude
    jacobian = np.repeat((jacobian_bar + deviation)[None, :, :], 5, axis=0)
    frobenius = trunk_frob_rel(jacobian, jacobian_bar)
    assert frobenius is not None
    assert abs(frobenius - abs(amplitude) / np.sqrt(2.0)) < 1e-12
    direction = np.tile(np.array([0.0, 1.0]), (5, 1))
    directional = trunk_dir_rel(jacobian, jacobian_bar, direction)
    assert directional is not None
    assert abs(directional - abs(amplitude) / np.sqrt(1.0 + amplitude**2)) < 1e-12
    sensitivity = np.tile(np.array([1.0, 0.0]), (5, 1))
    fluctuation = np.einsum("nij,nj->ni", jacobian - jacobian_bar, direction)
    ratio = alignment_ratio(sensitivity, fluctuation)
    assert ratio is not None
    assert abs(ratio - np.sqrt(2.0)) < 1e-12


def test_rank2_checkpoint_keeps_the_stored_fourier_columns():
    run = Path("runs/v2/matched/C-d64-r2-n5000-seed1")
    weights = run / "checkpoints" / "step_00500.pt"
    if not weights.exists():
        pytest.skip("requires the recorded run and its checkpoints")
    from gram_vla.decomp import load_frozen

    model, _cfg = load_frozen(run, torch.device("cpu"), weights)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    assert tuple(model.psi.shape) == tuple(state["psi"].shape)
    assert torch.allclose(model.psi[:, : model.rank], state["psi"][:, : model.rank])
    hidden = torch.zeros(2, 4, model.width)
    logits = model.logits_from_hidden(model.forward_tail(hidden)[:, INSTR, :])
    assert logits.shape[-1] == 33


def test_recorded_v2_pair_reproduces_relative_l2():
    root = Path("runs/v2/matched")
    path_c = root / "C-d64-r6-n5000-seed1"
    path_a = root / "A-d64-r6-n5000-seed1"
    weights_c = path_c / "checkpoints" / "step_01500.pt"
    weights_a = path_a / "checkpoints" / "step_03750.pt"
    if not weights_c.exists() or not weights_a.exists():
        pytest.skip("requires the recorded run and its checkpoints")
    _model, cfg = load_checkpoint(path_c, torch.device("cpu"))
    bundles = _bundles_from(cfg)
    scenes = select_scene_ids(bundles["test"], 128, 0)
    device = torch.device("cpu")
    arm_c = evaluate_checkpoint(
        path_c, weights_c, bundles["test"], bundles["calibration"], scenes, 0.03, device, 32, 6
    )
    arm_a = evaluate_checkpoint(
        path_a, weights_a, bundles["test"], bundles["calibration"], scenes, 0.03, device, 32, 6
    )
    gain = _gain(arm_a["rel_fd"], arm_c["rel_fd"])
    assert gain is not None
    assert abs(gain - 0.22512957937650366) < 1e-4
    assert arm_c["identity_max"] < 1e-5
    assert arm_a["identity_max"] < 1e-5
    assert arm_c["fd_max"] < 5e-3
    assert arm_a["fd_max"] < 5e-3
