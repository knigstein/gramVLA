"""Block 2: layer-2 replay, finite-step slope, and token / calibration indexing."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gram_vla.block2 import (
    assert_block2_dir,
    frobenius_drift,
    mean_token_jacobians,
    probe_checkpoint,
    random_units,
    shift_object_a,
    token_jacobians,
)
from gram_vla.data import Bundle
from gram_vla.decomp import load_frozen
from gram_vla.diagnose import _bundles_from, _pair_indices
from gram_vla.evaluate import select_scene_ids
from gram_vla.model import INSTR, TinyVLA

OBJ = 1


def _bundle(n_scenes: int, seed: int) -> Bundle:
    generator = torch.Generator().manual_seed(seed)
    xy = torch.rand(n_scenes, 4, 2, generator=generator) * 1.6 - 0.8
    xy = xy.repeat_interleave(2, dim=0)
    n = xy.shape[0]
    return Bundle(
        "toy",
        xy,
        torch.tensor([0, 1] * n_scenes, dtype=torch.long),
        torch.zeros(n, 2),
        torch.zeros(n, 2, 33),
        torch.arange(n_scenes).repeat_interleave(2),
    )


def _model() -> TinyVLA:
    model = TinyVLA(width=8, n_layers=2, n_heads=4, head="C", rank=2, n_bins=33, seed=0, intervene_after=1)
    model.eval()
    return model


def test_output_dir_rejects_old_runs(tmp_path: Path):
    blocked = tmp_path / "runs" / "v2" / "matched"
    try:
        assert_block2_dir(blocked)
    except RuntimeError:
        pass
    else:
        raise AssertionError("v2 was accepted")
    decomp = tmp_path / "runs" / "v4" / "decomp"
    try:
        assert_block2_dir(decomp)
    except RuntimeError:
        pass
    else:
        raise AssertionError("decomp was accepted")
    allowed = tmp_path / "runs" / "v4" / "block2" / "runs_s"
    allowed.mkdir(parents=True)
    assert assert_block2_dir(allowed) == allowed.resolve()


def test_object_shift_stays_inside_and_flips_at_the_edge():
    xy = torch.zeros(2, 4, 2)
    xy[0, OBJ, 0] = 0.0
    xy[1, OBJ, 0] = 0.95
    shifted, flipped = shift_object_a(xy, axis=0, amount=0.08, low=-1.0, high=1.0)
    assert abs(float(shifted[0, OBJ, 0]) - 0.08) < 1e-6
    assert abs(float(shifted[1, OBJ, 0]) - 0.87) < 1e-6
    assert bool(flipped[1]) and not bool(flipped[0])
    assert float(shifted[:, OBJ, 0].max()) <= 1.0
    assert float(shifted[0, OBJ, 1]) == 0.0


def test_smooth_codes_start_on_psi():
    model = TinyVLA(width=8, n_layers=2, n_heads=4, head="S", rank=4, n_bins=33, seed=3, intervene_after=1)
    assert frobenius_drift(model) is not None
    assert frobenius_drift(model) < 1e-6


def test_finite_step_converges_to_exact_derivative():
    torch.manual_seed(0)
    model = _model()
    xy = torch.rand(4, 4, 2) * 1.6 - 0.8
    instr = torch.zeros(4, dtype=torch.long)
    hidden = model.forward_to(xy, instr)
    delta = torch.randn(4, model.width)
    delta = delta / delta.norm(dim=-1, keepdim=True)
    jacobian = token_jacobians(model, hidden, (INSTR,))[INSTR].detach().double()
    from gram_vla.decomp import _sensitivity

    _probs, action0, sensitivity, _final = _sensitivity(model, hidden)
    derived = torch.einsum("nij,nai,nj->na", jacobian, sensitivity.double(), delta.double())
    gaps = []
    for alpha in (1e-1, 1e-2, 1e-3):
        shifted = hidden.clone()
        shifted[:, INSTR] = shifted[:, INSTR] + alpha * delta
        _p, action, _y, _u = _sensitivity(model, shifted)
        slope = (action.double() - action0.double()) / alpha
        gaps.append(float((slope - derived).detach().abs().max()))
    assert gaps[2] < gaps[0]
    assert gaps[2] < 1e-3


def test_object_shift_jacobian_is_token_1_to_token_3():
    torch.manual_seed(1)
    model = _model()
    xy = torch.rand(3, 4, 2) * 1.6 - 0.8
    instr = torch.zeros(3, dtype=torch.long)
    hidden = model.forward_to(xy, instr)
    direction = torch.zeros(3, model.width)
    direction[:, 0] = 1.0
    jacobian = token_jacobians(model, hidden, (OBJ,))[OBJ]
    predicted = torch.einsum("nij,nj->ni", jacobian, direction)
    eps = 1e-3

    def slope(token: int) -> torch.Tensor:
        plus = hidden.clone()
        minus = hidden.clone()
        plus[:, token] = plus[:, token] + eps * direction
        minus[:, token] = minus[:, token] - eps * direction
        final_plus = model.forward_tail(plus)[:, INSTR, :]
        final_minus = model.forward_tail(minus)[:, INSTR, :]
        return (final_plus - final_minus) / (2 * eps)

    assert float((slope(OBJ) - predicted).detach().abs().max()) < 1e-4
    assert float((slope(0) - predicted).detach().abs().max()) > 1e-3


def test_gram_direction_uses_only_the_calibration_mean():
    torch.manual_seed(2)
    model = _model()
    calibration = _bundle(2, seed=4)
    test = _bundle(3, seed=9)
    device = torch.device("cpu")
    bar_cal, n_cal = mean_token_jacobians(model, calibration, device, batch_size=2)
    assert n_cal == len(calibration) == 4
    both = Bundle(
        "both",
        torch.cat((calibration.xy, test.xy), dim=0),
        torch.cat((calibration.instr, test.instr), dim=0),
        torch.cat((calibration.action, test.action), dim=0),
        torch.cat((calibration.soft, test.soft), dim=0),
        torch.cat((calibration.scene_id, test.scene_id + 100), dim=0),
    )
    bar_both, n_both = mean_token_jacobians(model, both, device, batch_size=2)
    assert n_both == len(both)
    assert not np.allclose(bar_cal[INSTR], bar_both[INSTR])
    y = np.random.default_rng(0).normal(size=(8,))
    raw_cal = bar_cal[INSTR].T @ y
    raw_both = bar_both[INSTR].T @ y
    delta_cal = raw_cal / np.linalg.norm(raw_cal)
    delta_both = raw_both / np.linalg.norm(raw_both)
    assert float(np.linalg.norm(delta_cal - delta_both)) > 1e-6
    scene_ids = np.array([0, 1])
    probed = probe_checkpoint(
        model,
        test,
        calibration,
        scene_ids,
        layers=(1,),
        batch_size=2,
        include_finite=False,
    )
    assert probed["n_cal"] == len(calibration)
    assert probed["n_cal"] != len(test)


def test_finite_grids_accept_numpy_directions():
    model = _model()
    calibration = _bundle(2, seed=1)
    test = _bundle(2, seed=2)
    probed = probe_checkpoint(
        model,
        test,
        calibration,
        np.array([0, 1]),
        layers=(2,),
        batch_size=4,
        include_finite=True,
        grid1_f=(0.01, 1.0),
        grid2_da=(0.02,),
    )
    assert probed["grid1"]["0.01"]["rel_lens"] is not None
    assert probed["grid2"]["0.02"]["n_probes"] == 4


def test_random_units_are_shared_and_normalized():
    left = random_units(16, 4, 20260302)
    right = random_units(16, 4, 20260302)
    assert torch.allclose(left, right)
    assert torch.allclose(left.norm(dim=-1), torch.ones(4), atol=1e-6)


def test_layer2_instr_swap_matches_block1():
    path = Path("runs/v4/decomp/block1_decomp.json")
    if not path.exists():
        pytest.skip("requires the recorded run and its checkpoints")
    payload = json.loads(path.read_text(encoding="utf-8"))
    block = next(item for item in payload["comparisons"] if item["name"] == "A→C (r=6)")
    pair = next(item for item in block["pairs"] if item.get("in_gain"))
    runs = Path("runs")
    gaps = []
    bundles = None
    scene_ids = None
    for side, step_key in (("candidate", "step_candidate"), ("reference", "step_reference")):
        metrics = pair[f"{side}_metrics"]
        root = runs / ("v2/matched" if metrics["head"] in {"A", "C"} else "v3/matched_rank")
        run = root / metrics["run"]
        weights = run / "checkpoints" / f"step_{int(pair[step_key]):05d}.pt"
        if not weights.exists():
            pytest.skip("requires the recorded run and its checkpoints")
        model, cfg = load_frozen(run, torch.device("cpu"), weights)
        if bundles is None:
            bundles = _bundles_from(cfg)
            scene_ids = select_scene_ids(bundles["test"], 128, 0)
        probed = probe_checkpoint(
            model,
            bundles["test"],
            bundles["calibration"],
            scene_ids,
            layers=(2,),
            batch_size=32,
            include_finite=False,
        )
        assert probed["n_cal"] == len(bundles["calibration"])
        got = probed["layers"]["2"]["instr_swap"]["rel"]
        gaps.append(abs(float(got) - float(metrics["rel_total"])))
    assert max(gaps) < 1e-4
