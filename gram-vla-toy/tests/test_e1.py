"""Low-rank head L, the E1 decision rule, and one v2 pair replay."""

from pathlib import Path

import pytest
import torch

from gram_vla.diagnose import matched_transport_one
from gram_vla.matched import _gain, e1_status
from gram_vla.model import TinyVLA


def _decision(wins: int, pairs: int, median: float | None, seeds: int = 10) -> dict:
    return {
        "seeds": seeds,
        "seeds_with_a_pair": pairs,
        "seeds_c_better": wins,
        "median_gain": median,
    }


def test_low_rank_head_has_rank_at_most_r():
    model = TinyVLA(width=16, n_layers=2, n_heads=4, head="L", rank=2, n_bins=33, seed=1)
    logits = model.logits_from_hidden(torch.randn(4, 16))
    assert tuple(logits.shape) == (4, 2, 33)
    weight, _other = model.logit_maps()
    kept = int((torch.linalg.svdvals(weight) > 1e-5).sum())
    assert kept <= 2
    assert model.target_output_gram() is None


def test_e1_labels_follow_the_locked_rule():
    assert e1_status(_decision(8, 10, 0.2), _decision(0, 10, -0.2), 8, 0.15, 0.05, 8) == "гладкость важна"
    assert e1_status(_decision(5, 10, 0.02), _decision(8, 10, 0.2), 8, 0.15, 0.05, 8) == "хватает низкого ранга"
    assert e1_status(_decision(6, 10, 0.08), _decision(8, 10, 0.2), 8, 0.15, 0.05, 8) == "промежуточный"
    assert e1_status(_decision(0, 3, None), _decision(0, 0, None), 8, 0.15, 0.05, 8) == "не интерпретируема"


def test_v2_pair_replays_the_recorded_gain():
    root = Path("runs/v2/matched")
    path_c = root / "C-d64-r6-n5000-seed1"
    path_a = root / "A-d64-r6-n5000-seed1"
    weights_c = path_c / "checkpoints" / "step_01500.pt"
    weights_a = path_a / "checkpoints" / "step_03750.pt"
    if not weights_c.exists() or not weights_a.exists():
        pytest.skip("requires the recorded run and its checkpoints")
    from gram_vla.diagnose import _bundles_from
    from gram_vla.evaluate import load_checkpoint, select_scene_ids

    _model, cfg = load_checkpoint(path_c, torch.device("cpu"))
    bundles = _bundles_from(cfg)
    scenes = select_scene_ids(bundles["test"], 128, 0)
    arm_c = matched_transport_one(
        path_c, bundles["test"], bundles["calibration"], scenes, 0.03, torch.device("cpu"), 1e-4, weights_c
    )
    arm_a = matched_transport_one(
        path_a, bundles["test"], bundles["calibration"], scenes, 0.03, torch.device("cpu"), 1e-4, weights_a
    )
    gain = _gain(arm_a["mean_jacobian"]["relative_l2"], arm_c["mean_jacobian"]["relative_l2"])
    assert gain is not None
    assert abs(gain - 0.22512957937650366) < 1e-4
