"""Tail Jacobian at zero residual weights, and checkpoint pairing."""

from pathlib import Path

import torch

from gram_vla.matched import choose_partner
from gram_vla.model import TinyVLA
from gram_vla.scale import tail_deviation
from gram_vla.train import main as train_main


def test_zero_residual_tail_is_identity():
    torch.manual_seed(0)
    model = TinyVLA(width=16, n_layers=4, n_heads=4, head="C", rank=2, n_bins=33, seed=0)
    model.double().eval()
    with torch.no_grad():
        for block in model.blocks[model.intervene_after :]:
            block.attn.out_proj.weight.zero_()
            block.attn.out_proj.bias.zero_()
            block.mlp[-1].weight.zero_()
            block.mlp[-1].bias.zero_()
    hidden = torch.randn(3, 4, 16, dtype=torch.float64)
    norm, deviation = tail_deviation(model, hidden)
    assert float(deviation.max()) < 1e-6
    assert float(norm.min()) > 0


def test_partner_uses_validation_gap_and_keeps_the_earlier_tie():
    chosen, gap = choose_partner(
        0.010,
        [{"step": 500, "val": 0.012}, {"step": 250, "val": 0.0104}, {"step": 1000, "val": 0.0104}],
        tolerance=0.05,
    )
    assert chosen["step"] == 250
    assert abs(gap - 0.04) < 1e-8
    missed, missed_gap = choose_partner(0.010, [{"step": 250, "val": 0.012}], tolerance=0.05)
    assert missed is None
    assert abs(missed_gap - 0.2) < 1e-8


def test_periodic_checkpoint_is_written(tmp_path: Path):
    config = tmp_path / "short.toml"
    runs = tmp_path / "runs"
    config.write_text(
        "\n".join(
            [
                'head = "C"',
                "width = 16",
                "seed = 0",
                "steps = 2",
                "val_every = 2",
                "checkpoint_every = 2",
                "batch_size = 8",
                "n_train = 16",
                "n_val = 8",
                "n_cal = 4",
                "n_test = 4",
                "warmup_steps = 0",
                'device = "cpu"',
                f'runs_dir = "{runs}"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    train_main(["--config", str(config), "--device", "cpu"])
    assert (runs / "C-d16-r6-n2-seed0" / "checkpoints" / "step_00002.pt").stat().st_size > 0
