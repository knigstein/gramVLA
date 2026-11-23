"""Split forward, VJP against finite differences, and a short training run."""

import json
from pathlib import Path

import torch

from gram_vla.data import Bundle
from gram_vla.evaluate import (
    action_input_grad,
    estimate_transport,
    evaluate_run,
    measured_response,
    transported_cross_penalty,
)
from gram_vla.model import TinyVLA
from gram_vla.train import main as train_main


def _model(head: str, dtype: torch.dtype = torch.float64) -> TinyVLA:
    torch.manual_seed(1)
    model = TinyVLA(
        width=16,
        n_layers=4,
        n_heads=4,
        head=head,
        rank=6,
        n_bins=33,
        seed=1,
    )
    model.to(dtype=dtype)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def test_split_forward_matches_the_full_forward():
    torch.manual_seed(0)
    model = TinyVLA(width=32, n_layers=4, n_heads=4, head="B", rank=6, n_bins=33, seed=0)
    model.eval()
    xy = torch.randn(6, 4, 2)
    instr = torch.randint(0, 2, (6,))
    full = model(xy, instr)
    split = model.forward_from(model.forward_to(xy, instr))
    torch.testing.assert_close(full["logits"], split["logits"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(full["action"], split["action"], atol=1e-6, rtol=1e-6)


def test_vjp_matches_central_difference_on_a_linear_map():
    hidden = torch.randn(5, 8, dtype=torch.float64)
    weight = torch.randn(8, dtype=torch.float64)
    direction = torch.randn(8, dtype=torch.float64)
    direction = direction / direction.norm()
    eps = 1e-6

    def score(point: torch.Tensor) -> torch.Tensor:
        return point @ weight

    finite = (score(hidden + eps * direction) - score(hidden - eps * direction)) / (2 * eps)
    point = hidden.detach().requires_grad_(True)
    grad = torch.autograd.grad(score(point).sum(), point, create_graph=False)[0]
    vjp = grad @ direction
    torch.testing.assert_close(finite, vjp, atol=1e-8, rtol=1e-8)


def test_vjp_matches_central_difference_on_a_small_fp64_model():
    model = _model("C")
    xy = torch.randn(4, 4, 2, dtype=torch.float64)
    instr = torch.tensor([0, 1, 0, 1])
    generator = torch.Generator().manual_seed(2)
    directions = torch.randn(3, model.width, generator=generator, dtype=torch.float64)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    finite = measured_response(model, xy, instr, directions, eps=1e-5)
    grads = action_input_grad(model, xy, instr)
    vjp = torch.einsum("nad,kd->nka", grads, directions)
    gap = (finite - vjp).norm(dim=-1)
    scale = vjp.norm(dim=-1).clamp_min(1e-12)
    median = float((gap / scale).median())
    assert median < 1e-4, median


def test_mean_transport_matches_vjp_on_one_example():
    generator = torch.Generator().manual_seed(3)
    directions = torch.randn(4, 16, generator=generator, dtype=torch.float64)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    for head in ("A", "B", "C", "S"):
        model = _model(head)
        xy = torch.randn(1, 4, 2, dtype=torch.float64)
        instr = torch.tensor([1])
        bundle = Bundle(
            name="calibration",
            xy=xy,
            instr=instr,
            action=torch.zeros(1, 2, dtype=torch.float64),
            soft=torch.zeros(1, 2, 33, dtype=torch.float64),
            scene_id=torch.zeros(1, dtype=torch.long),
        )
        transport = estimate_transport(model, bundle, torch.device("cpu"), batch_size=1)
        with torch.no_grad():
            out = model(xy, instr)
            predicted = transport.predict(out["probs"], out["action"], directions, "bar")
        grads = action_input_grad(model, xy, instr)
        vjp = torch.einsum("nad,kd->nka", grads, directions)
        gap = (predicted - vjp).norm()
        scale = vjp.norm().clamp_min(1e-12)
        assert float(gap / scale) < 1e-5, (head, float(gap / scale))


def test_cross_penalty_trains_the_tail_and_the_codes():
    torch.manual_seed(0)
    model = TinyVLA(width=16, n_layers=4, n_heads=4, head="S", rank=6, n_bins=33, seed=0)
    model.train()
    xy = torch.randn(4, 4, 2)
    instr = torch.tensor([0, 1, 0, 1])
    penalty = transported_cross_penalty(model, xy, instr)
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        penalty.backward()
    assert torch.isfinite(penalty)
    assert model.codes.grad is not None
    tail = model.blocks[model.intervene_after].mlp[0].weight.grad
    assert tail is not None and torch.isfinite(tail).all()


def test_short_run_writes_the_required_artifacts(tmp_path: Path):
    runs = tmp_path / "runs"
    config = tmp_path / "tiny.toml"
    config.write_text(
        "\n".join(
            [
                'head = "C"',
                "width = 16",
                "seed = 0",
                "data_seed = 0",
                "steps = 2",
                "val_every = 1",
                "batch_size = 8",
                "n_train = 16",
                "n_val = 8",
                "n_cal = 4",
                "n_test = 4",
                "warmup_steps = 0",
                'device = "cpu"',
                "n_directions = 2",
                "n_test_scenes_eval = 4",
                "epsilons = [0.01]",
                f'runs_dir = "{runs}"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    train_main(["--config", str(config), "--device", "cpu"])
    run_dir = runs / "C-d16-r6-n2-seed0"
    for name in ("checkpoint.pt", "config.json", "metrics.csv", "profile.json", "learning_curve.png"):
        assert (run_dir / name).stat().st_size > 0, name
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert saved["environment"]["dtype"] == "float32"
    assert saved["environment"]["device"] == "cpu"
    assert "torch" in saved["environment"]
    header = (run_dir / "metrics.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "train_loss" in header and "val_mae" in header
    profile = json.loads((run_dir / "profile.json").read_text(encoding="utf-8"))
    assert profile["median_step_sec"] > 0
    assert profile["ru_maxrss_bytes"] > 0
    evaluate_run(run_dir, "cpu")
    for name in ("eval_metrics.json", "gram_output.png", "gram_transported.png", "response_scatter.png"):
        assert (run_dir / name).stat().st_size > 0, name
    metrics = json.loads((run_dir / "eval_metrics.json").read_text(encoding="utf-8"))
    assert metrics["test"]["mae"] == metrics["test"]["mae"]
    assert metrics["test"]["n_scenes"] == 4
    assert metrics["response"]["paired"]["n_scenes"] == 4
    assert metrics["context_grams"]["n_contexts"] > 0
