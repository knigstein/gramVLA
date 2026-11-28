"""Heading and grip geometries. x and y stay the rank-2 semicircle head."""

from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

import torch
from torch import Tensor, nn

from .data import bin_centers, circular_soft_targets, generate_bundles, soft_nll, soft_targets
from .model import TinyVLA, fourier_codes


def circle_centers(n_bins: int = 33) -> Tensor:
    """Uniform bins on a full turn. The first and last bins are neighbors."""
    step = 2.0 / n_bins
    return -1.0 + step * (torch.arange(n_bins, dtype=torch.float32) + 0.5)


def circle_codes(centers: Tensor) -> Tensor:
    """One sine-cosine pair on a full turn. ``theta = pi (c + 1)``."""
    theta = math.pi * (centers + 1.0)
    codes = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    return codes / codes.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def angular_error(pred: Tensor, true: Tensor) -> Tensor:
    """Period-2 error on ``omega = atan2 / pi``."""
    gap = (pred - true).abs()
    return torch.minimum(gap, 2.0 - gap)


class AxesVLA(TinyVLA):
    """Trunk plus the fixed planar head and one varied axis."""

    def __init__(self, cfg: dict, seed: int):
        super().__init__(
            width=int(cfg["width"]),
            n_layers=int(cfg["n_layers"]),
            n_heads=int(cfg["n_heads"]),
            head="C",
            rank=2,
            n_bins=int(cfg["n_bins"]),
            seed=int(seed),
            intervene_after=int(cfg["intervene_after"]),
            bin_low=float(cfg["bin_low"]),
            bin_high=float(cfg["bin_high"]),
            n_instr=int(cfg.get("n_instr", 2)),
        )
        self.axis = str(cfg["axis"])
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) + 40011)
        if self.axis == "heading":
            self.geometry = str(cfg.get("heading_geometry") or "dense")
            rank = int(cfg.get("heading_rank") or 0)
            n_bins = int(cfg["n_bins"])
            if self.geometry == "dense":
                self.extra = nn.Linear(self.width, n_bins, bias=False)
                centers = bin_centers(n_bins, float(cfg["bin_low"]), float(cfg["bin_high"]))
            elif self.geometry == "semicircle":
                centers = bin_centers(n_bins, float(cfg["bin_low"]), float(cfg["bin_high"]))
                codes = fourier_codes(centers)[:, :rank]
                self._factor(rank, codes, generator)
            elif self.geometry == "circle":
                centers = circle_centers(n_bins)
                self._factor(rank, circle_codes(centers), generator)
            else:
                raise ValueError(f"unknown heading geometry {self.geometry!r}")
        elif self.axis == "grip":
            self.geometry = str(cfg.get("grip_geometry") or "dense")
            n_bins = int(cfg.get("grip_bins") or 2)
            centers = torch.tensor([0.0, 1.0])
            if self.geometry == "dense":
                self.extra = nn.Linear(self.width, n_bins, bias=False)
            elif self.geometry == "orthogonal":
                codes = torch.eye(int(cfg["grip_rank"]))
                self._factor(int(cfg["grip_rank"]), codes, generator)
            elif self.geometry == "antipodal":
                codes = torch.tensor([[1.0], [-1.0]])
                self._factor(1, codes, generator)
            else:
                raise ValueError(f"unknown grip geometry {self.geometry!r}")
        else:
            raise ValueError(f"unknown axis {self.axis!r}")
        self.register_buffer("extra_centers", centers)

    def _factor(self, rank: int, codes: Tensor, generator: torch.Generator) -> None:
        raw = torch.randn(self.width, rank, generator=generator)
        orthogonal, triangular = torch.linalg.qr(raw, mode="reduced")
        signs = torch.sign(torch.diagonal(triangular))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        self.register_buffer("extra_P", (orthogonal * signs.unsqueeze(0)).contiguous())
        self.register_buffer("extra_codes", codes.contiguous())

    def extra_logits(self, hidden: Tensor) -> Tensor:
        if self.geometry == "dense":
            return self.extra(hidden)
        return (hidden @ self.extra_P) @ self.extra_codes.T

    def forward(self, xy: Tensor, instr: Tensor) -> dict[str, Tensor]:
        hidden = self.forward_tail(self.forward_to(xy, instr))[:, 3]
        base = self.readout(hidden)
        logits = self.extra_logits(hidden)
        base["extra_logits"] = logits
        base["extra_probs"] = torch.softmax(logits, dim=-1)
        return base

    def decode_extra(self, probs: Tensor) -> Tensor:
        centers = self.extra_centers
        if self.axis == "heading" and self.geometry == "circle":
            theta = math.pi * (centers + 1.0)
            sin_part = (probs * torch.sin(theta)).sum(dim=-1)
            cos_part = (probs * torch.cos(theta)).sum(dim=-1)
            omega = torch.atan2(sin_part, cos_part) / math.pi - 1.0
            return torch.remainder(omega + 1.0, 2.0) - 1.0
        if self.axis == "grip":
            return probs.argmax(dim=-1).to(dtype=probs.dtype)
        return (probs * centers).sum(dim=-1)


def build_axes_model(cfg: dict, seed: int) -> AxesVLA:
    torch.manual_seed(int(seed))
    model = AxesVLA(cfg, seed)
    model.float()
    return model


def extra_soft(model: AxesVLA, heading: Tensor, grip: Tensor) -> Tensor:
    if model.axis == "heading":
        values = heading
        if model.geometry == "circle":
            return circular_soft_targets(values, model.extra_centers)
        return soft_targets(values, model.extra_centers)
    return soft_targets(grip, model.extra_centers)


def axes_loss(model: AxesVLA, xy: Tensor, instr: Tensor, soft: Tensor, heading: Tensor, grip: Tensor) -> Tensor:
    out = model(xy, instr)
    planar = soft_nll(out["logits"], soft)
    extra = soft_nll(out["extra_logits"], extra_soft(model, heading, grip))
    return (2.0 * planar + extra) / 3.0


def _iter_rows(bundle, batch_size: int):
    for start in range(0, len(bundle), batch_size):
        stop = start + batch_size
        yield (
            bundle.xy[start:stop],
            bundle.instr[start:stop],
            bundle.heading[start:stop],
            bundle.grip[start:stop],
        )


def score_bundle(model: AxesVLA, bundle, device: torch.device, batch_size: int, wrap_zone: float) -> dict:
    was_training = model.training
    model.eval()
    decoded = []
    probs = []
    truths = []
    with torch.no_grad():
        for xy, instr, heading, grip in _iter_rows(bundle, batch_size):
            out = model(xy.to(device), instr.to(device))
            decoded.append(model.decode_extra(out["extra_probs"]).cpu())
            probs.append(out["extra_probs"].cpu())
            truths.append(heading if model.axis == "heading" else grip)
    if was_training:
        model.train()
    guess = torch.cat(decoded)
    prob = torch.cat(probs)
    true = torch.cat(truths)
    if model.axis == "heading":
        error = angular_error(guess, true)
        wrap = true.abs() > wrap_zone
        return {
            "error": float(error.mean()),
            "error_wrap": float(error[wrap].mean()) if int(wrap.sum()) else None,
            "error_out": float(error[~wrap].mean()) if int((~wrap).sum()) else None,
            "n_wrap": int(wrap.sum()),
            "n_out": int((~wrap).sum()),
        }
    predicted = prob.argmax(dim=-1)
    correct = predicted == true.to(dtype=torch.long)
    confidence = prob.max(dim=-1).values
    gathered = prob.gather(1, true.to(dtype=torch.long).unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
    return {
        "accuracy": float(correct.float().mean()),
        "ece": _ece(confidence, correct),
        "nll": float((-gathered.log()).mean()),
        "positive_rate": float(true.mean()),
        "error": float(1.0 - correct.float().mean()),
    }


def _ece(confidence: Tensor, correct: Tensor, n_bins: int = 10) -> float:
    edges = torch.linspace(0, 1, n_bins + 1)
    total = confidence.numel()
    score = 0.0
    for index in range(n_bins):
        low, high = edges[index], edges[index + 1]
        if index == 0:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence > low) & (confidence <= high)
        count = int(mask.sum())
        if count == 0:
            continue
        gap = abs(float(correct[mask].float().mean()) - float(confidence[mask].mean()))
        score += (count / total) * gap
    return float(score)


def validation_error(model: AxesVLA, bundle, device: torch.device, batch_size: int, wrap_zone: float) -> float:
    return float(score_bundle(model, bundle, device, batch_size, wrap_zone)["error"])


def g1_status(pairs: list[dict]) -> str:
    """Circle against semicircle. Both clauses are required in at least 8 seeds."""
    if len(pairs) < 8:
        return "не интерпретируема"
    return "пройдена" if _g1_hits(pairs) >= 8 else "не пройдена"


def g2_status(rows: list[dict]) -> dict:
    """Equivalence is the median paired gap, in fraction and in ECE."""
    if not rows:
        return {"status": "не интерпретируема", "chosen": None, "accuracy_gap": None, "ece_gap": None}
    acc = [float(row["accuracy_antipodal"]) - float(row["accuracy_orthogonal"]) for row in rows]
    ece = [float(row["ece_antipodal"]) - float(row["ece_orthogonal"]) for row in rows]
    acc_gap = statistics.median(acc)
    ece_gap = statistics.median(ece)
    equivalent = abs(acc_gap) <= 0.005 and abs(ece_gap) <= 0.01
    return {
        "status": "пройдена" if equivalent else "не пройдена",
        "chosen": "antipodal" if equivalent else None,
        "accuracy_gap": acc_gap,
        "ece_gap": ece_gap,
    }


def axes_run_name(cfg: dict) -> str:
    width = int(cfg["width"])
    steps = int(cfg["steps"])
    seed = int(cfg["seed"])
    if cfg["axis"] == "heading":
        head = cfg["heading_head"]
        geometry = cfg.get("heading_geometry") or "dense"
        rank = int(cfg.get("heading_rank") or 0)
        return f"H-{head}-{geometry}-r{rank}-d{width}-n{steps}-seed{seed}"
    head = cfg["grip_head"]
    geometry = cfg.get("grip_geometry") or "dense"
    rank = int(cfg.get("grip_rank") or 0)
    bins = int(cfg.get("grip_bins") or 2)
    return f"G-{head}-{geometry}-r{rank}-b{bins}-d{width}-n{steps}-seed{seed}"


def _arm_cfg(cfg: dict, kind: str, arm: dict, seed: int) -> dict:
    local = dict(cfg)
    local["axis"] = kind
    local["seed"] = int(seed)
    local["xy_head"] = "C"
    local["xy_rank"] = 2
    local["xy_geometry"] = "semicircle"
    if kind == "heading":
        local["heading_head"] = str(arm["heading_head"])
        local["heading_geometry"] = str(arm.get("geometry") or "dense")
        local["heading_rank"] = int(arm.get("rank") or 0)
        local["head"] = local["heading_head"]
        local["rank"] = local["heading_rank"] or 2
    else:
        local["grip_head"] = str(arm["grip_head"])
        local["grip_geometry"] = str(arm.get("geometry") or "dense")
        local["grip_rank"] = int(arm.get("grip_rank") or 0)
        local["grip_bins"] = int(arm.get("grip_bins") or 2)
        local["head"] = local["grip_head"]
        local["rank"] = local["grip_rank"] or 2
    return local


def evaluate_saved(cfg: dict) -> dict:
    from .evaluate import dump_json, load_checkpoint

    device = torch.device(cfg["device"])
    torch.set_num_threads(int(cfg["torch_num_threads"]))
    wrap = float(cfg["wrap_zone"])
    bundle = None
    heading: dict[str, list] = {}
    grip: dict[str, list] = {}
    missing = []
    jobs = [("heading", arm, int(seed)) for arm in cfg["arms_heading"] for seed in cfg["seeds"]]
    jobs += [("grip", arm, int(seed)) for arm in cfg["arms_grip"] for seed in cfg["seeds"]]
    for kind, arm, seed in jobs:
        local = _arm_cfg(cfg, kind, arm, seed)
        path = Path(cfg["runs_dir"]) / axes_run_name(local)
        if not (path / "checkpoint.pt").exists():
            missing.append(str(path))
            continue
        model, saved = load_checkpoint(path, device)
        if bundle is None:
            bundle = generate_bundles(
                n_train=int(saved["n_train"]),
                n_val=int(saved["n_val"]),
                n_cal=int(saved["n_cal"]),
                n_test=int(saved["n_test"]),
                data_seed=int(saved["data_seed"]),
                kappa=float(saved["kappa"]),
                min_action_sep=float(saved["min_action_sep"]),
                n_bins=int(saved["n_bins"]),
                task_mode="axes",
                grip_radius=float(saved["grip_radius"]),
            )["test"]
        row = score_bundle(model, bundle, device, int(saved["batch_size"]), wrap)
        row["seed"] = seed
        row["run"] = str(path)
        key = axes_run_name(local).rsplit("-d", 1)[0]
        print(f"{key} seed {seed} { {k: row[k] for k in row if k != 'run'} }", flush=True)
        (heading if kind == "heading" else grip).setdefault(key, []).append(row)
    pairs = _g1_pairs(heading)
    verdict = {
        "G1": g1_status(pairs),
        "G1_hits": _g1_hits(pairs),
        "G2": g2_status(_g2_rows(grip)) if grip else {},
    }
    payload = {"heading": heading, "grip": grip, "verdict": verdict, "missing": missing}
    out = Path(cfg["runs_dir"]) / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    dump_json(out / "e3.json", payload)
    print(verdict, flush=True)
    return payload


def _by_seed(rows: list[dict]) -> dict[int, dict]:
    return {int(row["seed"]): row for row in rows}


def _g1_pairs(heading: dict[str, list]) -> list[dict]:
    semi = _by_seed(heading.get("H-C-semicircle-r2", []))
    circle = _by_seed(heading.get("H-C-circle-r2", []))
    pairs = []
    for seed in sorted(set(semi) & set(circle)):
        pairs.append(
            {
                "seed": seed,
                "error_wrap_semicircle": semi[seed]["error_wrap"],
                "error_wrap_circle": circle[seed]["error_wrap"],
                "error_out_semicircle": semi[seed]["error_out"],
                "error_out_circle": circle[seed]["error_out"],
            }
        )
    return pairs


def _g1_hits(pairs: list[dict]) -> int:
    hits = 0
    for row in pairs:
        if None in (
            row["error_wrap_semicircle"],
            row["error_wrap_circle"],
            row["error_out_semicircle"],
            row["error_out_circle"],
        ):
            continue
        base = float(row["error_wrap_semicircle"])
        if base <= 0:
            continue
        wrap_gain = (base - float(row["error_wrap_circle"])) / base
        outside = float(row["error_out_circle"]) <= 1.05 * float(row["error_out_semicircle"])
        hits += int(wrap_gain >= 0.30 and outside)
    return hits


def _g2_rows(grip: dict[str, list]) -> list[dict]:
    anti = _by_seed(grip.get("G-C-antipodal-r1-b2", []))
    orth = _by_seed(grip.get("G-C-orthogonal-r2-b2", []))
    rows = []
    for seed in sorted(set(anti) & set(orth)):
        rows.append(
            {
                "seed": seed,
                "accuracy_antipodal": anti[seed]["accuracy"],
                "accuracy_orthogonal": orth[seed]["accuracy"],
                "ece_antipodal": anti[seed]["ece"],
                "ece_orthogonal": orth[seed]["ece"],
            }
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    from .train import load_config

    parser = argparse.ArgumentParser(description="Score saved E3 checkpoints on the test split.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    evaluate_saved(load_config(Path(args.config)))


if __name__ == "__main__":
    main()
