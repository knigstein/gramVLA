"""Cross-token penalty: Hutchinson JVPs in training, exact Jacobian at evaluation."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from .data import drop_ood_scenes, keep_ood_scenes
from .model import INSTR

TOKEN_INDEX = {"robot": 0, "obj_a": 1, "obj_b": 2, "instruction": INSTR}


def axis_maps(model) -> tuple[Tensor, Tensor]:
    """``W_x, W_y`` with shape (bins, width). C is ``Ψ P^T``. A is dense."""
    if model.head_type == "A":
        return model.Wx.weight, model.Wy.weight
    if model.head_type != "C":
        raise RuntimeError("the cross-token penalty is defined for heads A and C")
    codes = model.factor_codes()
    return codes[0] @ model.P_x.T, codes[1] @ model.P_y.T


def ratio_from_probes(responses_x: list[Tensor], responses_y: list[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    """Unbiased Hutchinson estimates of the numerator and the two denominators.

    Independent probes give ``E[(a_i · a_j)(b_i · b_j)] = ||A B^T||_F^2`` and
    ``E[||a||^2] = ||A||_F^2``. The returned ratio is per example.
    """
    count = len(responses_x)
    denom_x = sum(item.square().sum(dim=-1) for item in responses_x) / count
    denom_y = sum(item.square().sum(dim=-1) for item in responses_y) / count
    numerator = responses_x[0].new_zeros(responses_x[0].shape[0])
    pairs = 0
    for left in range(count):
        for right in range(left + 1, count):
            dot_x = (responses_x[left] * responses_x[right]).sum(dim=-1)
            dot_y = (responses_y[left] * responses_y[right]).sum(dim=-1)
            numerator = numerator + dot_x * dot_y
            pairs += 1
    numerator = numerator / pairs
    ratio = numerator / (denom_x * denom_y).clamp_min(1e-12)
    return ratio, denom_x, denom_y


def cross_token_penalty(
    model,
    xy: Tensor,
    instr: Tensor,
    n_probes: int = 4,
    step: int = 0,
    tokens: tuple[str, ...] = ("obj_a", "obj_b"),
) -> Tensor:
    """Sum over object tokens of the normalized cross-axis coupling of ``J_obj``."""
    if n_probes < 2:
        raise ValueError("the cross term needs at least two probes")
    weight_x, weight_y = axis_maps(model)
    hidden = model.forward_to(xy, instr).detach().requires_grad_(True)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(1_000_003 + int(step))
    total = hidden.new_zeros(())
    with sdpa_kernel(SDPBackend.MATH):
        for name in tokens:
            token = TOKEN_INDEX[name]
            draws = torch.randint(0, 2, (n_probes, hidden.shape[0], hidden.shape[-1]), generator=generator)
            draws = draws.to(device=hidden.device, dtype=hidden.dtype).mul_(2).sub_(1)
            responses_x = []
            responses_y = []
            for probe in draws:
                direction = torch.zeros_like(hidden)
                direction[:, token] = probe

                def _tail(point: Tensor, _model=model) -> Tensor:
                    return _model.forward_tail(point)[:, INSTR]

                _value, transported = torch.autograd.functional.jvp(
                    _tail, (hidden,), (direction,), create_graph=True
                )
                responses_x.append(transported @ weight_x.T)
                responses_y.append(transported @ weight_y.T)
            ratio, _dx, _dy = ratio_from_probes(responses_x, responses_y)
            total = total + ratio.mean()
    return total


def _jacobian_wrt(model, hidden: Tensor, token: int) -> Tensor:
    """Exact ``∂ h_final[instr] / ∂ h_2[token]``. Shape (N, width, width)."""
    point = hidden.detach().requires_grad_(True)
    final = model.forward_tail(point)[:, INSTR]
    width = int(final.shape[-1])
    rows = []
    for feature in range(width):
        grad = torch.autograd.grad(
            final[:, feature].sum(),
            point,
            retain_graph=feature + 1 < width,
            create_graph=False,
        )[0][:, token, :]
        rows.append(grad)
    return torch.stack(rows, dim=1)


def exact_coupling(model, xy: Tensor, instr: Tensor, tokens: tuple[str, ...] = ("obj_a", "obj_b")) -> dict[str, Tensor]:
    """Per-example coupling and ``||W J||_F``, summed over the object tokens."""
    weight_x, weight_y = axis_maps(model)
    with torch.no_grad():
        hidden = model.forward_to(xy, instr)
    coupling = None
    norm = None
    with torch.enable_grad():
        for name in tokens:
            jacobian = _jacobian_wrt(model, hidden, TOKEN_INDEX[name])
            mapped_x = torch.einsum("od,ndh->noh", weight_x, jacobian)
            mapped_y = torch.einsum("od,ndh->noh", weight_y, jacobian)
            cross = torch.einsum("noh,nph->nop", mapped_x, mapped_y)
            numerator = cross.square().sum(dim=(1, 2))
            denom_x = mapped_x.square().sum(dim=(1, 2))
            denom_y = mapped_y.square().sum(dim=(1, 2))
            ratio = numerator / (denom_x * denom_y).clamp_min(1e-12)
            token_norm = (denom_x + denom_y).sqrt()
            coupling = ratio if coupling is None else coupling + ratio
            norm = token_norm if norm is None else norm + token_norm
    return {"coupling": coupling.detach(), "wj_norm": norm.detach()}


def apply_ood_filter(bundles: dict) -> dict:
    filtered = dict(bundles)
    for name in ("train", "val"):
        filtered[name] = drop_ood_scenes(bundles[name])
    return filtered


def best_val(metrics_path: Path) -> float | None:
    best = None
    with metrics_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row["val_mae"]:
                continue
            value = float(row["val_mae"])
            if best is None or value < best:
                best = value
    return best


def choose_lambda(cfg: dict) -> dict:
    """Largest calibration lambda whose median validation gap stays within +3%."""
    from .diagnose import run_dir_for

    root = Path(cfg["runs_dir"])
    width = int(cfg["width"])
    rank = int(cfg["rank"])
    steps = int(cfg["steps"])
    seeds = [int(seed) for seed in cfg["calib_seeds"]]
    base = {}
    for seed in seeds:
        path = run_dir_for(root, "C", width, rank, steps, seed, 0.0) / "metrics.csv"
        base[seed] = best_val(path)
    chosen = None
    checked = []
    for penalty in sorted((float(item) for item in cfg["calib_lambdas"]), reverse=True):
        gaps = []
        per_seed = []
        for seed in seeds:
            path = run_dir_for(root, "C", width, rank, steps, seed, penalty) / "metrics.csv"
            value = best_val(path)
            gap = None if base[seed] in (None, 0) or value is None else (value - base[seed]) / base[seed]
            if gap is not None:
                gaps.append(gap)
            per_seed.append({"seed": seed, "val": value, "base": base[seed], "gap": gap})
        median_gap = statistics.median(gaps) if gaps else None
        ok = median_gap is not None and median_gap <= float(cfg["calib_val_tolerance"]) and len(gaps) == len(seeds)
        checked.append({"lambda": penalty, "median_gap": median_gap, "accepted": ok, "seeds": per_seed})
        if ok and chosen is None:
            chosen = penalty
    return {"lambda": chosen, "tolerance": float(cfg["calib_val_tolerance"]), "checked": checked}


def e4_status(rows: list[dict]) -> dict:
    """Locked E4 label. A failed protective clause overrides the other clauses."""
    quality = statistics.median((row["test_pen"] - row["test_0"]) / row["test_0"] for row in rows)
    quality_ok = quality <= 0.03
    coupling_hits = sum(row["coupling_0"] / row["coupling_pen"] >= 5.0 for row in rows)
    coupling_ok = coupling_hits >= 8
    ood_hits = sum((row["ood_0"] - row["ood_pen"]) / row["ood_0"] >= 0.10 for row in rows)
    h2_hits = sum(row["h2_gain"] is not None and row["h2_gain"] >= 0.10 for row in rows)
    benefit_ok = ood_hits >= 8 or h2_hits >= 8
    wj_ratio = statistics.median(row["wj_pen"] / row["wj_0"] for row in rows)
    h_ratio = statistics.median(row["h_pen"] / row["h_0"] for row in rows)
    nontrivial = 0.5 <= wj_ratio <= 2.0 and h_ratio <= 2.0
    if not nontrivial:
        label = "не интерпретируема"
    elif quality_ok and coupling_ok and benefit_ok:
        label = "пройдена"
    else:
        label = "не пройдена"
    return {
        "status": label,
        "quality_gap": quality,
        "quality_ok": quality_ok,
        "coupling_hits": coupling_hits,
        "coupling_ok": coupling_ok,
        "ood_hits": ood_hits,
        "h2_hits": h2_hits,
        "benefit_ok": benefit_ok,
        "wj_ratio": wj_ratio,
        "h_ratio": h_ratio,
        "nontrivial": nontrivial,
    }


def _score_checkpoint(model, bundles, device, batch_size: int, tokens: tuple[str, ...]) -> dict:
    from .evaluate import policy_metrics
    from .scale import tail_deviation

    full = policy_metrics(model, bundles["test"], device, batch_size)
    ood = policy_metrics(model, keep_ood_scenes(bundles["test"]), device, batch_size)
    coupling_parts = []
    norm_parts = []
    h_parts = []
    j_parts = []
    bundle = bundles["test"]
    for start in range(0, len(bundle), batch_size):
        xy = bundle.xy[start : start + batch_size].to(device)
        instr = bundle.instr[start : start + batch_size].to(device)
        stats = exact_coupling(model, xy, instr, tokens)
        coupling_parts.append(stats["coupling"].cpu())
        norm_parts.append(stats["wj_norm"].cpu())
        hidden = model.forward_to(xy, instr)
        norms, deviation = tail_deviation(model, hidden)
        h_parts.append(norms.detach().cpu())
        j_parts.append(deviation.detach().cpu())
    return {
        "test_mae": float(full["mae"]),
        "ood_mae": float(ood["mae"]),
        "n_ood": len(keep_ood_scenes(bundles["test"])),
        "coupling": float(torch.cat(coupling_parts).mean()),
        "wj_norm": float(torch.cat(norm_parts).mean()),
        "h2": float(torch.cat(h_parts).mean()),
        "j_self": float(torch.cat(j_parts).mean()),
    }


def _h2_gain(cfg: dict, seed: int, penalty: float, bundles, device) -> float | None:
    """Median matched-validation transport gain of penalized C against plain C."""
    from .diagnose import matched_transport_one, run_dir_for
    from .evaluate import select_scene_ids
    from .matched import _gain, _val_curve, choose_partner

    root = Path(cfg["runs_dir"])
    width = int(cfg["width"])
    rank = int(cfg["rank"])
    steps = int(cfg["steps"])
    plain = run_dir_for(root, "C", width, rank, steps, seed, 0.0)
    other = run_dir_for(root, "C", width, rank, steps, seed, penalty)
    curve_plain = _val_curve(plain / "metrics.csv")
    curve_other = _val_curve(other / "metrics.csv")
    scenes = select_scene_ids(bundles["test"], 128, 0)
    gains = []
    for point in curve_other:
        weights = other / "checkpoints" / f"step_{point['step']:05d}.pt"
        if not weights.exists():
            continue
        partner, _gap = choose_partner(point["val"], curve_plain, 0.05)
        if partner is None:
            continue
        weights_plain = plain / "checkpoints" / f"step_{partner['step']:05d}.pt"
        if not weights_plain.exists():
            continue
        arm_other = matched_transport_one(
            other, bundles["test"], bundles["calibration"], scenes, 0.03, device, 1e-4, weights
        )
        arm_plain = matched_transport_one(
            plain, bundles["test"], bundles["calibration"], scenes, 0.03, device, 1e-4, weights_plain
        )
        gain = _gain(arm_plain["mean_jacobian"]["relative_l2"], arm_other["mean_jacobian"]["relative_l2"])
        if gain is not None and not arm_other["weak_signal"] and not arm_plain["weak_signal"]:
            gains.append(gain)
    if not gains:
        return None
    return float(statistics.median(gains))


def evaluate_saved(cfg: dict, penalty: float) -> dict:
    from .diagnose import _bundles_from, run_dir_for
    from .evaluate import dump_json, load_checkpoint

    device = torch.device(cfg["device"])
    torch.set_num_threads(int(cfg["torch_num_threads"]))
    tokens = tuple(cfg["penalty_tokens"])
    bundles = None
    rows = []
    for seed in cfg["seeds"]:
        seed = int(seed)
        plain_dir = run_dir_for(Path(cfg["runs_dir"]), "C", int(cfg["width"]), int(cfg["rank"]), int(cfg["steps"]), seed, 0.0)
        pen_dir = run_dir_for(Path(cfg["runs_dir"]), "C", int(cfg["width"]), int(cfg["rank"]), int(cfg["steps"]), seed, penalty)
        if bundles is None:
            _model, saved = load_checkpoint(plain_dir, device)
            bundles = _bundles_from(saved)
        plain, _saved = load_checkpoint(plain_dir, device)
        other, _saved = load_checkpoint(pen_dir, device)
        base = _score_checkpoint(plain, bundles, device, int(cfg["batch_size"]), tokens)
        cand = _score_checkpoint(other, bundles, device, int(cfg["batch_size"]), tokens)
        gain = _h2_gain(cfg, seed, penalty, bundles, device)
        row = {
            "seed": seed,
            "test_0": base["test_mae"],
            "test_pen": cand["test_mae"],
            "ood_0": base["ood_mae"],
            "ood_pen": cand["ood_mae"],
            "coupling_0": base["coupling"],
            "coupling_pen": cand["coupling"],
            "wj_0": base["wj_norm"],
            "wj_pen": cand["wj_norm"],
            "h_0": base["h2"],
            "h_pen": cand["h2"],
            "j_self_0": base["j_self"],
            "j_self_pen": cand["j_self"],
            "h2_gain": gain,
            "n_ood": base["n_ood"],
        }
        rows.append(row)
        print(
            f"seed {seed} test {row['test_0']:.4f}->{row['test_pen']:.4f} "
            f"ood {row['ood_0']:.4f}->{row['ood_pen']:.4f} "
            f"coupling {row['coupling_0']:.4f}->{row['coupling_pen']:.4f} h2 {gain}",
            flush=True,
        )
    verdict = e4_status(rows)
    payload = {"lambda": penalty, "rows": rows, "verdict": verdict}
    out = Path(cfg["runs_dir"]) / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    dump_json(out / "e4.json", payload)
    print(verdict, flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    from .evaluate import dump_json
    from .train import load_config

    parser = argparse.ArgumentParser(description="Calibrate or score the E4 cross-token penalty.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=("calibrate", "evaluate"), required=True)
    parser.add_argument("--lambda", dest="penalty", type=float, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))
    if args.stage == "calibrate":
        payload = choose_lambda(cfg)
        path = Path(cfg["runs_dir"]) / "calibration.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        dump_json(path, payload)
        print(payload, flush=True)
        return
    if args.penalty is None:
        saved = __import__("json").loads((Path(cfg["runs_dir"]) / "calibration.json").read_text(encoding="utf-8"))
        if saved["lambda"] is None:
            raise SystemExit("calibration did not accept a lambda")
        args.penalty = float(saved["lambda"])
    evaluate_saved(cfg, args.penalty)


if __name__ == "__main__":
    main()
