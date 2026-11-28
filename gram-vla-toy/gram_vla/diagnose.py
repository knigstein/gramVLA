"""Stage-1 diagnosis of frozen v1 checkpoints. No training."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .data import generate_bundles
from .evaluate import (
    dump_json,
    estimate_transport,
    load_checkpoint,
    make_directions,
    policy_metrics,
    predict_per_example,
    select_epsilon,
    select_scene_ids,
)
from .model import INSTR, TinyVLA
from .train import environment, load_config

POSITIONS: tuple[tuple[str, int], ...] = (
    ("robot", 0),
    ("object_a", 1),
    ("object_b", 2),
    ("instruction", 3),
)
ALL_POSITIONS = tuple(index for _name, index in POSITIONS)


def global_norm_metrics(measured: np.ndarray, predicted: np.ndarray) -> dict[str, float | int | None]:
    """Ratio of stacked Euclidean norms, plus RMSE and RMS.

    This is not the mean of per-probe ratios.
    """
    measured = np.asarray(measured, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if measured.shape != predicted.shape or measured.ndim != 2 or measured.shape[-1] != 2:
        raise ValueError("expected arrays of shape (N, 2)")
    diff = predicted - measured
    numerator = float(np.linalg.norm(diff))
    denominator = float(np.linalg.norm(measured))
    per = np.sum(diff * diff, axis=-1)
    signal = np.sum(measured * measured, axis=-1)
    return {
        "relative_l2": None if denominator < 1e-12 else numerator / denominator,
        "rmse": float(np.sqrt(np.mean(per))) if measured.shape[0] else None,
        "rms": float(np.sqrt(np.mean(signal))) if measured.shape[0] else None,
        "n": int(measured.shape[0]),
    }


def replace_positions(hidden: Tensor, donor: Tensor, positions: tuple[int, ...]) -> Tensor:
    """Copy donor activations at ``positions``. The other tokens stay."""
    out = hidden.clone()
    for position in positions:
        out[:, position, :] = donor[:, position, :]
    return out


def position_action_jacobian(model: TinyVLA, hidden: Tensor) -> Tensor:
    """``∂ â / ∂ h`` at every token. Shape (N, 2 axes, 4 positions, d)."""
    with torch.enable_grad():
        point = hidden.detach().requires_grad_(True)
        action = model.forward_from(point)["action"]
        grads = []
        for axis in range(2):
            grad = torch.autograd.grad(
                action[:, axis].sum(),
                point,
                retain_graph=axis == 0,
                create_graph=False,
            )[0]
            grads.append(grad)
    return torch.stack(grads, dim=1)


def central_at_position(
    model: TinyVLA, hidden: Tensor, position: int, direction: Tensor, eps: float
) -> Tensor:
    """Central difference along one direction at one token. Shape (N, 2)."""
    plus = hidden.clone()
    minus = hidden.clone()
    plus[:, position, :] = plus[:, position, :] + eps * direction
    minus[:, position, :] = minus[:, position, :] - eps * direction
    with torch.no_grad():
        action_plus = model.forward_from(plus)["action"]
        action_minus = model.forward_from(minus)["action"]
    return (action_plus - action_minus) / (2.0 * eps)


def _pair_indices(bundle, scene_ids: np.ndarray) -> tuple[Tensor, Tensor, list[int]]:
    chosen = {int(scene) for scene in scene_ids}
    buckets: dict[int, dict[int, int]] = {}
    for index in range(len(bundle)):
        scene = int(bundle.scene_id[index])
        if scene in chosen:
            buckets.setdefault(scene, {})[int(bundle.instr[index])] = index
    scenes = [scene for scene, pair in buckets.items() if 0 in pair and 1 in pair]
    index_a = torch.tensor([buckets[scene][0] for scene in scenes], dtype=torch.long)
    index_b = torch.tensor([buckets[scene][1] for scene in scenes], dtype=torch.long)
    return index_a, index_b, scenes


def _blank_position() -> dict:
    return {
        "n_directional": 0,
        "sse_fd_vjp": 0.0,
        "sse_vjp": 0.0,
        "sum_abs_vjp": np.zeros(2, dtype=np.float64),
        "sum_signed_vjp": np.zeros(2, dtype=np.float64),
        "sum_sensitivity": np.zeros(2, dtype=np.float64),
        "sum_swap_abs": np.zeros(2, dtype=np.float64),
        "sum_swap_signed": np.zeros(2, dtype=np.float64),
        "swap_dot": 0.0,
        "swap_gap_sse": 0.0,
        "n_swap": 0,
        "sum_hidden_delta": 0.0,
        "n_hidden": 0,
    }


def _add_swap(stats: dict, step: Tensor, gap: Tensor) -> None:
    step_np = step.detach().cpu().numpy().astype(np.float64)
    gap_np = gap.detach().cpu().numpy().astype(np.float64)
    stats["sum_swap_abs"] += np.abs(step_np).sum(axis=0)
    stats["sum_swap_signed"] += step_np.sum(axis=0)
    stats["swap_dot"] += float((step_np * gap_np).sum())
    stats["swap_gap_sse"] += float((gap_np * gap_np).sum())
    stats["n_swap"] += int(step_np.shape[0])


def _finish_position(stats: dict, n_examples: int) -> dict:
    n_dir = max(stats["n_directional"], 1)
    n_swap = max(stats["n_swap"], 1)
    vjp_norm = float(np.sqrt(stats["sse_vjp"]))
    sensitivity = stats["sum_sensitivity"] / max(n_examples, 1)
    return {
        "sensitivity_l2": sensitivity.tolist(),
        "unit_vjp_signed_mean": (stats["sum_signed_vjp"] / n_dir).tolist(),
        "unit_vjp_abs_mean": (stats["sum_abs_vjp"] / n_dir).tolist(),
        "fd_vjp_relative_l2": None if vjp_norm < 1e-12 else float(np.sqrt(stats["sse_fd_vjp"]) / vjp_norm),
        "n_directional": int(stats["n_directional"]),
        "swap_abs_mean": (stats["sum_swap_abs"] / n_swap).tolist(),
        "swap_signed_mean": (stats["sum_swap_signed"] / n_swap).tolist(),
        "swap_gap_fraction": None
        if stats["swap_gap_sse"] < 1e-18
        else float(stats["swap_dot"] / stats["swap_gap_sse"]),
        "hidden_delta_mean": float(stats["sum_hidden_delta"] / max(stats["n_hidden"], 1)),
    }


def positional_and_ablation(
    model: TinyVLA,
    bundle,
    scene_ids: np.ndarray,
    eps: float,
    device: torch.device,
    batch_size: int,
    hidden_delta_floor: float,
) -> dict:
    """Local responses and counterfactual token swaps on one checkpoint."""
    index_a, index_b, scenes = _pair_indices(bundle, scene_ids)
    stats = {name: _blank_position() for name, _index in POSITIONS}
    joint = {"dot": 0.0, "gap_sse": 0.0, "n": 0, "max_donor_gap": 0.0, "max_same_gap": 0.0}
    n_examples = 0
    for start in range(0, len(scenes), batch_size):
        rows_a = index_a[start : start + batch_size]
        rows_b = index_b[start : start + batch_size]
        xy = bundle.xy[rows_a].to(device)
        instr_a = bundle.instr[rows_a].to(device)
        instr_b = bundle.instr[rows_b].to(device)
        with torch.no_grad():
            hidden_a = model.forward_to(xy, instr_a)
            hidden_b = model.forward_to(xy, instr_b)
            action_a = model.forward_from(hidden_a)["action"]
            action_b = model.forward_from(hidden_b)["action"]
            same = model.forward_from(replace_positions(hidden_a, hidden_a, ALL_POSITIONS))["action"]
            swapped_all = model.forward_from(replace_positions(hidden_a, hidden_b, ALL_POSITIONS))["action"]
        gap = action_b - action_a
        jacobian = position_action_jacobian(model, hidden_a)
        n_examples += int(xy.shape[0])
        joint["max_same_gap"] = max(joint["max_same_gap"], float((same - action_a).abs().max()))
        joint["max_donor_gap"] = max(
            joint["max_donor_gap"], float((swapped_all - action_b).abs().max())
        )
        step_all = swapped_all - action_a
        joint["dot"] += float((step_all * gap).sum())
        joint["gap_sse"] += float((gap * gap).sum())
        joint["n"] += int(xy.shape[0])
        for name, position in POSITIONS:
            delta = hidden_b[:, position, :] - hidden_a[:, position, :]
            norm = delta.norm(dim=-1, keepdim=True)
            stats[name]["sum_hidden_delta"] += float(norm.sum())
            stats[name]["n_hidden"] += int(norm.shape[0])
            direction = delta / norm.clamp_min(1e-8)
            keep = (norm.squeeze(-1) >= hidden_delta_floor).detach()
            jacobian_pos = jacobian[:, :, position, :]
            sensitivity = jacobian_pos.norm(dim=-1)
            stats[name]["sum_sensitivity"] += sensitivity.sum(dim=0).detach().cpu().numpy()
            if bool(keep.any()):
                vjp = (jacobian_pos * direction[:, None, :]).sum(dim=-1)
                finite = central_at_position(model, hidden_a, position, direction, eps)
                diff = (finite - vjp)[keep]
                ref = vjp[keep]
                stats[name]["sse_fd_vjp"] += float((diff * diff).sum())
                stats[name]["sse_vjp"] += float((ref * ref).sum())
                kept = vjp[keep].detach().cpu().numpy().astype(np.float64)
                stats[name]["sum_abs_vjp"] += np.abs(kept).sum(axis=0)
                stats[name]["sum_signed_vjp"] += kept.sum(axis=0)
                stats[name]["n_directional"] += int(kept.shape[0])
            with torch.no_grad():
                swapped = model.forward_from(replace_positions(hidden_a, hidden_b, (position,)))["action"]
            _add_swap(stats[name], swapped - action_a, gap)
    finished = {
        name: _finish_position(stats[name], n_examples) for name, _index in POSITIONS
    }
    total = np.zeros(2, dtype=np.float64)
    for name, _index in POSITIONS:
        total += np.asarray(finished[name]["sensitivity_l2"], dtype=np.float64)
    for name, _index in POSITIONS:
        share = np.asarray(finished[name]["sensitivity_l2"], dtype=np.float64) / np.clip(total, 1e-12, None)
        finished[name]["sensitivity_share"] = share.tolist()
    return {
        "n_scenes": len(scenes),
        "positions": finished,
        "joint_swap_gap_fraction": None if joint["gap_sse"] < 1e-18 else float(joint["dot"] / joint["gap_sse"]),
        "joint_swap_max_abs_vs_donor": joint["max_donor_gap"],
        "same_state_max_abs": joint["max_same_gap"],
    }


def distribution_gap(full: Tensor, other: Tensor) -> dict[str, float]:
    """KL(full || other) and total variation, averaged over examples and axes."""
    left = full.clamp_min(1e-12)
    right = other.clamp_min(1e-12)
    kl = (left * (left.log() - right.log())).sum(dim=-1).mean()
    variation = 0.5 * (left - right).abs().sum(dim=-1).mean()
    return {"kl_full_to_ablated": float(kl), "total_variation": float(variation)}


def tail_ablation(model: TinyVLA, bundle, device: torch.device, batch_size: int) -> dict:
    """Read the trained head from the block-2 instruction token. No new fit."""
    preds, ablated_preds, full_probs, ablated_probs = [], [], [], []
    actions, scenes, instrs = [], [], []
    loader_xy = bundle.xy.split(batch_size)
    loader_instr = bundle.instr.split(batch_size)
    loader_action = bundle.action.split(batch_size)
    loader_scene = bundle.scene_id.split(batch_size)
    was = model.training
    model.eval()
    with torch.no_grad():
        for xy, instr, action, scene in zip(loader_xy, loader_instr, loader_action, loader_scene, strict=True):
            xy = xy.to(device)
            instr = instr.to(device)
            hidden = model.forward_to(xy, instr)
            full = model.forward_from(hidden)
            early = model.readout(hidden[:, INSTR, :])
            preds.append(full["action"].cpu())
            ablated_preds.append(early["action"].cpu())
            full_probs.append(full["probs"].cpu())
            ablated_probs.append(early["probs"].cpu())
            actions.append(action)
            scenes.append(scene)
            instrs.append(instr.cpu())
    if was:
        model.train()
    pred = torch.cat(preds)
    early = torch.cat(ablated_preds)
    action = torch.cat(actions)
    scene = torch.cat(scenes)
    instr = torch.cat(instrs)
    from .evaluate import _per_scene

    _ids, full_switch, _mae = _per_scene(pred, action, scene, instr)
    _ids, early_switch, _mae = _per_scene(early, action, scene, instr)
    full_mae = float((pred - action).abs().mean())
    early_mae = float((early - action).abs().mean())
    gap = None if full_mae == 0 else (early_mae - full_mae) / full_mae
    return {
        "full_mae": full_mae,
        "ablated_mae": early_mae,
        "mae_relative_change": gap,
        "full_e_switch": float(full_switch.mean()),
        "ablated_e_switch": float(early_switch.mean()),
        **distribution_gap(torch.cat(full_probs), torch.cat(ablated_probs)),
    }


def run_dir_for(root: Path, head: str, width: int, rank: int, steps: int, seed: int, penalty: float) -> Path:
    name = f"{head}-d{width}-r{rank}-n{steps}-seed{seed}"
    if penalty > 0:
        name += f"-g{penalty:.3g}"
    return root / name


def _bundles_from(cfg: dict):
    return generate_bundles(
        n_train=int(cfg["n_train"]),
        n_val=int(cfg["n_val"]),
        n_cal=int(cfg["n_cal"]),
        n_test=int(cfg["n_test"]),
        data_seed=int(cfg["data_seed"]),
        kappa=float(cfg["kappa"]),
        min_action_sep=float(cfg["min_action_sep"]),
        coord_low=float(cfg["coord_low"]),
        coord_high=float(cfg["coord_high"]),
        n_bins=int(cfg["n_bins"]),
        bin_low=float(cfg["bin_low"]),
        bin_high=float(cfg["bin_high"]),
    )


def check_saved_mae(run_dir: Path, device: torch.device, atol: float, rtol: float) -> dict:
    saved_path = run_dir / "eval_metrics.json"
    if not saved_path.exists():
        return {"run": str(run_dir), "status": "missing eval_metrics.json"}
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    model, cfg = load_checkpoint(run_dir, device)
    bundles = _bundles_from(cfg)
    fresh = policy_metrics(model, bundles["test"], device, int(cfg["batch_size"]))
    target = float(saved["test"]["mae"])
    got = float(fresh["mae"])
    ok = abs(got - target) <= atol + rtol * abs(target)
    return {
        "run": run_dir.name,
        "saved_test_mae": target,
        "recomputed_test_mae": got,
        "abs_delta": abs(got - target),
        "matches": ok,
    }


def choose_epsilon(run_dir: Path, device: torch.device, epsilons: list[float]) -> dict:
    model, cfg = load_checkpoint(run_dir, device)
    bundles = _bundles_from(cfg)
    directions = make_directions(int(cfg["width"]), 2, seed=1, dtype=torch.float32)
    eps, agree, sweep = select_epsilon(
        model,
        bundles["calibration"],
        directions.to(device),
        device,
        epsilons,
        subset=min(16, len(bundles["calibration"])),
    )
    return {"eps": eps, "agree": bool(agree), "sweep": sweep, "run": run_dir.name}


def matched_transport_one(
    run_dir: Path,
    bundle_test,
    bundle_cal,
    scene_ids: np.ndarray,
    eps: float,
    device: torch.device,
    signal_floor: float,
    weights: Path | None = None,
) -> dict:
    model, cfg = load_checkpoint(run_dir, device, weights)
    val = policy_metrics(model, _bundles_from(cfg)["val"], device, int(cfg["batch_size"]))
    transport = estimate_transport(model, bundle_cal, device, int(cfg["batch_size"]))
    index_a, index_b, scenes = _pair_indices(bundle_test, scene_ids)
    measured, vjp_all, predicted, identity = [], [], [], []
    max_fd = 0.0
    for start in range(0, len(scenes), int(cfg["batch_size"])):
        rows_a = index_a[start : start + int(cfg["batch_size"])]
        rows_b = index_b[start : start + int(cfg["batch_size"])]
        xy = bundle_test.xy[rows_a].to(device)
        instr_a = bundle_test.instr[rows_a].to(device)
        instr_b = bundle_test.instr[rows_b].to(device)
        with torch.no_grad():
            hidden_a = model.forward_to(xy, instr_a)
            hidden_b = model.forward_to(xy, instr_b)
            delta = hidden_b[:, INSTR, :] - hidden_a[:, INSTR, :]
            direction = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out = model.forward_from(hidden_a)
        finite = central_at_position(model, hidden_a, INSTR, direction, eps)
        jacobian = position_action_jacobian(model, hidden_a)[:, :, INSTR, :]
        exact = (jacobian * direction[:, None, :]).sum(dim=-1)
        max_fd = max(max_fd, float((finite - exact).abs().max()))
        forecast = predict_per_example(transport, out["probs"], out["action"], direction, "bar")
        eye = predict_per_example(transport, out["probs"], out["action"], direction, "eye")
        measured.append(finite.detach().cpu().numpy())
        vjp_all.append(exact.detach().cpu().numpy())
        predicted.append(forecast.detach().cpu().numpy())
        identity.append(eye.detach().cpu().numpy())
    measured_np = np.concatenate(measured, axis=0)
    vjp_np = np.concatenate(vjp_all, axis=0)
    predicted_np = np.concatenate(predicted, axis=0)
    identity_np = np.concatenate(identity, axis=0)
    zero = np.zeros_like(measured_np)
    score = global_norm_metrics(measured_np, predicted_np)
    eye_score = global_norm_metrics(measured_np, identity_np)
    zero_score = global_norm_metrics(measured_np, zero)
    fd_score = global_norm_metrics(vjp_np, measured_np)
    rms = score["rms"]
    weak = rms is None or float(rms) < signal_floor
    return {
        "run": run_dir.name,
        "head": cfg["head"],
        "seed": int(cfg["seed"]),
        "steps": int(cfg["steps"]),
        "best_val_mae_stored": cfg.get("best_val_mae"),
        "val_mae": float(val["mae"]),
        "n_scenes": len(scenes),
        "mean_jacobian": score,
        "identity": eye_score,
        "zero": zero_score,
        "fd_versus_vjp": fd_score,
        "fd_vjp_max_abs": max_fd,
        "weak_signal": weak,
        "identity_beats_mean_j": (
            eye_score["rmse"] is not None
            and score["rmse"] is not None
            and float(score["rmse"]) < float(eye_score["rmse"])
        ),
    }


def _median(values: list[float]) -> float | None:
    clean = [float(item) for item in values if item is not None and np.isfinite(item)]
    if not clean:
        return None
    return float(np.median(np.asarray(clean, dtype=np.float64)))


def _summarize_positions(rows: list[dict]) -> dict:
    summary = {}
    for name, _index in POSITIONS:
        shares = [row["positions"][name]["sensitivity_share"] for row in rows]
        fractions = [row["positions"][name]["swap_gap_fraction"] for row in rows]
        array = np.asarray(shares, dtype=np.float64)
        summary[name] = {
            "n": len(rows),
            "sensitivity_share_median": np.median(array, axis=0).tolist() if len(rows) else None,
            "swap_gap_fraction_median": _median(fractions),
            "fd_vjp_relative_l2_median": _median(
                [row["positions"][name]["fd_vjp_relative_l2"] for row in rows]
            ),
            "unit_vjp_abs_mean_median": np.median(
                np.asarray([row["positions"][name]["unit_vjp_abs_mean"] for row in rows], dtype=np.float64),
                axis=0,
            ).tolist()
            if rows
            else None,
        }
    summary["joint_swap_max_abs_vs_donor_max"] = max(row["joint_swap_max_abs_vs_donor"] for row in rows)
    summary["same_state_max_abs_max"] = max(row["same_state_max_abs"] for row in rows)
    summary["joint_swap_gap_fraction_median"] = _median([row["joint_swap_gap_fraction"] for row in rows])
    return summary


def plot_sensitivity(summary: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    names = [name for name, _index in POSITIONS]
    labels = list(summary)
    if not labels:
        return
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for axis, title in ((0, "output x"), (1, "output y")):
        offset = np.arange(len(names), dtype=np.float64)
        width = 0.18
        for index, label in enumerate(labels):
            shares = [
                summary[label][name]["sensitivity_share_median"][axis]
                for name in names
            ]
            axes[axis].bar(offset + (index - 1.5) * width, shares, width=width, label=label)
        axes[axis].set_xticks(offset, names, rotation=15)
        axes[axis].set_title(title)
        axes[axis].set_ylabel("share of ||d a / d h||")
    axes[1].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def run_diagnosis(cfg: dict, config_path: Path) -> dict:
    threads = int(cfg["torch_num_threads"])
    torch.set_num_threads(threads)
    device = torch.device(cfg["device"])
    source = Path(cfg["source_runs"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    reference = run_dir_for(
        source, "C", int(cfg["position_width"]), int(cfg["position_rank"]), int(cfg["position_steps"]), int(cfg["seeds"][0]), 0.0
    )
    mae_check = check_saved_mae(reference, device, float(cfg["mae_atol"]), float(cfg["mae_rtol"]))
    dump_json(out / "mae_check_seed1.json", mae_check)
    print(
        f"MAE check {mae_check['run']} saved {mae_check.get('saved_test_mae')} "
        f"recomputed {mae_check.get('recomputed_test_mae')} match {mae_check.get('matches')}",
        flush=True,
    )
    if not mae_check.get("matches"):
        raise RuntimeError(f"checkpoint MAE did not reproduce: {mae_check}")
    eps_info = choose_epsilon(reference, device, [float(item) for item in cfg["epsilons"]])
    eps = float(eps_info["eps"])
    print(f"frozen epsilon {eps} from {eps_info['run']} sweep {eps_info['sweep']}", flush=True)
    _model, ref_cfg = load_checkpoint(reference, device)
    bundles = _bundles_from(ref_cfg)
    position_ids = select_scene_ids(bundles["test"], int(cfg["n_position_scenes"]), int(cfg["scene_seed"]))
    transport_ids = select_scene_ids(bundles["test"], int(cfg["n_transport_scenes"]), int(cfg["scene_seed"]))
    positional: dict[str, list] = {}
    ablation: dict[str, list] = {}
    for penalty in cfg["penalties"]:
        for head in cfg["position_heads"]:
            label = f"{head}-g{float(penalty):.3g}" if float(penalty) > 0 else head
            positional[label] = []
            ablation[label] = []
            for seed in cfg["seeds"]:
                path = run_dir_for(
                    source,
                    head,
                    int(cfg["position_width"]),
                    int(cfg["position_rank"]),
                    int(cfg["position_steps"]),
                    int(seed),
                    float(penalty),
                )
                if not (path / "checkpoint.pt").exists():
                    positional[label].append({"seed": int(seed), "status": "missing", "run": str(path)})
                    continue
                model, arm_cfg = load_checkpoint(path, device)
                arm_bundles = _bundles_from(arm_cfg)
                print(f"positions {path.name}", flush=True)
                report = positional_and_ablation(
                    model,
                    arm_bundles["test"],
                    position_ids,
                    eps,
                    device,
                    int(arm_cfg["batch_size"]),
                    float(cfg["hidden_delta_floor"]),
                )
                report["seed"] = int(seed)
                report["run"] = path.name
                report["status"] = "ok"
                positional[label].append(report)
                ablated = tail_ablation(model, arm_bundles["test"], device, int(arm_cfg["batch_size"]))
                ablated["seed"] = int(seed)
                ablated["run"] = path.name
                ablated["small_mae_change"] = (
                    ablated["mae_relative_change"] is not None
                    and abs(float(ablated["mae_relative_change"])) <= float(cfg["ablation_small_mae_gap"])
                )
                ablation[label].append(ablated)
                print(
                    f"  joint donor gap {report['joint_swap_max_abs_vs_donor']:.3e}  "
                    f"ablated MAE {ablated['ablated_mae']:.4f} full {ablated['full_mae']:.4f}",
                    flush=True,
                )
    position_summary = {
        label: _summarize_positions([row for row in rows if row.get("status") == "ok"])
        for label, rows in positional.items()
        if any(row.get("status") == "ok" for row in rows)
    }
    plot_sensitivity(position_summary, out / "sensitivity_share.png")
    matched = []
    for seed in cfg["seeds"]:
        path_a = run_dir_for(
            source, "A", int(cfg["position_width"]), int(cfg["position_rank"]), int(cfg["match_steps_a"]), int(seed), 0.0
        )
        path_c = run_dir_for(
            source, "C", int(cfg["position_width"]), int(cfg["position_rank"]), int(cfg["match_steps_c"]), int(seed), 0.0
        )
        if not (path_a / "checkpoint.pt").exists() or not (path_c / "checkpoint.pt").exists():
            matched.append({"seed": int(seed), "status": "missing"})
            continue
        print(f"matched transport seed {seed}", flush=True)
        arm_a = matched_transport_one(
            path_a, bundles["test"], bundles["calibration"], transport_ids, eps, device, float(cfg["signal_rms_floor"])
        )
        arm_c = matched_transport_one(
            path_c, bundles["test"], bundles["calibration"], transport_ids, eps, device, float(cfg["signal_rms_floor"])
        )
        gap = abs(arm_a["val_mae"] - arm_c["val_mae"]) / max(arm_c["val_mae"], 1e-12)
        comparable = gap <= float(cfg["match_val_tolerance"])
        matched.append(
            {
                "seed": int(seed),
                "status": "comparable" if comparable else "not_comparable",
                "val_relative_gap": gap,
                "A": arm_a,
                "C": arm_c,
            }
        )
        print(
            f"  val A {arm_a['val_mae']:.4f} C {arm_c['val_mae']:.4f} gap {gap:.3f} "
            f"rel A {arm_a['mean_jacobian']['relative_l2']} C {arm_c['mean_jacobian']['relative_l2']}",
            flush=True,
        )
    payload = {
        "protocol": str(config_path),
        "environment": environment(str(device)),
        "platform": platform.platform(),
        "command": " ".join(sys.argv),
        "epsilon": eps_info,
        "mae_check": mae_check,
        "positional": positional,
        "positional_summary": position_summary,
        "ablation": ablation,
        "matched_transport": matched,
        "note": (
            "Relative transport error is the ratio of stacked L2 norms. "
            "Single-position swaps are not added. "
            "A small tail ablation is not a two-block model trained from scratch."
        ),
    }
    dump_json(out / "diagnose.json", payload)
    _write_text(out / "diagnose.txt", _render(payload, float(cfg["ablation_small_mae_gap"])))
    print(f"saved {out / 'diagnose.json'}", flush=True)
    return payload


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _render(payload: dict, small_gap: float) -> str:
    lines = ["Gram-VLA v2 stage 1", ""]
    check = payload["mae_check"]
    lines.append(
        f"MAE check {check.get('run')}: saved {_fmt(check.get('saved_test_mae'))}, "
        f"recomputed {_fmt(check.get('recomputed_test_mae'))}, match {check.get('matches')}"
    )
    lines.append(f"Frozen epsilon {payload['epsilon']['eps']}")
    lines.append("")
    lines.append("Sensitivity share, median over seeds, axes (x, y):")
    for label, summary in payload["positional_summary"].items():
        parts = []
        for name, _index in POSITIONS:
            share = summary[name]["sensitivity_share_median"]
            parts.append(f"{name} ({share[0]:.3f}, {share[1]:.3f})")
        lines.append(f"  {label}: " + "; ".join(parts))
        lines.append(
            f"    joint swap vs donor max {summary['joint_swap_max_abs_vs_donor_max']:.3e}, "
            f"same-state max {summary['same_state_max_abs_max']:.3e}, "
            f"joint gap fraction {_fmt(summary['joint_swap_gap_fraction_median'])}"
        )
    lines.append("")
    lines.append("Tail ablation, per seed full MAE -> ablated MAE:")
    for label, rows in payload["ablation"].items():
        changes = [row["mae_relative_change"] for row in rows if "mae_relative_change" in row]
        lines.append(
            f"  {label}: median relative MAE change {_fmt(_median(changes))}; "
            f"threshold for 'almost unchanged' is {small_gap}"
        )
        for row in rows:
            if "full_mae" not in row:
                lines.append(f"    seed {row.get('seed')}: {row.get('status')}")
                continue
            lines.append(
                f"    seed {row['seed']}: MAE {row['full_mae']:.4f} -> {row['ablated_mae']:.4f}, "
                f"E_switch {row['full_e_switch']:.4f} -> {row['ablated_e_switch']:.4f}, "
                f"KL {row['kl_full_to_ablated']:.4f}"
            )
    lines.append("")
    lines.append("Matched transport, validation MAE, then stacked relative L2 of the mean Jacobian:")
    comparable = 0
    for row in payload["matched_transport"]:
        if row.get("status") != "comparable" and "A" not in row:
            lines.append(f"  seed {row.get('seed')}: {row.get('status')}")
            continue
        if row["status"] == "comparable":
            comparable += 1
        arm_a, arm_c = row["A"], row["C"]
        lines.append(
            f"  seed {row['seed']}: {row['status']}, val gap {row['val_relative_gap']:.3f}, "
            f"val A {arm_a['val_mae']:.4f} C {arm_c['val_mae']:.4f}, "
            f"rel A {_fmt(arm_a['mean_jacobian']['relative_l2'])} "
            f"C {_fmt(arm_c['mean_jacobian']['relative_l2'])}, "
            f"RMS A {_fmt(arm_a['mean_jacobian']['rms'])} C {_fmt(arm_c['mean_jacobian']['rms'])}, "
            f"weak A {arm_a['weak_signal']} C {arm_c['weak_signal']}"
        )
    lines.append(f"Strictly comparable pairs: {comparable}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Diagnose frozen Gram-VLA checkpoints.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))
    done = Path(cfg["out_dir"]) / "diagnose.json"
    if done.exists() and not args.force:
        print(f"skip existing {done}", flush=True)
        return
    run_diagnosis(cfg, Path(args.config))


if __name__ == "__main__":
    main()
