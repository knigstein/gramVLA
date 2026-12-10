"""Post-hoc split of the mean-Jacobian forecast on frozen checkpoints.

The head reads the residual stream directly. There is no RMSNorm or LayerNorm
between the trunk and the logits, so the final map N is the identity, the
radial term is identically zero, and the pre-norm and post-norm trunk
Jacobians are the same matrix. Block LayerNorms sit inside the trunk and are
already part of J.

New files are written only under ``runs/v4/decomp``. Checkpoints in v0–v3 are
opened for reading.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .diagnose import (
    _bundles_from,
    _pair_indices,
    central_at_position,
    global_norm_metrics,
    run_dir_for,
)
from .evaluate import (
    dump_json,
    estimate_transport,
    load_checkpoint,
    predict_per_example,
    select_scene_ids,
)
from .matched import _decide, _gain, _median, _val_curve, choose_partner
from .model import INSTR, TinyVLA
from .train import environment, load_config

_DATA_KEYS = (
    "data_seed",
    "n_train",
    "n_val",
    "n_cal",
    "n_test",
    "kappa",
    "min_action_sep",
    "coord_low",
    "coord_high",
    "n_bins",
    "bin_low",
    "bin_high",
    "width",
    "n_layers",
    "n_heads",
    "intervene_after",
)


def assert_output_dir(path: Path) -> Path:
    """Refuse any destination that is not ``runs/v4/decomp``."""
    resolved = path.resolve()
    banned = {"v0", "v1", "v2", "v3"}
    if banned.intersection(resolved.parts) or resolved.name != "decomp" or "v4" not in resolved.parts:
        raise RuntimeError(f"refusing to write outside runs/v4/decomp: {resolved}")
    return resolved


def norm_contract(model: TinyVLA) -> dict:
    """Record the norm that actually sits in front of the head."""
    block = model.blocks[0]
    return {
        "final_norm": "identity",
        "final_eps": None,
        "final_gain": "none",
        "formula": "N(u) = u, DN(u) = I, c_rad = 0, E_rad = 0, D_hat = <J_bar^T y, delta>",
        "block_norm": type(block.norm1).__name__,
        "block_eps": float(block.norm1.eps),
        "block_elementwise_affine": bool(block.norm1.elementwise_affine),
        "block_gamma_shape": list(block.norm1.weight.shape),
        "note": (
            "LayerNorm is pre-norm inside each block. It is part of the trunk map "
            "h_2 -> u and therefore part of J, not a final N(u)."
        ),
    }


def effective_weights(model: TinyVLA) -> tuple[Tensor, Tensor]:
    """``W_x, W_y`` with logits ``W u``. Shape ``(n_bins, d)`` each."""
    return model.logit_maps()


def trunk_jacobian(model: TinyVLA, hidden: Tensor) -> Tensor:
    """``∂ u / ∂ h_2`` at the instruction token. Shape ``(N, d, d)``.

    ``J[n, i, j] = ∂ u_i / ∂ h_j``. ``u`` is the final residual, equal to
    ``N(u)`` because ``N`` is the identity.
    """
    point = hidden.detach().requires_grad_(True)
    final = model.forward_tail(point)[:, INSTR, :]
    width = int(final.shape[-1])
    rows = []
    for feature in range(width):
        grad = torch.autograd.grad(
            final[:, feature].sum(),
            point,
            retain_graph=feature + 1 < width,
            create_graph=False,
        )[0][:, INSTR, :]
        rows.append(grad)
    return torch.stack(rows, dim=1)


def mean_trunk_jacobian(
    model: TinyVLA, bundle, device: torch.device, batch_size: int
) -> tuple[np.ndarray, int]:
    """Float64 mean of ``J`` over every example in ``bundle``."""
    total = None
    count = 0
    xy_all = bundle.xy
    instr_all = bundle.instr
    for start in range(0, len(bundle), batch_size):
        xy = xy_all[start : start + batch_size].to(device)
        instr = instr_all[start : start + batch_size].to(device)
        with torch.no_grad():
            hidden = model.forward_to(xy, instr)
        jacobian = trunk_jacobian(model, hidden).to(dtype=torch.float64)
        batch = jacobian.sum(dim=0)
        total = batch if total is None else total + batch
        count += int(jacobian.shape[0])
    if total is None or count == 0:
        raise RuntimeError("empty bundle for J_bar")
    return (total / count).cpu().numpy(), count


def split_identity(
    jacobian: np.ndarray, jacobian_bar: np.ndarray, sensitivity: np.ndarray, direction: np.ndarray
) -> dict[str, np.ndarray]:
    """Exact split for ``N = Id``.

    ``jacobian`` is ``(N, d, d)``, ``sensitivity`` is ``y`` of shape ``(N, 2, d)``,
    ``direction`` is ``(N, d)``. ``E_rad`` is a zero array of shape ``(N, 2)``.
    """
    derived = np.einsum("nij,nai,nj->na", jacobian, sensitivity, direction)
    forecast = np.einsum("ij,nai,nj->na", jacobian_bar, sensitivity, direction)
    fluctuation = np.einsum("nij,nai,nj->na", jacobian - jacobian_bar, sensitivity, direction)
    radial = np.zeros_like(derived)
    return {
        "D": derived,
        "D_hat": forecast,
        "E_fluct": fluctuation,
        "E_rad": radial,
    }


def trunk_frob_rel(jacobian: np.ndarray, jacobian_bar: np.ndarray) -> float | None:
    deviation = jacobian - jacobian_bar
    numerator = np.sqrt(np.mean(np.sum(deviation * deviation, axis=(1, 2))))
    denominator = np.linalg.norm(jacobian_bar)
    if denominator < 1e-12:
        return None
    return float(numerator / denominator)


def trunk_dir_rel(jacobian: np.ndarray, jacobian_bar: np.ndarray, direction: np.ndarray) -> float | None:
    transported = np.einsum("nij,nj->ni", jacobian, direction)
    fluctuation = np.einsum("nij,nj->ni", jacobian - jacobian_bar, direction)
    numerator = np.sqrt(np.mean(np.sum(fluctuation * fluctuation, axis=1)))
    denominator = np.sqrt(np.mean(np.sum(transported * transported, axis=1)))
    if denominator < 1e-12:
        return None
    return float(numerator / denominator)


def alignment_ratio(sensitivity: np.ndarray, vector: np.ndarray) -> float | None:
    """``sqrt(E[<y_hat, v>^2]) / sqrt(E[||v||^2] / d)``. ``> 1`` beats a random unit vector."""
    norms = np.linalg.norm(sensitivity, axis=1)
    keep = norms > 1e-8
    if not np.any(keep):
        return None
    unit = sensitivity[keep] / norms[keep, None]
    probed = vector[keep]
    numerator = np.sqrt(np.mean(np.sum(unit * probed, axis=1) ** 2))
    denominator = np.sqrt(np.mean(np.sum(probed * probed, axis=1)) / sensitivity.shape[1])
    if denominator < 1e-12:
        return None
    return float(numerator / denominator)


def spectrum_ranks(vectors: np.ndarray) -> dict[str, float]:
    """Participation ratio and exp(entropy) of the covariance of row vectors."""
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    count = max(int(vectors.shape[0]), 1)
    covariance = (centered.T @ centered) / count
    eigenvalues = np.clip(np.linalg.eigvalsh(covariance), 0.0, None)
    total = float(eigenvalues.sum())
    if total < 1e-18:
        return {"participation": 0.0, "entropy": 0.0}
    participation = float(total**2 / np.sum(eigenvalues**2))
    share = eigenvalues / total
    share = share[share > 0]
    entropy = float(-np.sum(share * np.log(share)))
    return {"participation": participation, "entropy": float(np.exp(entropy))}


def row_basis(weight: np.ndarray, rank: int | None) -> np.ndarray:
    """Orthonormal basis of the row space of ``W``, or its top-``rank`` right vectors.

    ``weight`` has shape ``(n_bins, d)``. Columns of the result live in ``R^d``.
    """
    _left, singular, right = np.linalg.svd(weight, full_matrices=False)
    if singular.size == 0 or singular[0] <= 0:
        return np.zeros((weight.shape[1], 0), dtype=np.float64)
    if rank is None:
        keep = int(np.sum(singular > 1e-5 * singular[0]))
    else:
        keep = int(rank)
    keep = max(0, min(keep, int(right.shape[0])))
    return right[:keep].T


def energy_fraction(vector: np.ndarray, basis: np.ndarray) -> float | None:
    denominator = float(np.sum(vector * vector))
    if denominator < 1e-18 or basis.shape[1] == 0:
        return None
    coefficient = vector @ basis
    return float(np.sum(coefficient * coefficient) / denominator)


def bias_terms(jacobian: np.ndarray, jacobian_bar: np.ndarray, sensitivity: np.ndarray) -> tuple[float, float]:
    """``||E[Δ]^T E[y]||`` and ``||E[(Δ-EΔ)^T (y-Ey)]||`` for one axis."""
    delta = jacobian - jacobian_bar
    mean_delta = delta.mean(axis=0)
    mean_y = sensitivity.mean(axis=0)
    shift = mean_delta.T @ mean_y
    centered_j = delta - mean_delta
    centered_y = sensitivity - mean_y
    covariance = np.einsum("nij,ni->nj", centered_j, centered_y).mean(axis=0)
    return float(np.linalg.norm(shift)), float(np.linalg.norm(covariance))


def _median_cv(values: np.ndarray) -> tuple[float | None, float | None]:
    if values.size == 0:
        return None, None
    median = float(np.median(values))
    mean = float(np.mean(values))
    if abs(mean) < 1e-12:
        return median, None
    return median, float(np.std(values) / mean)


def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    left_n = float(np.linalg.norm(left))
    right_n = float(np.linalg.norm(right))
    if left_n < 1e-12 or right_n < 1e-12:
        return None
    return float(np.dot(left.reshape(-1), right.reshape(-1)) / (left_n * right_n))


def _axis_mean(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(0.5 * (left + right))


def summarize_probe(
    split: dict[str, np.ndarray],
    finite: np.ndarray,
    stock_pred: np.ndarray,
    jacobian: np.ndarray,
    jacobian_bar: np.ndarray,
    sensitivity: np.ndarray,
    direction: np.ndarray,
    final_state: np.ndarray,
    probs: np.ndarray,
    action: np.ndarray,
    centers: np.ndarray,
    weight_x: np.ndarray,
    weight_y: np.ndarray,
    rank: int,
) -> dict:
    """Reduce one checkpoint's test probes to scalars. Axes are stored separately."""
    derived = split["D"]
    forecast = split["D_hat"]
    fluctuation = split["E_fluct"]
    radial = split["E_rad"]
    identity_max = float(np.max(np.abs(derived - (forecast + fluctuation + radial))))
    fd_max = float(np.max(np.abs(finite - derived)))
    pred_gap = float(np.max(np.abs(stock_pred - forecast)))
    rel_total = global_norm_metrics(derived, forecast)["relative_l2"]
    rel_eval = global_norm_metrics(derived, stock_pred)["relative_l2"]
    rel_fd = global_norm_metrics(finite, stock_pred)["relative_l2"]
    signal = float(np.linalg.norm(derived))
    rel_fluct = None if signal < 1e-12 else float(np.linalg.norm(fluctuation) / signal)
    rel_rad = None if signal < 1e-12 else float(np.linalg.norm(radial) / signal)
    rms = global_norm_metrics(finite, stock_pred)["rms"]

    transported_fluct = np.einsum("nij,nj->ni", jacobian - jacobian_bar, direction)
    transported_mean = np.einsum("ij,nj->ni", jacobian_bar, direction)
    metrics: dict = {
        "rel_total": rel_total,
        "rel_eval": rel_eval,
        "rel_fd": rel_fd,
        "rel_fluct": rel_fluct,
        "rel_rad": rel_rad,
        "cos_fluct_rad": _cosine(fluctuation, radial),
        "trunk_frob_rel": trunk_frob_rel(jacobian, jacobian_bar),
        "trunk_dir_rel": trunk_dir_rel(jacobian, jacobian_bar, direction),
        "identity_max": identity_max,
        "fd_max": fd_max,
        "s_pred_gap_max": pred_gap,
        "rms_fd": rms,
        "n_scenes": int(derived.shape[0]),
        "rad_mean": 0.0,
    }
    deviation = centers.reshape(1, 1, -1) - action[:, :, None]
    predictive_sd = np.sqrt(np.maximum(np.sum(probs * deviation**2, axis=-1), 0.0))
    state_rms = np.linalg.norm(final_state, axis=1) / np.sqrt(final_state.shape[1])
    rms_med, rms_cv = _median_cv(state_rms)
    sd_scene = predictive_sd.mean(axis=1)
    sd_med, sd_cv = _median_cv(sd_scene)
    metrics["rms_u_median"] = rms_med
    metrics["rms_u_cv"] = rms_cv
    metrics["sd_p_median"] = sd_med
    metrics["sd_p_cv"] = sd_cv

    widths = (weight_x, weight_y)
    y_norms = []
    radial_shares = []
    for axis, weight in enumerate(widths):
        y_axis = sensitivity[:, axis, :]
        suffix = "x" if axis == 0 else "y"
        shift, covariance = bias_terms(jacobian, jacobian_bar, y_axis)
        metrics[f"shift_{suffix}"] = shift
        metrics[f"cov_{suffix}"] = covariance
        metrics[f"align_fluct_{suffix}"] = alignment_ratio(y_axis, transported_fluct)
        metrics[f"align_mean_{suffix}"] = alignment_ratio(y_axis, transported_mean)
        fluct = metrics[f"align_fluct_{suffix}"]
        mean = metrics[f"align_mean_{suffix}"]
        metrics[f"align_ratio_{suffix}"] = None if mean in (None, 0) else float(fluct / mean)
        ranks = spectrum_ranks(y_axis)
        metrics[f"rank_participation_{suffix}"] = ranks["participation"]
        metrics[f"rank_entropy_{suffix}"] = ranks["entropy"]
        full = row_basis(weight, None)
        top = row_basis(weight, rank)
        metrics[f"row_rank_{suffix}"] = int(full.shape[1])
        metrics[f"energy_fluct_full_{suffix}"] = energy_fraction(transported_fluct, full)
        metrics[f"energy_mean_full_{suffix}"] = energy_fraction(transported_mean, full)
        metrics[f"energy_fluct_top_{suffix}"] = energy_fraction(transported_fluct, top)
        metrics[f"energy_mean_top_{suffix}"] = energy_fraction(transported_mean, top)
        y_norm = np.linalg.norm(y_axis, axis=1)
        y_norms.append(y_norm)
        unit = final_state / np.linalg.norm(final_state, axis=1, keepdims=True).clip(min=1e-12)
        radial_shares.append(np.abs(np.sum(unit * y_axis, axis=1)) / np.maximum(y_norm, 1e-12))
    y_med, y_cv = _median_cv(np.mean(np.stack(y_norms, axis=0), axis=0))
    rad_med, rad_cv = _median_cv(np.mean(np.stack(radial_shares, axis=0), axis=0))
    metrics["ynorm_median"] = y_med
    metrics["ynorm_cv"] = y_cv
    metrics["radial_share_median"] = rad_med
    metrics["radial_share_cv"] = rad_cv
    metrics["shift_mean"] = _axis_mean(metrics["shift_x"], metrics["shift_y"])
    metrics["cov_mean"] = _axis_mean(metrics["cov_x"], metrics["cov_y"])
    metrics["align_fluct"] = _axis_mean(metrics["align_fluct_x"], metrics["align_fluct_y"])
    metrics["align_mean"] = _axis_mean(metrics["align_mean_x"], metrics["align_mean_y"])
    metrics["align_ratio"] = _axis_mean(metrics["align_ratio_x"], metrics["align_ratio_y"])
    metrics["rank_participation"] = _axis_mean(
        metrics["rank_participation_x"], metrics["rank_participation_y"]
    )
    metrics["rank_entropy"] = _axis_mean(metrics["rank_entropy_x"], metrics["rank_entropy_y"])
    metrics["energy_fluct"] = _axis_mean(metrics["energy_fluct_top_x"], metrics["energy_fluct_top_y"])
    metrics["energy_mean"] = _axis_mean(metrics["energy_mean_top_x"], metrics["energy_mean_top_y"])
    metrics["energy_fluct_full"] = _axis_mean(
        metrics["energy_fluct_full_x"], metrics["energy_fluct_full_y"]
    )
    metrics["energy_mean_full"] = _axis_mean(metrics["energy_mean_full_x"], metrics["energy_mean_full_y"])
    return metrics


def _sensitivity(model: TinyVLA, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Probs, action, ``y = W^T (p ⊙ (c-a))``, and the final state ``u``."""
    final = model.forward_tail(hidden)[:, INSTR, :]
    readout = model.readout(final)
    weight_x, weight_y = effective_weights(model)
    weights = torch.stack((weight_x, weight_y), dim=0)
    centers = model.centers.to(dtype=readout["probs"].dtype)
    score = readout["probs"] * (centers.view(1, 1, -1) - readout["action"][:, :, None])
    sensitivity = torch.einsum("obd,nob->nod", weights, score)
    return readout["probs"], readout["action"], sensitivity, final


def load_frozen(run_dir: Path, device: torch.device, weights: Path | None = None) -> tuple[TinyVLA, dict]:
    """Load a checkpoint, keeping the Fourier table that was actually saved.

    Rank 2 runs were written when ``psi`` was still the full three-harmonic
    table of shape ``(33, 6)``. The head used ``psi[:, :rank]``. A model built
    today allocates ``(33, 2)`` for rank 2, so the buffer is resized to the
    stored table before ``load_state_dict``. Rank 6 is unchanged.
    """
    import json

    from .model import build_model

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("task_mode") == "axes":
        raise RuntimeError("axis-task checkpoints are outside this block")
    model = build_model(cfg, seed=int(cfg["seed"]))
    model.float()
    path = weights if weights is not None else run_dir / "checkpoint.pt"
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if "psi" in state and tuple(state["psi"].shape) != tuple(model.psi.shape):
        if int(state["psi"].shape[0]) != int(model.psi.shape[0]) or int(state["psi"].shape[1]) < int(model.rank):
            raise RuntimeError(f"checkpoint psi {tuple(state['psi'].shape)} cannot serve rank {model.rank}")
        model.register_buffer("psi", state["psi"].detach().to(dtype=model.psi.dtype).contiguous())
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, cfg


def evaluate_checkpoint(
    run_dir: Path,
    weights: Path,
    bundle_test,
    bundle_cal,
    scene_ids: np.ndarray,
    eps: float,
    device: torch.device,
    batch_size: int,
    rank: int,
) -> dict:
    """Stock ``s_pred`` plus the identity split on one frozen checkpoint."""
    model, cfg = load_frozen(run_dir, device, weights)
    if int(cfg["intervene_after"]) != 2:
        raise RuntimeError(f"{run_dir.name} intervenes after block {cfg['intervene_after']}, expected 2")
    transport = estimate_transport(model, bundle_cal, device, batch_size)
    jacobian_bar, n_cal = mean_trunk_jacobian(model, bundle_cal, device, batch_size)
    weight_x, weight_y = effective_weights(model)
    bar = torch.from_numpy(jacobian_bar).to(device=weight_x.device, dtype=torch.float64)
    predicted_rows = torch.stack((weight_x.double() @ bar, weight_y.double() @ bar), dim=0)
    contract_gap = float((predicted_rows - transport.rows_bar.to(dtype=torch.float64)).abs().max())

    index_a, index_b, scenes = _pair_indices(bundle_test, scene_ids)
    finite_parts = []
    stock_parts = []
    jacobians = []
    sensitivities = []
    directions = []
    finals = []
    probs_parts = []
    action_parts = []
    for start in range(0, len(scenes), batch_size):
        rows_a = index_a[start : start + batch_size]
        rows_b = index_b[start : start + batch_size]
        xy = bundle_test.xy[rows_a].to(device)
        instr_a = bundle_test.instr[rows_a].to(device)
        instr_b = bundle_test.instr[rows_b].to(device)
        with torch.no_grad():
            hidden_a = model.forward_to(xy, instr_a)
            hidden_b = model.forward_to(xy, instr_b)
            delta = hidden_b[:, INSTR, :] - hidden_a[:, INSTR, :]
            direction = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        finite = central_at_position(model, hidden_a, INSTR, direction, eps)
        probs, action, sensitivity, final = _sensitivity(model, hidden_a)
        forecast = predict_per_example(transport, probs, action, direction, "bar")
        finite_parts.append(finite.detach().cpu().numpy())
        stock_parts.append(forecast.detach().cpu().numpy())
        jacobians.append(trunk_jacobian(model, hidden_a).detach().cpu().numpy())
        sensitivities.append(sensitivity.detach().cpu().numpy())
        directions.append(direction.detach().cpu().numpy())
        finals.append(final.detach().cpu().numpy())
        probs_parts.append(probs.detach().cpu().numpy())
        action_parts.append(action.detach().cpu().numpy())

    finite_np = np.concatenate(finite_parts).astype(np.float64)
    stock_np = np.concatenate(stock_parts).astype(np.float64)
    jacobian = np.concatenate(jacobians).astype(np.float64)
    sensitivity = np.concatenate(sensitivities).astype(np.float64)
    direction_np = np.concatenate(directions).astype(np.float64)
    final_np = np.concatenate(finals).astype(np.float64)
    probs_np = np.concatenate(probs_parts).astype(np.float64)
    action_np = np.concatenate(action_parts).astype(np.float64)
    split = split_identity(jacobian, jacobian_bar, sensitivity, direction_np)
    metrics = summarize_probe(
        split,
        finite_np,
        stock_np,
        jacobian,
        jacobian_bar,
        sensitivity,
        direction_np,
        final_np,
        probs_np,
        action_np,
        model.centers.detach().cpu().numpy().astype(np.float64),
        weight_x.detach().cpu().numpy().astype(np.float64),
        weight_y.detach().cpu().numpy().astype(np.float64),
        rank,
    )
    metrics["contract_gap"] = contract_gap
    metrics["n_cal"] = int(n_cal)
    metrics["head"] = str(cfg["head"])
    metrics["run"] = run_dir.name
    if metrics["identity_max"] > 1e-5:
        raise AssertionError(f"identity residual {metrics['identity_max']} on {weights}")
    if metrics["fd_max"] > 5e-3:
        raise AssertionError(f"finite-difference gap {metrics['fd_max']} on {weights}")
    return metrics


def _root_for(runs_root: Path, head: str) -> Path:
    if head in {"A", "C"}:
        return runs_root / "v2" / "matched"
    if head in {"R", "L"}:
        return runs_root / "v3" / "matched_rank"
    raise RuntimeError(f"no frozen matched runs for head {head}")


def _same_data(left: dict, right: dict) -> bool:
    return all(left.get(key) == right.get(key) for key in _DATA_KEYS)


def inventory_s(runs_root: Path) -> dict:
    """Count head-S checkpoints. Does not train."""
    groups = []
    for series in ("v1", "v2", "v3"):
        base = runs_root / series
        if not base.exists():
            groups.append({"series": series, "n_runs": 0, "n_step_grid": 0, "n_best_only": 0})
            continue
        runs = [path for pattern in (base.glob("S-*"), base.glob("*/S-*")) for path in pattern]
        unique = []
        seen = set()
        for path in runs:
            if path.name.startswith("S-") and path not in seen and (path / "config.json").exists():
                seen.add(path)
                unique.append(path)
        n_grid = 0
        n_best = 0
        spacings = set()
        for path in unique:
            steps = sorted(int(item.stem.split("_")[1]) for item in path.glob("checkpoints/step_*.pt"))
            if steps:
                n_grid += 1
                if len(steps) >= 2:
                    spacings.add(steps[1] - steps[0])
            elif (path / "checkpoint.pt").exists():
                n_best += 1
        groups.append(
            {
                "series": series,
                "n_runs": len(unique),
                "n_step_grid": n_grid,
                "n_best_only": n_best,
                "grid_spacings": sorted(spacings),
            }
        )
    return {
        "groups": groups,
        "step_250_available": False,
        "conclusion": (
            "Сетки шага 250 для головы S нет. runs/v1 хранит только лучший checkpoint.pt "
            "(40 каталогов S, 1000 шагов, val_every 100, checkpoint_every не задан). "
            "В runs/v2 и runs/v3 каталогов S нет. Сопоставимое сравнение S нужно дообучать; "
            "это обучение не запускалось."
        ),
    }


def _recorded_block(v2_payload: dict, e1_payload: dict, reference: str, candidate: str, rank: int) -> dict:
    if reference == "A" and candidate == "C":
        return v2_payload["by_rank"][str(rank)]
    return e1_payload["comparisons"][f"{reference}_to_{candidate}"][str(rank)]


def _recorded_pairs(block: dict, kind: str) -> dict[tuple[int, int, int], dict]:
    found = {}
    for item in block["details"]:
        if item.get("status") != "comparable":
            continue
        if kind == "v2":
            key = (int(item["seed"]), int(item["step_c"]), int(item["step_a"]))
            found[key] = {
                "rel_candidate": float(item["rel_c"]),
                "rel_reference": float(item["rel_a"]),
                "gain": None if item.get("gain") is None else float(item["gain"]),
                "weak_candidate": bool(item["weak_c"]),
                "weak_reference": bool(item["weak_a"]),
            }
        else:
            key = (int(item["seed"]), int(item["step_candidate"]), int(item["step_reference"]))
            found[key] = {
                "rel_candidate": float(item["rel_candidate"]),
                "rel_reference": float(item["rel_reference"]),
                "gain": None if item.get("gain") is None else float(item["gain"]),
                "weak_candidate": bool(item["weak_candidate"]),
                "weak_reference": bool(item["weak_reference"]),
            }
    return found


def _check_reproduction(name: str, seed_rows: list[dict], recorded: dict, atol: float) -> dict:
    kind = "v2" if name.startswith("A_to_C") else "e1"
    expected = _recorded_pairs(recorded, kind)
    got = {}
    max_rel = 0.0
    max_gain = 0.0
    for row in seed_rows:
        for pair in row["pairs"]:
            key = (int(pair["seed"]), int(pair["step_candidate"]), int(pair["step_reference"]))
            got[key] = pair
            if key not in expected:
                raise RuntimeError(f"{name} produced an unrecorded pair {key}")
            ref = expected[key]
            for label, mine, theirs in (
                ("rel_candidate", pair["rel_candidate"], ref["rel_candidate"]),
                ("rel_reference", pair["rel_reference"], ref["rel_reference"]),
            ):
                gap = abs(float(mine) - float(theirs))
                max_rel = max(max_rel, gap)
                if gap > atol:
                    raise RuntimeError(f"{name} {key} {label} differs by {gap} (limit {atol})")
            if pair["gain"] is not None and ref["gain"] is not None:
                gap = abs(float(pair["gain"]) - float(ref["gain"]))
                max_gain = max(max_gain, gap)
                if gap > atol:
                    raise RuntimeError(f"{name} {key} gain differs by {gap}")
    missing = sorted(set(expected) - set(got))
    if missing:
        raise RuntimeError(f"{name} missed recorded pairs, first {missing[:3]}")
    decision = _decide(seed_rows, 0.15, 8)
    rms_rows = [{"median_gain": row.get("median_gain_matched_rms")} for row in seed_rows]
    rms = _decide(rms_rows, 0.15, 8)
    recorded_decision = recorded["decision"]
    recorded_rms = recorded["matched_rms"]
    gain_gap = abs(float(decision["median_gain"]) - float(recorded_decision["median_gain"]))
    if gain_gap > atol:
        raise RuntimeError(f"{name} median gain {decision['median_gain']} vs {recorded_decision['median_gain']}")
    if int(decision["seeds_c_better"]) != int(recorded_decision["seeds_c_better"]):
        raise RuntimeError(f"{name} win count {decision['seeds_c_better']} vs {recorded_decision['seeds_c_better']}")
    if int(decision["seeds_with_a_pair"]) != int(recorded_decision["seeds_with_a_pair"]):
        raise RuntimeError(f"{name} pairable seeds differ")
    rms_gap = None
    if recorded_rms.get("median_gain") is not None and rms.get("median_gain") is not None:
        rms_gap = abs(float(rms["median_gain"]) - float(recorded_rms["median_gain"]))
        if rms_gap > atol:
            raise RuntimeError(f"{name} RMS-slice median differs by {rms_gap}")
    if int(rms["seeds_c_better"]) != int(recorded_rms["seeds_c_better"]):
        raise RuntimeError(f"{name} RMS-slice wins differ")
    seed_gap = 0.0
    for row, stored in zip(seed_rows, recorded["seeds"], strict=True):
        if row["median_gain"] is None or stored.get("median_gain") is None:
            if row["median_gain"] != stored.get("median_gain"):
                raise RuntimeError(f"{name} seed {row['seed']} pair presence differs")
            continue
        seed_gap = max(seed_gap, abs(float(row["median_gain"]) - float(stored["median_gain"])))
        if seed_gap > atol:
            raise RuntimeError(
                f"{name} seed {row['seed']} median {row['median_gain']} vs {stored['median_gain']}"
            )
    return {
        "ok": True,
        "max_abs_rel": max_rel,
        "max_abs_pair_gain": max_gain,
        "max_abs_seed_median": seed_gap,
        "median_gain_gap": gain_gap,
        "rms_median_gap": rms_gap,
        "decision": decision,
        "matched_rms": rms,
    }


def _spread(values: list[float | None]) -> dict | None:
    clean = [float(item) for item in values if item is not None and np.isfinite(item)]
    if not clean:
        return None
    array = np.asarray(clean, dtype=np.float64)
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "q25": float(np.percentile(array, 25)),
        "q75": float(np.percentile(array, 75)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def _aggregate_metric(seed_rows: list[dict], key: str) -> dict:
    ref_seeds = []
    cand_seeds = []
    wins = 0
    used = 0
    for row in seed_rows:
        chosen = [pair for pair in row["pairs"] if pair["in_gain"]]
        if not chosen:
            ref_seeds.append(None)
            cand_seeds.append(None)
            continue
        ref_m = _median([pair["reference_metrics"][key] for pair in chosen])
        cand_m = _median([pair["candidate_metrics"][key] for pair in chosen])
        ref_seeds.append(ref_m)
        cand_seeds.append(cand_m)
        used += 1
        if ref_m is not None and cand_m is not None and cand_m < ref_m:
            wins += 1
    return {
        "reference": _spread(ref_seeds),
        "candidate": _spread(cand_seeds),
        "wins_candidate_lower": wins,
        "seeds_with_value": used,
    }


def _val_spread(seed_rows: list[dict], side: str) -> dict | None:
    per_seed = []
    for row in seed_rows:
        chosen = [pair for pair in row["pairs"] if pair["in_gain"]]
        per_seed.append(_median([pair[side] for pair in chosen]) if chosen else None)
    return _spread(per_seed)


def _anomalies(seed_rows: list[dict]) -> list[str]:
    gains = [(row["seed"], row["median_gain"]) for row in seed_rows if row["median_gain"] is not None]
    if not gains:
        return []
    sign = np.sign(np.median([gain for _seed, gain in gains]))
    notes = []
    for seed, gain in gains:
        if sign != 0 and np.sign(gain) != sign and abs(gain) > 0.05:
            notes.append(f"сид {seed}: медианный выигрыш {gain:.4f} против знака группы")
    for row in seed_rows:
        for pair in row["pairs"]:
            if pair["in_gain"] and (
                pair["candidate_metrics"]["identity_max"] > 1e-5
                or pair["reference_metrics"]["identity_max"] > 1e-5
                or pair["candidate_metrics"]["fd_max"] > 5e-3
                or pair["reference_metrics"]["fd_max"] > 5e-3
            ):
                notes.append(
                    f"сид {row['seed']} шаги {pair['step_reference']}->{pair['step_candidate']}: "
                    "проверка тождества или конечной разности не прошла"
                )
    return notes


def run_comparison(
    cfg: dict,
    runs_root: Path,
    reference: str,
    candidate: str,
    rank: int,
    bundles,
    scene_ids: np.ndarray,
    cache: dict,
    device: torch.device,
) -> dict:
    root_ref = _root_for(runs_root, reference)
    root_cand = _root_for(runs_root, candidate)
    width = int(cfg["width"])
    steps = int(cfg["steps"])
    tolerance = float(cfg["match_val_tolerance"])
    eps = float(cfg["transport_eps"])
    batch_size = int(cfg["batch_size"])
    floor = float(cfg["signal_rms_floor"])
    seed_rows = []
    for seed in cfg["seeds"]:
        path_c = run_dir_for(root_cand, candidate, width, rank, steps, int(seed), 0.0)
        path_r = run_dir_for(root_ref, reference, width, rank, steps, int(seed), 0.0)
        curve_c = _val_curve(path_c / "metrics.csv")
        curve_r = _val_curve(path_r / "metrics.csv")
        if not curve_c or not curve_r:
            seed_rows.append(
                {
                    "seed": int(seed),
                    "status": "missing",
                    "n_pairs": 0,
                    "median_gain": None,
                    "median_gain_matched_rms": None,
                    "pairs": [],
                }
            )
            continue
        gains = []
        rms_gains = []
        pairs = []
        for point in curve_c:
            weights_c = path_c / "checkpoints" / f"step_{point['step']:05d}.pt"
            if not weights_c.exists():
                continue
            partner, gap = choose_partner(point["val"], curve_r, tolerance)
            if partner is None:
                continue
            weights_r = path_r / "checkpoints" / f"step_{partner['step']:05d}.pt"
            if not weights_r.exists():
                continue
            arm_c = _cached(
                cache, weights_c, path_c, bundles, scene_ids, eps, device, batch_size, rank
            )
            arm_r = _cached(
                cache, weights_r, path_r, bundles, scene_ids, eps, device, batch_size, rank
            )
            rel_c = arm_c["rel_fd"]
            rel_r = arm_r["rel_fd"]
            gain = _gain(rel_r, rel_c)
            rms_c = arm_c["rms_fd"]
            rms_r = arm_r["rms_fd"]
            ratio = None if not rms_r else float(rms_c) / float(rms_r)
            weak_c = rms_c is None or float(rms_c) < floor
            weak_r = rms_r is None or float(rms_r) < floor
            in_gain = gain is not None and not weak_c and not weak_r
            rms_ok = ratio is not None and float(cfg["rms_ratio_low"]) <= ratio <= float(cfg["rms_ratio_high"])
            if in_gain:
                gains.append(gain)
                if rms_ok:
                    rms_gains.append(gain)
            pairs.append(
                {
                    "seed": int(seed),
                    "rank": rank,
                    "step_candidate": int(point["step"]),
                    "step_reference": int(partner["step"]),
                    "val_candidate": float(point["val"]),
                    "val_reference": float(partner["val"]),
                    "val_gap": gap,
                    "rel_candidate": rel_c,
                    "rel_reference": rel_r,
                    "gain": gain,
                    "rms_candidate": rms_c,
                    "rms_reference": rms_r,
                    "rms_ratio": ratio,
                    "rms_comparable": bool(rms_ok and in_gain),
                    "weak_candidate": weak_c,
                    "weak_reference": weak_r,
                    "in_gain": in_gain,
                    "candidate_metrics": arm_c,
                    "reference_metrics": arm_r,
                }
            )
        seed_rows.append(
            {
                "seed": int(seed),
                "status": "ok",
                "n_pairs": len(gains),
                "median_gain": _median(gains),
                "median_gain_matched_rms": _median(rms_gains),
                "n_matched_rms": len(rms_gains),
                "pairs": pairs,
            }
        )
        print(
            f"{reference}->{candidate} r={rank} seed {seed} pairs {len(gains)} "
            f"median {_median(gains)}",
            flush=True,
        )
    return {"seeds": seed_rows}


def _cached(cache, weights, run_dir, bundles, scene_ids, eps, device, batch_size, rank) -> dict:
    key = str(weights.resolve())
    if key not in cache:
        print(f"  checkpoint {weights.parent.parent.name} {weights.name}", flush=True)
        cache[key] = evaluate_checkpoint(
            run_dir,
            weights,
            bundles["test"],
            bundles["calibration"],
            scene_ids,
            eps,
            device,
            batch_size,
            rank,
        )
    return cache[key]


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    number = float(value)
    if not np.isfinite(number):
        return "—"
    if number != 0 and abs(number) < 10 ** (-digits):
        return f"{number:.2e}"
    return f"{number:.{digits}f}"


def _fmt_spread(spread: dict | None) -> str:
    if not spread:
        return "—"
    return (
        f"{_fmt(spread['median'])} "
        f"(IQR {_fmt(spread['q25'])}–{_fmt(spread['q75'])}, "
        f"{_fmt(spread['min'])}–{_fmt(spread['max'])})"
    )


def _metric_cell(block: dict, key: str, side: str) -> str:
    return _fmt_spread(block["metrics"][key][side])


def render_report(payload: dict) -> str:
    contract = payload["contract"]
    lines = [
        "# Блок 1. Разложение ошибки прогноза среднего якобиана",
        "",
        "Пост-хок расчёт на замороженных чекпойнтах. Обучение не запускалось. "
        "`runs/v0`, `runs/v1`, `runs/v2` и `runs/v3` не перезаписывались. "
        "Новые файлы лежат в `runs/v4/decomp/`.",
        "",
        "## 1. Контракт N(u), W_eff и s_pred",
        "",
        "Финальная нормировка перед головой — тождественная: `N(u) = u`. "
        f"У неё нет `eps` и нет обучаемого усиления Γ. "
        f"Внутри каждого блока стоит `{contract['block_norm']}` с `eps = {contract['block_eps']}` "
        f"и `elementwise_affine = {contract['block_elementwise_affine']}` "
        f"(обучаемые γ и β, размер {contract['block_gamma_shape'][0]}). "
        "Это pre-norm остаточного блока: LayerNorm входит в отображение `h_2 → u` и поэтому в `J`, "
        "а не в отдельный множитель `DN(u)` перед головой.",
        "",
        "Следствие цепного правила при `DN = I`:",
        "",
        "- `D(δ) = ⟨Jᵀ y, δ⟩`",
        "- `D_hat(δ) = ⟨J_barᵀ y, δ⟩`",
        "- `E_fluct(δ) = ⟨(J − J_bar)ᵀ y, δ⟩`",
        "- `E_rad(δ) = 0`",
        "- тождество `D = D_hat + E_fluct + E_rad` выполняется алгебраически",
        "",
        "`J = ∂u / ∂h_2` в позиции токена инструкции, `u` — финальное состояние ствола. "
        "`J_bar` — среднее `J` по всей калибровочной выборке (оба инструкционных токена, float64). "
        "`δ = unit(h_2(B) − h_2(A))` на тех же 128 тестовых сценах, что в `matched.py`. "
        "`y = W_effᵀ (p ⊙ (c − â))`, отдельно по осям x и y.",
        "",
        "Эффективные матрицы логитов `z = W u`:",
        "",
        "| Голова | `W_eff` | Что обучается |",
        "| :-- | :-- | :-- |",
        "| A | `W_x`, `W_y` размера 33×64, без bias | все строки независимо |",
        "| C | `Ψ_{:,:r} Pᵀ`, одна и та же на обеих осях | ничего в голове; `P` фиксирован и ортонормирован |",
        "| R | `C_a P_aᵀ`, `C` размера 2×33×r | коды бинов; `P` фиксирован |",
        "| L | `U_x V_xᵀ`, `U_y V_yᵀ` | оба фактора, ранг не выше r |",
        "",
        "Чекпойнты C при r=2 хранят буфер `psi` размера 33×6: это три гармоники, нормированные по бину вместе. "
        "В логиты входят первые r столбцов этой таблицы. Отдельно построенный одногармонический код другой.",
        "",
        "Штатный `s_pred` в `evaluate.py` — это не отдельная пост-норм линза. "
        "`estimate_transport` усредняет по калибровке строки `W J` (float32), "
        "а `predict_per_example` сворачивает их с тем же весом `p ⊙ (c − â)` и с `δ`. "
        "Для линейной по `u` головы это `⟨J_codeᵀ y, δ⟩`, где `J_code` — якобиан, "
        "неявно усреднённый внутри накопления `W J`. "
        "`D_hat` использует явное float64-среднее самого `J`. "
        f"Максимальный зазор `|s_pred − D_hat|` по всем пробам: `{_fmt(payload['checks']['max_s_pred_gap'], 3)}`. "
        f"Максимальный зазор `|W J_bar − rows_bar|`: `{_fmt(payload['checks']['max_contract_gap'], 3)}`. "
        "Пост-норм якобиан `J_tilde = ∂N(u)/∂h` совпадает с `J`, потому что `N = Id`. "
        "Отдельной пост-норм колонки поэтому нет: числа pre-norm и post-norm одни и те же.",
        "",
        "Формула RMSNorm из постановки (`D_hat + E_fluct + E_rad` с `c_rad` и `1/r`) "
        "к этой модели не применяется: делить на `rms(u)` или вычитать радиальный проектор "
        "значило бы добавить нормировку, которой в `model.py` нет. "
        "`rms(u)`, `sd_p(a)`, `||y||` и доля `|⟨u_hat, y⟩| / ||y||` ниже — описания масштаба, не члены разложения.",
        "",
        "## 2. Проверки",
        "",
        f"- Воспроизведение шести медианных выигрышей против `matched.json` и `e1.json`: "
        f"максимальный зазор по паре `{_fmt(payload['checks']['max_pair_gain_gap'], 3)}`, "
        f"по сиду `{_fmt(payload['checks']['max_seed_median_gap'], 3)}`, "
        f"по сводной медиане `{_fmt(payload['checks']['max_median_gap'], 3)}`. "
        f"Порог `1e-4` выдержан: `{payload['checks']['reproduction_ok']}`.",
        f"- Максимум `|D − (D_hat + E_fluct + E_rad)|` = `{_fmt(payload['checks']['max_identity'], 3)}` "
        f"(порог `1e-5`).",
        f"- Максимум `|D − FD(ε=0.03)|` = `{_fmt(payload['checks']['max_fd'], 3)}` (порог `5e-3`).",
        f"- Pytest: {payload['checks']['pytest']}.",
        f"- Голова S: {payload['inventory_s']['conclusion']}",
        "",
        "Агрегация совпадает с `matched.py`: внутри сида медиана по сопоставимым парам "
        "(допуск validation MAE 5%, обе руки не weak при RMS сигнала `1e-4`), "
        "затем медиана, IQR и min–max по сидам. Выигрыш `(rel_ref − rel_cand) / rel_ref`, "
        "где `rel` — штатный stacked L2 `||FD − s_pred|| / ||FD||`. "
        "Победа — строгое уменьшение метрики у кандидата.",
        "",
        "## 3. Сопоставимые пары",
        "",
        "| Пара | Сиды с парой | Побед | Медиана | IQR | min–max | val MAE ref | val MAE cand | RMS 0.8–1.25: сиды, победы, медиана |",
        "| :-- | --: | --: | --: | :-- | :-- | --: | --: | :-- |",
    ]
    for block in payload["comparisons"]:
        decision = block["decision"]
        rms = block["matched_rms"]
        gain = _spread([row["median_gain"] for row in block["seeds"]])
        rms_gain = _spread([row["median_gain_matched_rms"] for row in block["seeds"]])
        lines.append(
            "| {name} | {pairs}/{seeds} | {wins}/{seeds} | {med} | {iqr} | {span} | {vref} | {vcand} | {rms_n}/{seeds}, {rms_wins}/{seeds}, {rms_med} |".format(
                name=block["name"],
                pairs=decision["seeds_with_a_pair"],
                seeds=decision["seeds"],
                wins=decision["seeds_c_better"],
                med=_fmt(None if gain is None else gain["median"]),
                iqr="—" if gain is None else f"{_fmt(gain['q25'])}–{_fmt(gain['q75'])}",
                span="—" if gain is None else f"{_fmt(gain['min'])}–{_fmt(gain['max'])}",
                vref=_fmt(None if block["val_reference"] is None else block["val_reference"]["median"]),
                vcand=_fmt(None if block["val_candidate"] is None else block["val_candidate"]["median"]),
                rms_n=rms["seeds_with_a_pair"],
                rms_wins=rms["seeds_c_better"],
                rms_med=_fmt(None if rms_gain is None else rms_gain["median"]),
            )
        )
    lines += [
        "",
        "IQR и min–max относятся к десяти сидовым медианам. "
        "val MAE — медиана сидовых медиан validation MAE сопоставимых чекпойнтов. "
        "Срез RMS считает сид только если у него есть пара с `rms_cand / rms_ref` в `[0.8, 1.25]`; "
        "победа в срезе — положительная сидовая медиана на этих парах.",
        "",
        "## 4. Разложение ошибки",
        "",
        "Каждая ячейка: медиана сидов (IQR, min–max). `rel_*` — stacked L2. "
        "`rel_total = ||D − D_hat|| / ||D||`, `rel_eval = ||D − s_pred|| / ||D||`, "
        "`rel_fluct = ||E_fluct|| / ||D||`, `rel_rad = ||E_rad|| / ||D||`. "
        "`shift` и `cov` — среднее по осям x и y норм из раздела про смещение. "
        "`rad_mean = ||E[rad_vec]|| = 0`.",
        "",
        "| Пара | Рука | rel_total | rel_eval | rel_fluct | rel_rad | cos(E_fluct, E_rad) | shift | cov | rad_mean |",
        "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for block in payload["comparisons"]:
        for side, label in (("reference", block["reference"]), ("candidate", block["candidate"])):
            cells = [
                _metric_cell(block, key, side)
                for key in ("rel_total", "rel_eval", "rel_fluct", "rel_rad", "cos_fluct_rad", "shift_mean", "cov_mean")
            ]
            lines.append(f"| {block['name']} | {label} | " + " | ".join(cells) + " | 0 |")
    lines += [
        "",
        "`cos` не определён: `E_rad` нулевой, и норма второго аргумента равна нулю. "
        "В таблице это «—». `rel_rad` и `rad_mean` нулевые по тождеству, не по оценке.",
        "",
        "## 5. H1a, H1b, H1c",
        "",
        "Победа в этой секции — сидовая медиана кандидата строго меньше сидовой медианы опоры. "
        "Для H1b меньшая относительная дисперсия якобиана означает более стабильный ствол. "
        "Для H1a меньшее `align_fluct / align_mean` означает, что `y` слабее цепляет флуктуацию, чем средний транспорт. "
        "Пост-норм столбцы равны pre-norm, потому что `N = Id`.",
        "",
        "### H1b. Дисперсия ствола",
        "",
        "| Пара | Рука | trunk_frob_rel | trunk_dir_rel | Побед cand по Frob | Побед cand по dir |",
        "| :-- | :-- | --: | --: | --: | --: |",
    ]
    for block in payload["comparisons"]:
        for side, label in (("reference", block["reference"]), ("candidate", block["candidate"])):
            frob = block["metrics"]["trunk_frob_rel"]
            dire = block["metrics"]["trunk_dir_rel"]
            wins_f = "—" if side == "reference" else f"{frob['wins_candidate_lower']}/10"
            wins_d = "—" if side == "reference" else f"{dire['wins_candidate_lower']}/10"
            lines.append(
                f"| {block['name']} | {label} | {_fmt_spread(frob[side])} | {_fmt_spread(dire[side])} | {wins_f} | {wins_d} |"
            )
    lines += [
        "",
        "### H1a. Геометрия y",
        "",
        "Энергия — доля `||v||²`, попавшая в топ-r правых сингулярных векторов `W`. "
        "Для C, R и L этот топ-r совпадает со всем строчным подпространством. "
        "Для A рядом в JSON лежит энергия полного численного строчного ранга. "
        "Ранг — participation ratio ковариации `{y}` по тестовым сценам, среднее осей.",
        "",
        "| Пара | Рука | align_fluct | align_mean | align_fluct/align_mean | Побед по отношению | Ранг y | Энергия v_fluct | Энергия v_mean | Побед по энергии fluct |",
        "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for block in payload["comparisons"]:
        for side, label in (("reference", block["reference"]), ("candidate", block["candidate"])):
            ratio = block["metrics"]["align_ratio"]
            energy = block["metrics"]["energy_fluct"]
            wins_r = "—" if side == "reference" else f"{ratio['wins_candidate_lower']}/10"
            wins_e = "—" if side == "reference" else f"{energy['wins_candidate_lower']}/10"
            lines.append(
                "| {name} | {label} | {fluct} | {mean} | {ratio} | {wins_r} | {rank} | {ef} | {em} | {wins_e} |".format(
                    name=block["name"],
                    label=label,
                    fluct=_fmt_spread(block["metrics"]["align_fluct"][side]),
                    mean=_fmt_spread(block["metrics"]["align_mean"][side]),
                    ratio=_fmt_spread(ratio[side]),
                    wins_r=wins_r,
                    rank=_fmt_spread(block["metrics"]["rank_participation"][side]),
                    ef=_fmt_spread(energy[side]),
                    em=_fmt_spread(block["metrics"]["energy_mean"][side]),
                    wins_e=wins_e,
                )
            )
    lines += [
        "",
        "### H1c. Масштаб и радиальный член",
        "",
        "Медиана и CV считаются по сценам чекпойнта, затем медианой по парам сида и по сидам. "
        "В ячейке — сидовая сводка медианы; CV — сидовая сводка сценового CV.",
        "",
        "| Пара | Рука | rms(u) медиана | rms(u) CV | sd_p(a) медиана | sd_p(a) CV | ||y|| медиана | ||y|| CV | радиальная доля медиана | радиальная доля CV |",
        "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for block in payload["comparisons"]:
        for side, label in (("reference", block["reference"]), ("candidate", block["candidate"])):
            lines.append(
                "| {name} | {label} | {a} | {b} | {c} | {d} | {e} | {f} | {g} | {h} |".format(
                    name=block["name"],
                    label=label,
                    a=_fmt_spread(block["metrics"]["rms_u_median"][side]),
                    b=_fmt_spread(block["metrics"]["rms_u_cv"][side]),
                    c=_fmt_spread(block["metrics"]["sd_p_median"][side]),
                    d=_fmt_spread(block["metrics"]["sd_p_cv"][side]),
                    e=_fmt_spread(block["metrics"]["ynorm_median"][side]),
                    f=_fmt_spread(block["metrics"]["ynorm_cv"][side]),
                    g=_fmt_spread(block["metrics"]["radial_share_median"][side]),
                    h=_fmt_spread(block["metrics"]["radial_share_cv"][side]),
                )
            )
    lines += [
        "",
        "## 6. Факты",
        "",
        payload["facts"],
        "",
        "## 7. Аномалии по сидам",
        "",
    ]
    if not payload["anomalies"]:
        lines.append("Сидов со знаком выигрыша, противоположным групповой медиане и модулем больше 0.05, нет. Проверки тождества и конечной разности на парах прошли.")
    else:
        lines.extend(f"- {item}" for item in payload["anomalies"])
    lines += [
        "",
        "Сырые числа по сидам, парам и осям — в `block1_decomp.json`.",
        "",
    ]
    return "\n".join(lines)


def _support_line(name: str, block: dict, key: str) -> str:
    item = block["metrics"][key]
    cand = item["candidate"]
    ref = item["reference"]
    if cand is None or ref is None:
        return f"{name}, {key}: нет чисел. Поддержка: нет."
    wins = int(item["wins_candidate_lower"])
    lower = cand["median"] < ref["median"]
    supported = lower and wins >= 8
    return (
        f"{name}, {key}: медиана C {_fmt(cand['median'])} против {_fmt(ref['median'])}, "
        f"C ниже в {wins}/10 сидах. Поддержка: {'да' if supported else 'нет'}."
    )


def build_facts(comparisons: list[dict]) -> str:
    parts = [
        "Правило словесного итога, зафиксированное до чтения знака: гипотеза получает поддержку на паре, "
        "если медиана кандидата лежит в предсказанную сторону и так же ведут себя не меньше 8 сидов из 10. "
        "Для H1b и для отношения align предсказанная сторона — меньшее значение у C, когда C является кандидатом. "
        "Пары A→R и A→L не содержат C; они не голосуют за H1a/H1b в пользу гладкой головы.",
        "",
        "H1c. `E_rad = 0` и `rel_rad = 0` на всех чекпойнтах, `rad_mean = 0`. "
        "Радиальный член финальной нормировки не объясняет ни ошибку линзы, ни выигрыш C: "
        "такой нормировки перед головой нет. Различие `rms(u)`, `sd_p(a)` и `||y||` между руками, "
        "если оно есть в таблице, остаётся фактом о масштабе, но не членом разложения `D`.",
        "",
    ]
    c_pairs = [block for block in comparisons if block["candidate"] == "C"]
    parts.append("H1b, пары, где кандидат — C. Поддержка требует и меньшую медиану, и 8/10 сидов.")
    for block in c_pairs:
        parts.append(_support_line(block["name"], block, "trunk_frob_rel"))
        parts.append(_support_line(block["name"], block, "trunk_dir_rel"))
    parts.append("")
    parts.append(
        "H1a. Поддержка — меньшее отношение align_fluct/align_mean у C при тех же 8/10. "
        "Participation rank вектора y у C, R и L не выше r по построению W_eff, "
        "поэтому меньший ранг C против A сам по себе не является эмпирическим результатом."
    )
    for block in c_pairs:
        parts.append(_support_line(block["name"], block, "align_ratio"))
        parts.append(_support_line(block["name"], block, "energy_fluct"))
    parts.append("")
    parts.append(
        "Контрольные пары A→R и A→L сравнивают плотную голову с низким рангом без гладкого базиса. "
        "Их выигрыш в таблице раздела 3 уже воспроизведён; механические метрики лежат в тех же таблицах "
        "и не переинтерпретируются как эффект C."
    )
    return "\n".join(parts)


_METRIC_KEYS = (
    "rel_total",
    "rel_eval",
    "rel_fluct",
    "rel_rad",
    "cos_fluct_rad",
    "shift_mean",
    "cov_mean",
    "trunk_frob_rel",
    "trunk_dir_rel",
    "align_fluct",
    "align_mean",
    "align_ratio",
    "rank_participation",
    "rank_entropy",
    "energy_fluct",
    "energy_mean",
    "energy_fluct_full",
    "energy_mean_full",
    "rms_u_median",
    "rms_u_cv",
    "sd_p_median",
    "sd_p_cv",
    "ynorm_median",
    "ynorm_cv",
    "radial_share_median",
    "radial_share_cv",
)


def run(cfg: dict, config_path: Path, pytest_status: str) -> dict:
    torch.set_num_threads(int(cfg["torch_num_threads"]))
    if int(cfg["torch_num_threads"]) != 4:
        raise RuntimeError("this block is specified at 4 CPU threads")
    runs_root = Path(cfg["runs_root"])
    out = assert_output_dir(Path(cfg["out_dir"]))
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg["device"])
    v2_path = runs_root / "v2" / "matched" / "comparison" / "matched.json"
    e1_path = runs_root / "v3" / "matched_rank" / "comparison" / "e1.json"
    v2_payload = load_config_json(v2_path)
    e1_payload = load_config_json(e1_path)
    probe = run_dir_for(runs_root / "v2" / "matched", "C", int(cfg["width"]), 6, int(cfg["steps"]), 1, 0.0)
    _model, arm_cfg = load_checkpoint(probe, device)
    contract = norm_contract(_model)
    bundles = _bundles_from(arm_cfg)
    scene_ids = select_scene_ids(bundles["test"], int(cfg["n_transport_scenes"]), int(cfg["scene_seed"]))
    cache: dict = {}
    comparisons = []
    reproduction = []
    try:
        for spec in cfg["comparisons"]:
            reference, candidate, rank = str(spec[0]), str(spec[1]), int(spec[2])
            name = f"{reference}_to_{candidate}_r{rank}"
            print(f"comparison {name}", flush=True)
            raw = run_comparison(cfg, runs_root, reference, candidate, rank, bundles, scene_ids, cache, device)
            recorded = _recorded_block(v2_payload, e1_payload, reference, candidate, rank)
            check = _check_reproduction(name, raw["seeds"], recorded, float(cfg["reproduction_atol"]))
            reproduction.append({"name": name, **check})
            metrics = {key: _aggregate_metric(raw["seeds"], key) for key in _METRIC_KEYS}
            comparisons.append(
                {
                    "name": f"{reference}→{candidate} (r={rank})",
                    "reference": reference,
                    "candidate": candidate,
                    "rank": rank,
                    "seeds": [
                        {key: value for key, value in row.items() if key != "pairs"} | {"n_pairs": row["n_pairs"]}
                        for row in raw["seeds"]
                    ],
                    "pairs": [pair for row in raw["seeds"] for pair in row["pairs"]],
                    "decision": check["decision"],
                    "matched_rms": check["matched_rms"],
                    "val_reference": _val_spread(raw["seeds"], "val_reference"),
                    "val_candidate": _val_spread(raw["seeds"], "val_candidate"),
                    "metrics": metrics,
                    "anomalies": _anomalies(raw["seeds"]),
                    "reproduction": {key: value for key, value in check.items() if key not in {"decision", "matched_rms"}},
                }
            )
    except RuntimeError as exc:
        failure = {"ok": False, "error": str(exc), "completed": [item["name"] for item in comparisons]}
        dump_json(out / "block1_reproduction_failure.json", failure)
        (out / "block1_reproduction_failure.md").write_text(
            "# Воспроизведение остановилось\n\n" + str(exc) + "\n",
            encoding="utf-8",
        )
        raise
    identity_max = 0.0
    fd_max = 0.0
    pred_gap = 0.0
    contract_gap = 0.0
    for item in cache.values():
        identity_max = max(identity_max, float(item["identity_max"]))
        fd_max = max(fd_max, float(item["fd_max"]))
        pred_gap = max(pred_gap, float(item["s_pred_gap_max"]))
        contract_gap = max(contract_gap, float(item["contract_gap"]))
    anomalies = [f"{block['name']}: {note}" for block in comparisons for note in block["anomalies"]]
    # Drop per-pair tensors-already-scalars, but keep pairs. They are JSON scalars.
    payload = {
        "protocol": (
            "Frozen checkpoints only. N is the identity. "
            "Gain matches matched.py on the finite-difference stacked L2 ratio."
        ),
        "command": "OMP_NUM_THREADS=4 python -m gram_vla.decomp --config configs/v4_decomp.toml",
        "config": str(config_path),
        "environment": environment(cfg["device"]),
        "contract": contract,
        "inventory_s": inventory_s(runs_root),
        "checks": {
            "reproduction_ok": True,
            "max_pair_gain_gap": max(item["max_abs_pair_gain"] for item in reproduction),
            "max_seed_median_gap": max(item["max_abs_seed_median"] for item in reproduction),
            "max_median_gap": max(item["median_gain_gap"] for item in reproduction),
            "max_rel_gap": max(item["max_abs_rel"] for item in reproduction),
            "max_identity": identity_max,
            "max_fd": fd_max,
            "max_s_pred_gap": pred_gap,
            "max_contract_gap": contract_gap,
            "pytest": pytest_status,
            "n_checkpoints": len(cache),
        },
        "reproduction": reproduction,
        "comparisons": comparisons,
        "anomalies": anomalies,
        "facts": "",
    }
    payload["facts"] = build_facts(comparisons)
    dump_json(out / "block1_decomp.json", payload)
    report = render_report(payload)
    (out / "block1_results_for_analysis.md").write_text(report, encoding="utf-8")
    for stale in ("block1_reproduction_failure.json", "block1_reproduction_failure.md"):
        leftover = out / stale
        if leftover.exists():
            leftover.unlink()
    print(f"wrote {out / 'block1_decomp.json'}", flush=True)
    print(f"wrote {out / 'block1_results_for_analysis.md'}", flush=True)
    return payload


def load_config_json(path: Path) -> dict:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Decompose the mean-Jacobian forecast on frozen runs.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pytest-status", default="not recorded in this process")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    try:
        run(cfg, args.config, args.pytest_status)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
