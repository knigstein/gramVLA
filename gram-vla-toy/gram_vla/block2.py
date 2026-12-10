"""Block 2: trainable smooth head, layer and direction stress, finite steps.

Writes only under ``runs/v4/block2``. Reads frozen Block 1 checkpoints and
``runs/v4/decomp/block1_decomp.json`` without modifying them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .data import Bundle
from .decomp import (
    _aggregate_metric,
    _anomalies,
    _fmt,
    _fmt_spread,
    _sensitivity,
    _spread,
    _val_spread,
    evaluate_checkpoint,
    load_frozen,
    split_identity,
)
from .diagnose import _bundles_from, _pair_indices, global_norm_metrics, run_dir_for
from .evaluate import dump_json, select_scene_ids
from .matched import _decide, _gain, _median, _val_curve, choose_partner
from .model import INSTR, TinyVLA
from .train import environment, load_config, train_one

OBJ_TOKEN = 1
LAYERS = (1, 2, 3)
DIRECTIONS = ("instr_swap", "obj_shift", "gram_dir", "random_unit")
GRID1_F = (0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00)
GRID2_DA = (0.02, 0.05, 0.10, 0.20, 0.35)
RANDOM_SEED = 20260302
N_RANDOM = 4
OBJ_SHIFT = 0.08
ALPHA_CAP_RMS = 5.0
PART1_KEYS = (
    "rel_eval",
    "rel_fd",
    "rel_total",
    "trunk_frob_rel",
    "trunk_dir_rel",
    "align_fluct",
    "align_mean",
    "align_ratio",
    "sd_p_cv",
    "code_drift_frob",
    "code_drift_mean",
)


def assert_block2_dir(path: Path) -> Path:
    """Refuse any destination that is not inside ``runs/v4/block2``."""
    resolved = path.resolve()
    parts = resolved.parts
    banned = {"v0", "v1", "v2", "v3", "decomp"}
    if banned.intersection(parts) or "v4" not in parts or "block2" not in parts:
        raise RuntimeError(f"refusing to write outside runs/v4/block2: {resolved}")
    index = parts.index("block2")
    if index == 0 or parts[index - 1] != "v4":
        raise RuntimeError(f"refusing to write outside runs/v4/block2: {resolved}")
    return resolved


def frobenius_drift(model: TinyVLA) -> float | None:
    """``||C - Ψ||_F / ||Ψ||_F`` with both axes stacked. Ψ is the smooth init."""
    if model.head_type != "S":
        return None
    psi = model.psi[:, : model.rank].detach()
    target = torch.stack((psi, psi), dim=0)
    current = model.codes.detach()
    denom = torch.linalg.norm(target).clamp_min(1e-12)
    return float(torch.linalg.norm(current - target) / denom)


def shift_object_a(
    xy: Tensor,
    axis: int,
    amount: float = OBJ_SHIFT,
    low: float = -1.0,
    high: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Move object A (token 1) by ``+amount`` on one axis.

    If ``coord + amount`` would pass ``high``, the step is ``-amount`` instead.
    The coordinate is then clamped to ``[low, high]``. The mask is true where
    the negative step was used.
    """
    out = xy.clone()
    coord = out[:, OBJ_TOKEN, axis]
    positive = coord + float(amount) <= float(high)
    step = torch.where(
        positive,
        torch.full_like(coord, float(amount)),
        torch.full_like(coord, -float(amount)),
    )
    out[:, OBJ_TOKEN, axis] = (coord + step).clamp(float(low), float(high))
    return out, ~positive


def random_units(width: int, n: int = N_RANDOM, seed: int = RANDOM_SEED) -> Tensor:
    """``n`` unit vectors in ``R^width``. One generator for every head and scene."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    raw = torch.randn(int(n), int(width), generator=generator)
    return raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def token_jacobians(model: TinyVLA, hidden: Tensor, tokens: tuple[int, ...]) -> dict[int, Tensor]:
    """``∂ u / ∂ h`` at the readout of the instruction token, for each source token.

    ``J[n, i, j] = ∂ u_i / ∂ h_j``. One backward of each output feature fills
    every requested token.
    """
    point = hidden.detach().requires_grad_(True)
    final = model.forward_tail(point)[:, INSTR, :]
    width = int(final.shape[-1])
    rows = {token: [] for token in tokens}
    for feature in range(width):
        grad = torch.autograd.grad(
            final[:, feature].sum(),
            point,
            retain_graph=feature + 1 < width,
            create_graph=False,
        )[0]
        for token in tokens:
            rows[token].append(grad[:, token, :])
    return {token: torch.stack(rows[token], dim=1) for token in tokens}


def mean_token_jacobians(
    model: TinyVLA,
    bundle: Bundle,
    device: torch.device,
    batch_size: int,
    tokens: tuple[int, ...] = (OBJ_TOKEN, INSTR),
) -> tuple[dict[int, np.ndarray], int]:
    """Float64 mean of ``J`` over exactly the rows of ``bundle``."""
    totals = {token: None for token in tokens}
    count = 0
    for start in range(0, len(bundle), batch_size):
        xy = bundle.xy[start : start + batch_size].to(device)
        instr = bundle.instr[start : start + batch_size].to(device)
        with torch.no_grad():
            hidden = model.forward_to(xy, instr)
        jacobian = token_jacobians(model, hidden, tokens)
        for token, matrix in jacobian.items():
            batch = matrix.detach().to(dtype=torch.float64).sum(dim=0)
            totals[token] = batch if totals[token] is None else totals[token] + batch
        count += int(xy.shape[0])
    if count == 0 or any(value is None for value in totals.values()):
        raise RuntimeError("empty bundle for J_bar")
    means = {token: (totals[token] / count).cpu().numpy() for token in tokens}
    return means, count


def _unit(vector: Tensor) -> Tensor:
    return vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _rel_rms(exact: np.ndarray, forecast: np.ndarray) -> tuple[float | None, float | None]:
    if exact.size == 0:
        return None, None
    score = global_norm_metrics(np.asarray(exact, dtype=np.float64), np.asarray(forecast, dtype=np.float64))
    rel = score["relative_l2"]
    rms = score["rms"]
    return (None if rel is None else float(rel), None if rms is None else float(rms))


def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    left_n = float(np.linalg.norm(left))
    right_n = float(np.linalg.norm(right))
    if left_n < 1e-12 or right_n < 1e-12:
        return None
    return float(np.dot(left.reshape(-1), right.reshape(-1)) / (left_n * right_n))


def _score_vectors(true: np.ndarray, pred: np.ndarray, tang: np.ndarray) -> dict:
    rel_lens, _rms = _rel_rms(true, pred)
    rel_nonlin, _rms_t = _rel_rms(true, tang)
    return {
        "rel_lens": rel_lens,
        "rel_nonlin": rel_nonlin,
        "cos": _cosine(true, pred),
        "med_shift": float(np.median(np.abs(true))) if true.size else None,
    }


def _actions(model: TinyVLA, hidden: Tensor) -> Tensor:
    with torch.no_grad():
        final = model.forward_tail(hidden)[:, INSTR, :]
        return model.readout(final)["action"]


def _finite_grids(model: TinyVLA, pack: dict, grid1_f: tuple[float, ...], grid2_da: tuple[float, ...], cap_rms: float) -> dict:
    """Finite tail responses at layer 2, instruction token."""
    device = next(model.parameters()).device
    hidden = pack["hidden"].to(device)
    action0 = _actions(model, hidden)
    diff = pack["diff"].to(device)
    norm = diff.norm(dim=-1, keepdim=True)
    unit = diff / norm.clamp_min(1e-8)
    derived = pack["D_instr"]
    forecast = pack["Dhat_instr"]
    grid1 = {}
    for fraction in grid1_f:
        alpha = (float(fraction) * norm.squeeze(-1)).unsqueeze(-1)
        shifted = hidden.clone()
        shifted[:, INSTR] = hidden[:, INSTR] + alpha * unit
        true = (_actions(model, shifted) - action0).detach().double().cpu().numpy()
        alpha_np = alpha.squeeze(-1).detach().double().cpu().numpy()
        grid1[f"{float(fraction):.2f}"] = _score_vectors(
            true, alpha_np[:, None] * forecast, alpha_np[:, None] * derived
        )
    derived_g = pack["D_gram"]
    forecast_g = pack["Dhat_gram"]
    delta_g = torch.from_numpy(np.ascontiguousarray(pack["delta_gram"])).to(device)
    rms = hidden[:, INSTR, :].norm(dim=-1) / np.sqrt(hidden.shape[-1])
    cap = float(cap_rms) * rms
    cap_np = cap.detach().double().cpu().numpy()
    grid2 = {}
    for target in grid2_da:
        trues = []
        preds = []
        tangs = []
        controlled = []
        hits = 0
        probes = 0
        for axis in range(2):
            controlled_hat = forecast_g[:, axis, axis]
            alpha = float(target) / np.maximum(np.abs(controlled_hat), 1e-6)
            hit = alpha > cap_np
            hits += int(np.sum(hit))
            probes += int(alpha.size)
            alpha = np.minimum(alpha, cap_np)
            alpha_t = torch.from_numpy(alpha.astype(np.float32)).to(device)
            shifted = hidden.clone()
            shifted[:, INSTR] = hidden[:, INSTR] + alpha_t[:, None] * delta_g[:, axis, :]
            true = (_actions(model, shifted) - action0).detach().double().cpu().numpy()
            trues.append(true)
            preds.append(alpha[:, None] * forecast_g[:, axis, :])
            tangs.append(alpha[:, None] * derived_g[:, axis, :])
            controlled.append(true[:, axis])
        scored = _score_vectors(np.concatenate(trues), np.concatenate(preds), np.concatenate(tangs))
        scored["med_shift"] = float(np.median(np.abs(np.concatenate(controlled))))
        scored["cap_fraction"] = float(hits / probes) if probes else None
        scored["n_cap"] = int(hits)
        scored["n_probes"] = int(probes)
        grid2[f"{float(target):.2f}"] = scored
    return {"grid1": grid1, "grid2": grid2}


def _layer_probe(
    model: TinyVLA,
    bundle_test: Bundle,
    index_a: Tensor,
    index_b: Tensor,
    jacobian_bar: dict[int, np.ndarray],
    units: Tensor,
    batch_size: int,
    amount: float,
    low: float,
    high: float,
    keep_finite: bool,
) -> dict:
    device = next(model.parameters()).device
    chunks = {name: [] for name in DIRECTIONS}
    hidden_parts = []
    diff_parts = []
    gram_d = []
    gram_hat = []
    gram_delta = []
    for start in range(0, len(index_a), batch_size):
        rows_a = index_a[start : start + batch_size]
        rows_b = index_b[start : start + batch_size]
        xy = bundle_test.xy[rows_a].to(device)
        instr_a = bundle_test.instr[rows_a].to(device)
        instr_b = bundle_test.instr[rows_b].to(device)
        with torch.no_grad():
            hidden_a = model.forward_to(xy, instr_a)
            hidden_b = model.forward_to(xy, instr_b)
        jacobian = token_jacobians(model, hidden_a, (OBJ_TOKEN, INSTR))
        _probs, _action, sensitivity, _final = _sensitivity(model, hidden_a)
        y = sensitivity.detach().double().cpu().numpy()
        j_instr = jacobian[INSTR].detach().double().cpu().numpy()
        j_obj = jacobian[OBJ_TOKEN].detach().double().cpu().numpy()
        diff = (hidden_b[:, INSTR, :] - hidden_a[:, INSTR, :]).detach()
        direction = _unit(diff).detach().double().cpu().numpy()
        instr = split_identity(j_instr, jacobian_bar[INSTR], y, direction)
        chunks["instr_swap"].append((instr["D"], instr["D_hat"]))

        random_exact = []
        random_hat = []
        for vector in units:
            broadcast = vector.to(device).expand(xy.shape[0], -1).detach().double().cpu().numpy()
            piece = split_identity(j_instr, jacobian_bar[INSTR], y, broadcast)
            random_exact.append(piece["D"])
            random_hat.append(piece["D_hat"])
        chunks["random_unit"].append((np.concatenate(random_exact), np.concatenate(random_hat)))

        gram_exact = []
        gram_forecast = []
        gram_dirs = []
        for axis in range(2):
            raw = np.einsum("ij,ni->nj", jacobian_bar[INSTR], y[:, axis, :])
            delta = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
            piece = split_identity(j_instr, jacobian_bar[INSTR], y, delta)
            gram_exact.append(piece["D"])
            gram_forecast.append(piece["D_hat"])
            gram_dirs.append(delta)
        chunks["gram_dir"].append((np.stack(gram_exact, axis=1), np.stack(gram_forecast, axis=1)))

        obj_exact = []
        obj_hat = []
        for axis in range(2):
            shifted, _flips = shift_object_a(xy, axis, amount, low, high)
            with torch.no_grad():
                hidden_s = model.forward_to(shifted, instr_a)
            delta_h = (hidden_s[:, OBJ_TOKEN, :] - hidden_a[:, OBJ_TOKEN, :]).detach()
            delta = _unit(delta_h).detach().double().cpu().numpy()
            piece = split_identity(j_obj, jacobian_bar[OBJ_TOKEN], y, delta)
            obj_exact.append(piece["D"])
            obj_hat.append(piece["D_hat"])
        chunks["obj_shift"].append((np.concatenate(obj_exact), np.concatenate(obj_hat)))

        if keep_finite:
            hidden_parts.append(hidden_a.detach().cpu())
            diff_parts.append(diff.cpu())
            gram_d.append(np.stack(gram_exact, axis=1))
            gram_hat.append(np.stack(gram_forecast, axis=1))
            gram_delta.append(np.stack(gram_dirs, axis=1))

    scores = {}
    for name, parts in chunks.items():
        if name == "gram_dir":
            exact = np.concatenate([item[0].reshape(-1, 2) for item in parts], axis=0)
            forecast = np.concatenate([item[1].reshape(-1, 2) for item in parts], axis=0)
        else:
            exact = np.concatenate([item[0] for item in parts], axis=0)
            forecast = np.concatenate([item[1] for item in parts], axis=0)
        rel, rms = _rel_rms(exact, forecast)
        scores[name] = {"rel": rel, "rms": rms}
    finite = None
    if keep_finite:
        finite = {
            "hidden": torch.cat(hidden_parts, dim=0),
            "diff": torch.cat(diff_parts, dim=0),
            "D_instr": np.concatenate([item[0] for item in chunks["instr_swap"]], axis=0),
            "Dhat_instr": np.concatenate([item[1] for item in chunks["instr_swap"]], axis=0),
            "D_gram": np.concatenate(gram_d, axis=0),
            "Dhat_gram": np.concatenate(gram_hat, axis=0),
            "delta_gram": np.concatenate(gram_delta, axis=0).astype(np.float32),
        }
    return {"scores": scores, "finite": finite}


def probe_checkpoint(
    model: TinyVLA,
    bundle_test: Bundle,
    bundle_cal: Bundle,
    scene_ids: np.ndarray,
    *,
    layers: tuple[int, ...] = LAYERS,
    batch_size: int = 32,
    include_finite: bool = False,
    random_seed: int = RANDOM_SEED,
    n_random: int = N_RANDOM,
    obj_shift: float = OBJ_SHIFT,
    obj_low: float = -1.0,
    obj_high: float = 1.0,
    grid1_f: tuple[float, ...] = GRID1_F,
    grid2_da: tuple[float, ...] = GRID2_DA,
    cap_rms: float = ALPHA_CAP_RMS,
) -> dict:
    """Layer-wise relative L2 and, at layer 2, the two finite-amplitude grids.

    ``J_bar`` is the mean over ``bundle_cal`` only. Test rows never enter it.
    """
    saved = int(model.intervene_after)
    units = random_units(int(model.width), n_random, random_seed)
    index_a, index_b, _scenes = _pair_indices(bundle_test, scene_ids)
    device = next(model.parameters()).device
    try:
        bars: dict[int, dict[int, np.ndarray]] = {}
        n_cal = 0
        for layer in layers:
            model.intervene_after = int(layer)
            bars[int(layer)], n_cal = mean_token_jacobians(model, bundle_cal, device, batch_size)
        layers_out = {}
        finite_pack = None
        for layer in layers:
            model.intervene_after = int(layer)
            probed = _layer_probe(
                model,
                bundle_test,
                index_a,
                index_b,
                bars[int(layer)],
                units,
                batch_size,
                obj_shift,
                obj_low,
                obj_high,
                include_finite and int(layer) == 2,
            )
            layers_out[str(int(layer))] = probed["scores"]
            if probed["finite"] is not None:
                finite_pack = probed["finite"]
        grids = {"grid1": {}, "grid2": {}}
        if finite_pack is not None:
            model.intervene_after = 2
            grids = _finite_grids(model, finite_pack, grid1_f, grid2_da, cap_rms)
        return {"n_cal": int(n_cal), "layers": layers_out, **grids}
    finally:
        model.intervene_after = saved


def object_shift_stats(bundle: Bundle, scene_ids: np.ndarray, amount: float, low: float, high: float) -> dict:
    index_a, _index_b, _scenes = _pair_indices(bundle, scene_ids)
    xy = bundle.xy[index_a]
    flips = 0
    coords = 0
    for axis in range(2):
        _shifted, mask = shift_object_a(xy, axis, amount, low, high)
        flips += int(mask.sum())
        coords += int(mask.numel())
    return {
        "amount": float(amount),
        "low": float(low),
        "high": float(high),
        "token": OBJ_TOKEN,
        "rule": (
            f"object A (token {OBJ_TOKEN}) moves by +{amount} on one axis; "
            f"if coord+{amount} would exceed {high}, the step is -{amount}; "
            f"the result is clamped to [{low}, {high}]. Axes x and y are separate probes."
        ),
        "n_negative_steps": flips,
        "n_coords": coords,
        "flip_fraction": float(flips / coords) if coords else None,
    }


def _root_for(runs_root: Path, runs_s: Path, head: str) -> Path:
    if head == "S":
        return runs_s
    if head in {"A", "C"}:
        return runs_root / "v2" / "matched"
    if head in {"R", "L"}:
        return runs_root / "v3" / "matched_rank"
    raise RuntimeError(f"no runs for head {head}")


def _weights(root: Path, head: str, width: int, rank: int, steps: int, seed: int, step: int) -> tuple[Path, Path]:
    run = run_dir_for(root, head, width, rank, steps, seed, 0.0)
    return run, run / "checkpoints" / f"step_{int(step):05d}.pt"


def train_smooth(cfg: dict, runs_s: Path) -> list[dict]:
    """Train S at rank 6 for each seed. Skip a seed whose final step file exists."""
    assert_block2_dir(runs_s)
    width = int(cfg["width"])
    rank = int(cfg["rank"])
    steps = int(cfg["steps"])
    trained = []
    for seed in cfg["seeds"]:
        run, final = _weights(runs_s, "S", width, rank, steps, int(seed), steps)
        if final.exists():
            print(f"skip S seed {seed}: {final}", flush=True)
            trained.append({"seed": int(seed), "status": "skipped", "run": str(run)})
            continue
        train_cfg = dict(cfg)
        train_cfg["head"] = "S"
        train_cfg["seed"] = int(seed)
        train_cfg["rank"] = rank
        train_cfg["runs_dir"] = str(runs_s)
        print(f"train S seed {seed}", flush=True)
        train_one(train_cfg)
        trained.append({"seed": int(seed), "status": "trained", "run": str(run)})
    return trained


def _cached_metrics(cache: dict, run: Path, weights: Path, bundles, scene_ids, eps, device, batch_size, rank) -> dict:
    key = str(weights.resolve())
    if key not in cache:
        print(f"  metrics {run.name} {weights.name}", flush=True)
        metrics = evaluate_checkpoint(run, weights, bundles["test"], bundles["calibration"], scene_ids, eps, device, batch_size, rank)
        if str(metrics["head"]) == "S":
            model, _cfg = load_frozen(run, device, weights)
            metrics["code_drift_frob"] = frobenius_drift(model)
            metrics["code_drift_mean"] = model.code_drift()
        else:
            metrics["code_drift_frob"] = None
            metrics["code_drift_mean"] = None
        cache[key] = metrics
    return cache[key]


def run_part1(cfg, runs_root, runs_s, reference, candidate, rank, bundles, scene_ids, cache, device) -> dict:
    root_ref = _root_for(runs_root, runs_s, reference)
    root_cand = _root_for(runs_root, runs_s, candidate)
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
            seed_rows.append({"seed": int(seed), "status": "missing", "n_pairs": 0, "median_gain": None, "median_gain_fd": None, "pairs": []})
            continue
        gains = []
        gains_fd = []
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
            arm_c = _cached_metrics(cache, path_c, weights_c, bundles, scene_ids, eps, device, batch_size, rank)
            arm_r = _cached_metrics(cache, path_r, weights_r, bundles, scene_ids, eps, device, batch_size, rank)
            gain_fd = _gain(arm_r["rel_fd"], arm_c["rel_fd"])
            gain_eval = _gain(arm_r["rel_eval"], arm_c["rel_eval"])
            weak_c = arm_c["rms_fd"] is None or float(arm_c["rms_fd"]) < floor
            weak_r = arm_r["rms_fd"] is None or float(arm_r["rms_fd"]) < floor
            in_gain = gain_fd is not None and not weak_c and not weak_r
            if in_gain:
                gains.append(gain_eval)
                gains_fd.append(gain_fd)
            pairs.append(
                {
                    "seed": int(seed),
                    "rank": int(rank),
                    "step_candidate": int(point["step"]),
                    "step_reference": int(partner["step"]),
                    "val_candidate": float(point["val"]),
                    "val_reference": float(partner["val"]),
                    "val_gap": gap,
                    "rel_eval_candidate": arm_c["rel_eval"],
                    "rel_eval_reference": arm_r["rel_eval"],
                    "rel_fd_candidate": arm_c["rel_fd"],
                    "rel_fd_reference": arm_r["rel_fd"],
                    "gain": gain_eval,
                    "gain_fd": gain_fd,
                    "in_gain": in_gain,
                    "candidate_metrics": arm_c,
                    "reference_metrics": arm_r,
                    "weights_candidate": str(weights_c),
                    "weights_reference": str(weights_r),
                    "run_candidate": str(path_c),
                    "run_reference": str(path_r),
                }
            )
        seed_rows.append(
            {
                "seed": int(seed),
                "status": "ok",
                "n_pairs": len(gains),
                "median_gain": _median(gains),
                "median_gain_fd": _median(gains_fd),
                "pairs": pairs,
            }
        )
        print(
            f"{reference}->{candidate} r={rank} seed {seed} pairs {len(gains)} "
            f"eval {_median(gains)} fd {_median(gains_fd)}",
            flush=True,
        )
    return {"seeds": seed_rows}


def _block1_pairs(payload: dict, reference: str, candidate: str, rank: int) -> list[dict]:
    name = f"{reference}→{candidate} (r={rank})"
    for block in payload["comparisons"]:
        if block["name"] == name:
            return [pair for pair in block["pairs"] if pair.get("in_gain")]
    raise RuntimeError(f"Block 1 has no comparison {name}")


def _locate(runs_root: Path, runs_s: Path, metrics: dict, step: int) -> tuple[Path, Path]:
    run = _root_for(runs_root, runs_s, str(metrics["head"])) / str(metrics["run"])
    return run, run / "checkpoints" / f"step_{int(step):05d}.pt"


def comparable_pairs(cfg, runs_root, runs_s, reference, candidate, rank, part1_by_name, block1) -> list[dict]:
    """Val-matched, non-weak pairs. Old heads come from Block 1; S pairs from Part 1."""
    name = f"{reference}→{candidate} (r={rank})"
    if name in part1_by_name:
        source = []
        for row in part1_by_name[name]["seeds"]:
            source.extend(pair for pair in row["pairs"] if pair["in_gain"])
        return source
    located = []
    for pair in _block1_pairs(block1, reference, candidate, rank):
        run_c, weights_c = _locate(runs_root, runs_s, pair["candidate_metrics"], pair["step_candidate"])
        run_r, weights_r = _locate(runs_root, runs_s, pair["reference_metrics"], pair["step_reference"])
        located.append(
            {
                "seed": int(pair["seed"]),
                "rank": int(rank),
                "step_candidate": int(pair["step_candidate"]),
                "step_reference": int(pair["step_reference"]),
                "in_gain": True,
                "rel_total_candidate": pair["candidate_metrics"]["rel_total"],
                "rel_total_reference": pair["reference_metrics"]["rel_total"],
                "weights_candidate": str(weights_c),
                "weights_reference": str(weights_r),
                "run_candidate": str(run_c),
                "run_reference": str(run_r),
            }
        )
    return located


def _cached_probe(cache, run, weights, bundles, scene_ids, device, cfg) -> dict:
    key = str(Path(weights).resolve())
    if key not in cache:
        print(f"  probe {Path(run).name} {Path(weights).name}", flush=True)
        model, _model_cfg = load_frozen(Path(run), device, Path(weights))
        cache[key] = probe_checkpoint(
            model,
            bundles["test"],
            bundles["calibration"],
            scene_ids,
            layers=tuple(int(item) for item in cfg["layers"]),
            batch_size=int(cfg["batch_size"]),
            include_finite=True,
            random_seed=int(cfg["random_seed"]),
            n_random=int(cfg["n_random"]),
            obj_shift=float(cfg["obj_shift"]),
            obj_low=float(cfg["obj_shift_low"]),
            obj_high=float(cfg["obj_shift_high"]),
            grid1_f=tuple(float(item) for item in cfg["grid1_f"]),
            grid2_da=tuple(float(item) for item in cfg["grid2_da"]),
            cap_rms=float(cfg["alpha_cap_rms"]),
        )
        if int(cache[key]["n_cal"]) != len(bundles["calibration"]):
            raise RuntimeError("J_bar count does not equal the calibration bundle")
    return cache[key]


def _direction_rows(pairs: list[dict], layer: int, kind: str, floor: float) -> list[dict]:
    by_seed: dict[int, list] = {}
    for pair in pairs:
        by_seed.setdefault(int(pair["seed"]), []).append(pair)
    rows = []
    for seed in sorted(by_seed):
        gains = []
        built = []
        for pair in by_seed[seed]:
            ref = pair["reference_probe"]["layers"][str(layer)][kind]
            cand = pair["candidate_probe"]["layers"][str(layer)][kind]
            weak = (
                ref["rms"] is None
                or cand["rms"] is None
                or float(ref["rms"]) < floor
                or float(cand["rms"]) < floor
            )
            gain = None if weak else _gain(ref["rel"], cand["rel"])
            if gain is not None:
                gains.append(gain)
            built.append(
                {
                    "in_gain": gain is not None,
                    "reference_metrics": {"rel": ref["rel"]},
                    "candidate_metrics": {"rel": cand["rel"]},
                    "rel_reference": ref["rel"],
                    "rel_candidate": cand["rel"],
                    "rms_reference": ref["rms"],
                    "rms_candidate": cand["rms"],
                    "gain": gain,
                    "step_reference": pair["step_reference"],
                    "step_candidate": pair["step_candidate"],
                }
            )
        rows.append({"seed": seed, "median_gain": _median(gains), "n_pairs": len(gains), "pairs": built})
    return rows


def _grid_rows(pairs: list[dict], grid: str, point: str, floor: float) -> list[dict]:
    by_seed: dict[int, list] = {}
    for pair in pairs:
        by_seed.setdefault(int(pair["seed"]), []).append(pair)
    rows = []
    for seed in sorted(by_seed):
        gains = []
        built = []
        for pair in by_seed[seed]:
            ref = pair["reference_probe"][grid][point]
            cand = pair["candidate_probe"][grid][point]
            # A finite step with no true motion is not a signal.
            weak = ref["rel_lens"] is None or cand["rel_lens"] is None
            if not weak and grid == "grid1":
                # Reuse the layer-2 instruction RMS gate from the paired probes.
                ref_rms = pair["reference_probe"]["layers"]["2"]["instr_swap"]["rms"]
                cand_rms = pair["candidate_probe"]["layers"]["2"]["instr_swap"]["rms"]
                weak = ref_rms is None or cand_rms is None or float(ref_rms) < floor or float(cand_rms) < floor
            if not weak and grid == "grid2":
                ref_rms = pair["reference_probe"]["layers"]["2"]["gram_dir"]["rms"]
                cand_rms = pair["candidate_probe"]["layers"]["2"]["gram_dir"]["rms"]
                weak = ref_rms is None or cand_rms is None or float(ref_rms) < floor or float(cand_rms) < floor
            gain = None if weak else _gain(ref["rel_lens"], cand["rel_lens"])
            if gain is not None:
                gains.append(gain)
            built.append(
                {
                    "in_gain": gain is not None,
                    "reference_metrics": ref,
                    "candidate_metrics": cand,
                    "gain": gain,
                }
            )
        rows.append({"seed": seed, "median_gain": _median(gains), "n_pairs": len(gains), "pairs": built})
    return rows


def _summarize_direction(rows: list[dict]) -> dict:
    decision = _decide(rows, 0.0, 8)
    return {
        "decision": decision,
        "gain": _spread([row["median_gain"] for row in rows]),
        "rel": _aggregate_metric(rows, "rel"),
        "seeds_with_signal": decision["seeds_with_a_pair"],
        "wins": decision["seeds_c_better"],
        "seeds": [
            {"seed": row["seed"], "n_pairs": row["n_pairs"], "median_gain": row["median_gain"]}
            for row in rows
        ],
        "pairs": [
            {
                "seed": row["seed"],
                "step_reference": pair["step_reference"],
                "step_candidate": pair["step_candidate"],
                "rel_reference": pair["rel_reference"],
                "rel_candidate": pair["rel_candidate"],
                "rms_reference": pair["rms_reference"],
                "rms_candidate": pair["rms_candidate"],
                "gain": pair["gain"],
                "in_gain": pair["in_gain"],
            }
            for row in rows
            for pair in row["pairs"]
        ],
    }


def _summarize_grid(rows: list[dict]) -> dict:
    decision = _decide(rows, 0.0, 8)
    keys = ("rel_lens", "rel_nonlin", "cos", "med_shift")
    return {
        "decision": decision,
        "gain": _spread([row["median_gain"] for row in rows]),
        "wins": decision["seeds_c_better"],
        "seeds_with_signal": decision["seeds_with_a_pair"],
        "metrics": {key: _aggregate_metric(rows, key) for key in keys},
        "seeds": [
            {"seed": row["seed"], "n_pairs": row["n_pairs"], "median_gain": row["median_gain"]}
            for row in rows
        ],
    }


def _cap_pool(pairs: list[dict], point: str) -> dict:
    hits = 0
    probes = 0
    seen = set()
    for pair in pairs:
        for side in ("reference_probe", "candidate_probe"):
            probe = pair[side]
            key = id(probe)
            if key in seen:
                continue
            seen.add(key)
            cell = probe["grid2"][point]
            hits += int(cell["n_cap"])
            probes += int(cell["n_probes"])
    return {
        "n_cap": hits,
        "n_probes": probes,
        "fraction": float(hits / probes) if probes else None,
    }


def _support(decision: dict) -> bool:
    gain = decision.get("median_gain")
    return int(decision.get("seeds_c_better") or 0) >= 8 and gain is not None and float(gain) > 0


def _fact_line(name: str, decision: dict) -> str:
    wins = int(decision.get("seeds_c_better") or 0)
    seeds = int(decision.get("seeds_with_a_pair") or 0)
    gain = decision.get("median_gain")
    verdict = "держится" if _support(decision) else "не держится"
    return f"{name}: {verdict} ({wins}/{seeds} сидов с парой, медиана {_fmt(gain)})."


def build_facts(part1: list[dict], part2: list[dict], part3: list[dict]) -> list[str]:
    lines = [
        "Правило 8/10, зафиксированное до чтения знаков: эффект поддерживается, только если медианный выигрыш кандидата положителен и не меньше 8 из 10 сидов имеют выигрыш > 0. Выигрыш = (ошибка ref − ошибка cand) / ошибка ref. Меньшая ошибка у кандидата даёт положительный выигрыш.",
    ]
    lines.append("Гладкость против заморозки, выигрыш по rel_eval.")
    for block in part1:
        lines.append(_fact_line(block["name"], block["decision_eval"]))
        fd = block["decision_fd"]
        lines.append(
            f"  тот же набор пар по rel_fd (протокол matched.py): {fd['seeds_c_better']}/{fd['seeds_with_a_pair']}, медиана {_fmt(fd['median_gain'])}."
        )
    lines.append("Слои и направления, выигрыш по rel_l2. Ниже только клетки, где правило 8/10 выполняется. Остальные клетки — в таблице Части 2.")
    held = []
    n_cells = 0
    for block in part2:
        for layer in ("1", "2", "3"):
            for kind in DIRECTIONS:
                n_cells += 1
                cell = block["directions"][layer][kind]
                if _support(cell["decision"]):
                    held.append(_fact_line(f"{block['name']}, l={layer}, {kind}", cell["decision"]))
    lines.append(f"Клеток слой×направление: {n_cells}, из них проходят 8/10: {len(held)}.")
    lines.extend(held or ["Ни одна клетка слой×направление не проходит 8/10."])
    lines.append("Конечная амплитуда. Эффект линзы держится на точке сетки при том же правиле 8/10 по rel_err_lens.")
    for block in part3:
        for grid, points in (("Сетка 1 f", block["grid1"]), ("Сетка 2 target_da", block["grid2"])):
            ordered = list(points.items())
            held_points = [point for point, cell in ordered if _support(cell["decision"])]
            prefix = []
            for point, cell in ordered:
                if _support(cell["decision"]):
                    prefix.append(point)
                else:
                    break
            nonlin = []
            for point, cell in ordered:
                cand = cell["metrics"]["rel_nonlin"]["candidate"]
                lens = cell["metrics"]["rel_lens"]["candidate"]
                if not cand or not lens or lens["median"] in (None, 0):
                    continue
                if float(cand["median"]) >= 0.5 * float(lens["median"]):
                    nonlin.append(point)
            lines.append(
                f"{block['name']}, {grid}: 8/10 на {', '.join(held_points) or 'ни одной точке'}; "
                f"непрерывный префикс от начала сетки до {prefix[-1] if prefix else 'пустого'}. "
                f"Медиана rel_err_nonlin кандидата ≥ половины его rel_err_lens начиная с {', '.join(nonlin) or 'ни одной точки'}."
            )
    return lines


def _pair_name(reference: str, candidate: str, rank: int) -> str:
    return f"{reference}→{candidate} (r={rank})"


def _med(spread: dict | None) -> str:
    if not spread:
        return "—"
    return _fmt(spread["median"])


def _side(block: dict, key: str, side: str) -> str:
    return _fmt_spread(block["metrics"][key][side])


def render_report(payload: dict) -> str:
    checks = payload["checks"]
    contract = payload["contract"]
    lines = [
        "# Блок 2. Гладкая голова, слои, направления, конечный шаг",
        "",
        "Все новые чекпойнты и этот отчёт лежат в `runs/v4/block2`. `runs/v0`–`runs/v3` и `runs/v4/decomp` не перезаписывались. Устройство: CPU, FP32, `OMP_NUM_THREADS=4`. Голова S обучена схемой `configs/v3_matched_rank.toml`: 5000 шагов, чекпойнт каждые 250, те же сплиты (`data_seed=0`, 4096/512/128/512), AdamW, soft NLL, без штрафа Грама.",
        "",
        "Сопоставимая пара — ближайший чекпойнт референса по val MAE, допуск 5%, ничья оставляет более ранний шаг. Слабый сигнал (RMS < 1e-4) в выигрыш не входит. Внутри сида берётся медиана по парам, затем медиана, IQR и min–max по 10 сидам. Выигрыш = (ошибка ref − ошибка cand) / ошибка ref.",
        "",
        "`rel_eval = ||D − s_pred|| / ||D||` — ошибка штатного прогноза среднего якобиана. `rel_l2 = ||D − D_hat|| / ||D||`, где `D = <J^T y, δ>` и `D_hat = <J_bar^T y, δ>`. `J_bar` — float64-среднее по всей калибровке (256 строк, обе инструкции) и не видит тест. Позиция вмешательства: инструкция — токен 3; сдвиг объекта A — токен 1. Считывание действия всегда с токена 3. `N(u) = u`, как в Блоке 1.",
        "",
        "## 1. Проверки",
        "",
        f"- pytest: `{checks['pytest']}`.",
        f"- Воспроизведение `instr_swap` на слое l=2 против `rel_total` Блока 1: max |Δ| = {_fmt(checks['l2_reproduction_max'], 6)} на {checks['l2_reproduction_n']} руках (порог 1e-4, статус {'пройден' if checks['l2_reproduction_ok'] else 'не пройден'}).",
        f"- obj_shift: {contract['obj_shift']['rule']} Доля отрицательных шагов на 128 тестовых сценах и двух осях: {_fmt(contract['obj_shift']['flip_fraction'])} ({contract['obj_shift']['n_negative_steps']}/{contract['obj_shift']['n_coords']}).",
        f"- Сетка 2, доля проб с `alpha` у потолка `5 * rms(h_2)`: общая {_fmt(checks['cap_fraction'])} ({checks['cap_hits']}/{checks['cap_probes']}). По целевым сдвигам: "
        + ", ".join(f"{point} → {_fmt(cell['fraction'])}" for point, cell in checks["cap_by_target"].items())
        + ".",
        f"- `J_bar` считается только по калибровке: n_cal = {checks['n_cal']} на каждом проверенном чекпойнте.",
        f"- Случайные направления: {contract['n_random']} единичных вектора, seed {contract['random_seed']}, одни и те же для всех голов и сцен.",
        f"- Время: обучение S {_fmt(checks['train_sec'], 1)} с, весь прогон {_fmt(checks['elapsed_sec'], 1)} с. Чекпойнтов метрик: {checks['n_metric_checkpoints']}, зондов: {checks['n_probe_checkpoints']}.",
        "",
        "Дрейф кодов S — одна величина `||C − Ψ||_F / ||Ψ||_F`, где `C` и `Ψ` сложены по осям x и y, а `Ψ` — гладкий базис, скопированный в обе оси при инициализации. Рядом в скобках — среднее двух покомпонентных отношений из `code_drift()`.",
        "",
        "## 2. Часть 1. Голова S, r=6",
        "",
        "Заголовочный выигрыш считается по `rel_eval` на парах, отобранных протоколом matched.py (val MAE 5% и RMS конечной разности ≥ 1e-4). Рядом — выигрыш по `rel_fd`, той же величине, по которой Блок 1 сверялся с `matched.json`.",
        "",
        "| Пара | пар/сид | wins rel_eval | выигрыш rel_eval | wins rel_fd | выигрыш rel_fd | val MAE ref | val MAE cand | дрейф S |",
        "|---|---:|---:|---|---:|---|---|---|---|",
    ]
    for block in payload["part1"]:
        drift_side = "candidate" if block["candidate"] == "S" else "reference"
        drift = block["metrics"]["code_drift_frob"][drift_side]
        drift_mean = block["metrics"]["code_drift_mean"][drift_side]
        drift_cell = "—" if not drift else f"{_fmt(drift['median'])} ({_fmt(drift_mean['median']) if drift_mean else '—'})"
        lines.append(
            "| "
            + " | ".join(
                [
                    block["name"],
                    _fmt(block["pairs_per_seed"], 1),
                    f"{block['decision_eval']['seeds_c_better']}/10",
                    _fmt_spread(block["gain_eval"]),
                    f"{block['decision_fd']['seeds_c_better']}/10",
                    _fmt_spread(block["gain_fd"]),
                    _fmt_spread(block["val_reference"]),
                    _fmt_spread(block["val_candidate"]),
                    drift_cell,
                ]
            )
            + " |"
        )
    lines += [
        "",
        "H1b — относительная флуктуация ствола. H1a — `align_ratio = align_fluct / align_mean`. Меньшее значение у кандидата даёт wins. `sd_p(a)` — коэффициент вариации предсказательного std по сценам.",
        "",
        "| Пара | trunk_frob ref | trunk_frob cand | wins | trunk_dir ref | trunk_dir cand | wins | align_fluct ref | align_fluct cand | align_mean ref | align_mean cand | align_ratio ref | align_ratio cand | wins | sd_p CV ref | sd_p CV cand |",
        "|---|---|---|---:|---|---|---:|---|---|---|---|---|---|---:|---|---|",
    ]
    for block in payload["part1"]:
        def wins(key: str) -> str:
            return f"{block['metrics'][key]['wins_candidate_lower']}/10"

        lines.append(
            "| "
            + " | ".join(
                [
                    block["name"],
                    _side(block, "trunk_frob_rel", "reference"),
                    _side(block, "trunk_frob_rel", "candidate"),
                    wins("trunk_frob_rel"),
                    _side(block, "trunk_dir_rel", "reference"),
                    _side(block, "trunk_dir_rel", "candidate"),
                    wins("trunk_dir_rel"),
                    _med(block["metrics"]["align_fluct"]["reference"]),
                    _med(block["metrics"]["align_fluct"]["candidate"]),
                    _med(block["metrics"]["align_mean"]["reference"]),
                    _med(block["metrics"]["align_mean"]["candidate"]),
                    _med(block["metrics"]["align_ratio"]["reference"]),
                    _med(block["metrics"]["align_ratio"]["candidate"]),
                    wins("align_ratio"),
                    _med(block["metrics"]["sd_p_cv"]["reference"]),
                    _med(block["metrics"]["sd_p_cv"]["candidate"]),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Медианы `rel_eval` (ref / cand): "
        + "; ".join(
            f"{block['name']} {_med(block['metrics']['rel_eval']['reference'])} / {_med(block['metrics']['rel_eval']['candidate'])}"
            for block in payload["part1"]
        )
        + ".",
        "",
        "## 3. Часть 2. Слои и четыре направления",
        "",
        "128 тестовых сцен, оси действия x и y сложены в одну L2-норму. `instr_swap`: `δ = unit(h_l(B) − h_l(A))` на токене 3. `obj_shift`: два сдвига объекта A, `δ` на токене 1, якобиан из токена 1 в токен 3. `gram_dir`: `δ = unit(J_bar^T y)` отдельно по осям, `J_bar` только с калибровки. `random_unit`: 4 общих единичных вектора, сложенных вместе. Сид считается с сигналом, если хотя бы одна сопоставимая пара имеет RMS > 1e-4 на обеих руках.",
        "",
        "| Пара | l | направление | сиды с сигналом | wins | медиана | IQR | min–max | rel ref | rel cand |",
        "|---|---:|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for block in payload["part2"]:
        for layer in ("1", "2", "3"):
            for kind in DIRECTIONS:
                cell = block["directions"][layer][kind]
                gain = cell["gain"] or {}
                iqr = "—" if not gain else f"{_fmt(gain.get('q25'))}–{_fmt(gain.get('q75'))}"
                span = "—" if not gain else f"{_fmt(gain.get('min'))}–{_fmt(gain.get('max'))}"
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            block["name"],
                            layer,
                            kind,
                            f"{cell['seeds_with_signal']}/10",
                            f"{cell['wins']}/10",
                            _fmt(cell["decision"]["median_gain"]),
                            iqr,
                            span,
                            _med(cell["rel"]["reference"]),
                            _med(cell["rel"]["candidate"]),
                        ]
                    )
                    + " |"
                )
    lines += [
        "",
        "## 4. Часть 3. Конечные амплитуды, слой l=2, токен инструкции",
        "",
        "Истинный отклик — прямой проход блоков 3–4 и головы. `rel_err_lens = ||Δ_true − α D_hat|| / ||Δ_true||`, `rel_err_nonlin = ||Δ_true − α D|| / ||Δ_true||`, `cos` — косинус этих двух векторов (true и прогноз линзы). `med_shift` — медиана модулей компонент истинного сдвига; на Сетке 2 это модуль управляемой компоненты действия.",
        "",
        "Сетка 1. `α = f ||h_2(B) − h_2(A)||`, `δ = unit(h_2(B) − h_2(A))`. При f=1 токен инструкции заменяется целиком.",
        "",
        "| Пара | f | wins | выигрыш | lens ref | lens cand | nonlin ref | nonlin cand | cos ref | cos cand | shift ref | shift cand |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for block in payload["part3"]:
        for point, cell in block["grid1"].items():
            lines.append(_grid_row(block["name"], point, cell))
    lines += [
        "",
        "Сетка 2. `δ = unit(J_bar_2^T y)` по каждой оси. `α = target_da / max(|D_hat на этой оси|, 1e-6)`, потолок `α ≤ 5 rms(h_2)`, `rms = ||h_2||_2 / sqrt(d)`.",
        "",
        "| Пара | target | wins | выигрыш | lens ref | lens cand | nonlin ref | nonlin cand | cos ref | cos cand | shift ref | shift cand | cap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for block in payload["part3"]:
        for point, cell in block["grid2"].items():
            lines.append(_grid_row(block["name"], point, cell, block["cap"][point]["fraction"]))
    lines += ["", "## 5. Сухие факты", ""]
    lines.extend(f"- {line}" for line in payload["facts"])
    lines += [
        "",
        "Числа выше — медианы по сидам после медианы по парам внутри сида. Сырые пары лежат в `runs/v4/block2/block2_results.json`.",
        "",
    ]
    return "\n".join(lines)


def _grid_row(name: str, point: str, cell: dict, cap: float | None = None) -> str:
    metrics = cell["metrics"]

    def med(key: str, side: str) -> str:
        return _med(metrics[key][side])

    values = [
        name,
        point,
        f"{cell['wins']}/10",
        _fmt(cell["decision"]["median_gain"]),
        med("rel_lens", "reference"),
        med("rel_lens", "candidate"),
        med("rel_nonlin", "reference"),
        med("rel_nonlin", "candidate"),
        med("cos", "reference"),
        med("cos", "candidate"),
        med("med_shift", "reference"),
        med("med_shift", "candidate"),
    ]
    if cap is not None:
        values.append(_fmt(cap))
    return "| " + " | ".join(values) + " |"


def _strip_probe(probe: dict) -> dict:
    """Drop nothing: probes are already scalars. Kept as a stable copy point."""
    return probe


def run(cfg: dict, config_path: Path, pytest_status: str) -> dict:
    started = time.perf_counter()
    if cfg.get("torch_num_threads"):
        torch.set_num_threads(int(cfg["torch_num_threads"]))
    runs_root = Path(cfg["runs_root"])
    runs_s = Path(cfg["runs_dir"])
    out = assert_block2_dir(Path(cfg["out_dir"]))
    out.mkdir(parents=True, exist_ok=True)
    assert_block2_dir(runs_s)
    bench = out / "_bench"
    if bench.exists():
        import shutil

        shutil.rmtree(bench)
    device = torch.device(cfg["device"])
    train_started = time.perf_counter()
    training = train_smooth(cfg, runs_s)
    train_sec = time.perf_counter() - train_started

    anchor = run_dir_for(runs_s, "S", int(cfg["width"]), int(cfg["rank"]), int(cfg["steps"]), int(cfg["seeds"][0]), 0.0)
    _model, arm_cfg = load_frozen(anchor, device, anchor / "checkpoints" / f"step_{int(cfg['steps']):05d}.pt")
    bundles = _bundles_from(arm_cfg)
    scene_ids = select_scene_ids(bundles["test"], int(cfg["n_transport_scenes"]), int(cfg["scene_seed"]))
    shift_stats = object_shift_stats(
        bundles["test"], scene_ids, float(cfg["obj_shift"]), float(cfg["obj_shift_low"]), float(cfg["obj_shift_high"])
    )
    block1 = json.loads(Path(cfg["block1_json"]).read_text(encoding="utf-8"))

    metric_cache: dict = {}
    part1 = []
    part1_by_name = {}
    for spec in cfg["part1"]:
        reference, candidate, rank = str(spec[0]), str(spec[1]), int(spec[2])
        print(f"part1 {reference}->{candidate} r={rank}", flush=True)
        raw = run_part1(cfg, runs_root, runs_s, reference, candidate, rank, bundles, scene_ids, metric_cache, device)
        rows_fd = [{**row, "median_gain": row["median_gain_fd"]} for row in raw["seeds"]]
        name = _pair_name(reference, candidate, rank)
        block = {
            "name": name,
            "reference": reference,
            "candidate": candidate,
            "rank": rank,
            "seeds": [{key: value for key, value in row.items() if key != "pairs"} for row in raw["seeds"]],
            "pairs": [pair for row in raw["seeds"] for pair in row["pairs"]],
            "decision_eval": _decide(raw["seeds"], 0.0, 8),
            "decision_fd": _decide(rows_fd, 0.0, 8),
            "gain_eval": _spread([row["median_gain"] for row in raw["seeds"]]),
            "gain_fd": _spread([row["median_gain_fd"] for row in raw["seeds"]]),
            "val_reference": _val_spread(raw["seeds"], "val_reference"),
            "val_candidate": _val_spread(raw["seeds"], "val_candidate"),
            "metrics": {key: _aggregate_metric(raw["seeds"], key) for key in PART1_KEYS},
            "anomalies": _anomalies(raw["seeds"]),
            "pairs_per_seed": _median([row["n_pairs"] for row in raw["seeds"]]),
        }
        part1.append(block)
        part1_by_name[name] = raw

    probe_cache: dict = {}
    part2 = []
    part3 = []
    reproduction_gaps = []
    floor = float(cfg["signal_rms_floor"])
    part3_names = {_pair_name(str(spec[0]), str(spec[1]), int(spec[2])) for spec in cfg["part3"]}
    part3_probes: dict[str, dict] = {}
    for spec in cfg["part2"]:
        reference, candidate, rank = str(spec[0]), str(spec[1]), int(spec[2])
        name = _pair_name(reference, candidate, rank)
        print(f"part2 {name}", flush=True)
        pairs = comparable_pairs(cfg, runs_root, runs_s, reference, candidate, rank, part1_by_name, block1)
        enriched = []
        for pair in pairs:
            ref_probe = _cached_probe(probe_cache, pair["run_reference"], pair["weights_reference"], bundles, scene_ids, device, cfg)
            cand_probe = _cached_probe(probe_cache, pair["run_candidate"], pair["weights_candidate"], bundles, scene_ids, device, cfg)
            item = dict(pair)
            item["reference_probe"] = ref_probe
            item["candidate_probe"] = cand_probe
            enriched.append(item)
            if "rel_total_reference" in pair:
                for side, key in (("reference", "rel_total_reference"), ("candidate", "rel_total_candidate")):
                    got = item[f"{side}_probe"]["layers"]["2"]["instr_swap"]["rel"]
                    expected = float(pair[key])
                    gap = abs(float(got) - expected)
                    reproduction_gaps.append(gap)
                    if gap > 1e-4:
                        dump_json(
                            out / "block2_reproduction_failure.json",
                            {
                                "gap": gap,
                                "expected": expected,
                                "got": got,
                                "pair": name,
                                "side": side,
                                "seed": pair["seed"],
                                "step_reference": pair["step_reference"],
                                "step_candidate": pair["step_candidate"],
                            },
                        )
                        raise RuntimeError(f"l=2 instr_swap gap {gap} exceeds 1e-4 on {name} {side}")
        directions = {}
        for layer in cfg["layers"]:
            directions[str(int(layer))] = {}
            for kind in cfg["directions"]:
                rows = _direction_rows(enriched, int(layer), str(kind), floor)
                directions[str(int(layer))][str(kind)] = _summarize_direction(rows)
        part2.append({"name": name, "reference": reference, "candidate": candidate, "rank": rank, "n_pairs": len(enriched), "directions": directions})
        if name in part3_names:
            for pair in enriched:
                part3_probes[pair["weights_reference"]] = pair["reference_probe"]
                part3_probes[pair["weights_candidate"]] = pair["candidate_probe"]
            grid1 = {}
            grid2 = {}
            cap = {}
            for point in (f"{float(item):.2f}" for item in cfg["grid1_f"]):
                grid1[point] = _summarize_grid(_grid_rows(enriched, "grid1", point, floor))
            for point in (f"{float(item):.2f}" for item in cfg["grid2_da"]):
                grid2[point] = _summarize_grid(_grid_rows(enriched, "grid2", point, floor))
                cap[point] = _cap_pool(enriched, point)
            part3.append({"name": name, "reference": reference, "candidate": candidate, "rank": rank, "grid1": grid1, "grid2": grid2, "cap": cap})

    # Part 3 order follows the config, not the part-2 loop.
    order = {_pair_name(str(spec[0]), str(spec[1]), int(spec[2])): index for index, spec in enumerate(cfg["part3"])}
    part3.sort(key=lambda block: order[block["name"]])
    cap_hits = 0
    cap_probes = 0
    cap_by_target = {}
    for point in (f"{float(item):.2f}" for item in cfg["grid2_da"]):
        hits = 0
        probes = 0
        for probe in part3_probes.values():
            cell = probe["grid2"][point]
            hits += int(cell["n_cap"])
            probes += int(cell["n_probes"])
        cap_hits += hits
        cap_probes += probes
        cap_by_target[point] = {"n_cap": hits, "n_probes": probes, "fraction": float(hits / probes) if probes else None}
    n_cal_values = {int(item["n_cal"]) for item in probe_cache.values()}
    if n_cal_values != {len(bundles["calibration"])}:
        raise RuntimeError(f"calibration leak or empty probe: {n_cal_values}")
    facts = build_facts(part1, part2, part3)
    payload = {
        "protocol": (
            "Head S trained at r=6 for 5000 steps. Part 1 gain is on rel_eval over the matched.py pair set. "
            "Part 2 rel_l2 uses the exact identity split. J_bar is the calibration mean only."
        ),
        "command": "OMP_NUM_THREADS=4 python -m gram_vla.block2 --config configs/v4_block2.toml",
        "config": str(config_path),
        "environment": environment(cfg["device"]),
        "training": training,
        "contract": {
            "obj_shift": shift_stats,
            "random_seed": int(cfg["random_seed"]),
            "n_random": int(cfg["n_random"]),
            "alpha_cap_rms": float(cfg["alpha_cap_rms"]),
            "rms_definition": "||h_2[token 3]||_2 / sqrt(width)",
            "grid1_f": [float(item) for item in cfg["grid1_f"]],
            "grid2_da": [float(item) for item in cfg["grid2_da"]],
            "readout_token": INSTR,
            "object_token": OBJ_TOKEN,
            "j_bar": "float64 mean over the full calibration bundle; test rows are not included",
        },
        "checks": {
            "pytest": pytest_status,
            "l2_reproduction_ok": True,
            "l2_reproduction_max": float(max(reproduction_gaps) if reproduction_gaps else 0.0),
            "l2_reproduction_n": len(reproduction_gaps),
            "n_cal": len(bundles["calibration"]),
            "cap_fraction": float(cap_hits / cap_probes) if cap_probes else None,
            "cap_hits": int(cap_hits),
            "cap_probes": int(cap_probes),
            "cap_by_target": cap_by_target,
            "train_sec": train_sec,
            "elapsed_sec": time.perf_counter() - started,
            "n_metric_checkpoints": len(metric_cache),
            "n_probe_checkpoints": len(probe_cache),
        },
        "part1": part1,
        "part2": part2,
        "part3": part3,
        "facts": facts,
    }
    # Probes are shared by identity and would explode the JSON. Drop them from pairs
    # already summarized; Part 1 keeps scalar metrics.
    for block in payload["part1"]:
        for pair in block["pairs"]:
            pair.pop("candidate_probe", None)
            pair.pop("reference_probe", None)
    dump_json(out / "block2_results.json", payload)
    report = render_report(payload)
    (out / "block2_results_for_analysis.md").write_text(report, encoding="utf-8")
    failure = out / "block2_reproduction_failure.json"
    if failure.exists():
        failure.unlink()
    print(f"wrote {out / 'block2_results.json'}", flush=True)
    print(f"wrote {out / 'block2_results_for_analysis.md'}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train head S and run the Block 2 stress tests.")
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
