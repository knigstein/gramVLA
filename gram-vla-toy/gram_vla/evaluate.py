"""Policy metrics, Gram maps, and the transport check on a frozen checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

_CACHE = Path(__file__).resolve().parents[1] / ".cache"
(_CACHE / "matplotlib").mkdir(parents=True, exist_ok=True)
(_CACHE / "fontconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
from torch.nn.attention import SDPBackend, sdpa_kernel
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from .data import Bundle, ExampleDataset, generate_bundles, soft_nll
from .model import INSTR, TinyVLA, build_model

# Probes smaller than this are left out of the relative-error mean.
_SIGNAL_TAU = 1e-6
# Below this RMS the relative error is not a meaningful transport score.
_RMS_FLOOR = 1e-4
# Median relative gap between finite differences and VJP.
_VJP_AGREE = 0.05


@dataclass
class Transport:
    """Shared linear map from an intermediate direction to bin-logit slopes.

    ``rows_bar`` is ``W J_bar`` and ``rows_eye`` is ``W``. Local bin
    probabilities stay outside this object and are applied in ``predict``.
    """

    rows_bar: Tensor
    rows_eye: Tensor
    centers: Tensor

    def predict(self, probs: Tensor, action: Tensor, directions: Tensor, which: str) -> Tensor:
        rows = self.rows_bar if which == "bar" else self.rows_eye
        rows = rows.to(device=probs.device, dtype=probs.dtype)
        centers = self.centers.to(device=probs.device, dtype=probs.dtype)
        slopes = torch.einsum("abd,kd->abk", rows, directions)
        weight = probs * (centers.view(1, 1, -1) - action[:, :, None])
        return torch.einsum("abk,nab->nka", slopes, weight)


def policy_metrics(
    model: TinyVLA, bundle: Bundle, device: torch.device, batch_size: int
) -> dict[str, Tensor | float]:
    pred, logits, action, soft, scene_id, instr = predict_all(
        model, bundle, device, batch_size
    )
    forced, _, _, _, _, _ = predict_all(
        model, bundle, device, batch_size, instr_override=0
    )
    scene_ids, switch, scene_mae = _per_scene(pred, action, scene_id, instr)
    return {
        "mae": float((pred - action).abs().mean()),
        "nll": float(soft_nll(logits, soft)),
        "e_switch": float(switch.mean()),
        "mae_forced_a": float((forced - action).abs().mean()),
        "n_examples": int(pred.shape[0]),
        "n_scenes": int(scene_ids.shape[0]),
        "scene_id": scene_ids,
        "scene_mae": scene_mae,
        "scene_switch": switch,
    }


def predict_all(
    model: TinyVLA,
    bundle: Bundle,
    device: torch.device,
    batch_size: int,
    instr_override: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    loader = DataLoader(
        ExampleDataset(bundle), batch_size=batch_size, shuffle=False, num_workers=0
    )
    preds, logits_all, actions, softs, scenes, instrs = [], [], [], [], [], []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch in loader:
            xy = batch["xy"].to(device)
            instr = batch["instr"].to(device)
            if instr_override is not None:
                instr = torch.full_like(instr, instr_override)
            out = model(xy, instr)
            preds.append(out["action"].cpu())
            logits_all.append(out["logits"].cpu())
            actions.append(batch["action"])
            softs.append(batch["soft"])
            scenes.append(batch["scene_id"])
            instrs.append(batch["instr"])
    if was_training:
        model.train()
    return (
        torch.cat(preds),
        torch.cat(logits_all),
        torch.cat(actions),
        torch.cat(softs),
        torch.cat(scenes),
        torch.cat(instrs),
    )


def _per_scene(
    pred: Tensor, action: Tensor, scene_id: Tensor, instr: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    buckets: dict[int, dict[int, int]] = {}
    for index in range(scene_id.shape[0]):
        buckets.setdefault(int(scene_id[index]), {})[int(instr[index])] = index
    ids: list[int] = []
    switch: list[Tensor] = []
    mae: list[Tensor] = []
    for sid, pair in buckets.items():
        if 0 not in pair or 1 not in pair:
            continue
        left, right = pair[0], pair[1]
        delta_hat = pred[right] - pred[left]
        delta_star = action[right] - action[left]
        switch.append(torch.linalg.norm(delta_hat - delta_star))
        err_left = (pred[left] - action[left]).abs().mean()
        err_right = (pred[right] - action[right]).abs().mean()
        mae.append(0.5 * (err_left + err_right))
        ids.append(sid)
    if not ids:
        empty = torch.zeros(0)
        return torch.zeros(0, dtype=torch.long), empty, empty
    order = torch.argsort(torch.tensor(ids))
    return (
        torch.tensor(ids, dtype=torch.long)[order],
        torch.stack(switch)[order],
        torch.stack(mae)[order],
    )


def action_input_grad(model: TinyVLA, xy: Tensor, instr: Tensor) -> Tensor:
    """``∂ â / ∂ h_ℓ`` at the instruction position. Shape (N, 2, d).

    ``create_graph`` stays off: checkpoints are frozen and the pilot only
    needs the first derivative.
    """
    with torch.enable_grad():
        hidden = model.forward_to(xy, instr).detach().requires_grad_(True)
        action = model.forward_from(hidden)["action"]
        grads = []
        for axis in range(2):
            retain = axis == 0
            grad = torch.autograd.grad(
                action[:, axis].sum(),
                hidden,
                retain_graph=retain,
                create_graph=False,
            )[0]
            grads.append(grad[:, INSTR, :])
    return torch.stack(grads, dim=1)


def measured_response(
    model: TinyVLA, xy: Tensor, instr: Tensor, directions: Tensor, eps: float
) -> Tensor:
    """Central difference of both action axes. Shape (N, K, 2)."""
    hidden = model.forward_to(xy, instr).detach()
    samples = []
    with torch.no_grad():
        for direction in directions:
            plus = _shift(hidden, direction, eps)
            minus = _shift(hidden, direction, -eps)
            action_plus = model.forward_from(plus)["action"]
            action_minus = model.forward_from(minus)["action"]
            samples.append((action_plus - action_minus) / (2.0 * eps))
    return torch.stack(samples, dim=1)


def _shift(hidden: Tensor, direction: Tensor, scale: float) -> Tensor:
    shifted = hidden.clone()
    shifted[:, INSTR, :] = shifted[:, INSTR, :] + scale * direction
    return shifted


def per_example_logit_rows(model: TinyVLA, xy: Tensor, instr: Tensor) -> Tensor:
    """``W J_n`` for each example. Shape (N, 2, n_bins, d)."""
    with torch.enable_grad():
        hidden = model.forward_to(xy, instr).detach().requires_grad_(True)
        final = model.forward_tail(hidden)[:, INSTR, :]
        if model.head_type in {"A", "L"}:
            return _dense_rows(model, hidden, final)
        return _factor_rows(model, hidden, final)


def _dense_rows(model: TinyVLA, hidden: Tensor, final: Tensor) -> Tensor:
    weight_x, weight_y = model.logit_maps()
    weights = torch.stack((weight_x, weight_y), dim=0).to(dtype=torch.float64)
    n, width = final.shape
    acc = torch.zeros(n, 2, weight_x.shape[0], width, dtype=torch.float64, device=final.device)
    for feature in range(width):
        grad = torch.autograd.grad(
            final[:, feature].sum(),
            hidden,
            retain_graph=True,
            create_graph=False,
        )[0][:, INSTR, :]
        column = weights[:, :, feature].view(1, 2, -1, 1)
        acc = acc + column * grad.to(dtype=torch.float64).view(n, 1, 1, width)
    return acc.to(dtype=final.dtype)


def _factor_rows(model: TinyVLA, hidden: Tensor, final: Tensor) -> Tensor:
    """Contract ``P^T J`` only. The full ``d × d`` Jacobian is not formed."""
    codes = model.factor_codes()
    factors = []
    for basis in (model.P_x, model.P_y):
        rows = []
        for column in range(basis.shape[1]):
            grad = torch.autograd.grad(
                (final * basis[:, column]).sum(),
                hidden,
                retain_graph=True,
                create_graph=False,
            )[0][:, INSTR, :]
            rows.append(grad)
        factors.append(torch.stack(rows, dim=1))
    factor = torch.stack(factors, dim=1)
    return torch.einsum("abr,nard->nabd", codes, factor)


def estimate_transport(
    model: TinyVLA, bundle: Bundle, device: torch.device, batch_size: int
) -> Transport:
    row_sum: Tensor | None = None
    count = 0
    loader = DataLoader(
        ExampleDataset(bundle), batch_size=batch_size, shuffle=False, num_workers=0
    )
    for batch in loader:
        xy = batch["xy"].to(device)
        instr = batch["instr"].to(device)
        rows = per_example_logit_rows(model, xy, instr)
        batch_sum = rows.sum(dim=0)
        row_sum = batch_sum if row_sum is None else row_sum + batch_sum
        count += int(xy.shape[0])
    if row_sum is None or count == 0:
        raise RuntimeError("calibration split is empty")
    weight_x, weight_y = model.logit_maps()
    return Transport(
        rows_bar=(row_sum / count).detach().cpu(),
        rows_eye=torch.stack((weight_x, weight_y), dim=0).detach().cpu(),
        centers=model.centers.detach().cpu(),
    )


def select_epsilon(
    model: TinyVLA,
    bundle: Bundle,
    directions: Tensor,
    device: torch.device,
    epsilons: list[float],
    subset: int,
) -> tuple[float, bool, list[dict[str, float]]]:
    take = min(subset, int(bundle.xy.shape[0]))
    xy = bundle.xy[:take].to(device)
    instr = bundle.instr[:take].to(device)
    probe = directions[: min(2, directions.shape[0])]
    vjp = torch.einsum("nad,kd->nka", action_input_grad(model, xy, instr), probe)
    sweep = []
    best: dict[str, float] | None = None
    for eps in epsilons:
        finite = measured_response(model, xy, instr, probe, float(eps))
        gap = (finite - vjp).abs()
        rel = gap / vjp.abs().clamp_min(1e-8)
        record = {
            "eps": float(eps),
            "median_rel": float(rel.median()),
            "median_abs": float(gap.median()),
        }
        sweep.append(record)
        if best is None or record["median_rel"] < best["median_rel"]:
            best = record
    assert best is not None
    return best["eps"], best["median_rel"] < _VJP_AGREE, sweep


def make_directions(width: int, n_directions: int, seed: int, dtype: torch.dtype) -> Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    directions = torch.randn(n_directions, width, generator=generator, dtype=torch.float32)
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return directions.to(dtype=dtype)


def select_scene_ids(bundle: Bundle, n_scenes: int, seed: int) -> np.ndarray:
    ids = torch.unique(bundle.scene_id).numpy()
    rng = np.random.default_rng(seed)
    take = min(int(n_scenes), int(ids.shape[0]))
    chosen = rng.choice(ids, size=take, replace=False)
    return np.sort(chosen)


def response_on_scenes(
    model: TinyVLA,
    bundle: Bundle,
    scene_ids: np.ndarray,
    directions: Tensor,
    transport: Transport,
    eps: float,
    device: torch.device,
    batch_size: int,
) -> dict[str, np.ndarray]:
    mask = torch.isin(bundle.scene_id, torch.tensor(scene_ids, dtype=torch.long))
    index = torch.where(mask)[0]
    measured_parts = []
    vjp_parts = []
    pred_parts = []
    eye_parts = []
    scene_parts = []
    for start in range(0, int(index.shape[0]), batch_size):
        rows = index[start : start + batch_size]
        xy = bundle.xy[rows].to(device)
        instr = bundle.instr[rows].to(device)
        directions = directions.to(device)
        measured = measured_response(model, xy, instr, directions, eps)
        grads = action_input_grad(model, xy, instr)
        vjp = torch.einsum("nad,kd->nka", grads, directions)
        with torch.no_grad():
            out = model.forward_from(model.forward_to(xy, instr))
            # Local probabilities, shared transport. The error is the cost of
            # replacing J_c by the calibration average, not of a second bin head.
            predicted = transport.predict(out["probs"], out["action"], directions, "bar")
            identity = transport.predict(out["probs"], out["action"], directions, "eye")
        n, k, _ = measured.shape
        measured_parts.append(measured.reshape(n * k, 2).cpu())
        vjp_parts.append(vjp.reshape(n * k, 2).cpu())
        pred_parts.append(predicted.reshape(n * k, 2).cpu())
        eye_parts.append(identity.reshape(n * k, 2).cpu())
        scene_parts.append(bundle.scene_id[rows].repeat_interleave(k))
    return {
        "scene_id": torch.cat(scene_parts).numpy(),
        "measured": torch.cat(measured_parts).numpy(),
        "vjp": torch.cat(vjp_parts).numpy(),
        "predicted": torch.cat(pred_parts).numpy(),
        "identity": torch.cat(eye_parts).numpy(),
    }


def summarize_response(
    measured: np.ndarray, predicted: np.ndarray, tau: float = _SIGNAL_TAU
) -> dict[str, float | int | None]:
    diff = predicted - measured
    num = np.linalg.norm(diff, axis=-1)
    den = np.linalg.norm(measured, axis=-1)
    mask = den > tau
    relative = float((num[mask] / den[mask]).mean()) if bool(mask.any()) else None
    rmse = float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))
    rms = float(np.sqrt(np.mean(np.sum(measured * measured, axis=-1))))
    corr = _corr(measured.reshape(-1), predicted.reshape(-1))
    return {
        "normalized_error": relative,
        "rmse": rmse,
        "rms": rms,
        "correlation": corr,
        "n_probes": int(measured.shape[0]),
        "n_relative": int(mask.sum()),
    }


def _corr(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.size < 2:
        return None
    left = left - left.mean()
    right = right - right.mean()
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom < 1e-12:
        return None
    return float(np.dot(left, right) / denom)


def cosine_blocks(xx: Tensor, yy: Tensor, xy: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    scale_x = torch.sqrt(torch.diagonal(xx).clamp_min(1e-12))
    scale_y = torch.sqrt(torch.diagonal(yy).clamp_min(1e-12))
    cos_xx = xx / (scale_x[:, None] * scale_x[None, :])
    cos_yy = yy / (scale_y[:, None] * scale_y[None, :])
    cos_xy = xy / (scale_x[:, None] * scale_y[None, :])
    return cos_xx, cos_yy, cos_xy


def measured_response_per_example(
    model: TinyVLA, xy: Tensor, instr: Tensor, direction: Tensor, eps: float
) -> Tensor:
    """Central difference for a separate unit direction per example. Shape (N, 2)."""
    hidden = model.forward_to(xy, instr).detach()
    plus = hidden.clone()
    minus = hidden.clone()
    plus[:, INSTR, :] = plus[:, INSTR, :] + eps * direction
    minus[:, INSTR, :] = minus[:, INSTR, :] - eps * direction
    with torch.no_grad():
        action_plus = model.forward_from(plus)["action"]
        action_minus = model.forward_from(minus)["action"]
    return (action_plus - action_minus) / (2.0 * eps)


def predict_per_example(
    transport: Transport, probs: Tensor, action: Tensor, direction: Tensor, which: str
) -> Tensor:
    """Mean-J prediction for one direction per example. Shape (N, 2)."""
    rows = transport.rows_bar if which == "bar" else transport.rows_eye
    rows = rows.to(device=probs.device, dtype=probs.dtype)
    centers = transport.centers.to(device=probs.device, dtype=probs.dtype)
    projected = torch.einsum("abd,nd->nab", rows, direction)
    weight = probs * (centers.view(1, 1, -1) - action[:, :, None])
    return (weight * projected).sum(dim=-1)


def paired_instruction_probes(
    model: TinyVLA,
    bundle: Bundle,
    scene_ids: np.ndarray,
    transport: Transport,
    eps: float,
    device: torch.device,
    batch_size: int,
) -> dict[str, np.ndarray]:
    """Derivative and finite step along h(instruction B) - h(instruction A)."""
    chosen = {int(scene) for scene in scene_ids}
    buckets: dict[int, dict[int, int]] = {}
    for index in range(len(bundle)):
        scene = int(bundle.scene_id[index])
        if scene in chosen:
            buckets.setdefault(scene, {})[int(bundle.instr[index])] = index
    scenes = [scene for scene, pair in buckets.items() if 0 in pair and 1 in pair]
    measured, predicted, finite, switch, ids = [], [], [], [], []
    for start in range(0, len(scenes), batch_size):
        chunk = scenes[start : start + batch_size]
        index_a = torch.tensor([buckets[scene][0] for scene in chunk], dtype=torch.long)
        index_b = torch.tensor([buckets[scene][1] for scene in chunk], dtype=torch.long)
        xy_a = bundle.xy[index_a].to(device)
        xy_b = bundle.xy[index_b].to(device)
        instr_a = bundle.instr[index_a].to(device)
        instr_b = bundle.instr[index_b].to(device)
        with torch.no_grad():
            hidden_a = model.forward_to(xy_a, instr_a)
            hidden_b = model.forward_to(xy_b, instr_b)
            state_a = hidden_a[:, INSTR, :]
            state_b = hidden_b[:, INSTR, :]
            delta = state_b - state_a
            direction = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out_a = model.forward_from(hidden_a)
            out_b = model.forward_from(hidden_b)
            swapped = hidden_a.clone()
            swapped[:, INSTR, :] = state_b
            action_swap = model.forward_from(swapped)["action"]
        local = measured_response_per_example(model, xy_a, instr_a, direction, eps)
        forecast = predict_per_example(transport, out_a["probs"], out_a["action"], direction, "bar")
        measured.append(local.cpu())
        predicted.append(forecast.cpu())
        finite.append((action_swap - out_a["action"]).cpu())
        switch.append((out_b["action"] - out_a["action"]).cpu())
        ids.append(torch.tensor(chunk, dtype=torch.long))
    return {
        "scene_id": torch.cat(ids).numpy(),
        "measured": torch.cat(measured).numpy(),
        "predicted": torch.cat(predicted).numpy(),
        "finite": torch.cat(finite).numpy(),
        "switch": torch.cat(switch).numpy(),
    }


def _alignment(left: np.ndarray, right: np.ndarray) -> dict[str, float | None]:
    left_n = np.linalg.norm(left, axis=-1)
    right_n = np.linalg.norm(right, axis=-1)
    denom = left_n * right_n
    mask = denom > 1e-8
    cosine = float(np.mean(np.sum(left[mask] * right[mask], axis=-1) / denom[mask])) if bool(mask.any()) else None
    ratio = float(np.mean(left_n[right_n > 1e-8] / right_n[right_n > 1e-8])) if bool((right_n > 1e-8).any()) else None
    return {"cosine": cosine, "norm_ratio": ratio}


def context_gram_report(
    model: TinyVLA,
    bundle: Bundle,
    scene_ids: np.ndarray,
    device: torch.device,
    batch_size: int,
    limit: int = 32,
) -> dict[str, float | int]:
    """Per-context transported rank and cross-block, next to the averaged operator."""
    chosen = np.sort(np.unique(scene_ids))[:limit]
    mask = torch.isin(bundle.scene_id, torch.tensor(chosen, dtype=torch.long))
    index = torch.where(mask)[0]
    chunks = []
    for start in range(0, int(index.shape[0]), batch_size):
        rows = index[start : start + batch_size]
        chunks.append(
            per_example_logit_rows(
                model, bundle.xy[rows].to(device), bundle.instr[rows].to(device)
            ).detach().cpu()
        )
    rows = torch.cat(chunks, dim=0)
    stacked = rows.flatten(1, 2)
    per_rank = _participation_rank(stacked)
    per_cross = torch.linalg.matrix_norm(torch.einsum("nbd,ncd->nbc", rows[:, 0], rows[:, 1]), ord="fro")
    average = rows.mean(dim=0)
    average_rank = float(_participation_rank(average.flatten(0, 1).unsqueeze(0))[0])
    average_cross = float(torch.linalg.matrix_norm(average[0] @ average[1].T, ord="fro"))
    return {
        "n_contexts": int(rows.shape[0]),
        "per_context_rank_median": float(per_rank.median()),
        "per_context_rank_mean": float(per_rank.mean()),
        "average_operator_rank": average_rank,
        "per_context_cross_fro_median": float(per_cross.median()),
        "per_context_cross_fro_mean": float(per_cross.mean()),
        "average_operator_cross_fro": average_cross,
    }


def _participation_rank(matrix: Tensor) -> Tensor:
    singular = torch.linalg.svdvals(matrix)
    energy = singular.square()
    total = energy.sum(dim=-1).clamp_min(1e-12)
    return total.square() / energy.square().sum(dim=-1).clamp_min(1e-12)


def transported_cross_penalty(model: TinyVLA, xy: Tensor, instr: Tensor) -> Tensor:
    """Mean squared Frobenius norm of each example's transported cross Gram.

    The early blocks are detached. Gradients flow into the tail and the codes,
    and the Jacobian is kept in the graph so the penalty can train them.
    """
    if model.head_type == "A":
        raise RuntimeError("the level-2 penalty is defined for factor heads")
    # CPU flash attention has no second derivative. The math kernel does.
    with sdpa_kernel(SDPBackend.MATH):
        hidden = model.forward_to(xy, instr).detach().requires_grad_(True)
        final = model.forward_tail(hidden)[:, INSTR, :]
        codes = model.factor_codes()
        factors = []
        for basis in (model.P_x, model.P_y):
            columns = []
            for column in range(basis.shape[1]):
                grad = torch.autograd.grad(
                    (final * basis[:, column]).sum(),
                    hidden,
                    retain_graph=True,
                    create_graph=True,
                )[0][:, INSTR, :]
                columns.append(grad)
            factors.append(torch.stack(columns, dim=1))
    mapped_x = torch.einsum("br,nrd->nbd", codes[0], factors[0])
    mapped_y = torch.einsum("br,nrd->nbd", codes[1], factors[1])
    cross = torch.einsum("nbd,ncd->nbc", mapped_x, mapped_y)
    return cross.square().sum(dim=(1, 2)).mean()


def grams_from_rows(rows: Tensor) -> dict[str, Tensor]:
    return {
        "xx": rows[0] @ rows[0].T,
        "yy": rows[1] @ rows[1].T,
        "xy": rows[0] @ rows[1].T,
    }


def _relative_fro(actual: Tensor, target: Tensor) -> float:
    denom = torch.linalg.norm(target).clamp_min(1e-12)
    return float(torch.linalg.norm(actual - target) / denom)


def geometry_report(model: TinyVLA, transport: Transport) -> dict[str, float | None]:
    output = model.output_grams()
    transported = grams_from_rows(transport.rows_bar.to(dtype=output["xx"].dtype))
    cross_out = float(output["xy"].abs().max())
    cross_moved = float(transported["xy"].abs().max())
    target = model.target_output_gram()
    output_error = None
    transported_error = None
    if target is not None:
        target_cos = cosine_blocks(target, target, torch.zeros_like(target))[0]
        output_error = _axis_cosine_error(output, target_cos)
        transported_error = _axis_cosine_error(transported, target_cos)
    return {
        "output_cosine_error": output_error,
        "transported_cosine_error": transported_error,
        "output_cross_absmax": cross_out,
        "transported_cross_absmax": cross_moved,
        "code_drift": model.code_drift(),
        "output": {key: value.detach().cpu() for key, value in output.items()},
        "transported": {key: value.detach().cpu() for key, value in transported.items()},
    }


def _axis_cosine_error(grams: dict[str, Tensor], target_cos: Tensor) -> float:
    errors = []
    for key in ("xx", "yy"):
        cos, _, _ = cosine_blocks(grams[key], grams[key], torch.zeros_like(grams[key]))
        errors.append(_relative_fro(cos, target_cos.to(dtype=cos.dtype)))
    return float(sum(errors) / len(errors))


def plot_grams(grams: dict[str, Tensor], path: Path, title: str) -> None:
    cos_xx, cos_yy, cos_xy = cosine_blocks(grams["xx"], grams["yy"], grams["xy"])
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1))
    for ax, matrix, name in zip(
        axes, (cos_xx, cos_yy, cos_xy), ("axis x", "axis y", "cross xy"), strict=True
    ):
        image = ax.imshow(
            matrix.detach().cpu().numpy(),
            vmin=-1,
            vmax=1,
            cmap="coolwarm",
            interpolation="nearest",
        )
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_response(measured: np.ndarray, predicted: np.ndarray, identity: np.ndarray, path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6))
    _scatter(axes[0], measured, predicted, "predicted by mean J")
    _scatter(axes[1], measured, identity, "predicted by J = I")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _scatter(ax: plt.Axes, measured: np.ndarray, predicted: np.ndarray, ylabel: str) -> None:
    left = measured.reshape(-1)
    right = predicted.reshape(-1)
    ax.scatter(left, right, s=8, c="black", alpha=0.45, linewidths=0)
    limit = float(max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6))
    ax.plot([-limit, limit], [-limit, limit], color="0.6", lw=1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("measured response")
    ax.set_ylabel(ylabel)


def plot_overlaid_curves(curves: dict[str, dict[str, np.ndarray]], path: Path) -> None:
    """Median validation MAE across seeds, with the seed min and max."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for label, curve in curves.items():
        steps = curve["steps"]
        median = curve["median"]
        ax.plot(steps, median, label=label, lw=1.5)
        ax.fill_between(steps, curve["low"], curve["high"], alpha=0.15)
    ax.set_xlabel("step")
    ax.set_ylabel("validation MAE")
    ax.set_title("A and C learning curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_learning_curve(rows: list[dict], path: Path) -> None:
    steps = [row["step"] for row in rows]
    loss = [row["train_loss"] for row in rows]
    val_steps = [row["step"] for row in rows if row["val_mae"] is not None]
    val_mae = [row["val_mae"] for row in rows if row["val_mae"] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    axes[0].plot(steps, loss, color="black", lw=1)
    axes[0].set_title("Train soft NLL")
    axes[0].set_xlabel("step")
    axes[1].plot(val_steps, val_mae, marker="o", color="black")
    axes[1].set_title("Validation MAE")
    axes[1].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def dump_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, str):
        return value
    if value is None:
        return None
    raise TypeError(f"cannot encode {type(value)}")


def load_checkpoint(
    run_dir: Path, device: torch.device, weights: Path | None = None
) -> tuple[TinyVLA, dict]:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("task_mode") == "axes":
        from .axes import build_axes_model

        model = build_axes_model(cfg, seed=int(cfg["seed"]))
    else:
        model = build_model(cfg, seed=int(cfg["seed"]))
    path = weights if weights is not None else run_dir / "checkpoint.pt"
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    # Historical checkpoints stored the full Fourier table. The saved rows
    # and their scaling take precedence over the constructor's defaults.
    if isinstance(model, TinyVLA) and "psi" in state and state["psi"].shape != model.psi.shape:
        saved_psi = state["psi"]
        if saved_psi.ndim != 2 or saved_psi.shape[0] != model.psi.shape[0] or saved_psi.shape[1] < model.rank:
            raise RuntimeError(f"checkpoint psi {tuple(saved_psi.shape)} cannot serve rank {model.rank}")
        model.register_buffer("psi", saved_psi.detach().to(dtype=model.psi.dtype).contiguous())
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, cfg


def evaluate_run(run_dir: Path, device_name: str | None = None) -> dict:
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"missing {cfg_path}")
    preview = json.loads(cfg_path.read_text(encoding="utf-8"))
    device = torch.device(device_name or preview.get("device", "cpu"))
    model, cfg = load_checkpoint(run_dir, device)
    bundles = generate_bundles(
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
    batch_size = int(cfg["batch_size"])
    policy = policy_metrics(model, bundles["test"], device, batch_size)
    directions = make_directions(
        int(cfg["width"]), int(cfg["n_directions"]), int(cfg["seed"]), next(model.parameters()).dtype
    )
    eps, sweep_agree, sweep = select_epsilon(
        model,
        bundles["calibration"],
        directions.to(device),
        device,
        [float(item) for item in cfg["epsilons"]],
        subset=min(16, len(bundles["calibration"])),
    )
    transport = estimate_transport(model, bundles["calibration"], device, batch_size)
    scene_ids = select_scene_ids(
        bundles["test"], int(cfg["n_test_scenes_eval"]), int(cfg["seed"])
    )
    probes = response_on_scenes(
        model,
        bundles["test"],
        scene_ids,
        directions,
        transport,
        eps,
        device,
        batch_size,
    )
    paired = paired_instruction_probes(
        model, bundles["test"], scene_ids, transport, eps, device, batch_size
    )
    contexts = context_gram_report(
        model, bundles["test"], scene_ids, device, batch_size
    )
    bar = summarize_response(probes["measured"], probes["predicted"])
    paired_bar = summarize_response(paired["measured"], paired["predicted"])
    paired_align = _alignment(paired["finite"], paired["switch"])
    eye = summarize_response(probes["measured"], probes["identity"])
    zero = summarize_response(probes["measured"], np.zeros_like(probes["measured"]))
    fd_gap = np.abs(probes["measured"] - probes["vjp"])
    fd_rel = fd_gap / np.maximum(np.abs(probes["vjp"]), 1e-8)
    fd_median = float(np.median(fd_rel))
    signal_ok = bar["rms"] is not None and float(bar["rms"]) >= _RMS_FLOOR
    interpret = bool(sweep_agree and fd_median < _VJP_AGREE and signal_ok and bar["normalized_error"] is not None)
    geometry = geometry_report(model, transport)
    plot_grams(
        geometry["output"],
        run_dir / "gram_output.png",
        f"output cosine Gram  {cfg['head']}-d{cfg['width']}-seed{cfg['seed']}",
    )
    plot_grams(
        geometry["transported"],
        run_dir / "gram_transported.png",
        f"transported cosine Gram  {cfg['head']}-d{cfg['width']}-seed{cfg['seed']}",
    )
    plot_response(
        probes["measured"],
        probes["predicted"],
        probes["identity"],
        run_dir / "response_scatter.png",
        f"response  eps={eps:g}  interpret={interpret}",
    )
    np.savez(
        run_dir / "eval_arrays.npz",
        policy_scene_id=policy["scene_id"].numpy(),
        policy_mae=policy["scene_mae"].numpy(),
        policy_switch=policy["scene_switch"].numpy(),
        response_scene_id=probes["scene_id"],
        response_measured=probes["measured"],
        response_predicted=probes["predicted"],
        response_identity=probes["identity"],
        gram_output_xx=geometry["output"]["xx"].numpy(),
        gram_output_yy=geometry["output"]["yy"].numpy(),
        gram_output_xy=geometry["output"]["xy"].numpy(),
        gram_transported_xx=geometry["transported"]["xx"].numpy(),
        gram_transported_yy=geometry["transported"]["yy"].numpy(),
        gram_transported_xy=geometry["transported"]["xy"].numpy(),
        paired_scene_id=paired["scene_id"],
        paired_measured=paired["measured"],
        paired_predicted=paired["predicted"],
        paired_finite=paired["finite"],
        paired_switch=paired["switch"],
    )
    metrics = {
        "head": cfg["head"],
        "width": int(cfg["width"]),
        "seed": int(cfg["seed"]),
        "rank": int(cfg["rank"]),
        "steps": int(cfg["steps"]),
        "gram_penalty": float(cfg.get("gram_penalty") or 0.0),
        "test": {
            "mae": policy["mae"],
            "nll": policy["nll"],
            "e_switch": policy["e_switch"],
            "mae_forced_a": policy["mae_forced_a"],
            "n_examples": policy["n_examples"],
            "n_scenes": policy["n_scenes"],
        },
        "response": {
            "eps": eps,
            "epsilon_sweep": sweep,
            "sweep_agree": sweep_agree,
            "vjp_fd_median_rel": fd_median,
            "vjp_fd_agree": fd_median < _VJP_AGREE,
            "signal_rms": bar["rms"],
            "signal_ok": signal_ok,
            "interpret": interpret,
            "normalized_error": bar["normalized_error"],
            "normalized_error_identity": eye["normalized_error"],
            "normalized_error_zero": zero["normalized_error"],
            "rmse": bar["rmse"],
            "rmse_identity": eye["rmse"],
            "rmse_zero": zero["rmse"],
            "correlation": bar["correlation"],
            "n_probes": bar["n_probes"],
            "n_relative": bar["n_relative"],
            "n_scenes": int(scene_ids.shape[0]),
            "n_directions": int(directions.shape[0]),
            "paired": {
                "normalized_error": paired_bar["normalized_error"],
                "rmse": paired_bar["rmse"],
                "rms": paired_bar["rms"],
                "finite_cosine": paired_align["cosine"],
                "finite_norm_ratio": paired_align["norm_ratio"],
                "n_scenes": int(paired["scene_id"].shape[0]),
            },
        },
        "context_grams": contexts,
        "geometry": {
            "output_cosine_error": geometry["output_cosine_error"],
            "transported_cosine_error": geometry["transported_cosine_error"],
            "output_cross_absmax": geometry["output_cross_absmax"],
            "transported_cross_absmax": geometry["transported_cross_absmax"],
            "code_drift": geometry["code_drift"],
        },
    }
    dump_json(run_dir / "eval_metrics.json", metrics)
    _print_eval(metrics)
    return metrics


def _print_eval(metrics: dict) -> None:
    test = metrics["test"]
    response = metrics["response"]
    geometry = metrics["geometry"]
    print(
        f"test MAE {test['mae']:.4f}  NLL {test['nll']:.4f}  "
        f"E_switch {test['e_switch']:.4f}  MAE|instr=A {test['mae_forced_a']:.4f}"
    )
    rel = response["normalized_error"]
    rel_text = "n/a" if rel is None else f"{rel:.4f}"
    print(
        f"response eps {response['eps']:g}  rel {rel_text}  "
        f"RMSE {response['rmse']:.4f}  RMS {response['signal_rms']:.4f}  "
        f"RMSE_I {response['rmse_identity']:.4f}  interpret {response['interpret']}"
    )
    paired = response.get("paired") or {}
    paired_rel = paired.get("normalized_error")
    paired_text = "n/a" if paired_rel is None else f"{paired_rel:.4f}"
    print(
        f"paired rel {paired_text}  finite cosine {paired.get('finite_cosine')}  "
        f"context rank {metrics.get('context_grams', {}).get('per_context_rank_median')}"
    )
    print(
        "cosine preservation "
        f"output {geometry['output_cosine_error']}  "
        f"transported {geometry['transported_cosine_error']}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate one frozen Gram-VLA arm.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    evaluate_run(Path(args.run_dir), args.device)


if __name__ == "__main__":
    main()
