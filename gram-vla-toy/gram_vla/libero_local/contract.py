"""Frame/action checks. Thresholds come from the locked config, not from the outcome."""

from __future__ import annotations

import numpy as np

CONTINUOUS_AXES = 6
GRIPPER_AXIS = 6
POSITION_AXES = (0, 1, 2)


def _corr(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    left = left - left.mean()
    right = right - right.mean()
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(left, right) / denom)


def _residual_mse(command: np.ndarray, delta: np.ndarray) -> float:
    """Mean squared error of one positive scale per axis."""
    errors = []
    for axis in range(3):
        left = command[:, axis]
        right = delta[:, axis]
        scale = float(np.dot(left, right) / (np.dot(left, left) + 1e-12))
        errors.append(float(np.mean((right - scale * left) ** 2)))
    return float(np.mean(errors))


def position_alignment(
    state: np.ndarray,
    action: np.ndarray,
    episode: np.ndarray,
    frame: np.ndarray,
) -> dict:
    """Match the command to the translation on sharp changes.

    Smooth commands correlate with every neighbouring step, so the raw
    correlation cannot see a one-frame shift. The comparison uses frames
    where the command itself jumps, and three candidates: the step that
    arrives at the frame, the step that leaves it, and the step that leaves
    the next frame.
    """
    packs = {name: [] for name in ("previous", "same", "delayed")}
    for episode_id in np.unique(episode):
        rows = np.flatnonzero(episode == episode_id)
        order = rows[np.argsort(frame[rows], kind="mergesort")]
        if order.size < 4:
            continue
        command = action[order, :3]
        pose = state[order, :3]
        jump = np.linalg.norm(np.diff(command, axis=0), axis=1)
        interior = np.arange(1, order.size - 2)
        cutoff = float(np.quantile(jump, 0.9))
        chosen = interior[jump[interior - 1] >= cutoff]
        if chosen.size < 8:
            chosen = interior
        for index in chosen:
            packs["previous"].append((command[index], pose[index] - pose[index - 1]))
            packs["same"].append((command[index], pose[index + 1] - pose[index]))
            packs["delayed"].append((command[index], pose[index + 2] - pose[index + 1]))
    mse = {}
    corr = {}
    axis_corr = {}
    for name, pairs in packs.items():
        if not pairs:
            mse[name] = 1.0
            corr[name] = 0.0
            axis_corr[name] = {axis: 0.0 for axis in POSITION_AXES}
            continue
        left = np.stack([item[0] for item in pairs])
        right = np.stack([item[1] for item in pairs])
        mse[name] = _residual_mse(left, right)
        corr[name] = _corr(left, right)
        axis_corr[name] = {}
        for axis in POSITION_AXES:
            if float(left[:, axis].std()) < 1e-8:
                axis_corr[name][axis] = None
            else:
                axis_corr[name][axis] = _corr(left[:, axis], right[:, axis])
    timing = min(mse, key=mse.get)
    return {
        "timing": timing,
        "mse": mse,
        "corr": corr,
        "axis_corr": axis_corr,
        "n_sharp": int(len(packs["same"])),
    }


def gripper_report(
    state: np.ndarray,
    action: np.ndarray,
    episode: np.ndarray,
    frame: np.ndarray,
    horizon: int,
) -> dict:
    """Opening change after a gripper command, and how close commands are to ±1."""
    gripper = action[:, GRIPPER_AXIS]
    near = np.minimum(np.abs(gripper - 1.0), np.abs(gripper + 1.0)) < 0.05
    opening = np.abs(state[:, 6]) + np.abs(state[:, 7])
    sums = {1.0: [], -1.0: []}
    for episode_id in np.unique(episode):
        rows = np.flatnonzero(episode == episode_id)
        order = rows[np.argsort(frame[rows], kind="mergesort")]
        if order.size <= horizon + 1:
            continue
        open_now = opening[order]
        command = gripper[order]
        for index in range(1, order.size - horizon):
            previous = command[index - 1]
            current = command[index]
            if abs(abs(previous) - 1.0) > 0.05 or abs(abs(current) - 1.0) > 0.05:
                continue
            if abs(current - previous) < 0.5:
                continue
            change = open_now[index + horizon] - open_now[index]
            sums[float(np.sign(current))].append(np.asarray([change]))
    means = {}
    for sign, parts in sums.items():
        means[sign] = float(np.concatenate(parts).mean()) if parts else None
    rounded = np.round(gripper, 3)
    unique, counts = np.unique(rounded, return_counts=True)
    order = np.argsort(-counts)
    common = [
        {"value": float(unique[index]), "fraction": float(counts[index] / max(gripper.size, 1))}
        for index in order[:6]
    ]
    return {
        "binary_fraction": float(near.mean()) if gripper.size else 0.0,
        "min": float(gripper.min()) if gripper.size else None,
        "max": float(gripper.max()) if gripper.size else None,
        "common": common,
        "opening_change": means,
        "n": int(gripper.size),
    }


def decide(alignment: dict, gripper: dict, cfg: dict) -> dict:
    """Accept the contract only when every locked check passes."""
    timing = str(alignment["timing"])
    mse = alignment["mse"]
    ranked = sorted(mse, key=mse.get)
    best, second = ranked[0], ranked[1]
    if float(mse[second]) - float(mse[best]) <= 1e-18:
        gap = 0.0
    else:
        gap = 1.0 - float(mse[best]) / float(mse[second])
    active = [value for value in alignment["axis_corr"][timing].values() if value is not None]
    axes_ok = bool(active) and all(float(value) >= float(cfg["align_axis_min_corr"]) for value in active)
    position_ok = (
        timing == best
        and gap >= float(cfg["residual_gap"])
        and float(alignment["corr"][timing]) >= float(cfg["align_min_corr"])
        and axes_ok
    )
    binary_ok = float(gripper["binary_fraction"]) >= float(cfg["gripper_binary_fraction"])
    plus = gripper["opening_change"].get(1.0)
    minus = gripper["opening_change"].get(-1.0)
    margin = float(cfg["gripper_opening_margin"])
    if plus is None or minus is None or abs(plus - minus) < margin:
        sign = None
        sign_ok = False
    elif plus < minus:
        sign = 1.0
        sign_ok = True
    else:
        sign = -1.0
        sign_ok = True
    accepted = bool(position_ok and binary_ok and sign_ok)
    return {
        "accepted": accepted,
        "position_ok": bool(position_ok),
        "binary_ok": bool(binary_ok),
        "gripper_sign_is_close": sign if sign_ok else None,
        "timing": timing,
        "residual_gap": gap,
        "status": "accepted" if accepted else "blocked",
    }
