"""Pair frozen arms by seed and width and apply the v0 decision thresholds.

The thresholds decide whether a second iteration is worth running. They are
not a significance test. Scene bootstrap intervals describe one trained arm;
seeds stay separate.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .evaluate import plot_overlaid_curves

# Decision rules from the plan. H1/H2/H4 are read at width 64.
H1_MAE_GAIN = 0.05
H1_SWITCH_WORSE = 0.05
H2_REL_GAIN = 0.10
H2_RMS_RATIO = 0.80
H4_MAE_GAP = 0.05
MIN_SEEDS = 3
V1_SEEDS = 10

PROTOCOL_FIELDS = (
    "steps",
    "n_train",
    "n_val",
    "n_cal",
    "n_test",
    "batch_size",
    "lr",
    "weight_decay",
    "rank",
    "data_seed",
    "kappa",
    "min_action_sep",
    "n_layers",
    "n_heads",
    "gram_penalty",
)


def discover(runs_dir: Path) -> list[dict]:
    runs = []
    if not runs_dir.exists():
        return runs
    for path in sorted(item for item in runs_dir.iterdir() if item.is_dir()):
        cfg_path = path / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        eval_path = path / "eval_metrics.json"
        evaluation = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None
        runs.append(
            {
                "dir": str(path),
                "name": path.name,
                "config": cfg,
                "eval": evaluation,
                "arrays": path / "eval_arrays.npz",
            }
        )
    return runs


def protocol_key(cfg: dict) -> tuple:
    values = []
    for field in PROTOCOL_FIELDS:
        if field == "gram_penalty":
            values.append(float(cfg.get(field) or 0.0))
        else:
            values.append(cfg.get(field))
    return tuple(values)


def _gain(reference: float, candidate: float) -> float | None:
    if reference == 0:
        return None
    return (reference - candidate) / reference


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _bootstrap_policy(path: Path, rng: np.random.Generator, n_boot: int) -> dict | None:
    if not path.exists():
        return None
    with np.load(path) as data:
        mae = data["policy_mae"].astype(np.float64)
        switch = data["policy_switch"].astype(np.float64)
    return {
        "mae": _bootstrap_mean(mae, rng, n_boot),
        "e_switch": _bootstrap_mean(switch, rng, n_boot),
    }


def _bootstrap_response(path: Path, rng: np.random.Generator, n_boot: int) -> dict | None:
    if not path.exists():
        return None
    with np.load(path) as data:
        scene = data["response_scene_id"]
        measured = data["response_measured"].astype(np.float64)
        predicted = data["response_predicted"].astype(np.float64)
        identity = data["response_identity"].astype(np.float64)
    groups = [np.where(scene == sid)[0] for sid in np.unique(scene)]
    if not groups:
        return None
    rel_bar, rel_eye, rmse_bar, rmse_eye, rms = [], [], [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        index = np.concatenate([groups[i] for i in pick])
        bar = _response_numbers(measured[index], predicted[index])
        eye = _response_numbers(measured[index], identity[index])
        rel_bar.append(bar["normalized_error"])
        rel_eye.append(eye["normalized_error"])
        rmse_bar.append(bar["rmse"])
        rmse_eye.append(eye["rmse"])
        rms.append(bar["rms"])
    return {
        "normalized_error": _quantiles(rel_bar),
        "rmse": _quantiles(rmse_bar),
        "rmse_identity": _quantiles(rmse_eye),
        "rms": _quantiles(rms),
    }


def _bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict:
    draws = rng.integers(0, values.shape[0], size=(n_boot, values.shape[0]))
    means = values[draws].mean(axis=1)
    return _quantiles(means.tolist(), point=float(values.mean()))


def _quantiles(samples: list[float | None], point: float | None = None) -> dict:
    clean = [float(item) for item in samples if item is not None and np.isfinite(item)]
    if not clean:
        return {"mean": point, "low": None, "high": None}
    array = np.asarray(clean, dtype=np.float64)
    return {
        "mean": point if point is not None else float(array.mean()),
        "low": float(np.quantile(array, 0.05)),
        "high": float(np.quantile(array, 0.95)),
    }


def _response_numbers(measured: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    diff = predicted - measured
    num = np.linalg.norm(diff, axis=-1)
    den = np.linalg.norm(measured, axis=-1)
    mask = den > 1e-6
    relative = float((num[mask] / den[mask]).mean()) if bool(mask.any()) else None
    rmse = float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))
    rms = float(np.sqrt(np.mean(np.sum(measured * measured, axis=-1))))
    return {"normalized_error": relative, "rmse": rmse, "rms": rms}


def _arm_row(run: dict) -> dict:
    evaluation = run["eval"]["test"]
    response = run["eval"]["response"]
    paired = response.get("paired") or {}
    context = run["eval"].get("context_grams") or {}
    geometry = run["eval"].get("geometry") or {}
    return {
        "name": run["name"],
        "dir": run["dir"],
        "head": run["eval"]["head"],
        "width": int(run["eval"]["width"]),
        "seed": int(run["eval"]["seed"]),
        "rank": int(run["eval"].get("rank", run["config"].get("rank", 0))),
        "steps": int(run["eval"].get("steps", run["config"].get("steps", 0))),
        "gram_penalty": float(run["eval"].get("gram_penalty", run["config"].get("gram_penalty") or 0.0)),
        "mae": evaluation["mae"],
        "nll": evaluation["nll"],
        "e_switch": evaluation["e_switch"],
        "mae_forced_a": evaluation["mae_forced_a"],
        "normalized_error": response["normalized_error"],
        "rmse": response["rmse"],
        "rms": response["signal_rms"],
        "rmse_identity": response["rmse_identity"],
        "interpret": response["interpret"],
        "paired_rel": paired.get("normalized_error"),
        "paired_rms": paired.get("rms"),
        "paired_cosine": paired.get("finite_cosine"),
        "paired_ratio": paired.get("finite_norm_ratio"),
        "context_rank": context.get("per_context_rank_median"),
        "average_rank": context.get("average_operator_rank"),
        "context_cross": context.get("per_context_cross_fro_median"),
        "average_cross": context.get("average_operator_cross_fro"),
        "code_drift": geometry.get("code_drift"),
    }


def compare_runs(runs_dir: Path, n_boot: int = 1000) -> dict:
    found = discover(runs_dir)
    grouped: dict[tuple, list[dict]] = {}
    pending = []
    for run in found:
        if run["eval"] is None:
            pending.append(run["name"])
            continue
        grouped.setdefault(protocol_key(run["config"]), []).append(run)
    protocols = []
    for key, runs in grouped.items():
        protocols.append(_one_protocol(key, runs, n_boot))
    report = {
        "note": (
            "Thresholds decide whether a second iteration is worth running. "
            "They are not a claim of statistical significance. "
            "Bootstrap resamples scenes inside one seed; seeds are reported separately."
        ),
        "pending_evaluate": pending,
        "protocols": protocols,
        "v1": _v1_report(found, runs_dir),
    }
    text = render_report(report)
    (runs_dir / "comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (runs_dir / "comparison.txt").write_text(text, encoding="utf-8")
    print(text, end="" if text.endswith("\n") else "\n")
    return report


def _one_protocol(key: tuple, runs: list[dict], n_boot: int) -> dict:
    protocol = {field: value for field, value in zip(PROTOCOL_FIELDS, key, strict=True)}
    by_width: dict[int, dict[int, dict[str, dict]]] = {}
    rng = np.random.default_rng(0)
    rows = []
    for run in runs:
        row = _arm_row(run)
        row["bootstrap_policy"] = _bootstrap_policy(run["arrays"], rng, n_boot)
        row["bootstrap_response"] = _bootstrap_response(run["arrays"], rng, n_boot)
        rows.append(row)
        by_width.setdefault(row["width"], {}).setdefault(row["seed"], {})[row["head"]] = row
    return {
        "protocol": protocol,
        "arms": [
            {key: value for key, value in row.items() if not key.startswith("bootstrap")}
            for row in rows
        ],
        "bootstrap": [
            {
                "name": row["name"],
                "policy": row["bootstrap_policy"],
                "response": row["bootstrap_response"],
            }
            for row in rows
        ],
        "hypotheses": {
            "H1": _h1(by_width.get(64, {})),
            "H2": _h2(by_width.get(64, {})),
            "H3": _h3(by_width),
            "H4": _h4(by_width.get(64, {})),
        },
    }


def _pairs(seed_map: dict[int, dict[str, dict]], left: str, right: str) -> list[tuple[int, dict, dict]]:
    found = []
    for seed, heads in sorted(seed_map.items()):
        if left in heads and right in heads:
            found.append((seed, heads[left], heads[right]))
    return found


def _h1(seed_map: dict[int, dict[str, dict]]) -> dict:
    pairs = _pairs(seed_map, "B", "C")
    gains = []
    switch = []
    wins = 0
    details = []
    for seed, arm_b, arm_c in pairs:
        gain = _gain(arm_b["mae"], arm_c["mae"])
        if arm_b["e_switch"] == 0:
            worse = 0.0 if arm_c["e_switch"] <= 1e-12 else float("inf")
        else:
            worse = (arm_c["e_switch"] - arm_b["e_switch"]) / arm_b["e_switch"]
        if gain is not None:
            gains.append(gain)
        if worse is not None:
            switch.append(worse)
        if arm_c["mae"] < arm_b["mae"]:
            wins += 1
        details.append({"seed": seed, "mae_gain": gain, "switch_change": worse, "mae_b": arm_b["mae"], "mae_c": arm_c["mae"], "switch_b": arm_b["e_switch"], "switch_c": arm_c["e_switch"]})
    enough = len(pairs) >= MIN_SEEDS
    mae_ok = _median(gains) is not None and _median(gains) >= H1_MAE_GAIN
    win_ok = wins >= 2 and enough
    switch_ok = bool(switch) and max(switch) <= H1_SWITCH_WORSE
    return {
        "status": _status(enough, mae_ok and win_ok and switch_ok),
        "n_pairs": len(pairs),
        "median_mae_gain": _median(gains),
        "seeds_with_lower_mae": wins,
        "max_switch_change": max(switch) if switch else None,
        "seeds": details,
    }


def _h2(seed_map: dict[int, dict[str, dict]]) -> dict:
    pairs = _pairs(seed_map, "B", "C")
    gains = []
    rms_ratios = []
    details = []
    interpretable = 0
    beats_identity = 0
    for seed, arm_b, arm_c in pairs:
        gain = None
        if arm_b["normalized_error"] not in (None, 0) and arm_c["normalized_error"] is not None:
            gain = _gain(arm_b["normalized_error"], arm_c["normalized_error"])
        ratio = None if not arm_b["rms"] else arm_c["rms"] / arm_b["rms"]
        identity = arm_c["rmse"] < arm_c["rmse_identity"]
        ok = bool(arm_b["interpret"] and arm_c["interpret"])
        if ok and gain is not None:
            gains.append(gain)
            interpretable += 1
        if ok and ratio is not None:
            rms_ratios.append(ratio)
        if ok and identity:
            beats_identity += 1
        details.append(
            {
                "seed": seed,
                "rel_gain": gain,
                "rms_ratio": ratio,
                "beats_identity": identity,
                "interpret": ok,
                "rel_b": arm_b["normalized_error"],
                "rel_c": arm_c["normalized_error"],
                "rms_b": arm_b["rms"],
                "rms_c": arm_c["rms"],
                "rmse_c": arm_c["rmse"],
                "rmse_identity_c": arm_c["rmse_identity"],
            }
        )
    enough = len(pairs) >= MIN_SEEDS and interpretable >= MIN_SEEDS
    rel_ok = _median(gains) is not None and _median(gains) >= H2_REL_GAIN
    rms_ok = bool(rms_ratios) and min(rms_ratios) >= H2_RMS_RATIO
    identity_ok = beats_identity >= MIN_SEEDS
    return {
        "status": _status(enough, rel_ok and rms_ok and identity_ok),
        "n_pairs": len(pairs),
        "n_interpretable": interpretable,
        "median_rel_gain": _median(gains),
        "min_rms_ratio": min(rms_ratios) if rms_ratios else None,
        "seeds_beating_identity": beats_identity,
        "seeds": details,
    }


def _h3(by_width: dict[int, dict[int, dict[str, dict]]]) -> dict:
    gains = {}
    for width, seed_map in sorted(by_width.items()):
        width_gains = []
        for seed, arm_b, arm_c in _pairs(seed_map, "B", "C"):
            gain = _gain(arm_b["mae"], arm_c["mae"])
            if gain is not None:
                width_gains.append({"seed": seed, "mae_gain": gain})
        gains[str(width)] = {
            "median_mae_gain": _median([item["mae_gain"] for item in width_gains]),
            "seeds": width_gains,
        }
    g64 = gains.get("64", {}).get("median_mae_gain")
    g128 = gains.get("128", {}).get("median_mae_gain")
    if g64 is None or g128 is None:
        status = "нет обеих ширин"
    elif g64 > g128:
        status = "предварительный сигнал: выигрыш C больше при d=64"
    else:
        status = "предварительный сигнал: выигрыш C при d=64 не сильнее, чем при d=128"
    return {"status": status, "widths": gains}


def _h4(seed_map: dict[int, dict[str, dict]]) -> dict:
    pairs = _pairs(seed_map, "A", "C")
    gaps = []
    details = []
    for seed, arm_a, arm_c in pairs:
        gap = None if arm_a["mae"] == 0 else (arm_c["mae"] - arm_a["mae"]) / arm_a["mae"]
        if gap is not None:
            gaps.append(gap)
        details.append({"seed": seed, "mae_gap": gap, "mae_a": arm_a["mae"], "mae_c": arm_c["mae"]})
    enough = len(pairs) >= MIN_SEEDS
    ok = _median(gaps) is not None and _median(gaps) <= H4_MAE_GAP
    return {
        "status": _status(enough, ok),
        "n_pairs": len(pairs),
        "median_mae_gap": _median(gaps),
        "seeds": details,
    }


def _status(enough: bool, passed: bool) -> str:
    if not enough:
        return f"недостаточно парных сидов (нужно {MIN_SEEDS})"
    if passed:
        return "порог второй итерации пройден"
    return "порог второй итерации не пройден"


def render_report(report: dict) -> str:
    lines = [
        "Gram-VLA v0, парное сравнение голов.",
        report["note"],
        "",
    ]
    if report["pending_evaluate"]:
        lines.append("Ещё без evaluate: " + ", ".join(report["pending_evaluate"]))
        lines.append("")
    if not report["protocols"]:
        lines.append("Оценённых прогонов нет.")
        return "\n".join(lines) + "\n"
    for index, protocol in enumerate(report["protocols"], start=1):
        proto = protocol["protocol"]
        lines.append(
            f"Протокол {index}: steps={proto['steps']} batch={proto['batch_size']} "
            f"train={proto['n_train']} data_seed={proto['data_seed']} rank={proto['rank']}"
        )
        lines.append("head  width  seed   MAE     E_switch   rel      RMSE     RMS")
        for arm in sorted(protocol["arms"], key=lambda item: (item["width"], item["seed"], item["head"])):
            rel = arm["normalized_error"]
            rel_text = "  n/a " if rel is None else f"{rel:7.4f}"
            lines.append(
                f"{arm['head']:>4}  {arm['width']:5d}  {arm['seed']:4d}  "
                f"{arm['mae']:7.4f}  {arm['e_switch']:8.4f}  {rel_text}  "
                f"{arm['rmse']:7.4f}  {arm['rms']:7.4f}"
            )
        lines.append("")
        for name in ("H1", "H2", "H3", "H4"):
            hypothesis = protocol["hypotheses"][name]
            lines.append(f"{name}: {hypothesis['status']}")
            if name == "H1":
                lines.append(
                    f"    медиана выигрыша MAE C против B: {_fmt(hypothesis['median_mae_gain'])}; "
                    f"сидов с меньшей MAE: {hypothesis['seeds_with_lower_mae']}; "
                    f"худшее изменение E_switch: {_fmt(hypothesis['max_switch_change'])}"
                )
            elif name == "H2":
                lines.append(
                    f"    медиана выигрыша относительной ошибки: {_fmt(hypothesis['median_rel_gain'])}; "
                    f"мин. RMS_C/RMS_B: {_fmt(hypothesis['min_rms_ratio'])}; "
                    f"сидов, где J_bar лучше I: {hypothesis['seeds_beating_identity']}"
                )
            elif name == "H3":
                for width, info in hypothesis["widths"].items():
                    lines.append(
                        f"    d={width}: медиана выигрыша MAE {_fmt(info['median_mae_gain'])}"
                    )
            elif name == "H4":
                lines.append(
                    f"    медиана (MAE_C - MAE_A) / MAE_A: {_fmt(hypothesis['median_mae_gap'])}"
                )
        lines.append("")
    if report.get("v1"):
        lines.extend(_render_v1(report["v1"]))
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def _v1_report(found: list[dict], runs_dir: Path) -> dict:
    arms = [_arm_row(run) for run in found if run["eval"] is not None]
    standard = [
        arm for arm in arms
        if arm["width"] == 64 and arm["gram_penalty"] == 0 and arm["steps"] == 1000
    ]
    rank6 = [arm for arm in standard if arm["rank"] == 6]
    floor = _read_floor(runs_dir / "expressivity_floor.json")
    curves = _learning_curves(found, runs_dir)
    return {
        "floor": floor,
        "controls": _control_summary(rank6),
        "h2": _h2_v1(rank6),
        "rank_sweep": _rank_summary(standard),
        "curves": curves,
        "regularizer": _regularizer_summary(arms),
        "context_grams": _context_summary(rank6),
    }


def _read_floor(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _head_index(arms: list[dict]) -> dict[str, dict[int, dict]]:
    index: dict[str, dict[int, dict]] = {}
    for arm in arms:
        index.setdefault(arm["head"], {})[arm["seed"]] = arm
    return index


def _control_summary(arms: list[dict]) -> dict:
    index = _head_index(arms)
    levels = {
        head: _median([arm["mae"] for arm in seeds.values()])
        for head, seeds in index.items()
    }
    details = {}
    for other in ("S", "R"):
        pairs = _named_pairs(index, other, "C")
        gains = []
        wins = 0
        for _seed, baseline, candidate in pairs:
            gain = _gain(baseline["mae"], candidate["mae"])
            if gain is not None:
                gains.append(gain)
            if candidate["mae"] < baseline["mae"]:
                wins += 1
        details[other] = {
            "n_pairs": len(pairs),
            "median_mae_gain_of_C": _median(gains),
            "seeds_C_lower_mae": wins,
        }
    init_pairs = _named_pairs(index, "R", "S")
    init_gains = []
    for _seed, random_arm, smooth_arm in init_pairs:
        gain = _gain(random_arm["mae"], smooth_arm["mae"])
        if gain is not None:
            init_gains.append(gain)
    enough = min((len(index.get(head, {})) for head in ("C", "R", "S")), default=0) >= V1_SEEDS
    beats_both = all(
        item["seeds_C_lower_mae"] >= max(7, int(np.ceil(0.7 * item["n_pairs"])))
        and (item["median_mae_gain_of_C"] or -1) > 0
        for item in details.values()
        if item["n_pairs"]
    )
    if not enough:
        status = f"недостаточно сидов (нужно {V1_SEEDS} для C, R и S)"
    elif beats_both:
        status = "фиксированная гладкая геометрия лучше обоих обучаемых контролей"
    else:
        status = "фиксированная геометрия не лучше обоих обучаемых контролей"
    return {
        "status": status,
        "median_mae": levels,
        "against": details,
        "smooth_init_gain_vs_random": _median(init_gains),
    }


def _named_pairs(index: dict[str, dict[int, dict]], left: str, right: str):
    pairs = []
    for seed in sorted(set(index.get(left, {})) & set(index.get(right, {}))):
        pairs.append((seed, index[left][seed], index[right][seed]))
    return pairs


def _h2_v1(arms: list[dict]) -> dict:
    index = _head_index(arms)
    pairs = _named_pairs(index, "A", "C")
    random_probe = _probe_clause(pairs, "normalized_error", "rms", "rmse", "rmse_identity")
    paired_probe = _probe_clause(pairs, "paired_rel", "paired_rms", None, None)
    spread = _seed_spread(pairs)
    enough = len(pairs) >= V1_SEEDS
    passed = bool(random_probe["passed"] and paired_probe["passed"] and enough)
    if not enough:
        status = f"недостаточно сидов (нужно {V1_SEEDS})"
    elif passed:
        status = "порог H2 v1 пройден"
    else:
        status = "порог H2 v1 не пройден"
    return {
        "status": status,
        "random_directions": random_probe,
        "paired_instruction": paired_probe,
        "seed_spread": spread,
        "paired_cosine_C": _median([arm["paired_cosine"] for arm in index.get("C", {}).values() if arm["paired_cosine"] is not None]),
        "paired_cosine_A": _median([arm["paired_cosine"] for arm in index.get("A", {}).values() if arm["paired_cosine"] is not None]),
    }


def _probe_clause(pairs, rel_key: str, rms_key: str, rmse_key: str | None, identity_key: str | None) -> dict:
    gains = []
    ratios = []
    wins = 0
    identity = 0
    for _seed, baseline, candidate in pairs:
        gain = None
        if baseline[rel_key] not in (None, 0) and candidate[rel_key] is not None:
            gain = _gain(baseline[rel_key], candidate[rel_key])
            gains.append(gain)
            if candidate[rel_key] < baseline[rel_key]:
                wins += 1
        if baseline[rms_key]:
            ratios.append(candidate[rms_key] / baseline[rms_key])
        if rmse_key and identity_key and candidate[rmse_key] is not None and candidate[identity_key] is not None:
            if candidate[rmse_key] < candidate[identity_key]:
                identity += 1
    need = max(7, int(np.ceil(0.7 * len(pairs)))) if pairs else V1_SEEDS
    rel_ok = _median(gains) is not None and _median(gains) >= H2_REL_GAIN and wins >= need
    rms_ok = bool(ratios) and min(ratios) >= H2_RMS_RATIO
    identity_ok = identity_key is None or identity >= need
    return {
        "passed": bool(len(pairs) >= V1_SEEDS and rel_ok and rms_ok and identity_ok),
        "n_pairs": len(pairs),
        "median_rel_gain": _median(gains),
        "seeds_C_lower": wins,
        "min_rms_ratio": min(ratios) if ratios else None,
        "seeds_beating_identity": identity if identity_key else None,
    }


def _seed_spread(pairs) -> dict:
    diffs = []
    widths = []
    for _seed, baseline, candidate in pairs:
        if baseline["normalized_error"] is None or candidate["normalized_error"] is None:
            continue
        diffs.append(baseline["normalized_error"] - candidate["normalized_error"])
        width = _paired_interval_width(
            Path(baseline["dir"]) / "eval_arrays.npz",
            Path(candidate["dir"]) / "eval_arrays.npz",
        )
        if width is not None:
            widths.append(width)
    between = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else None
    within = float(np.median(widths)) if widths else None
    return {
        "between_seed_std_of_rel_gap": between,
        "median_within_seed_interval_width": within,
        "between_exceeds_within": None if between is None or within is None else between > within,
    }


def _paired_interval_width(path_a: Path, path_c: Path, n_boot: int = 400) -> float | None:
    if not path_a.exists() or not path_c.exists():
        return None
    left = _scene_relative(path_a)
    right = _scene_relative(path_c)
    shared = sorted(set(left) & set(right))
    if len(shared) < 8:
        return None
    gap = np.array([left[scene] - right[scene] for scene in shared], dtype=np.float64)
    rng = np.random.default_rng(0)
    draw = rng.integers(0, gap.shape[0], size=(n_boot, gap.shape[0]))
    means = gap[draw].mean(axis=1)
    return float(np.quantile(means, 0.95) - np.quantile(means, 0.05))


def _scene_relative(path: Path) -> dict[int, float]:
    with np.load(path) as data:
        scene = data["response_scene_id"]
        measured = data["response_measured"].astype(np.float64)
        predicted = data["response_predicted"].astype(np.float64)
    found = {}
    for sid in np.unique(scene):
        mask = scene == sid
        num = np.linalg.norm(predicted[mask] - measured[mask], axis=-1)
        den = np.linalg.norm(measured[mask], axis=-1)
        keep = den > 1e-6
        if bool(keep.any()):
            found[int(sid)] = float((num[keep] / den[keep]).mean())
    return found


def _rank_summary(arms: list[dict]) -> dict:
    table = {}
    for head in ("C", "R", "S"):
        table[head] = {}
        for rank in (2, 4, 6):
            chosen = [arm for arm in arms if arm["head"] == head and arm["rank"] == rank]
            table[head][str(rank)] = {
                "n": len(chosen),
                "median_mae": _median([arm["mae"] for arm in chosen]),
                "median_switch": _median([arm["e_switch"] for arm in chosen]),
            }
    return table


def _context_summary(arms: list[dict]) -> dict:
    summary = {}
    for head in ("A", "C", "R", "S"):
        chosen = [arm for arm in arms if arm["head"] == head and arm["context_rank"] is not None]
        if not chosen:
            continue
        summary[head] = {
            "per_context_rank": _median([arm["context_rank"] for arm in chosen]),
            "average_operator_rank": _median([arm["average_rank"] for arm in chosen]),
            "per_context_cross": _median([arm["context_cross"] for arm in chosen]),
            "average_operator_cross": _median([arm["average_cross"] for arm in chosen]),
        }
    return summary


def _regularizer_summary(arms: list[dict]) -> dict:
    base = {
        (arm["head"], arm["seed"], arm["rank"], arm["steps"], arm["width"]): arm
        for arm in arms
        if arm["gram_penalty"] == 0
    }
    grouped: dict[tuple, list] = {}
    for arm in arms:
        if arm["gram_penalty"] <= 0:
            continue
        twin = base.get((arm["head"], arm["seed"], arm["rank"], arm["steps"], arm["width"]))
        if twin is None:
            continue
        mae_gap = None if twin["mae"] == 0 else (arm["mae"] - twin["mae"]) / twin["mae"]
        switch_gap = None if twin["e_switch"] == 0 else (arm["e_switch"] - twin["e_switch"]) / twin["e_switch"]
        grouped.setdefault((arm["head"], arm["gram_penalty"], arm["rank"], arm["steps"]), []).append(
            {"mae_gap": mae_gap, "switch_gap": switch_gap}
        )
    rows = []
    for (head, penalty, rank, steps), items in sorted(grouped.items()):
        mae = _median([item["mae_gap"] for item in items if item["mae_gap"] is not None])
        switch = _median([item["switch_gap"] for item in items if item["switch_gap"] is not None])
        ok = (
            len(items) >= V1_SEEDS
            and mae is not None
            and switch is not None
            and mae <= H4_MAE_GAP
            and switch <= H1_SWITCH_WORSE
        )
        rows.append(
            {
                "head": head,
                "penalty": penalty,
                "rank": rank,
                "steps": steps,
                "n_pairs": len(items),
                "median_mae_gap": mae,
                "median_switch_gap": switch,
                "preserves_policy": ok,
            }
        )
    return {"rows": rows}


def _learning_curves(found: list[dict], runs_dir: Path) -> dict:
    collected: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"A": [], "C": []}
    for run in found:
        cfg = run["config"]
        head = str(cfg.get("head"))
        if head not in collected:
            continue
        if int(cfg.get("steps", 0)) != 5000 or int(cfg.get("width", 0)) != 64:
            continue
        if int(cfg.get("rank", 0)) != 6 or float(cfg.get("gram_penalty") or 0) != 0:
            continue
        steps, mae = _read_val_curve(Path(run["dir"]) / "metrics.csv")
        if len(steps):
            collected[head].append((steps, mae))
    summary = {}
    plottable = {}
    for head, series in collected.items():
        if not series:
            continue
        grid = series[0][0]
        stack = [mae for steps, mae in series if np.array_equal(steps, grid)]
        if not stack:
            continue
        array = np.stack(stack)
        plottable[head] = {
            "steps": grid,
            "median": np.median(array, axis=0),
            "low": array.min(axis=0),
            "high": array.max(axis=0),
        }
        summary[head] = {
            "n_seeds": int(array.shape[0]),
            "val_mae_at_1000": _value_at(grid, np.median(array, axis=0), 1000),
            "val_mae_at_5000": _value_at(grid, np.median(array, axis=0), 5000),
        }
    if plottable:
        plot_overlaid_curves(plottable, runs_dir / "curves_A_C.png")
    return summary


def _read_val_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        return np.zeros(0), np.zeros(0)
    steps, maes = [], []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("val_mae"):
                steps.append(int(row["step"]))
                maes.append(float(row["val_mae"]))
    return np.array(steps), np.array(maes)


def _value_at(steps: np.ndarray, values: np.ndarray, target: int) -> float | None:
    if steps.size == 0:
        return None
    position = int(np.argmin(np.abs(steps - target)))
    return float(values[position])


def _render_v1(v1: dict) -> list[str]:
    lines = ["V1", ""]
    floor = v1.get("floor")
    if floor:
        lines.append("Пол выразительности (оракул по латенту, train):")
        for row in floor["ranks"]:
            lines.append(
                f"    r={row['rank']}: фиксированный MAE {row['fixed_smooth']['mae']:.4f} "
                f"NLL {row['fixed_smooth']['nll']:.4f}, "
                f"обучаемый MAE {row['learnable_best_mae']:.4f} "
                f"NLL {row['learnable_best_nll']:.4f}, "
                f"плотный NLL {row['dense']['nll']:.4f}, "
                f"равная MAE={row['equal_expressivity_mae']}"
            )
    controls = v1["controls"]
    lines.append(f"Контроли R/S против C: {controls['status']}")
    medians = ", ".join(
        f"{head} {_fmt(value)}" for head, value in sorted(controls["median_mae"].items())
    )
    lines.append(f"    медиана тестовой MAE: {medians or 'n/a'}")
    for other, item in controls["against"].items():
        lines.append(
            f"    C против {other}: медиана выигрыша MAE {_fmt(item['median_mae_gain_of_C'])}, "
            f"сидов с меньшей MAE {item['seeds_C_lower_mae']}/{item['n_pairs']}"
        )
    lines.append(
        f"    выигрыш гладкой инициализации S против случайной R: {_fmt(controls['smooth_init_gain_vs_random'])}"
    )
    h2 = v1["h2"]
    lines.append(f"H2 v1, C против A: {h2['status']}")
    for label, clause in (("случайные направления", h2["random_directions"]), ("парное направление инструкций", h2["paired_instruction"])):
        lines.append(
            f"    {label}: медиана выигрыша относительной ошибки {_fmt(clause['median_rel_gain'])}, "
            f"сидов {clause['seeds_C_lower']}/{clause['n_pairs']}, "
            f"мин. RMS_C/RMS_A {_fmt(clause['min_rms_ratio'])}"
        )
    spread = h2["seed_spread"]
    lines.append(
        f"    межсидовое std разрыва rel { _fmt(spread['between_seed_std_of_rel_gap']) }, "
        f"медианная ширина внутрисидового интервала {_fmt(spread['median_within_seed_interval_width'])}"
    )
    lines.append(
        f"    косинус конечного шага вдоль разности инструкций: "
        f"A {_fmt(h2['paired_cosine_A'])}, C {_fmt(h2['paired_cosine_C'])}"
    )
    lines.append("Перебор ранга, медиана MAE / E_switch:")
    for head, ranks in v1["rank_sweep"].items():
        parts = []
        for rank, info in ranks.items():
            parts.append(f"r={rank} {_fmt(info['median_mae'])}/{_fmt(info['median_switch'])} (n={info['n']})")
        lines.append(f"    {head}: " + "; ".join(parts))
    if v1["curves"]:
        lines.append("Кривые до 5000 шагов, медиана validation MAE:")
        for head, info in v1["curves"].items():
            lines.append(
                f"    {head}: на 1000 {_fmt(info['val_mae_at_1000'])}, "
                f"на 5000 {_fmt(info['val_mae_at_5000'])}, сидов {info['n_seeds']}"
            )
    if v1["context_grams"]:
        lines.append("Грамы по контекстам (медиана сидов, r=6):")
        for head, info in v1["context_grams"].items():
            lines.append(
                f"    {head}: ранг контекста {_fmt(info['per_context_rank'])}, "
                f"ранг среднего оператора {_fmt(info['average_operator_rank'])}, "
                f"кросс контекста {_fmt(info['per_context_cross'])}, "
                f"кросс среднего {_fmt(info['average_operator_cross'])}"
            )
    rows = v1["regularizer"]["rows"]
    if rows:
        lines.append("Штраф межосевого блока:")
        for row in rows:
            lines.append(
                f"    {row['head']} λ={row['penalty']:g} r={row['rank']}: "
                f"медиана прироста MAE {_fmt(row['median_mae_gap'])}, "
                f"E_switch {_fmt(row['median_switch_gap'])}, "
                f"политика сохранена={row['preserves_policy']}"
            )
    lines.append("")
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare paired Gram-VLA runs.")
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)
    compare_runs(Path(args.runs_dir), n_boot=args.n_boot)


if __name__ == "__main__":
    main()
