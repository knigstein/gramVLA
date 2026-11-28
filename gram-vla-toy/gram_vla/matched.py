"""Transport of A and C at matched validation MAE.

Checkpoints are the periodic saves from ``configs/v2_matched.toml``. Pairing
reads validation MAE from ``metrics.csv`` and does not look at test error.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from .diagnose import global_norm_metrics, matched_transport_one, run_dir_for
from .evaluate import dump_json, load_checkpoint, select_scene_ids
from .train import environment, load_config


def choose_partner(
    target: float, candidates: list[dict], tolerance: float
) -> tuple[dict | None, float | None]:
    """Closest validation MAE. Ties keep the earlier step."""
    best: tuple[tuple[float, int], dict, float] | None = None
    for item in candidates:
        gap = abs(float(item["val"]) - float(target)) / max(float(target), 1e-12)
        key = (gap, int(item["step"]))
        if best is None or key < best[0]:
            best = (key, item, gap)
    if best is None:
        return None, None
    _key, item, gap = best
    if gap <= tolerance:
        return item, gap
    return None, gap


def _val_curve(path: Path) -> list[dict]:
    if not path.exists():
        return []
    found = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("val_mae"):
                found.append({"step": int(row["step"]), "val": float(row["val_mae"])})
    return found


def _gain(baseline: float | None, candidate: float | None) -> float | None:
    if baseline in (None, 0) or candidate is None:
        return None
    return (float(baseline) - float(candidate)) / float(baseline)


def _median(values: list[float | None]) -> float | None:
    clean = [float(item) for item in values if item is not None and np.isfinite(item)]
    if not clean:
        return None
    return float(np.median(np.asarray(clean, dtype=np.float64)))


def _decide(seed_rows: list[dict], gain_threshold: float, seeds_required: int) -> dict:
    gains = []
    wins = 0
    for row in seed_rows:
        gain = row.get("median_gain")
        if gain is None:
            continue
        gains.append(gain)
        if gain > 0:
            wins += 1
    median_gain = _median(gains)
    return {
        "seeds": len(seed_rows),
        "seeds_with_a_pair": len(gains),
        "seeds_c_better": wins,
        "median_gain": median_gain,
        "passed": wins >= seeds_required and median_gain is not None and median_gain >= gain_threshold,
    }


def run_matched(cfg: dict, config_path: Path) -> dict:
    torch.set_num_threads(int(cfg["torch_num_threads"]))
    device = torch.device(cfg["device"])
    root = Path(cfg["runs_dir"])
    out = root / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    width = int(cfg["width"])
    steps = int(cfg["steps"])
    tolerance = float(cfg["match_val_tolerance"])
    eps = float(cfg["transport_eps"])
    bundles = None
    scene_ids = None
    by_rank = {}
    for rank in cfg["ranks"]:
        seed_rows = []
        details = []
        for seed in cfg["seeds"]:
            path_c = run_dir_for(root, "C", width, int(rank), steps, int(seed), 0.0)
            path_a = run_dir_for(root, "A", width, int(rank), steps, int(seed), 0.0)
            curve_c = _val_curve(path_c / "metrics.csv")
            curve_a = _val_curve(path_a / "metrics.csv")
            if not curve_c or not curve_a:
                seed_rows.append({"seed": int(seed), "status": "missing", "median_gain": None, "n_pairs": 0})
                continue
            if bundles is None:
                _model, arm_cfg = load_checkpoint(path_c, device)
                from .diagnose import _bundles_from

                bundles = _bundles_from(arm_cfg)
                scene_ids = select_scene_ids(
                    bundles["test"], int(cfg["n_transport_scenes"]), int(cfg["scene_seed"])
                )
            gains = []
            rms_gains = []
            comparable = 0
            for point in curve_c:
                weights_c = path_c / "checkpoints" / f"step_{point['step']:05d}.pt"
                if not weights_c.exists():
                    continue
                partner, gap = choose_partner(point["val"], curve_a, tolerance)
                record = {
                    "seed": int(seed),
                    "rank": int(rank),
                    "step_c": point["step"],
                    "val_c": point["val"],
                    "val_gap": gap,
                    "status": "unmatched" if partner is None else "comparable",
                }
                if partner is None:
                    details.append(record)
                    continue
                weights_a = path_a / "checkpoints" / f"step_{partner['step']:05d}.pt"
                if not weights_a.exists():
                    record["status"] = "missing_weights"
                    details.append(record)
                    continue
                arm_c = matched_transport_one(
                    path_c, bundles["test"], bundles["calibration"], scene_ids, eps, device,
                    float(cfg["signal_rms_floor"]), weights_c,
                )
                arm_a = matched_transport_one(
                    path_a, bundles["test"], bundles["calibration"], scene_ids, eps, device,
                    float(cfg["signal_rms_floor"]), weights_a,
                )
                rel_c = arm_c["mean_jacobian"]["relative_l2"]
                rel_a = arm_a["mean_jacobian"]["relative_l2"]
                gain = _gain(rel_a, rel_c)
                rms_c = arm_c["mean_jacobian"]["rms"]
                rms_a = arm_a["mean_jacobian"]["rms"]
                ratio = None if not rms_a else float(rms_c) / float(rms_a)
                rms_ok = (
                    ratio is not None
                    and float(cfg["rms_ratio_low"]) <= ratio <= float(cfg["rms_ratio_high"])
                )
                if gain is not None and not arm_c["weak_signal"] and not arm_a["weak_signal"]:
                    gains.append(gain)
                    comparable += 1
                    if rms_ok:
                        rms_gains.append(gain)
                record.update(
                    {
                        "step_a": partner["step"],
                        "val_a": partner["val"],
                        "rel_c": rel_c,
                        "rel_a": rel_a,
                        "gain": gain,
                        "rmse_c": arm_c["mean_jacobian"]["rmse"],
                        "rmse_a": arm_a["mean_jacobian"]["rmse"],
                        "rms_c": rms_c,
                        "rms_a": rms_a,
                        "rms_ratio": ratio,
                        "rms_comparable": rms_ok,
                        "weak_c": arm_c["weak_signal"],
                        "weak_a": arm_a["weak_signal"],
                        "fd_c": arm_c["fd_versus_vjp"]["relative_l2"],
                        "fd_a": arm_a["fd_versus_vjp"]["relative_l2"],
                    }
                )
                details.append(record)
                print(
                    f"r={rank} seed {seed} C@{point['step']} A@{partner['step']} "
                    f"val {point['val']:.4f}/{partner['val']:.4f} gain {gain}",
                    flush=True,
                )
            seed_rows.append(
                {
                    "seed": int(seed),
                    "status": "ok",
                    "n_pairs": comparable,
                    "median_gain": _median(gains),
                    "median_gain_matched_rms": _median(rms_gains),
                    "n_matched_rms": len(rms_gains),
                }
            )
        decision = _decide(seed_rows, float(cfg["gain_threshold"]), int(cfg["seeds_required"]))
        rms_rows = [
            {"median_gain": row["median_gain_matched_rms"]}
            for row in seed_rows
            if row.get("median_gain_matched_rms") is not None
        ]
        # The RMS slice uses the same win count, but a seed wins there only
        # when its RMS-matched median gain is positive. It is reported, not
        # used to choose checkpoints.
        rms_decision_rows = []
        for row in seed_rows:
            rms_decision_rows.append(
                {
                    "median_gain": row.get("median_gain_matched_rms"),
                }
            )
        by_rank[str(rank)] = {
            "seeds": seed_rows,
            "decision": decision,
            "matched_rms": _decide(
                rms_decision_rows, float(cfg["gain_threshold"]), int(cfg["seeds_required"])
            ),
            "details": details,
        }
        print(f"rank {rank} decision {decision}", flush=True)
    payload = {
        "protocol": str(config_path),
        "command": " ".join(sys.argv),
        "environment": environment(str(device)),
        "by_rank": by_rank,
        "note": (
            "Pairs are chosen by validation MAE. The reported error is the "
            "stacked L2 ratio along the instruction-switch direction. The RMS "
            "slice is an extra report and does not choose the checkpoint."
        ),
    }
    dump_json(out / "matched.json", payload)
    (out / "matched.txt").write_text(_render(payload), encoding="utf-8")
    print(f"saved {out / 'matched.json'}", flush=True)
    return payload


def _render(payload: dict) -> str:
    lines = ["Matched transport", ""]
    for rank, block in payload["by_rank"].items():
        decision = block["decision"]
        lines.append(
            f"r={rank}: passed {decision['passed']}, "
            f"seeds C better {decision['seeds_c_better']}/{decision['seeds']}, "
            f"with a pair {decision['seeds_with_a_pair']}, "
            f"median gain {decision['median_gain']}"
        )
        rms = block["matched_rms"]
        lines.append(
            f"  RMS in [0.8, 1.25]: seeds C better {rms['seeds_c_better']}/{rms['seeds']}, "
            f"median gain {rms['median_gain']}"
        )
        for row in block["seeds"]:
            lines.append(
                f"  seed {row['seed']}: pairs {row.get('n_pairs')} "
                f"median gain {row.get('median_gain')} "
                f"rms-matched {row.get('median_gain_matched_rms')}"
            )
        lines.append("")
    return "\n".join(lines)


def e1_status(
    reference_to_c: dict,
    a_to_r: dict,
    min_pairs: int,
    gain_threshold: float,
    null_band: float,
    seeds_required: int,
) -> str:
    """Pre-registered E1 label. Smoothness is checked before the null band."""
    if int(reference_to_c["seeds_with_a_pair"]) < int(min_pairs):
        return "не интерпретируема"
    median = reference_to_c["median_gain"]
    smooth = (
        int(reference_to_c["seeds_c_better"]) >= int(seeds_required)
        and median is not None
        and float(median) >= float(gain_threshold)
    )
    if smooth:
        return "гладкость важна"
    low_rank = (
        median is not None
        and abs(float(median)) <= float(null_band)
        and int(a_to_r["seeds_with_a_pair"]) >= int(min_pairs)
        and int(a_to_r["seeds_c_better"]) >= int(seeds_required)
        and a_to_r["median_gain"] is not None
        and float(a_to_r["median_gain"]) >= float(gain_threshold)
    )
    if low_rank:
        return "хватает низкого ранга"
    return "промежуточный"


def _root_for(cfg: dict, head: str) -> Path:
    reused = {str(item) for item in cfg.get("reuse_heads", [])}
    if head in reused and cfg.get("reuse_runs_dir"):
        return Path(cfg["reuse_runs_dir"])
    return Path(cfg["runs_dir"])


def _first_step_at(curve: list[dict], level: float) -> int | None:
    for point in curve:
        if float(point["val"]) <= level:
            return int(point["step"])
    return None


def _compare_heads(cfg: dict, config_path: Path, reference: str, candidate: str) -> dict:
    """Match each candidate checkpoint to the closest reference validation MAE."""
    torch.set_num_threads(int(cfg["torch_num_threads"]))
    device = torch.device(cfg["device"])
    width = int(cfg["width"])
    steps = int(cfg["steps"])
    tolerance = float(cfg["match_val_tolerance"])
    eps = float(cfg["transport_eps"])
    bundles = None
    scene_ids = None
    by_rank = {}
    for rank in cfg["ranks"]:
        seed_rows = []
        details = []
        for seed in cfg["seeds"]:
            path_c = run_dir_for(_root_for(cfg, candidate), candidate, width, int(rank), steps, int(seed), 0.0)
            path_r = run_dir_for(_root_for(cfg, reference), reference, width, int(rank), steps, int(seed), 0.0)
            curve_c = _val_curve(path_c / "metrics.csv")
            curve_r = _val_curve(path_r / "metrics.csv")
            if not curve_c or not curve_r:
                seed_rows.append({"seed": int(seed), "status": "missing", "median_gain": None, "n_pairs": 0})
                continue
            if bundles is None:
                _model, arm_cfg = load_checkpoint(path_c, device)
                from .diagnose import _bundles_from

                bundles = _bundles_from(arm_cfg)
                scene_ids = select_scene_ids(
                    bundles["test"], int(cfg["n_transport_scenes"]), int(cfg["scene_seed"])
                )
            gains = []
            rms_gains = []
            comparable = 0
            for point in curve_c:
                weights_c = path_c / "checkpoints" / f"step_{point['step']:05d}.pt"
                if not weights_c.exists():
                    continue
                partner, gap = choose_partner(point["val"], curve_r, tolerance)
                record = {
                    "seed": int(seed),
                    "rank": int(rank),
                    "reference": reference,
                    "candidate": candidate,
                    "step_candidate": point["step"],
                    "val_candidate": point["val"],
                    "val_gap": gap,
                    "status": "unmatched" if partner is None else "comparable",
                }
                if partner is None:
                    details.append(record)
                    continue
                weights_r = path_r / "checkpoints" / f"step_{partner['step']:05d}.pt"
                if not weights_r.exists():
                    record["status"] = "missing_weights"
                    details.append(record)
                    continue
                arm_c = matched_transport_one(
                    path_c, bundles["test"], bundles["calibration"], scene_ids, eps, device,
                    float(cfg["signal_rms_floor"]), weights_c,
                )
                arm_r = matched_transport_one(
                    path_r, bundles["test"], bundles["calibration"], scene_ids, eps, device,
                    float(cfg["signal_rms_floor"]), weights_r,
                )
                rel_c = arm_c["mean_jacobian"]["relative_l2"]
                rel_r = arm_r["mean_jacobian"]["relative_l2"]
                gain = _gain(rel_r, rel_c)
                rms_c = arm_c["mean_jacobian"]["rms"]
                rms_r = arm_r["mean_jacobian"]["rms"]
                ratio = None if not rms_r else float(rms_c) / float(rms_r)
                rms_ok = (
                    ratio is not None
                    and float(cfg["rms_ratio_low"]) <= ratio <= float(cfg["rms_ratio_high"])
                )
                if gain is not None and not arm_c["weak_signal"] and not arm_r["weak_signal"]:
                    gains.append(gain)
                    comparable += 1
                    if rms_ok:
                        rms_gains.append(gain)
                record.update(
                    {
                        "step_reference": partner["step"],
                        "val_reference": partner["val"],
                        "rel_candidate": rel_c,
                        "rel_reference": rel_r,
                        "gain": gain,
                        "rms_candidate": rms_c,
                        "rms_reference": rms_r,
                        "rms_ratio": ratio,
                        "rms_comparable": rms_ok,
                        "weak_candidate": arm_c["weak_signal"],
                        "weak_reference": arm_r["weak_signal"],
                    }
                )
                details.append(record)
                print(
                    f"r={rank} {reference}->{candidate} seed {seed} "
                    f"{candidate}@{point['step']} {reference}@{partner['step']} gain {gain}",
                    flush=True,
                )
            seed_rows.append(
                {
                    "seed": int(seed),
                    "status": "ok",
                    "n_pairs": comparable,
                    "median_gain": _median(gains),
                    "median_gain_matched_rms": _median(rms_gains),
                    "n_matched_rms": len(rms_gains),
                    "steps_to_val_0.006": _first_step_at(curve_c, 0.006),
                    "candidate_best_val": min(point["val"] for point in curve_c),
                    "reference_best_val": min(point["val"] for point in curve_r),
                    "reference_steps_to_val_0.006": _first_step_at(curve_r, 0.006),
                }
            )
        decision = _decide(seed_rows, float(cfg["gain_threshold"]), int(cfg["seeds_required"]))
        rms_rows = [{"median_gain": row.get("median_gain_matched_rms")} for row in seed_rows]
        by_rank[str(rank)] = {
            "seeds": seed_rows,
            "decision": decision,
            "matched_rms": _decide(rms_rows, float(cfg["gain_threshold"]), int(cfg["seeds_required"])),
            "details": details,
        }
        print(f"{reference}->{candidate} r={rank} {decision}", flush=True)
    return by_rank


def run_comparisons(cfg: dict, config_path: Path) -> dict:
    out = Path(cfg["runs_dir"]) / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    comparisons = {}
    for pair in cfg["comparisons"]:
        reference, candidate = str(pair[0]), str(pair[1])
        comparisons[f"{reference}_to_{candidate}"] = _compare_heads(cfg, config_path, reference, candidate)
    verdicts = {}
    for rank in cfg["ranks"]:
        key = str(rank)
        rc = comparisons["R_to_C"][key]["decision"]
        ar = comparisons["A_to_R"][key]["decision"]
        verdicts[key] = e1_status(
            rc,
            ar,
            int(cfg["min_pairable_seeds"]),
            float(cfg["gain_threshold"]),
            float(cfg["null_band"]),
            int(cfg["seeds_required"]),
        )
        print(f"E1 r={rank}: {verdicts[key]}", flush=True)
    payload = {
        "protocol": str(config_path),
        "command": " ".join(sys.argv),
        "environment": environment(str(cfg["device"])),
        "comparisons": comparisons,
        "e1": verdicts,
        "note": (
            "Gain is (rel_reference - rel_candidate) / rel_reference. "
            "Checkpoints are paired by validation MAE. Test error is not used to choose them."
        ),
    }
    dump_json(out / "e1.json", payload)
    (out / "e1.txt").write_text(_render_e1(payload), encoding="utf-8")
    print(f"saved {out / 'e1.json'}", flush=True)
    return payload


def _render_e1(payload: dict) -> str:
    lines = ["E1 smoothness against low rank", ""]
    for rank, label in payload["e1"].items():
        lines.append(f"r={rank}: {label}")
    lines.append("")
    for name, by_rank in payload["comparisons"].items():
        lines.append(name)
        for rank, block in by_rank.items():
            decision = block["decision"]
            lines.append(
                f"  r={rank}: seeds better {decision['seeds_c_better']}/{decision['seeds']}, "
                f"with a pair {decision['seeds_with_a_pair']}, median gain {decision['median_gain']}"
            )
            for row in block["seeds"]:
                lines.append(
                f"    seed {row['seed']}: pairs {row.get('n_pairs')} "
                f"median {row.get('median_gain')} "
                f"candidate best val {row.get('candidate_best_val', row.get('best_val'))} "
                f"reference best val {row.get('reference_best_val')} "
                f"candidate steps to 0.006 {row.get('steps_to_val_0.006')}"
                )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare heads at matched validation MAE.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))
    if cfg.get("comparisons"):
        run_comparisons(cfg, Path(args.config))
    else:
        run_matched(cfg, Path(args.config))


if __name__ == "__main__":
    main()
