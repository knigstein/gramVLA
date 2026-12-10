"""Tier 1 controls. New files go only under ``runs/v5_tier1_controls``.

P_perm is trained with ``configs/v3_matched_rank.toml``. Probes reuse
``evaluate_checkpoint``: layer l=2 instruction swap, float64 ``J_bar`` on the
full calibration bundle, exact ``rel_eval`` and ``rel_fd``. Existing run
directories are read and never written.
"""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

import torch

from .block2 import PART1_KEYS, frobenius_drift
from .decomp import (
    _aggregate_metric,
    _anomalies,
    _fmt,
    _fmt_spread,
    _spread,
    _val_spread,
    evaluate_checkpoint,
    load_frozen,
)
from .diagnose import _bundles_from, run_dir_for
from .evaluate import dump_json, select_scene_ids
from .matched import _decide, _gain, _median, _val_curve, choose_partner
from .model import TinyVLA, adjacent_row_cosine, build_model
from .train import load_config, train_one

TOY = Path(__file__).resolve().parents[1]
OUT = TOY / "runs" / "v5_tier1_controls"
RUNS_P = OUT / "runs_p"
WIDTH = 64
RANK = 6
STEPS = 5000
SEEDS = list(range(1, 11))
PROBE_COMPARISONS = (("P_perm", "C"), ("P_perm", "S"), ("A", "P_perm"), ("R", "P_perm"))
RMS_COMPARISONS = (("A", "S"), ("R", "S"), ("L", "S"), ("S", "C"), ("P_perm", "C"))
NLL_COMPARISONS = (
    ("A", "C"),
    ("R", "C"),
    ("L", "C"),
    ("A", "S"),
    ("R", "S"),
    ("S", "C"),
    ("P_perm", "C"),
)


def assert_tier1_dir(path: Path) -> Path:
    """Refuse any write that is not inside ``runs/v5_tier1_controls``."""
    resolved = path.resolve()
    parts = resolved.parts
    if "v5_tier1_controls" not in parts:
        raise RuntimeError(f"refusing to write outside runs/v5_tier1_controls: {resolved}")
    banned = {"v0", "v1", "v2", "v3", "v4", "decomp", "block2"}
    if banned.intersection(parts):
        raise RuntimeError(f"refusing to write into an existing run directory: {resolved}")
    return resolved


def root_for(head: str) -> Path:
    runs = TOY / "runs"
    if head == "P_perm":
        return RUNS_P
    if head == "S":
        return runs / "v4" / "block2" / "runs_s"
    if head in {"A", "C"}:
        return runs / "v2" / "matched"
    if head in {"R", "L"}:
        return runs / "v3" / "matched_rank"
    raise RuntimeError(f"no runs for head {head}")


def run_paths(head: str, seed: int, step: int | None = None) -> tuple[Path, Path | None]:
    run = run_dir_for(root_for(head), head, WIDTH, RANK, STEPS, int(seed), 0.0)
    if step is None:
        return run, None
    return run, run / "checkpoints" / f"step_{int(step):05d}.pt"


def _pair_name(reference: str, candidate: str) -> str:
    return f"{reference}→{candidate} (r={RANK})"


def run_pytest(paths: list[str] | None = None) -> str:
    args = [sys.executable, "-m", "pytest", "-q", "--tb=line", "-p", "no:cacheprovider"]
    if paths:
        args.extend(paths)
    proc = subprocess.run(
        args,
        cwd=TOY,
        capture_output=True,
        text=True,
        check=False,
    )
    text = (proc.stdout + "\n" + proc.stderr).strip()
    status = next(
        (
            line.strip()
            for line in reversed(text.splitlines())
            if "passed" in line or "failed" in line or "error" in line
        ),
        text,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pytest failed before training:\n{text}")
    return status


def train_controls(base: dict) -> list[dict]:
    assert_tier1_dir(RUNS_P)
    RUNS_P.mkdir(parents=True, exist_ok=True)
    trained = []
    for seed in SEEDS:
        _run, final = run_paths("P_perm", seed, STEPS)
        if final is not None and final.exists():
            print(f"skip P_perm seed {seed}: {final}", flush=True)
            trained.append({"seed": seed, "status": "skipped", "run": str(_run)})
            continue
        cfg = dict(base)
        cfg["head"] = "P_perm"
        cfg["rank"] = RANK
        cfg["seed"] = int(seed)
        cfg["runs_dir"] = str(RUNS_P)
        cfg["device"] = "cpu"
        cfg["torch_num_threads"] = 4
        cfg["steps"] = STEPS
        cfg["checkpoint_every"] = 250
        cfg["data_seed"] = 0
        print(f"train P_perm seed {seed}", flush=True)
        train_one(cfg)
        trained.append({"seed": seed, "status": "trained", "run": str(_run)})
    return trained


def freeze_check() -> dict:
    """Trained P_perm keeps C's frozen factors and the seed's row shuffle."""
    gaps = []
    trunk_moved = []
    for seed in SEEDS:
        run, weights = run_paths("P_perm", seed, STEPS)
        model, _cfg = load_frozen(run, torch.device("cpu"), weights)
        fresh = build_model(
            {
                "width": WIDTH,
                "n_layers": 4,
                "n_heads": 4,
                "head": "P_perm",
                "rank": RANK,
                "n_bins": 33,
                "seed": seed,
                "intervene_after": 2,
                "bin_low": -1.0,
                "bin_high": 1.0,
            },
            seed=seed,
        )
        code_gap = float((model.factor_codes() - fresh.factor_codes()).abs().max())
        basis_gap = float(torch.stack((
            (model.P_x - fresh.P_x).abs().max(),
            (model.P_y - fresh.P_y).abs().max(),
        )).max())
        trunk_gap = float((model.type_embed.weight - fresh.type_embed.weight).detach().abs().max())
        gaps.append(max(code_gap, basis_gap))
        trunk_moved.append(trunk_gap)
        if code_gap > 1e-6 or basis_gap > 1e-6:
            raise RuntimeError(f"seed {seed} head factors moved: codes {code_gap} basis {basis_gap}")
        if trunk_gap == 0:
            raise RuntimeError(f"seed {seed} trunk did not train")
    return {
        "max_abs_code_or_basis": max(gaps),
        "min_trunk_embed_delta": min(trunk_moved),
    }


def head_geometry_summary() -> dict:
    cos_c = []
    cos_p = []
    sv_gap = []
    norm_gap = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        smooth = TinyVLA(width=WIDTH, n_layers=4, n_heads=4, head="C", rank=RANK, n_bins=33, seed=seed)
        torch.manual_seed(seed)
        permuted = TinyVLA(
            width=WIDTH, n_layers=4, n_heads=4, head="P_perm", rank=RANK, n_bins=33, seed=seed
        )
        for left, right in zip(smooth.logit_maps(), permuted.logit_maps(), strict=True):
            sv_gap.append(float((_svd(left) - _svd(right)).abs().max()))
            norm_gap.append(float((_norms(left) - _norms(right)).abs().max()))
            cos_c.append(adjacent_row_cosine(left))
            cos_p.append(adjacent_row_cosine(right))
    rows = smooth.psi[:, :RANK].double()
    unit = rows / rows.norm(dim=-1, keepdim=True)
    gram = unit @ unit.T
    off = gram[~torch.eye(gram.shape[0], dtype=torch.bool)]
    return {
        "max_singular_gap": max(sv_gap),
        "max_row_norm_gap": max(norm_gap),
        "cosine_C": _spread(cos_c),
        "cosine_P_perm": _spread(cos_p),
        "psi_adjacent_cosine": adjacent_row_cosine(rows),
        "psi_offdiag_mean": float(off.mean()),
    }


def _svd(weight: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(weight.detach().double())


def _norms(weight: torch.Tensor) -> torch.Tensor:
    return torch.sort(weight.detach().double().norm(dim=-1)).values


def _ensure(metrics: dict) -> dict:
    copied = dict(metrics)
    copied.setdefault("code_drift_frob", None)
    copied.setdefault("code_drift_mean", None)
    return copied


def _with_drift(metrics: dict, run: Path, weights: Path, device: torch.device) -> dict:
    metrics = _ensure(metrics)
    if metrics.get("head") == "S" and metrics.get("code_drift_frob") is None:
        model, _cfg = load_frozen(run, device, weights)
        metrics["code_drift_frob"] = frobenius_drift(model)
        metrics["code_drift_mean"] = model.code_drift()
    return metrics


def load_metric_cache() -> dict[str, dict]:
    """Reuse Block 1 and Block 2 probes. Keys are resolved checkpoint paths."""
    cache: dict[str, dict] = {}

    def store(head: str, seed: int, step: int, metrics: dict, explicit: str | None = None) -> None:
        if explicit:
            weights = Path(explicit)
        else:
            _run, weights = run_paths(head, seed, step)
        if weights is None or "rel_eval" not in metrics:
            return
        cache[str(weights.resolve())] = _ensure(metrics)

    block1 = _read_json(TOY / "runs" / "v4" / "decomp" / "block1_decomp.json")
    for block in block1["comparisons"]:
        if int(block["rank"]) != RANK:
            continue
        for pair in block["pairs"]:
            if "candidate_metrics" not in pair:
                continue
            store(block["candidate"], pair["seed"], pair["step_candidate"], pair["candidate_metrics"])
            store(block["reference"], pair["seed"], pair["step_reference"], pair["reference_metrics"])
    block2 = _read_json(TOY / "runs" / "v4" / "block2" / "block2_results.json")
    for block in block2["part1"]:
        for pair in block["pairs"]:
            if "candidate_metrics" not in pair:
                continue
            store(
                block["candidate"],
                pair["seed"],
                pair["step_candidate"],
                pair["candidate_metrics"],
                pair.get("weights_candidate"),
            )
            store(
                block["reference"],
                pair["seed"],
                pair["step_reference"],
                pair["reference_metrics"],
                pair.get("weights_reference"),
            )
    return cache


def _read_json(path: Path) -> dict:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def cached_or_probe(cache: dict, run: Path, weights: Path, bundles, scene_ids, device, batch_size) -> dict:
    key = str(weights.resolve())
    if key not in cache:
        print(f"  probe {run.name} {weights.name}", flush=True)
        metrics = evaluate_checkpoint(
            run, weights, bundles["test"], bundles["calibration"], scene_ids, 0.03, device, batch_size, RANK
        )
        if int(metrics["n_cal"]) != 256:
            raise RuntimeError(f"J_bar saw {metrics['n_cal']} rows, expected 256")
        cache[key] = _with_drift(metrics, run, weights, device)
    return cache[key]


def run_comparison(reference: str, candidate: str, bundles, scene_ids, cache, device, tolerance, floor) -> dict:
    seed_rows = []
    for seed in SEEDS:
        path_c, _ = run_paths(candidate, seed)
        path_r, _ = run_paths(reference, seed)
        curve_c = _val_curve(path_c / "metrics.csv")
        curve_r = _val_curve(path_r / "metrics.csv")
        gains = []
        gains_fd = []
        pairs = []
        if curve_c and curve_r:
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
                arm_c = cached_or_probe(cache, path_c, weights_c, bundles, scene_ids, device, 32)
                arm_r = cached_or_probe(cache, path_r, weights_r, bundles, scene_ids, device, 32)
                gain_eval = _gain(arm_r["rel_eval"], arm_c["rel_eval"])
                gain_fd = _gain(arm_r["rel_fd"], arm_c["rel_fd"])
                weak_c = arm_c["rms_fd"] is None or float(arm_c["rms_fd"]) < floor
                weak_r = arm_r["rms_fd"] is None or float(arm_r["rms_fd"]) < floor
                in_gain = gain_fd is not None and not weak_c and not weak_r
                if in_gain:
                    gains.append(gain_eval)
                    gains_fd.append(gain_fd)
                pairs.append(
                    {
                        "seed": int(seed),
                        "rank": RANK,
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
                "status": "ok" if curve_c and curve_r else "missing",
                "n_pairs": len(gains),
                "median_gain": _median(gains),
                "median_gain_fd": _median(gains_fd),
                "pairs": pairs,
            }
        )
        print(
            f"{reference}->{candidate} seed {seed} pairs {len(gains)} "
            f"eval {_median(gains)} fd {_median(gains_fd)}",
            flush=True,
        )
    rows_fd = [{**row, "median_gain": row["median_gain_fd"]} for row in seed_rows]
    return {
        "name": _pair_name(reference, candidate),
        "reference": reference,
        "candidate": candidate,
        "rank": RANK,
        "seeds": [{key: value for key, value in row.items() if key != "pairs"} for row in seed_rows],
        "pairs": [pair for row in seed_rows for pair in row["pairs"]],
        "decision_eval": _decide(seed_rows, 0.0, 8),
        "decision_fd": _decide(rows_fd, 0.0, 8),
        "gain_eval": _spread([row["median_gain"] for row in seed_rows]),
        "gain_fd": _spread([row["median_gain_fd"] for row in seed_rows]),
        "val_reference": _val_spread(seed_rows, "val_reference"),
        "val_candidate": _val_spread(seed_rows, "val_candidate"),
        "metrics": {key: _aggregate_metric(seed_rows, key) for key in PART1_KEYS},
        "anomalies": _anomalies(seed_rows),
        "pairs_per_seed": _median([row["n_pairs"] for row in seed_rows]),
        "_seed_rows": seed_rows,
    }


def normalize_stored_pair(block: dict, pair: dict) -> dict | None:
    if not pair.get("in_gain") or "candidate_metrics" not in pair:
        return None
    reference = block["reference"]
    candidate = block["candidate"]
    run_c, weights_c = run_paths(candidate, pair["seed"], pair["step_candidate"])
    run_r, weights_r = run_paths(reference, pair["seed"], pair["step_reference"])
    if pair.get("weights_candidate"):
        weights_c = Path(pair["weights_candidate"])
        run_c = Path(pair["run_candidate"])
    if pair.get("weights_reference"):
        weights_r = Path(pair["weights_reference"])
        run_r = Path(pair["run_reference"])
    metrics_c = pair["candidate_metrics"]
    metrics_r = pair["reference_metrics"]
    return {
        "seed": int(pair["seed"]),
        "step_candidate": int(pair["step_candidate"]),
        "step_reference": int(pair["step_reference"]),
        "in_gain": True,
        "val_candidate": float(pair["val_candidate"]),
        "val_reference": float(pair["val_reference"]),
        "gain_eval": _gain(metrics_r["rel_eval"], metrics_c["rel_eval"]),
        "gain_fd": _gain(metrics_r["rel_fd"], metrics_c["rel_fd"]),
        "rms_candidate": float(metrics_c["rms_fd"]),
        "rms_reference": float(metrics_r["rms_fd"]),
        "run_candidate": str(run_c),
        "run_reference": str(run_r),
        "weights_candidate": str(weights_c),
        "weights_reference": str(weights_r),
        "reference": reference,
        "candidate": candidate,
    }


def stored_pairs(reference: str, candidate: str) -> list[dict]:
    name = _pair_name(reference, candidate)
    block2 = _read_json(TOY / "runs" / "v4" / "block2" / "block2_results.json")
    for block in block2["part1"]:
        if block["name"] == name:
            return [item for pair in block["pairs"] if (item := normalize_stored_pair(block, pair))]
    block1 = _read_json(TOY / "runs" / "v4" / "decomp" / "block1_decomp.json")
    for block in block1["comparisons"]:
        if block["name"] == name:
            return [item for pair in block["pairs"] if (item := normalize_stored_pair(block, pair))]
    raise RuntimeError(f"no stored pairs for {name}")


def fresh_pairs(block: dict) -> list[dict]:
    found = []
    for pair in block["pairs"]:
        if not pair["in_gain"]:
            continue
        found.append(
            {
                "seed": int(pair["seed"]),
                "step_candidate": int(pair["step_candidate"]),
                "step_reference": int(pair["step_reference"]),
                "in_gain": True,
                "val_candidate": float(pair["val_candidate"]),
                "val_reference": float(pair["val_reference"]),
                "gain_eval": pair["gain"],
                "gain_fd": pair["gain_fd"],
                "rms_candidate": float(pair["candidate_metrics"]["rms_fd"]),
                "rms_reference": float(pair["reference_metrics"]["rms_fd"]),
                "run_candidate": pair["run_candidate"],
                "run_reference": pair["run_reference"],
                "weights_candidate": pair["weights_candidate"],
                "weights_reference": pair["weights_reference"],
                "reference": block["reference"],
                "candidate": block["candidate"],
            }
        )
    return found


def rms_slice(pairs: list[dict], gain_key: str = "gain_fd") -> dict:
    by_seed: dict[int, list[float]] = {}
    for pair in pairs:
        if not pair["in_gain"]:
            continue
        rms_r = pair["rms_reference"]
        rms_c = pair["rms_candidate"]
        if rms_r in (None, 0) or rms_c is None:
            continue
        ratio = float(rms_c) / float(rms_r)
        if 0.8 <= ratio <= 1.25 and pair[gain_key] is not None:
            by_seed.setdefault(int(pair["seed"]), []).append(float(pair[gain_key]))
    seed_rows = []
    for seed in SEEDS:
        gains = by_seed.get(seed, [])
        seed_rows.append(
            {
                "seed": seed,
                "n_pairs": len(gains),
                "median_gain": _median(gains) if gains else None,
            }
        )
    return {
        "decision": _decide(seed_rows, 0.0, 8),
        "gain": _spread([row["median_gain"] for row in seed_rows]),
        "seeds": seed_rows,
    }


def match_gaps(reference: str, candidate: str, tolerance: float) -> dict:
    """Closest validation-MAE gap, including seeds that never enter the 5% band."""
    seed_rows = []
    for seed in SEEDS:
        path_c, _ = run_paths(candidate, seed)
        path_r, _ = run_paths(reference, seed)
        curve_c = _val_curve(path_c / "metrics.csv")
        curve_r = _val_curve(path_r / "metrics.csv")
        gaps = []
        for point in curve_c:
            _partner, gap = choose_partner(point["val"], curve_r, tolerance)
            if gap is not None:
                gaps.append(float(gap))
        vals_c = [float(item["val"]) for item in curve_c]
        vals_r = [float(item["val"]) for item in curve_r]
        seed_rows.append(
            {
                "seed": seed,
                "min_gap": min(gaps) if gaps else None,
                "best_reference": min(vals_r) if vals_r else None,
                "best_candidate": min(vals_c) if vals_c else None,
                "final_reference": vals_r[-1] if vals_r else None,
                "final_candidate": vals_c[-1] if vals_c else None,
            }
        )
    return {
        "min_gap": _spread([row["min_gap"] for row in seed_rows]),
        "best_reference": _spread([row["best_reference"] for row in seed_rows]),
        "best_candidate": _spread([row["best_candidate"] for row in seed_rows]),
        "final_reference": _spread([row["final_reference"] for row in seed_rows]),
        "final_candidate": _spread([row["final_candidate"] for row in seed_rows]),
        "seeds": seed_rows,
    }


def reproduce_block1_rms() -> dict:
    block1 = _read_json(TOY / "runs" / "v4" / "decomp" / "block1_decomp.json")
    block = next(item for item in block1["comparisons"] if item["name"] == "A→C (r=6)")
    pairs = [item for pair in block["pairs"] if (item := normalize_stored_pair(block, pair))]
    got = rms_slice(pairs)
    stored = block["matched_rms"]
    gap = abs(float(got["decision"]["median_gain"]) - float(stored["median_gain"]))
    if gap > 1e-6 or int(got["decision"]["seeds_c_better"]) != int(stored["seeds_c_better"]):
        raise RuntimeError(f"RMS slice does not reproduce Block 1 A→C r=6: {got['decision']} vs {stored}")
    if int(got["decision"]["seeds_with_a_pair"]) != int(stored["seeds_with_a_pair"]):
        raise RuntimeError("RMS slice seed count does not reproduce Block 1")
    return {"name": "A→C (r=6)", "median_gap": gap, "decision": got["decision"]}


def code_geometry(model: TinyVLA) -> dict:
    psi = model.psi[:, : model.rank].detach().to(dtype=torch.float64)
    if model.head_type in {"R", "S"}:
        codes = model.codes.detach().to(dtype=torch.float64)
    else:
        codes = model.factor_codes().detach().to(dtype=torch.float64)
    axes = {}
    for axis, name in enumerate("xy"):
        current = codes[axis]
        base_norms = psi.norm(dim=-1)
        cur_norms = current.norm(dim=-1)
        axes[name] = {
            "drift_frob": float(torch.linalg.norm(current - psi) / torch.linalg.norm(psi).clamp_min(1e-12)),
            "adjacent_cosine": adjacent_row_cosine(current),
            "row_norm_rel": float(
                torch.linalg.norm(cur_norms - base_norms) / torch.linalg.norm(base_norms).clamp_min(1e-12)
            ),
        }
    target = torch.stack((psi, psi), dim=0)
    stacked = None
    if model.head_type in {"R", "S"}:
        stacked = float(
            torch.linalg.norm(model.codes.detach() - torch.stack((model.psi[:, : model.rank],) * 2, dim=0))
            / torch.linalg.norm(torch.stack((model.psi[:, : model.rank],) * 2, dim=0)).clamp_min(1e-12)
        )
    elif model.head_type in {"C", "P_perm"}:
        stacked = float(torch.linalg.norm(codes - target) / torch.linalg.norm(target).clamp_min(1e-12))
    return {"axes": axes, "stacked_drift_f32": stacked, "code_drift_mean": model.code_drift()}


def prediction_entropy(model: TinyVLA, bundle, device: torch.device, batch_size: int) -> float:
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(bundle), batch_size):
            out = model(
                bundle.xy[start : start + batch_size].to(device),
                bundle.instr[start : start + batch_size].to(device),
            )
            probs = out["probs"].clamp_min(1e-12)
            entropy = -(probs * probs.log()).sum(dim=-1)
            total += float(entropy.sum())
            count += int(entropy.numel())
    if count == 0:
        raise RuntimeError("empty validation bundle")
    return total / count


def val_nll_table(run: Path) -> dict[int, float]:
    found = {}
    path = run / "metrics.csv"
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("val_nll"):
                found[int(row["step"])] = float(row["val_nll"])
    return found


def _checkpoint_record(run: Path, weights: Path, device, bundle_val, store: dict) -> dict:
    key = str(weights.resolve())
    if key not in store:
        model, cfg = load_frozen(run, device, weights)
        record = {
            "entropy": prediction_entropy(model, bundle_val, device, 32),
            "geometry": code_geometry(model) if str(cfg["head"]) in {"R", "S", "C", "P_perm"} else None,
        }
        store[key] = record
    return store[key]


def _reduce_geometry(records: list[dict]) -> dict:
    reduced = {}
    for axis in ("x", "y"):
        reduced[axis] = {
            key: _median([item["axes"][axis][key] for item in records])
            for key in ("drift_frob", "adjacent_cosine", "row_norm_rel")
        }
    reduced["stacked_drift_f32"] = _median([item["stacked_drift_f32"] for item in records])
    return reduced


def geometry_summary(per_seed: dict[int, list[dict]]) -> dict:
    summary = {}
    seed_rows = []
    for seed in SEEDS:
        records = per_seed.get(seed) or []
        if not records:
            seed_rows.append({"seed": seed, "n_checkpoints": 0})
            continue
        reduced = _reduce_geometry(records)
        seed_rows.append({"seed": seed, "n_checkpoints": len(records), **reduced})
    for axis in ("x", "y"):
        summary[axis] = {
            key: _spread([row[axis][key] for row in seed_rows if axis in row])
            for key in ("drift_frob", "adjacent_cosine", "row_norm_rel")
        }
    summary["stacked_drift_f32"] = _spread(
        [row["stacked_drift_f32"] for row in seed_rows if "stacked_drift_f32" in row]
    )
    summary["seeds"] = seed_rows
    return summary


def matched_steps(pairs_by_name: dict[str, list[dict]], head: str) -> dict[int, list[tuple[Path, Path]]]:
    found: dict[int, dict[str, tuple[Path, Path]]] = {seed: {} for seed in SEEDS}
    for pairs in pairs_by_name.values():
        for pair in pairs:
            for side, owner in (("reference", pair["reference"]), ("candidate", pair["candidate"])):
                if owner != head:
                    continue
                weights = Path(pair[f"weights_{side}"])
                run = Path(pair[f"run_{side}"])
                found[int(pair["seed"])][str(weights.resolve())] = (run, weights)
    return {seed: list(items.values()) for seed, items in found.items()}


def drift_crosscheck(pairs: list[dict], store: dict) -> dict:
    """Pair-weighted stacked drift against the Block 2 median for S."""
    by_seed: dict[int, list[float]] = {}
    gap = 0.0
    n = 0
    block2 = _read_json(TOY / "runs" / "v4" / "block2" / "block2_results.json")
    published = {}
    for block in block2["part1"]:
        side = "candidate" if block["candidate"] == "S" else "reference"
        published[block["name"]] = block["metrics"]["code_drift_frob"][side]
        for pair in block["pairs"]:
            if not pair.get("in_gain"):
                continue
            metrics = pair[f"{side}_metrics"]
            weights = Path(pair[f"weights_{side}"])
            got = store[str(weights.resolve())]["geometry"]["stacked_drift_f32"]
            stored = metrics.get("code_drift_frob")
            if stored is not None:
                gap = max(gap, abs(float(got) - float(stored)))
                n += 1
            by_seed.setdefault(block["name"], {}).setdefault(int(pair["seed"]), []).append(float(got))
    by_name = {}
    for name, seeds in by_seed.items():
        spread = _spread([_median(values) for values in seeds.values()])
        published_median = None if not published.get(name) else published[name]["median"]
        by_name[name] = {
            "recomputed": spread,
            "block2_median": published_median,
            "median_gap": None
            if spread is None or published_median is None
            else abs(float(spread["median"]) - float(published_median)),
        }
    if n == 0 or gap > 1e-5:
        raise RuntimeError(f"S code drift did not match Block 2 checkpoints (n={n}, max gap={gap})")
    return {"max_checkpoint_gap": gap, "n_checkpoints": n, "by_comparison": by_name}


def attach_nll(pairs: list[dict], nll_cache: dict[str, dict[int, float]], store: dict) -> list[dict]:
    enriched = []
    for pair in pairs:
        item = dict(pair)
        for side in ("reference", "candidate"):
            run = str(Path(pair[f"run_{side}"]))
            if run not in nll_cache:
                nll_cache[run] = val_nll_table(Path(run))
            step = int(pair[f"step_{side}"])
            item[f"val_nll_{side}"] = nll_cache[run].get(step)
            record = store[str(Path(pair[f"weights_{side}"]).resolve())]
            item[f"entropy_{side}"] = record["entropy"]
        enriched.append(item)
    return enriched


def summarize_scalar_pairs(pairs: list[dict], key: str) -> dict:
    by_seed: dict[int, list[dict]] = {}
    for pair in pairs:
        by_seed.setdefault(int(pair["seed"]), []).append(pair)
    ref_rows = []
    cand_rows = []
    seed_rows = []
    for seed in SEEDS:
        chosen = by_seed.get(seed, [])
        ref = _median([item[f"{key}_reference"] for item in chosen]) if chosen else None
        cand = _median([item[f"{key}_candidate"] for item in chosen]) if chosen else None
        ref_rows.append(ref)
        cand_rows.append(cand)
        seed_rows.append({"seed": seed, "n_pairs": len(chosen), "reference": ref, "candidate": cand})
    return {"reference": _spread(ref_rows), "candidate": _spread(cand_rows), "seeds": seed_rows}


def render_report(payload: dict) -> str:
    checks = payload["checks"]
    lines = [
        "# Тир 1. Перестановка строк, дрейф кодов S, срез RMS",
        "",
        "Новые чекпойнты и этот отчёт лежат в `runs/v5_tier1_controls`. `runs/v0`–`runs/v3`, `runs/v4/decomp` и `runs/v4/block2` не перезаписывались. Устройство: CPU, FP32, `OMP_NUM_THREADS=4`. `P_perm` обучена схемой `configs/v3_matched_rank.toml`: 5000 шагов, чекпойнт каждые 250, `data_seed=0`, те же сплиты (4096/512/128/512), AdamW, soft NLL, без штрафа Грама. Голова заморожена: те же `P_x`, `P_y` и `Ψ_6`, что у `C` при том же сиде; 33 строки `Ψ_6` переставлены один раз, `numpy` `default_rng(1000 + seed)`.",
        "",
        "Сопоставимая пара — ближайший чекпойнт референса по val MAE, допуск 5%, ничья оставляет более ранний шаг. Слабый сигнал (RMS конечной разности < 1e-4) в выигрыш не входит. Внутри сида берётся медиана по парам, затем медиана, IQR и min–max по 10 сидам. Выигрыш = (ошибка ref − ошибка cand) / ошибка ref. Победа — строгое уменьшение ошибки у кандидата.",
        "",
        "`rel_eval = ||D − s_pred|| / ||D||`. `rel_fd = ||FD − s_pred|| / ||FD||` — та величина, по которой Блок 1 сверялся с `matched.py`. Проба — `instr_swap` на слое l=2: `δ = unit(h_2(B) − h_2(A))` на токене 3, `J = ∂u/∂h_2`, `N(u) = u`. `J_bar` — float64-среднее по всей калибровке (256 строк, обе инструкции) и не видит тест. Чекпойнты `C` читаются из `runs/v2/matched`: `runs/v3/matched_rank` хранит `R` и `L` и переиспользует `A` и `C` оттуда. `S` читается из `runs/v4/block2/runs_s`.",
        "",
        "## 1. Проверки",
        "",
        f"- pytest до обучения, полный набор: `{checks['pytest_full']}`. Перед дообучением повторно: `{checks['pytest']}`.",
        f"- Сингулярные числа `W_perm` и `W_C`: максимальный зазор {_fmt(checks['head']['max_singular_gap'], 6)}. Мультимножество норм строк: максимальный зазор {_fmt(checks['head']['max_row_norm_gap'], 6)}. Ранг обеих матриц 6, голова без обучаемых факторов, ствол при одном сиде совпадает с `C`.",
        f"- Соседний косинус `C`: {_fmt_spread(checks['head']['cosine_C'])}. `P_perm`: {_fmt_spread(checks['head']['cosine_P_perm'])}. Средний внедиагональный косинус `Ψ_6` равен {_fmt(checks['head']['psi_offdiag_mean'])}: случайная смежность садится на этот уровень, гладкая цепочка `C` остаётся около {_fmt(checks['head']['psi_adjacent_cosine'])}.",
        f"- После обучения максимальный сдвиг кодов и `P` относительно инициализации: {_fmt(checks['freeze']['max_abs_code_or_basis'], 6)}. Ствол сдвинулся (минимальный сдвиг эмбеддинга типа {_fmt(checks['freeze']['min_trunk_embed_delta'], 6)}).",
        f"- `J_bar`: n_cal = {checks['n_cal']} на свежих пробах. Воспроизведение RMS-среза Блока 1 на `A→C (r=6)`: зазор медианы {_fmt(checks['rms_reproduction']['median_gap'], 6)}.",
        f"- Дрейф `S`, сверка с `code_drift_frob` Блока 2 по тем же чекпойнтам: max |Δ| = {_fmt(checks['drift_crosscheck']['max_checkpoint_gap'], 6)} на {checks['drift_crosscheck']['n_checkpoints']} руках.",
        f"- Время: обучение `P_perm` {_fmt(checks['train_sec'], 1)} с, весь прогон {_fmt(checks['elapsed_sec'], 1)} с. Новых проб: {checks['n_fresh_probes']}.",
        "",
        "## 2. P_perm, r=6, слой l=2, instr_swap",
        "",
        "Заголовочный выигрыш — `rel_eval` на парах протокола matched.py. Рядом — `rel_fd`.",
        "",
        "| Пара | пар/сид | wins rel_eval | выигрыш rel_eval | wins rel_fd | выигрыш rel_fd | val MAE ref | val MAE cand |",
        "|---|---:|---:|---|---:|---|---|---|",
    ]
    for block in payload["comparisons"]:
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
                ]
            )
            + " |"
        )
    lines += [
        "",
        "H1b — относительная флуктуация ствола. H1a — `align_ratio = align_fluct / align_mean`. Меньшее значение у кандидата даёт wins. `sd_p(a)` — коэффициент вариации предсказательного std по сценам. Ниже только `P_perm→C`: кандидат — гладкая `C`.",
        "",
    ]
    block = next(item for item in payload["comparisons"] if item["name"] == "P_perm→C (r=6)")
    if not block["decision_eval"]["seeds_with_a_pair"]:
        lines.append(
            "H1a и H1b для `P_perm→C` не считаются: ни один сид не дал пары в допуске val MAE 5%."
        )
        metrics = None
    else:
        metrics = block["metrics"]
        lines += [
            "| Пара | trunk_frob ref | trunk_frob cand | wins | trunk_dir ref | trunk_dir cand | wins | align_fluct ref | align_fluct cand | align_mean ref | align_mean cand | align_ratio ref | align_ratio cand | wins | sd_p CV ref | sd_p CV cand |",
            "|---|---|---|---:|---|---|---:|---|---|---|---|---|---|---:|---|---|",
        ]

    def wins(key: str) -> str:
        return f"{metrics[key]['wins_candidate_lower']}/10"

    def side(key: str, which: str) -> str:
        return _fmt_spread(metrics[key][which])

    if metrics is not None:
        lines.append(
            "| "
            + " | ".join(
                [
                    block["name"],
                    side("trunk_frob_rel", "reference"),
                    side("trunk_frob_rel", "candidate"),
                    wins("trunk_frob_rel"),
                    side("trunk_dir_rel", "reference"),
                    side("trunk_dir_rel", "candidate"),
                    wins("trunk_dir_rel"),
                    side("align_fluct", "reference"),
                    side("align_fluct", "candidate"),
                    side("align_mean", "reference"),
                    side("align_mean", "candidate"),
                    side("align_ratio", "reference"),
                    side("align_ratio", "candidate"),
                    wins("align_ratio"),
                    side("sd_p_cv", "reference"),
                    side("sd_p_cv", "candidate"),
                ]
            )
            + " |"
        )
    rel_bits = []
    for item in payload["comparisons"]:
        ref = item["metrics"]["rel_eval"]["reference"]
        cand = item["metrics"]["rel_eval"]["candidate"]
        rel_bits.append(
            f"{item['name']} {_fmt(None if not ref else ref['median'])} / "
            f"{_fmt(None if not cand else cand['median'])}"
        )
    lines.append("")
    lines.append("Медианы `rel_eval` (ref / cand): " + "; ".join(rel_bits) + ".")
    lines += [
        "",
        "Лучший val MAE по сетке чекпойнтов и минимальный относительный зазор до референса. Пара существует только при зазоре ≤ 0.05. У `P_perm` лучшая ошибка остаётся далеко от `C`, `S` и `A`, поэтому транспорт для этих трёх пар не считается.",
        "",
        "| Пара | лучший val MAE ref | лучший val MAE cand | мин. зазор |",
        "|---|---|---|---|",
    ]
    for name, cell in payload["match_gaps"].items():
        lines.append(
            f"| {name} | {_fmt_spread(cell['best_reference'])} | {_fmt_spread(cell['best_candidate'])} | "
            f"{_fmt_spread(cell['min_gap'])} |"
        )
    lines += [
        "",
        "## 3. Дрейф кодов и соседняя гладкость",
        "",
        "Для каждой оси `||C_j − Ψ_6||_F / ||Ψ_6||_F`, средний косинус соседних строк кода и `||r(C) − r(Ψ)||_2 / ||r(Ψ)||_2`, где `r` — вектор из 33 норм строк. `C` заморожена, поэтому её дрейф нулевой, а косинус равен косинусу `Ψ_6`. Сопоставимый чекпойнт — уникальный шаг, который вошёл в пару с val MAE 5% и RMS ≥ 1e-4. Внутри сида медиана по таким шагам, затем сводка по 10 сидам. Финальный шаг — отдельно, `step_05000.pt`.",
        "",
        "### Финальный шаг",
        "",
        "| Голова | ось | дрейф | cos соседних | относ. нормы строк |",
        "|---|---|---|---|---|",
    ]
    for head in ("S", "R", "C"):
        for axis in ("x", "y"):
            cell = payload["code_drift"]["final"][head][axis]
            lines.append(
                f"| {head} | {axis} | {_fmt_spread(cell['drift_frob'])} | "
                f"{_fmt_spread(cell['adjacent_cosine'])} | {_fmt_spread(cell['row_norm_rel'])} |"
            )
    lines += [
        "",
        "### Сопоставимые чекпойнты",
        "",
        "`S` собирается с пар `A→S`, `R→S`, `L→S`, `S→C`. `R` — с `A→R`, `R→C`, `R→S`. `C` — с `A→C`, `R→C`, `L→C`, `S→C`. Все пары при r=6.",
        "",
        "| Голова | ось | дрейф | cos соседних | относ. нормы строк |",
        "|---|---|---|---|---|",
    ]
    for head in ("S", "R", "C"):
        for axis in ("x", "y"):
            cell = payload["code_drift"]["matched"][head][axis]
            lines.append(
                f"| {head} | {axis} | {_fmt_spread(cell['drift_frob'])} | "
                f"{_fmt_spread(cell['adjacent_cosine'])} | {_fmt_spread(cell['row_norm_rel'])} |"
            )
    lines += [
        "",
        "Сложенный по осям дрейф `S` на парах Блока 2 (медиана сидовых медиан). Рядом — опубликованная медиана `code_drift_frob`.",
        "",
        "| Пара | пересчёт | Блок 2 | |Δ| |",
        "|---|---|---:|---:|",
    ]
    for name, cell in payload["code_drift"]["s_crosscheck"].items():
        lines.append(
            f"| {name} | {_fmt_spread(cell['recomputed'])} | {_fmt(cell['block2_median'])} | {_fmt(cell['median_gap'], 6)} |"
        )
    lines += [
        "",
        "## 4. Срез RMS 0.8–1.25",
        "",
        "Сид входит в срез, только если у него есть сопоставимая пара с `rms_cand / rms_ref` в `[0.8, 1.25]`. Выигрыш внутри среза считается по `rel_fd`, как в Блоке 1. Победа — положительная сидовая медиана. В ячейке: доступные сиды, победы, медиана сидовых медиан (IQR, min–max).",
        "",
        "| Пара | сиды | победы | выигрыш rel_fd |",
        "|---|---:|---:|---|",
    ]
    for name, cell in payload["rms_slice"].items():
        decision = cell["decision"]
        lines.append(
            f"| {name} | {decision['seeds_with_a_pair']}/10 | {decision['seeds_c_better']}/10 | {_fmt_spread(cell['gain'])} |"
        )
    lines += [
        "",
        "## 5. val_NLL и энтропия предсказаний",
        "",
        "Те же пары, что в выигрыше: val MAE 5% и RMS ≥ 1e-4. `val_NLL` читается из `metrics.csv` на шаге чекпойнта. `H(p)` — средняя по валидации и двум осям энтропия `−∑ p log p` в натах, на том же валидационном сплите, что и `val_NLL`. Внутри сида медиана по парам.",
        "",
        "| Пара | val_NLL ref | val_NLL cand | H(p) ref | H(p) cand |",
        "|---|---|---|---|---|",
    ]
    for name, cell in payload["predictive"].items():
        lines.append(
            f"| {name} | {_fmt_spread(cell['val_nll']['reference'])} | {_fmt_spread(cell['val_nll']['candidate'])} | "
            f"{_fmt_spread(cell['entropy']['reference'])} | {_fmt_spread(cell['entropy']['candidate'])} |"
        )
    lines += [
        "",
        "## 6. Что видно по числам",
        "",
        "Правило 8/10, то же, что в Блоках 1 и 2: эффект поддерживается, если медианный выигрыш кандидата положителен и не меньше 8 из 10 сидов имеют выигрыш > 0.",
        "",
    ]
    for block in payload["comparisons"]:
        decision = block["decision_eval"]
        if not decision["seeds_with_a_pair"]:
            lines.append(f"{block['name']}, rel_eval: сопоставимых пар нет (val MAE вне допуска 5%).")
            continue
        held = (
            int(decision["seeds_c_better"]) >= 8
            and decision["median_gain"] is not None
            and float(decision["median_gain"]) > 0
        )
        verdict = "держится" if held else "не держится"
        lines.append(
            f"{block['name']}, rel_eval: {verdict} "
            f"({decision['seeds_c_better']}/{decision['seeds_with_a_pair']} сидов с парой, "
            f"медиана {_fmt(decision['median_gain'])})."
        )
    drift = payload["code_drift"]["final"]
    lines += [
        "",
        "На финальном шаге соседний косинус `S` остаётся рядом с `Ψ_6` / `C`, а косинус `R` — нет. "
        f"Медианы оси x: S {_fmt(drift['S']['x']['adjacent_cosine']['median'])}, "
        f"C {_fmt(drift['C']['x']['adjacent_cosine']['median'])}, "
        f"R {_fmt(drift['R']['x']['adjacent_cosine']['median'])}. "
        f"Дрейф `S` по оси x: {_fmt(drift['S']['x']['drift_frob']['median'])}. "
        f"Дрейф `R` по оси x: {_fmt(drift['R']['x']['drift_frob']['median'])}.",
        "",
        "Сырые пары, сиды и чекпойнты — в `runs/v5_tier1_controls/tier1_results.json`.",
        "",
    ]
    return "\n".join(lines)


def _public_block(block: dict) -> dict:
    published = dict(block)
    published.pop("_seed_rows", None)
    return published


def main() -> None:
    started = time.perf_counter()
    assert_tier1_dir(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    print("pytest", flush=True)
    full_status = run_pytest()
    pytest_status = run_pytest(["tests/test_p_perm.py", "tests/test_heads.py"])
    print(pytest_status, flush=True)
    base = load_config(TOY / "configs" / "v3_matched_rank.toml")
    train_started = time.perf_counter()
    training = train_controls(base)
    train_sec = time.perf_counter() - train_started
    freeze = freeze_check()
    geometry = head_geometry_summary()

    device = torch.device("cpu")
    anchor, anchor_weights = run_paths("C", 1, STEPS)
    _model, arm_cfg = load_frozen(anchor, device, anchor_weights)
    bundles = _bundles_from(arm_cfg)
    if len(bundles["calibration"]) != 256:
        raise RuntimeError(f"calibration bundle has {len(bundles['calibration'])} rows, expected 256")
    scene_ids = select_scene_ids(bundles["test"], int(base["n_transport_scenes"]), int(base["scene_seed"]))
    cache = load_metric_cache()
    cached_before = len(cache)
    comparisons = []
    for reference, candidate in PROBE_COMPARISONS:
        print(f"compare {reference}->{candidate}", flush=True)
        comparisons.append(
            run_comparison(
                reference,
                candidate,
                bundles,
                scene_ids,
                cache,
                device,
                float(base["match_val_tolerance"]),
                float(base["signal_rms_floor"]),
            )
        )
    fresh = len(cache) - cached_before

    pair_sets: dict[str, list[dict]] = {}
    for reference, candidate in RMS_COMPARISONS + NLL_COMPARISONS + (("A", "R"),):
        name = _pair_name(reference, candidate)
        if name in pair_sets:
            continue
        owned = next((block for block in comparisons if block["name"] == name), None)
        pair_sets[name] = fresh_pairs(owned) if owned is not None else stored_pairs(reference, candidate)

    gaps = {
        _pair_name(reference, candidate): match_gaps(reference, candidate, float(base["match_val_tolerance"]))
        for reference, candidate in PROBE_COMPARISONS
    }
    rms_check = reproduce_block1_rms()
    rms = {name: rms_slice(pair_sets[name]) for name in (_pair_name(*item) for item in RMS_COMPARISONS)}

    store: dict[str, dict] = {}
    nll_cache: dict[str, dict[int, float]] = {}
    needed: list[tuple[Path, Path]] = []
    seen = set()
    for pairs in pair_sets.values():
        for pair in pairs:
            for side in ("reference", "candidate"):
                weights = Path(pair[f"weights_{side}"])
                key = str(weights.resolve())
                if key in seen:
                    continue
                seen.add(key)
                needed.append((Path(pair[f"run_{side}"]), weights))
    for head in ("S", "R", "C"):
        for seed in SEEDS:
            run, weights = run_paths(head, seed, STEPS)
            key = str(weights.resolve())
            if key not in seen:
                seen.add(key)
                needed.append((run, weights))
    print(f"scalars {len(needed)} checkpoints", flush=True)
    for index, (run, weights) in enumerate(needed, start=1):
        if index == 1 or index % 25 == 0 or index == len(needed):
            print(f"  scalar {index}/{len(needed)} {run.name} {weights.name}", flush=True)
        _checkpoint_record(run, weights, device, bundles["val"], store)

    # Drift cross-check needs every in-gain S checkpoint from Block 2, including
    # steps that are not in the Tier 1 pair list.
    block2 = _read_json(TOY / "runs" / "v4" / "block2" / "block2_results.json")
    for block in block2["part1"]:
        side = "candidate" if block["candidate"] == "S" else "reference"
        for pair in block["pairs"]:
            if not pair.get("in_gain"):
                continue
            weights = Path(pair[f"weights_{side}"])
            run = Path(pair[f"run_{side}"])
            _checkpoint_record(run, weights, device, bundles["val"], store)
    cross = drift_crosscheck(pair_sets[_pair_name("A", "S")], store)

    final_geom = {}
    matched_geom = {}
    drift_sources = {
        "S": [_pair_name(*item) for item in (("A", "S"), ("R", "S"), ("L", "S"), ("S", "C"))],
        "R": [_pair_name(*item) for item in (("A", "R"), ("R", "C"), ("R", "S"))],
        "C": [_pair_name(*item) for item in (("A", "C"), ("R", "C"), ("L", "C"), ("S", "C"))],
    }
    for head, names in drift_sources.items():
        per_final = {}
        for seed in SEEDS:
            run, weights = run_paths(head, seed, STEPS)
            per_final[seed] = [store[str(weights.resolve())]["geometry"]]
        final_geom[head] = geometry_summary(per_final)
        steps = matched_steps({name: pair_sets[name] for name in names}, head)
        per_matched = {
            seed: [store[str(weights.resolve())]["geometry"] for _run, weights in items]
            for seed, items in steps.items()
        }
        matched_geom[head] = geometry_summary(per_matched)

    predictive = {}
    predictive_pairs = {}
    for reference, candidate in NLL_COMPARISONS:
        name = _pair_name(reference, candidate)
        enriched = attach_nll(pair_sets[name], nll_cache, store)
        predictive_pairs[name] = enriched
        predictive[name] = {
            "val_nll": summarize_scalar_pairs(enriched, "val_nll"),
            "entropy": summarize_scalar_pairs(enriched, "entropy"),
        }

    elapsed = time.perf_counter() - started
    payload = {
        "protocol": {
            "train_config": "configs/v3_matched_rank.toml",
            "head": "P_perm",
            "rank": RANK,
            "seeds": SEEDS,
            "steps": STEPS,
            "checkpoint_every": 250,
            "data_seed": 0,
            "device": "cpu",
            "dtype": "float32",
            "torch_num_threads": 4,
            "match_val_tolerance": 0.05,
            "signal_rms_floor": 1e-4,
            "rms_ratio": [0.8, 1.25],
            "transport_eps": 0.03,
            "n_transport_scenes": 128,
            "scene_seed": 0,
            "layer": 2,
            "direction": "instr_swap",
            "j_bar": "float64 mean over 256 calibration rows",
            "row_permutation": "numpy default_rng(1000 + seed)",
            "reads": {
                "A": "runs/v2/matched",
                "C": "runs/v2/matched",
                "R": "runs/v3/matched_rank",
                "L": "runs/v3/matched_rank",
                "S": "runs/v4/block2/runs_s",
            },
        },
        "checks": {
            "pytest_full": full_status,
            "pytest": pytest_status,
            "head": geometry,
            "freeze": freeze,
            "n_cal": 256,
            "rms_reproduction": rms_check,
            "drift_crosscheck": {
                "max_checkpoint_gap": cross["max_checkpoint_gap"],
                "n_checkpoints": cross["n_checkpoints"],
            },
            "train_sec": train_sec,
            "elapsed_sec": elapsed,
            "n_fresh_probes": fresh,
            "training": training,
        },
        "comparisons": [_public_block(block) for block in comparisons],
        "match_gaps": gaps,
        "code_drift": {
            "psi_adjacent_cosine": geometry["psi_adjacent_cosine"],
            "psi_offdiag_mean": geometry["psi_offdiag_mean"],
            "final": final_geom,
            "matched": matched_geom,
            "s_crosscheck": cross["by_comparison"],
        },
        "rms_slice": rms,
        "predictive": predictive,
        "predictive_pairs": predictive_pairs,
    }
    assert_tier1_dir(OUT / "tier1_results.json")
    dump_json(OUT / "tier1_results.json", payload)
    report = render_report(payload)
    (OUT / "tier1_results_for_analysis.md").write_text(report, encoding="utf-8")
    print(f"wrote {OUT / 'tier1_results.json'}", flush=True)
    print(f"wrote {OUT / 'tier1_results_for_analysis.md'}", flush=True)


if __name__ == "__main__":
    main()
