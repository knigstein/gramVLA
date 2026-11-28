"""E2 metrics for the bimodal task. Checkpoints are already chosen on validation."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch
from torch import Tensor

from .data import generate_bundles
from .evaluate import dump_json, load_checkpoint
from .train import load_config, run_dir_for


def _nearest_bin(action: Tensor, centers: Tensor) -> Tensor:
    return (action.unsqueeze(-1) - centers).abs().argmin(dim=-1)


def _window_mass(probs: Tensor, bins: Tensor, half: int) -> Tensor:
    n_bins = probs.shape[-1]
    offsets = torch.arange(-half, half + 1, device=probs.device)
    index = bins.unsqueeze(-1) + offsets
    valid = (index >= 0) & (index < n_bins)
    gathered = probs.gather(-1, index.clamp(0, n_bins - 1))
    return (gathered * valid.to(dtype=gathered.dtype)).sum(dim=-1)


def _window_mean(probs: Tensor, centers: Tensor, half: int) -> Tensor:
    peak = probs.argmax(dim=-1)
    n_bins = probs.shape[-1]
    offsets = torch.arange(-half, half + 1, device=probs.device)
    index = peak.unsqueeze(-1) + offsets
    valid = (index >= 0) & (index < n_bins)
    clamped = index.clamp(0, n_bins - 1)
    gathered = probs.gather(-1, clamped) * valid.to(dtype=probs.dtype)
    weight = gathered / gathered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return (weight * centers[clamped]).sum(dim=-1)


def _predict(model, xy: Tensor, instr: Tensor) -> dict[str, Tensor]:
    final = model.forward_tail(model.forward_to(xy, instr))[:, 3]
    centers = model.centers
    if model.head_type == "M":
        terms = model.mixture_terms(final)
        pi = terms["log_pi"].exp()
        component = pi.argmax(dim=-1)
        px = terms["log_x"].exp()
        py = terms["log_y"].exp()
        marginal_x = terms["log_marginal_x"].exp()
        marginal_y = terms["log_marginal_y"].exp()
        chosen_x = px[torch.arange(px.shape[0]), component]
        chosen_y = py[torch.arange(py.shape[0]), component]
    else:
        probs = model.readout(final)["probs"]
        marginal_x = probs[:, 0]
        marginal_y = probs[:, 1]
        chosen_x = marginal_x
        chosen_y = marginal_y
        component = None
    mean = torch.stack(
        ((marginal_x * centers).sum(-1), (marginal_y * centers).sum(-1)),
        dim=-1,
    )
    mode = torch.stack(
        (_window_mean(marginal_x, centers, 2), _window_mean(marginal_y, centers, 2)),
        dim=-1,
    )
    actions = {"mean": mean, "mode": mode}
    peaks = {"mean": (marginal_x.argmax(-1), marginal_y.argmax(-1))}
    peaks["mode"] = peaks["mean"]
    if model.head_type == "M":
        actions["component"] = torch.stack(
            ((chosen_x * centers).sum(-1), (chosen_y * centers).sum(-1)),
            dim=-1,
        )
        peaks["component"] = (chosen_x.argmax(-1), chosen_y.argmax(-1))
    return {
        "marginal_x": marginal_x,
        "marginal_y": marginal_y,
        "actions": actions,
        "peaks": peaks,
    }


def _scene_rows(bundle) -> tuple[list[int], list[int]]:
    any_rows: dict[int, int] = {}
    plain: list[int] = []
    for index in range(len(bundle)):
        if int(bundle.instr[index]) == 2:
            any_rows.setdefault(int(bundle.scene_id[index]), index)
        else:
            plain.append(index)
    return list(any_rows.values()), plain


def score_bundle(model, bundle, floor: float) -> dict[str, float | None]:
    """Metrics on one split. Any-scenes are scored once. Unambiguous rows give det_mae."""
    any_index, plain_index = _scene_rows(bundle)
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        pred = _predict(model, bundle.xy.to(device), bundle.instr.to(device))
    centers = model.centers
    mode_a = bundle.mode_a
    mode_b = bundle.mode_b
    if mode_a is None or mode_b is None:
        raise RuntimeError("bimodal metrics need both mode actions")
    bin_a = _nearest_bin(mode_a, centers)
    bin_b = _nearest_bin(mode_b, centers)
    any = torch.tensor(any_index, dtype=torch.long)
    covered = []
    spurious = {name: [] for name in pred["peaks"]}
    collapse = {name: [] for name in pred["actions"]}
    nearest = {name: [] for name in pred["actions"]}
    if any.numel():
        mass_x_a = _window_mass(pred["marginal_x"][any], bin_a[any, 0], 2)
        mass_x_b = _window_mass(pred["marginal_x"][any], bin_b[any, 0], 2)
        mass_y_a = _window_mass(pred["marginal_y"][any], bin_a[any, 1], 2)
        mass_y_b = _window_mass(pred["marginal_y"][any], bin_b[any, 1], 2)
        ok = (
            (mass_x_a >= floor)
            & (mass_x_b >= floor)
            & (mass_y_a >= floor)
            & (mass_y_b >= floor)
        )
        covered = ok.tolist()
        for name, (peak_x, peak_y) in pred["peaks"].items():
            assign_x = (peak_x[any] - bin_a[any, 0]).abs() > (peak_x[any] - bin_b[any, 0]).abs()
            assign_y = (peak_y[any] - bin_a[any, 1]).abs() > (peak_y[any] - bin_b[any, 1]).abs()
            spurious[name] = (assign_x != assign_y).tolist()
        mid = 0.5 * (mode_a + mode_b)
        for name, action in pred["actions"].items():
            guessed = action[any].cpu()
            dist_a = (guessed - mode_a[any]).abs().sum(dim=-1)
            dist_b = (guessed - mode_b[any]).abs().sum(dim=-1)
            dist_mid = (guessed - mid[any]).abs().sum(dim=-1)
            nearest[name] = (torch.minimum(dist_a, dist_b) / 2).tolist()
            collapse[name] = (dist_mid < torch.minimum(dist_a, dist_b)).tolist()
    det = {}
    if plain_index:
        rows = torch.tensor(plain_index, dtype=torch.long)
        truth = bundle.action[rows]
        for name, action in pred["actions"].items():
            det[name] = float((action[rows].cpu() - truth).abs().mean())
    def _mean(values: list) -> float | None:
        if not values:
            return None
        return float(sum(values) / len(values))

    return {
        "n_any": len(any_index),
        "n_plain": len(plain_index),
        "coverage": _mean(covered),
        "spurious_mode": _mean(spurious.get("mode", [])),
        "spurious_component": _mean(spurious.get("component", [])),
        "collapse_mean": _mean(collapse.get("mean", [])),
        "nm_mae_mean": _mean(nearest.get("mean", [])),
        "nm_mae_mode": _mean(nearest.get("mode", [])),
        "nm_mae_component": _mean(nearest.get("component", [])),
        "det_mae_mean": det.get("mean"),
        "det_mae_mode": det.get("mode"),
        "det_mae_component": det.get("component"),
    }


def e2_status(main: dict[str, list[dict]], sweep: dict[tuple[str, float], list[dict]]) -> dict:
    """Locked E2 labels. A missing 10-seed clause is not rewritten as a 3-seed pass."""

    def values(rows: list[dict], key: str) -> list[float]:
        return [float(row[key]) for row in rows if row.get(key) is not None]

    def count_at(rows: list[dict], key: str, pred) -> int:
        return sum(1 for row in rows if row.get(key) is not None and pred(float(row[key])))

    c2 = main["C-r2"]
    c4 = main["C-r4"]
    p1_hits = count_at(c2, "coverage", lambda value: value <= 0.1)
    p1 = "пройдена" if p1_hits >= 8 else "не пройдена"
    p2_04 = count_at(c4, "coverage", lambda value: value >= 0.9)
    low = sweep.get(("C-r4", 0.2), [])
    high = sweep.get(("C-r4", 0.8), [])
    low_values = values(low, "coverage")
    high_values = values(high, "coverage")
    low_median = statistics.median(low_values) if low_values else None
    high_median = statistics.median(high_values) if high_values else None
    if p2_04 < 8 or (low_median is not None and low_median >= 0.5):
        p2 = "не пройдена"
    elif len(high) < 8:
        p2 = "не интерпретируема"
    else:
        p2_08 = count_at(high, "coverage", lambda value: value >= 0.9)
        p2 = "пройдена" if p2_08 >= 8 else "не пройдена"
    c4_spurious = values(c4, "spurious_mode")
    m_spurious_hits = count_at(main["M-c2"], "spurious_component", lambda value: value <= 0.05)
    spurious_median = statistics.median(c4_spurious) if c4_spurious else None
    if spurious_median is None or spurious_median < 0.3 or m_spurious_hits < 8:
        p3 = "не пройдена"
    else:
        p3 = "пройдена"
    p4_ok = True
    for rows in main.values():
        collapse = values(rows, "collapse_mean")
        if not collapse or statistics.median(collapse) < 0.8:
            p4_ok = False
    p4 = "пройдена" if p4_ok else "не пройдена"
    paired = 0
    by_seed_c = {int(row["seed"]): row for row in c2}
    for row in main["M-c2"]:
        other = by_seed_c.get(int(row["seed"]))
        if other is None or row.get("nm_mae_component") is None:
            continue
        if other.get("det_mae_mean") is None or row.get("det_mae_mean") is None:
            continue
        near = float(row["nm_mae_component"]) <= 1.5 * float(row["det_mae_mean"])
        task = float(row["det_mae_mean"]) <= 1.1 * float(other["det_mae_mean"])
        paired += int(near and task)
    acceptance = "пройдена" if paired >= 8 else "не пройдена"
    return {
        "P1": p1,
        "P2": p2,
        "P3": p3,
        "P4": p4,
        "M": acceptance,
        "P1_hits": p1_hits,
        "P2_hits_0.4": p2_04,
        "P2_median_0.2": low_median,
        "P2_median_0.8": high_median,
        "P2_n_0.8": len(high),
        "P3_median_spurious_C": spurious_median,
        "P3_hits_M": m_spurious_hits,
        "M_hits": paired,
        "readout": "mode или component" if p4 == "пройдена" else "mean",
        "M_in_architecture": p3 == "пройдена" and acceptance == "пройдена",
    }


def _arm_cfg(cfg: dict, arm: dict, sep: float, seed: int) -> dict:
    out = dict(cfg)
    out["head"] = str(arm["head"])
    out["seed"] = int(seed)
    out["min_mode_sep"] = float(sep)
    if arm["head"] == "M":
        out["components"] = int(arm["components"])
        out["rank"] = int(arm["components"])
    elif "rank" in arm:
        out["rank"] = int(arm["rank"])
    return out


def _key(arm: dict) -> str:
    if arm["head"] == "M":
        return f"M-c{int(arm['components'])}"
    if "rank" in arm:
        return f"{arm['head']}-r{int(arm['rank'])}"
    return f"{arm['head']}-r6"


def evaluate_saved(cfg: dict) -> dict:
    device = torch.device(cfg["device"])
    torch.set_num_threads(int(cfg["torch_num_threads"]))
    floor = float(cfg["mode_mass_floor"])
    bundles = {}
    main: dict[str, list] = {}
    sweep: dict[str, list] = {}
    missing = []
    jobs = [(float(cfg["main_sep"]), arm, int(seed), "main") for arm in cfg["arms"] for seed in cfg["seeds"]]
    jobs += [
        (float(sep), arm, int(seed), "sweep")
        for sep in cfg["sweep_seps"]
        for arm in cfg["sweep_arms"]
        for seed in cfg["sweep_seeds"]
    ]
    for sep, arm, seed, kind in jobs:
        local = _arm_cfg(cfg, arm, sep, seed)
        path = run_dir_for(local)
        # run_dir_for creates the directory. Remove it when the run was never trained.
        weights = path / "checkpoint.pt"
        if not weights.exists():
            missing.append(str(path))
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
            continue
        cache = bundles.get(sep)
        if cache is None:
            _model, saved = load_checkpoint(path, device)
            cache = generate_bundles(
                n_train=int(saved["n_train"]),
                n_val=int(saved["n_val"]),
                n_cal=int(saved["n_cal"]),
                n_test=int(saved["n_test"]),
                data_seed=int(saved["data_seed"]),
                kappa=float(saved["kappa"]),
                min_action_sep=float(saved["min_action_sep"]),
                n_bins=int(saved["n_bins"]),
                task_mode=str(saved["task_mode"]),
                p_any=float(saved["p_any"]),
                min_mode_sep=float(saved["min_mode_sep"]),
            )
            bundles[sep] = cache
        model, _saved = load_checkpoint(path, device)
        row = score_bundle(model, cache["test"], floor)
        row["seed"] = seed
        row["head"] = local["head"]
        row["rank"] = int(local["rank"])
        row["sep"] = sep
        row["run"] = str(path)
        key = _key(arm)
        if kind == "main":
            main.setdefault(key, []).append(row)
        else:
            sweep.setdefault(f"{key}@{sep}", []).append(row)
        print(
            f"{kind} {key} s={sep} seed {seed} coverage {row['coverage']} "
            f"spurious_mode {row['spurious_mode']} collapse {row['collapse_mean']}",
            flush=True,
        )
    sweep_pairs = {}
    for name, rows in sweep.items():
        key, sep = name.split("@")
        sweep_pairs[(key, float(sep))] = rows
    verdict = e2_status(main, sweep_pairs) if main else {}
    payload = {"main": main, "sweep": sweep, "verdict": verdict, "missing": missing}
    out = Path(cfg["runs_dir"]) / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    dump_json(out / "e2.json", payload)
    print(verdict, flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score saved E2 checkpoints on the test split.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    evaluate_saved(load_config(Path(args.config)))


if __name__ == "__main__":
    main()
