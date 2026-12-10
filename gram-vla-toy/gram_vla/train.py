"""Reproducible FP32 training for one motor head, plus the smoke launcher."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader

from .data import ExampleDataset, generate_bundles, soft_nll
from .evaluate import plot_learning_curve, policy_metrics, transported_cross_penalty
from .model import INSTR, build_model, locality_stats

DEFAULTS: dict = {
    "head": "C",
    "heads": None,
    "width": 64,
    "seed": 1,
    "data_seed": 0,
    "steps": 1000,
    "val_every": 100,
    "batch_size": 32,
    "lr": 3e-4,
    "weight_decay": 1e-2,
    "n_train": 4096,
    "n_val": 512,
    "n_cal": 128,
    "n_test": 512,
    "n_layers": 4,
    "n_heads": 4,
    "rank": 6,
    "n_bins": 33,
    "kappa": 0.45,
    "min_action_sep": 0.2,
    "coord_low": -1.0,
    "coord_high": 1.0,
    "bin_low": -1.0,
    "bin_high": 1.0,
    "num_workers": 0,
    "warmup_steps": 5,
    "device": "cpu",
    "runs_dir": "runs",
    "intervene_after": 2,
    "n_directions": 8,
    "n_test_scenes_eval": 128,
    "epsilons": [0.003, 0.01, 0.03],
    "gram_penalty": 0.0,
    "checkpoint_every": 0,
}


def load_config(path: Path) -> dict:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    cfg = dict(DEFAULTS)
    cfg.update(raw)
    cfg["config_path"] = str(path)
    return cfg


def environment(device: str) -> dict:
    return {
        "python": platform.python_version(),
        "python_full": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": device,
        "dtype": "float32",
        "torch_num_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
    }


def rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes. Linux reports kilobytes.
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def memory_pressure_summary() -> str:
    try:
        proc = subprocess.run(
            ["memory_pressure"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {exc}"
    text = proc.stdout.strip()
    for line in text.splitlines():
        if "percentage" in line.lower():
            return line.strip()
    if text:
        return text.splitlines()[-1].strip()
    return proc.stderr.strip()[:200] or "unavailable"


def run_dir_for(cfg: dict) -> Path:
    if str(cfg.get("task_mode") or "") == "axes":
        from .axes import axes_run_name

        path = Path(cfg["runs_dir"]) / axes_run_name(cfg)
        path.mkdir(parents=True, exist_ok=True)
        return path
    name = (
        f"{cfg['head']}-d{int(cfg['width'])}-r{int(cfg['rank'])}"
        f"-n{int(cfg['steps'])}-seed{int(cfg['seed'])}"
    )
    if str(cfg.get("task_mode") or "point") == "bimodal":
        if cfg.get("head") == "M":
            name = (
                f"M-d{int(cfg['width'])}-c{int(cfg['components'])}"
                f"-s{float(cfg['min_mode_sep']):.3g}"
                f"-n{int(cfg['steps'])}-seed{int(cfg['seed'])}"
            )
        else:
            name += f"-s{float(cfg['min_mode_sep']):.3g}"
    penalty = float(cfg.get("gram_penalty") or 0.0)
    if penalty > 0:
        name += f"-g{penalty:.3g}"
    path = Path(cfg["runs_dir"]) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def train_one(cfg: dict) -> Path:
    if cfg.get("torch_num_threads"):
        torch.set_num_threads(int(cfg["torch_num_threads"]))
    if int(cfg["num_workers"]) != 0:
        raise ValueError("v0 trains with num_workers=0")
    device = _device(str(cfg["device"]))
    cfg = dict(cfg)
    cfg["head"] = str(cfg["head"])
    cfg.pop("heads", None)
    if str(cfg.get("task_mode") or "point") == "bimodal":
        if isinstance(cfg.get("min_mode_sep"), list):
            raise ValueError("train one min_mode_sep at a time")
        cfg["min_mode_sep"] = float(cfg["min_mode_sep"])
        cfg["p_any"] = float(cfg["p_any"])
        cfg["n_instr"] = 3
        if cfg["head"] == "M":
            cfg["components"] = int(cfg.get("components") or cfg["rank"])
            cfg["rank"] = int(cfg["components"])
    cfg["environment"] = environment(str(device))
    out = run_dir_for(cfg)
    _write_json(out / "config.json", cfg)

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
        task_mode=str(cfg.get("task_mode") or "point"),
        p_any=float(cfg.get("p_any") or 0.0),
        min_mode_sep=(
            None
            if str(cfg.get("task_mode") or "point") != "bimodal"
            else float(cfg["min_mode_sep"])
        ),
        grip_radius=float(cfg.get("grip_radius") or 0.3),
    )
    if cfg.get("ood_split") == "robot_q1_target_q3":
        from .data import drop_ood_scenes

        for split in ("train", "val"):
            before = len(bundles[split]) // 2
            bundles[split] = drop_ood_scenes(bundles[split])
            cfg[f"{split}_scenes_kept"] = len(bundles[split]) // 2
            cfg[f"{split}_scenes_dropped"] = before - cfg[f"{split}_scenes_kept"]
            print(
                f"ood {split}: kept {cfg[f'{split}_scenes_kept']} "
                f"dropped {cfg[f'{split}_scenes_dropped']}",
                flush=True,
            )
    # Model seed is independent of data_seed. Resetting it here is what makes
    # a B/C pair share trunk weights, batch order and axial bases.
    if str(cfg.get("task_mode") or "") == "axes":
        from .axes import build_axes_model

        model = build_axes_model(cfg, seed=int(cfg["seed"]))
    else:
        model = build_model(cfg, seed=int(cfg["seed"]))
    if any(param.dtype != torch.float32 for param in model.parameters()):
        raise RuntimeError("the working experiment is FP32")
    smooth = locality_stats(model.psi)
    permuted = locality_stats(model.psi[model.perm])
    if not (smooth["adj_mean"] < smooth["far_mean"] and smooth["corr"] > 0.2):
        raise RuntimeError(f"smooth codes are not physically local: {smooth}")
    if permuted["corr"] >= smooth["corr"]:
        print(
            "warning: this seed's permutation did not reduce code locality; "
            "the permutation is still kept"
        )
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    generator = torch.Generator()
    generator.manual_seed(int(cfg["seed"]))
    loader = DataLoader(
        ExampleDataset(bundles["train"]),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    rss_start = rss_bytes()
    rows: list[dict] = []
    best_mae = float("inf")
    best_step: int | None = None
    step_times: list[float] = []
    iterator = iter(loader)
    steps = int(cfg["steps"])
    val_every = int(cfg["val_every"])
    warmup = int(cfg["warmup_steps"])
    metrics_path = out / "metrics.csv"
    fields = ["step", "train_loss", "val_mae", "val_nll", "val_switch", "step_sec", "gram_pen", "h2_norm"]
    checkpoint_every = int(cfg.get("checkpoint_every") or 0)
    penalty_weight = float(cfg.get("gram_penalty") or 0.0)
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for step in range(1, steps + 1):
            batch, iterator = _next_batch(loader, iterator)
            started = time.perf_counter()
            xy = batch["xy"].to(device)
            instr = batch["instr"].to(device)
            soft = batch["soft"].to(device)
            optimizer.zero_grad(set_to_none=True)
            if str(cfg.get("task_mode") or "") == "axes":
                from .axes import axes_loss

                heading = batch["heading"].to(device)
                grip = batch["grip"].to(device)
                nll = axes_loss(model, xy, instr, soft, heading, grip)
            elif model.head_type == "M":
                nll = model.mixture_nll(xy, instr, soft)
            else:
                nll = soft_nll(model(xy, instr)["logits"], soft)
            penalty_term = nll.new_zeros(())
            if penalty_weight > 0 and cfg.get("penalty_type") == "cross_token":
                from .level2 import cross_token_penalty

                penalty_term = cross_token_penalty(
                    model,
                    xy,
                    instr,
                    n_probes=int(cfg.get("jvp_probes") or 4),
                    step=step,
                    tokens=tuple(cfg.get("penalty_tokens") or ("obj_a", "obj_b")),
                )
            elif penalty_weight > 0:
                penalty_term = transported_cross_penalty(model, xy, instr)
            loss = nll + penalty_weight * penalty_term
            if penalty_weight > 0:
                with sdpa_kernel(SDPBackend.MATH):
                    loss.backward()
            else:
                loss.backward()
            optimizer.step()
            elapsed = time.perf_counter() - started
            if step > warmup:
                step_times.append(elapsed)
            row: dict = {
                "step": step,
                "train_loss": float(loss.detach()),
                "val_mae": None,
                "val_nll": None,
                "val_switch": None,
                "step_sec": elapsed,
                "gram_pen": float(penalty_term.detach()),
                "h2_norm": None,
            }
            if step % val_every == 0 or step == steps:
                if str(cfg.get("task_mode") or "") == "axes":
                    from .axes import validation_error

                    score = {
                        "mae": validation_error(
                            model,
                            bundles["val"],
                            device,
                            int(cfg["batch_size"]),
                            float(cfg["wrap_zone"]),
                        ),
                        "nll": None,
                        "e_switch": None,
                    }
                else:
                    score = policy_metrics(
                        model, bundles["val"], device, int(cfg["batch_size"])
                    )
                row["val_mae"] = score["mae"]
                row["val_nll"] = score["nll"]
                row["val_switch"] = score["e_switch"]
                row["h2_norm"] = _instruction_norm(
                    model, bundles["val"], device, int(cfg["batch_size"])
                )
                model.train()
                # A tie keeps the earlier checkpoint.
                if score["mae"] < best_mae:
                    best_mae = score["mae"]
                    best_step = step
                    torch.save(model.state_dict(), out / "checkpoint.pt")
                if checkpoint_every and (step % checkpoint_every == 0 or step == steps):
                    periodic = out / "checkpoints" / f"step_{step:05d}.pt"
                    periodic.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), periodic)
            rows.append(row)
            writer.writerow(_csv_row(row))
            handle.flush()
            if step == 1 or step % val_every == 0 or step == steps:
                val_text = "" if row["val_mae"] is None else f"  val_mae {row['val_mae']:.4f}"
                print(
                    f"{cfg['head']}-d{cfg['width']}-seed{cfg['seed']}  "
                    f"step {step}/{steps}  loss {row['train_loss']:.4f}{val_text}",
                    flush=True,
                )
    if best_step is None:
        raise RuntimeError("training finished without a validation checkpoint")
    timed = step_times or [row["step_sec"] for row in rows]
    profile = {
        "median_step_sec": float(np.median(timed)),
        "mean_step_sec": float(np.mean(timed)),
        "warmup_steps": warmup,
        "steps_timed": len(timed),
        "rss_bytes_start": rss_start,
        "ru_maxrss_bytes": rss_bytes(),
        "ru_maxrss_mib": rss_bytes() / (1024 * 1024),
        "memory_pressure": memory_pressure_summary(),
        "locality_smooth": smooth,
        "locality_permuted": permuted,
        "best_step": best_step,
        "best_val_mae": best_mae,
        "note": "On macOS ru_maxrss is the peak RSS of this process, in bytes.",
    }
    _write_json(out / "profile.json", profile)
    cfg["best_step"] = best_step
    cfg["best_val_mae"] = best_mae
    _write_json(out / "config.json", cfg)
    plot_learning_curve(rows, out / "learning_curve.png")
    print(
        f"saved {out}  best step {best_step}  val MAE {best_mae:.4f}  "
        f"median step {profile['median_step_sec']:.4f}s  "
        f"peak RSS {profile['ru_maxrss_mib']:.1f} MiB",
        flush=True,
    )
    return out


def _instruction_norm(model, bundle, device: torch.device, batch_size: int) -> float:
    """Mean L2 norm of the block-2 instruction token on one split."""
    total = 0.0
    count = 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, len(bundle), batch_size):
            xy = bundle.xy[start : start + batch_size].to(device)
            instr = bundle.instr[start : start + batch_size].to(device)
            hidden = model.forward_to(xy, instr)
            norm = hidden[:, INSTR, :].norm(dim=-1)
            total += float(norm.sum())
            count += int(norm.shape[0])
    if was_training:
        model.train()
    return total / max(count, 1)


def _next_batch(loader: DataLoader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def _csv_row(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        if value is None:
            out[key] = ""
        elif isinstance(value, float):
            out[key] = f"{value:.8g}"
        else:
            out[key] = value
    return out


def _write_json(path: Path, payload: dict) -> None:
    def convert(value):
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, (np.floating, float)):
            return float(value)
        if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
            return int(value)
        if isinstance(value, Path):
            return str(value)
        return value

    path.write_text(json.dumps(convert(payload), indent=2) + "\n", encoding="utf-8")


def _device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("mps was requested but is not available")
        return torch.device("mps")
    raise RuntimeError("v0 runs on cpu; mps is optional and stays out of the main comparison")


def _selected_heads(cfg: dict, cli_head: str | None) -> list[str]:
    if cli_head:
        return [cli_head]
    if cfg.get("heads"):
        return [str(head) for head in cfg["heads"]]
    return [str(cfg["head"])]


def _spawn(args: argparse.Namespace, heads: list[str]) -> None:
    for head in heads:
        cmd = [
            sys.executable,
            "-m",
            "gram_vla.train",
            "--config",
            str(Path(args.config).resolve()),
            "--device",
            str(args.device),
            "--head",
            head,
            "--runs-dir",
            str(Path(args.runs_dir).resolve()),
        ]
        if args.width is not None:
            cmd += ["--width", str(args.width)]
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]
        if args.rank is not None:
            cmd += ["--rank", str(args.rank)]
        if args.steps is not None:
            cmd += ["--steps", str(args.steps)]
        if args.gram_penalty is not None:
            cmd += ["--gram-penalty", str(args.gram_penalty)]
        env = dict(os.environ)
        env["GRAM_VLA_CHILD"] = "1"
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=env)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train one Gram-VLA motor head.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--head", default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--gram-penalty", type=float, default=None)
    parser.add_argument("--mode-sep", type=float, default=None)
    parser.add_argument("--components", type=int, default=None)
    parser.add_argument("--axis", default=None)
    parser.add_argument("--geometry", default=None)
    parser.add_argument("--grip-bins", type=int, default=None)
    parser.add_argument("--grip-rank", type=int, default=None)
    parser.add_argument("--runs-dir", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))
    if args.device:
        cfg["device"] = args.device
    if args.width is not None:
        cfg["width"] = args.width
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.rank is not None:
        cfg["rank"] = args.rank
    if args.steps is not None:
        cfg["steps"] = args.steps
    if args.gram_penalty is not None:
        cfg["gram_penalty"] = args.gram_penalty
    if args.mode_sep is not None:
        cfg["min_mode_sep"] = args.mode_sep
    if args.components is not None:
        cfg["components"] = args.components
        cfg["rank"] = args.components
    if args.axis:
        cfg["axis"] = args.axis
        cfg["xy_head"] = "C"
        cfg["xy_rank"] = 2
        cfg["xy_geometry"] = "semicircle"
        if args.axis == "heading":
            cfg["heading_head"] = args.head or cfg.get("head")
            cfg["heading_geometry"] = args.geometry or "dense"
            cfg["heading_rank"] = args.rank or 0
            cfg["head"] = cfg["heading_head"]
        else:
            cfg["grip_head"] = args.head or cfg.get("head")
            cfg["grip_geometry"] = args.geometry or "dense"
            cfg["grip_rank"] = args.grip_rank or 0
            cfg["grip_bins"] = args.grip_bins or 2
            cfg["head"] = cfg["grip_head"]
    if args.runs_dir:
        cfg["runs_dir"] = args.runs_dir
    heads = _selected_heads(cfg, args.head)
    for head in heads:
        if head not in {"A", "B", "C", "R", "S", "L", "M", "P_perm"}:
            raise ValueError(f"unknown head {head!r}")
    multi = len(heads) > 1 and os.environ.get("GRAM_VLA_CHILD") != "1"
    if multi:
        if args.runs_dir is None:
            args.runs_dir = str(cfg["runs_dir"])
        if args.device is None:
            args.device = str(cfg["device"])
        _spawn(args, heads)
        return
    cfg["head"] = heads[0]
    train_one(cfg)


if __name__ == "__main__":
    main()
