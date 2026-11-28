"""Norm of h_2 and the tail Jacobian on frozen checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .diagnose import run_dir_for
from .evaluate import dump_json, load_checkpoint, select_scene_ids
from .model import INSTR, TinyVLA
from .train import environment, load_config


def tail_deviation(model: TinyVLA, hidden: Tensor) -> tuple[Tensor, Tensor]:
    """Per-example ||h|| and ||J - I||_F at the instruction token.

    ``J`` maps the block-2 instruction state through the tail to the final
    instruction state. The identity is the residual path. Shape of each
    result is (N,).
    """
    with torch.enable_grad():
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
        jacobian = torch.stack(rows, dim=1)
        eye = torch.eye(width, device=jacobian.device, dtype=jacobian.dtype)
        deviation = (jacobian - eye).flatten(1).norm(dim=-1)
        norm = point[:, INSTR, :].detach().norm(dim=-1)
    return norm, deviation


def measure_run(model: TinyVLA, bundle, scene_ids: np.ndarray, batch_size: int, device: torch.device) -> dict:
    from .diagnose import _pair_indices

    index_a, index_b, scenes = _pair_indices(bundle, scene_ids)
    index = torch.cat((index_a, index_b))
    norms, devs = [], []
    for start in range(0, int(index.shape[0]), batch_size):
        rows = index[start : start + batch_size]
        xy = bundle.xy[rows].to(device)
        instr = bundle.instr[rows].to(device)
        with torch.no_grad():
            hidden = model.forward_to(xy, instr)
        norm, deviation = tail_deviation(model, hidden)
        norms.append(norm.detach().cpu())
        devs.append(deviation.detach().cpu())
    norm_all = torch.cat(norms)
    dev_all = torch.cat(devs)
    product = norm_all * dev_all
    return {
        "n": int(norm_all.shape[0]),
        "n_scenes": len(scenes),
        "h_mean": float(norm_all.mean()),
        "h_median": float(norm_all.median()),
        "j_tail_mean": float(dev_all.mean()),
        "j_tail_median": float(dev_all.median()),
        "product_mean": float(product.mean()),
        "product_median": float(product.median()),
    }


def _bundles(cfg: dict):
    from .diagnose import _bundles_from

    return _bundles_from(cfg)


def run_scale(cfg: dict, config_path: Path) -> dict:
    torch.set_num_threads(int(cfg["torch_num_threads"]))
    device = torch.device(cfg["device"])
    source = Path(cfg["source_runs"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    bundles = None
    scene_ids = None
    for head in cfg["heads"]:
        for seed in cfg["seeds"]:
            base = run_dir_for(
                source, head, int(cfg["width"]), int(cfg["rank"]), int(cfg["steps"]), int(seed), 0.0
            )
            penalized = run_dir_for(
                source, head, int(cfg["width"]), int(cfg["rank"]), int(cfg["steps"]), int(seed), float(cfg["penalty"])
            )
            if not (base / "checkpoint.pt").exists() or not (penalized / "checkpoint.pt").exists():
                rows.append({"head": head, "seed": int(seed), "status": "missing"})
                continue
            model, arm_cfg = load_checkpoint(base, device)
            if bundles is None:
                bundles = _bundles(arm_cfg)
                scene_ids = select_scene_ids(bundles["test"], int(cfg["n_scenes"]), int(cfg["scene_seed"]))
            plain = measure_run(model, bundles["test"], scene_ids, int(arm_cfg["batch_size"]), device)
            other, _pen_cfg = load_checkpoint(penalized, device)
            reg = measure_run(other, bundles["test"], scene_ids, int(arm_cfg["batch_size"]), device)
            h_ratio = reg["h_mean"] / plain["h_mean"]
            product_ratio = reg["product_mean"] / plain["product_mean"]
            rows.append(
                {
                    "head": head,
                    "seed": int(seed),
                    "status": "ok",
                    "plain": plain,
                    "penalized": reg,
                    "h_ratio": h_ratio,
                    "product_ratio": product_ratio,
                    "h_in_window": float(cfg["h_ratio_low"]) <= h_ratio <= float(cfg["h_ratio_high"]),
                    "product_in_window": float(cfg["product_ratio_low"])
                    <= product_ratio
                    <= float(cfg["product_ratio_high"]),
                }
            )
            print(
                f"{head} seed {seed}  ||h|| x{h_ratio:.2f}  ||J-I||*||h|| x{product_ratio:.2f}",
                flush=True,
            )
    ok = [row for row in rows if row["status"] == "ok"]

    def median(key: str) -> float | None:
        if not ok:
            return None
        return float(np.median([row[key] for row in ok]))

    by_head = {}
    for head in cfg["heads"]:
        chosen = [row for row in ok if row["head"] == head]
        if not chosen:
            continue
        by_head[head] = {
            "n": len(chosen),
            "h_ratio_median": float(np.median([row["h_ratio"] for row in chosen])),
            "product_ratio_median": float(np.median([row["product_ratio"] for row in chosen])),
            "seeds_h_in_window": sum(bool(row["h_in_window"]) for row in chosen),
            "seeds_product_in_window": sum(bool(row["product_in_window"]) for row in chosen),
        }
    confirmed = bool(by_head) and all(
        float(cfg["h_ratio_low"]) <= item["h_ratio_median"] <= float(cfg["h_ratio_high"])
        and float(cfg["product_ratio_low"]) <= item["product_ratio_median"] <= float(cfg["product_ratio_high"])
        for item in by_head.values()
    )
    payload = {
        "protocol": str(config_path),
        "command": " ".join(sys.argv),
        "environment": environment(str(device)),
        "confirmed": confirmed,
        "by_head": by_head,
        "h_ratio_median": median("h_ratio"),
        "product_ratio_median": median("product_ratio"),
        "rows": rows,
        "note": (
            "J is the Jacobian of the final instruction state with respect to "
            "the block-2 instruction state. J_tail is J - I. The windows were "
            "fixed before this measurement."
        ),
    }
    dump_json(out / "scale.json", payload)
    print(f"confirmed {confirmed}  saved {out / 'scale.json'}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure the tail-norm bypass on frozen checkpoints.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    run_scale(load_config(Path(args.config)), Path(args.config))


if __name__ == "__main__":
    main()
