"""Expressivity floor of a motor head with an oracle latent per example.

The floor is the training NLL and MAE left when each example may use its own
latent in R^r and, for the learnable class, the shared bin codes are free.
Dense A can realize every soft target, so its floor is the label entropy and
zero action error. Fixed C and learnable R/S are fit by gradient descent.
R and S share this floor: initialization is not part of the function class.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from .data import generate_bundles, soft_nll
from .model import fourier_codes
from .train import load_config


def fit_floor(
    soft: Tensor,
    action: Tensor,
    centers: Tensor,
    rank: int,
    learnable: bool,
    steps: int = 2000,
    lr: float = 0.05,
    seed: int = 0,
    latent_init: Tensor | None = None,
    code_init: Tensor | None = None,
) -> dict:
    """Minimize soft NLL over per-example latents and, optionally, bin codes.

    A learnable fit may start from the fixed solution. That point is inside
    the learnable class, so the result is an upper bound on its floor.
    """
    count, _, _n_bins = soft.shape
    smooth = fourier_codes(centers)[:, :rank]
    smooth_codes = torch.stack((smooth, smooth), dim=0)
    if latent_init is None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        drawn = torch.randn(count, 2, rank, generator=generator)
        latent_init = drawn / drawn.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    latent = torch.nn.Parameter(latent_init.detach().clone())
    if learnable:
        start = smooth_codes if code_init is None else code_init
        codes = torch.nn.Parameter(start.detach().clone())
        optimizer = torch.optim.Adam([latent, codes], lr=lr)
    else:
        codes = smooth_codes
        optimizer = torch.optim.Adam([latent], lr=lr)
    final = None
    for _ in range(int(steps)):
        logits = torch.einsum("nar,abr->nab", latent, codes)
        loss = soft_nll(logits, soft)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        final = loss
    with torch.no_grad():
        logits = torch.einsum("nar,abr->nab", latent, codes)
        probs = torch.softmax(logits, dim=-1)
        prediction = (probs * centers).sum(dim=-1)
        mae = float((prediction - action).abs().mean())
        nll = float(soft_nll(logits, soft))
    return {
        "mae": mae,
        "nll": nll,
        "fit_nll": float(final.detach()) if final is not None else nll,
        "latent": latent.detach(),
        "codes": codes.detach(),
    }


def dense_floor(soft: Tensor) -> dict[str, float]:
    """Unrestricted logits can match the soft target, whose mean is the action."""
    safe = soft.clamp_min(1e-12)
    nll = float((-(soft * safe.log()).sum(dim=-1)).mean())
    return {"mae": 0.0, "nll": nll, "fit_nll": nll}


def floor_table(
    soft: Tensor,
    action: Tensor,
    centers: Tensor,
    ranks: list[int],
    steps: int,
    seed: int,
) -> dict:
    rows = []
    dense = dense_floor(soft)
    for rank in ranks:
        fixed = fit_floor(soft, action, centers, rank, learnable=False, steps=steps, seed=seed)
        # Continue from the fixed solution. The learnable class contains it,
        # so this is an upper bound on the learnable floor.
        learned = fit_floor(
            soft,
            action,
            centers,
            rank,
            learnable=True,
            steps=steps,
            seed=seed + 1,
            latent_init=fixed["latent"],
            code_init=fixed["codes"],
        )
        fixed_public = _public_floor(fixed)
        learned_public = _public_floor(learned)
        # The fixed solution is feasible for the learnable class, so its floor
        # cannot be worse than the fixed floor. Continuation is a second point.
        best_mae = min(fixed_public["mae"], learned_public["mae"])
        best_nll = min(fixed_public["nll"], learned_public["nll"])
        mae_gap = fixed_public["mae"] - best_mae
        rows.append(
            {
                "rank": rank,
                "fixed_smooth": fixed_public,
                "learnable_continued": learned_public,
                "learnable_best_mae": best_mae,
                "learnable_best_nll": best_nll,
                "dense": dense,
                "mae_gap_fixed_minus_learnable": mae_gap,
                "nll_gap_fixed_minus_learnable": fixed_public["nll"] - best_nll,
                "equal_expressivity_mae": mae_gap <= 0.005,
                "equal_expressivity": mae_gap <= 0.005,
            }
        )
    return {
        "steps": steps,
        "n_examples": int(soft.shape[0]),
        "note": (
            "Oracle latent per training example. The learnable class contains the "
            "fixed solution, so its floor is the better of that solution and a "
            "continuation from it. equal_expressivity uses action MAE within 0.005. "
            "NLL is reported separately: frozen Fourier codes need not match the "
            "soft-label entropy that free codes can reach. R and S share this floor."
        ),
        "ranks": rows,
    }


def _public_floor(result: dict) -> dict[str, float]:
    return {"mae": float(result["mae"]), "nll": float(result["nll"]), "fit_nll": float(result["fit_nll"])}


def run_floor(cfg: dict, steps: int, out_dir: Path) -> dict:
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
    train = bundles["train"]
    table = floor_table(
        train.soft,
        train.action,
        train_centers(cfg),
        ranks=[2, 4, 6],
        steps=steps,
        seed=0,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "expressivity_floor.json"
    path.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    for row in table["ranks"]:
        print(
            f"r={row['rank']}  fixed MAE {row['fixed_smooth']['mae']:.4f} NLL {row['fixed_smooth']['nll']:.4f}  "
            f"learnable MAE {row['learnable_best_mae']:.4f} NLL {row['learnable_best_nll']:.4f}  "
            f"dense NLL {row['dense']['nll']:.4f}  "
            f"mae_equal={row['equal_expressivity_mae']}",
            flush=True,
        )
    print(f"saved {path}", flush=True)
    return table


def train_centers(cfg: dict) -> Tensor:
    from .data import bin_centers

    return bin_centers(int(cfg["n_bins"]), float(cfg["bin_low"]), float(cfg["bin_high"]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compute motor-head expressivity floors.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--runs-dir", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))
    out = Path(args.runs_dir or cfg["runs_dir"])
    run_floor(cfg, args.steps, out)


if __name__ == "__main__":
    main()
