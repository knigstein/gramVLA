"""CLI for the LIBERO RGB pilot. Training stays out of the synthetic entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gram_vla.libero_rgb.camera import RolloutRefused
from gram_vla.libero_rgb.loop import (
    load_config,
    run_inspect_batch,
    run_overfit,
    run_rollout,
    run_train,
)
from gram_vla.libero_rgb.prepare import inspect_saved, prepare


def main() -> None:
    parser = argparse.ArgumentParser(description="LIBERO RGB pilot")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare_cmd = commands.add_parser("prepare")
    prepare_cmd.add_argument("--source", type=Path, default=Path("data/libero_nvidia_v3/libero_object"))
    prepare_cmd.add_argument("--out", type=Path, default=Path("runs/libero_rgb_pilot/prepare"))

    inspect_cmd = commands.add_parser("inspect")
    inspect_cmd.add_argument("--prepare", type=Path, default=Path("runs/libero_rgb_pilot/prepare"))

    batch_cmd = commands.add_parser("inspect-batch")
    batch_cmd.add_argument("--config", type=Path, default=Path("configs/libero_rgb_pilot.toml"))
    batch_cmd.add_argument("--head", choices=("A", "C"), default=None)

    overfit_cmd = commands.add_parser("overfit")
    overfit_cmd.add_argument("--config", type=Path, default=Path("configs/libero_rgb_pilot.toml"))
    overfit_cmd.add_argument("--head", choices=("A", "C"), default=None)
    overfit_cmd.add_argument("--steps", type=int, default=None)
    overfit_cmd.add_argument("--batch-size", type=int, default=None)
    overfit_cmd.add_argument("--device", default=None)

    train_cmd = commands.add_parser("train")
    train_cmd.add_argument("--config", type=Path, default=Path("configs/libero_rgb_pilot.toml"))
    train_cmd.add_argument("--head", choices=("A", "C"), default=None)
    train_cmd.add_argument("--device", default=None)

    resume_cmd = commands.add_parser("resume")
    resume_cmd.add_argument("--config", type=Path, default=Path("configs/libero_rgb_pilot.toml"))
    resume_cmd.add_argument("--checkpoint", type=Path, required=True)
    resume_cmd.add_argument("--head", choices=("A", "C"), default=None)
    resume_cmd.add_argument("--device", default=None)

    rollout_cmd = commands.add_parser("rollout")
    rollout_cmd.add_argument("--config", type=Path, default=Path("configs/libero_rgb_pilot.toml"))

    args = parser.parse_args()
    if args.command == "prepare":
        summary = prepare(args.source, args.out)
        print(json.dumps({"n_episodes": summary["n_episodes"], "n_frames": summary["n_frames"], "smoke_ok": summary["smoke"].get("ok")}))
        if not summary["smoke"].get("ok"):
            raise SystemExit(2)
        return
    if args.command == "inspect":
        print(json.dumps(inspect_saved(args.prepare)))
        return
    cfg = load_config(args.config)
    if getattr(args, "device", None):
        cfg["device"] = args.device
    head = getattr(args, "head", None) or str(cfg["head"])
    if args.command == "inspect-batch":
        run_inspect_batch(cfg, head)
        return
    if args.command == "overfit":
        run_overfit(cfg, head, args.steps, args.batch_size)
        return
    if args.command == "train":
        run_train(cfg, head)
        return
    if args.command == "resume":
        run_train(cfg, head, resume_from=args.checkpoint)
        return
    if args.command == "rollout":
        try:
            run_rollout(cfg)
        except RolloutRefused as exc:
            print(str(exc))
            raise SystemExit(2) from exc
    raise SystemExit(f"unknown command {args.command}")


if __name__ == "__main__":
    main()
