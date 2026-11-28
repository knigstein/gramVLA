"""Thin CLI for the fixed-batch Kaggle overfit.

Run these from the package root:

  python run_overfit.py inspect --batch data/smoke_batch.npz
  python run_overfit.py train --batch data/smoke_batch.npz --head A --device cuda --steps 400 --seed 1 --out-dir PATH
  python run_overfit.py train --batch data/smoke_batch.npz --head C --device cuda --steps 400 --seed 1 --out-dir PATH
  python run_overfit.py verify --batch data/smoke_batch.npz --checkpoint PATH/latest.pt --device cuda

Resume one more step from a saved checkpoint, still on the same batch:

  python run_overfit.py train --batch data/smoke_batch.npz --head C --device cpu --steps 1 --seed 1 --out-dir PATH --resume PATH/latest.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import overfit_lib  # noqa: E402


def _isolated() -> None:
    if os.environ.get("GRAMVLA_ISOLATED") != "1":
        return
    for module in sys.modules.values():
        raw = getattr(module, "__file__", None)
        if not raw:
            continue
        path = Path(raw).resolve()
        # The interpreter's own site-packages may live inside a checkout venv.
        # A source import is a file under that checkout and outside this package.
        if ".venv" in path.parts:
            continue
        if "gram-vla-toy" in path.parts and ROOT not in path.parents and path != ROOT:
            raise SystemExit(f"isolated run imported {path}")


def inspect_batch(path: Path) -> dict:
    batch = overfit_lib.load_batch(path)
    manifest_path = path.parent / "smoke_batch_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    task = batch["task_id"]
    grip = batch["action"][:, 6]
    summary = {
        "n_frames": int(batch["image"].shape[0]),
        "image_shape": list(batch["image"].shape),
        "image_dtype": str(batch["image"].dtype),
        "task_id_shape": list(task.shape),
        "action_shape": list(batch["action"].shape),
        "task_counts": {str(task_id): int((task == task_id).sum()) for task_id in (3, 7)},
        "gripper_counts": {"0": int((grip < 0.5).sum()), "1": int((grip >= 0.5).sum())},
        "episodes": manifest.get("episodes"),
        "sim_camera_transform": "unconfirmed",
        "mp4_rotated": False,
    }
    print(json.dumps(summary))
    return summary


def main() -> None:
    _isolated()
    parser = argparse.ArgumentParser(description="Fixed-batch Gram-VLA overfit")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect_cmd = commands.add_parser("inspect")
    inspect_cmd.add_argument("--batch", type=Path, required=True)
    train_cmd = commands.add_parser("train")
    train_cmd.add_argument("--batch", type=Path, required=True)
    train_cmd.add_argument("--head", choices=("A", "C"), required=True)
    train_cmd.add_argument("--device", choices=("cpu", "cuda"), required=True)
    train_cmd.add_argument("--steps", type=int, default=400)
    train_cmd.add_argument("--seed", type=int, default=1)
    train_cmd.add_argument("--out-dir", type=Path, required=True)
    train_cmd.add_argument("--resume", type=Path, default=None)
    verify_cmd = commands.add_parser("verify")
    verify_cmd.add_argument("--batch", type=Path, required=True)
    verify_cmd.add_argument("--checkpoint", type=Path, required=True)
    verify_cmd.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    if args.command == "inspect":
        inspect_batch(args.batch)
        return
    if args.command == "train":
        if args.device == "cuda" and not __import__("torch").cuda.is_available():
            raise SystemExit("cuda was requested but this process has no CUDA device")
        overfit_lib.train_fixed_batch(
            args.batch,
            args.head,
            args.device,
            args.steps,
            args.seed,
            args.out_dir,
            resume=args.resume,
        )
        return
    overfit_lib.verify_checkpoint(args.batch, args.checkpoint, args.device)


if __name__ == "__main__":
    main()
