"""Commands: data, extract, heads, compare."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np

from gram_vla.libero_local.extract import MODEL_IDS, run_extraction, smoke_without_weights


def _config(path: str) -> dict:
    payload = tomllib.loads(Path(path).read_text())
    payload["config_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return payload


def _data(args: argparse.Namespace) -> None:
    from gram_vla.libero_local.dataset import prepare
    cfg = _config(args.config)
    result = prepare(Path(cfg["source_dir"]), Path(cfg["manifest_dir"]), cfg)
    print(json.dumps({"status": result["status"], "n_rows": result["n_rows"], "split": result["split_counts"]}))
    if result["status"] != "accepted":
        raise SystemExit(2)


def _extract(args: argparse.Namespace) -> None:
    cfg = _config(args.config)
    size = args.model_size
    if size not in MODEL_IDS:
        raise SystemExit(f"model size must be one of {sorted(MODEL_IDS)}")
    out = Path(cfg["feature_root"]) / size
    if size == "7b" and not args.allow_7b:
        payload = smoke_without_weights(
            out,
            "7B stays a separate command and is not downloaded without --allow-7b",
        )
        print(json.dumps(payload))
        raise SystemExit(2)
    try:
        import mlx_vlm  # noqa: F401
    except ImportError:
        payload = smoke_without_weights(
            out,
            "mlx_vlm is not installed in this interpreter; use the separate MLX environment",
        )
        print(json.dumps(payload))
        raise SystemExit(2)
    if size != "3b":
        print(json.dumps({"status": "not-run", "reason": "7B is not part of this run"}))
        raise SystemExit(2)
    result = run_extraction(cfg, args.stage)
    print(json.dumps({key: result[key] for key in ("status", "stage", "n_forward", "median_forward_sec", "rss_mib", "reason")}))


def _heads(args: argparse.Namespace) -> None:
    from gram_vla.libero_local.train import train_one
    cfg = _config(args.config)
    kind = args.head
    seed = int(args.seed)
    tag = args.model_size
    manifest = Path(args.manifest) if args.manifest else Path(cfg["manifest_dir"]) / "subset.npz"
    summary = train_one(
        manifest,
        Path(cfg["feature_root"]) / tag,
        Path(cfg["heads_root"]) / tag / f"{kind}-seed{seed}",
        cfg,
        kind,
        seed,
        force=args.force,
    )
    print(json.dumps(summary))


def _compare(args: argparse.Namespace) -> None:
    cfg = _config(args.config)
    root = Path(cfg["heads_root"]) / args.model_size
    rows = []
    for path in sorted(root.glob("*/summary.json")):
        rows.append(json.loads(path.read_text()))
    out = Path(cfg["manifest_dir"]).parent / f"compare-{args.model_size}.json"
    out.write_text(json.dumps({"rows": rows, "n": len(rows)}, indent=2))
    print(json.dumps({"n": len(rows), "path": str(out)}))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m gram_vla.libero_local")
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data")
    data.add_argument("--config", required=True)
    data.set_defaults(func=_data)
    extract = sub.add_parser("extract")
    extract.add_argument("--config", required=True)
    extract.add_argument("--model-size", required=True, choices=("3b", "7b"))
    extract.add_argument("--allow-7b", action="store_true")
    extract.add_argument("--stage", default="pilot", choices=("pilot", "smoke", "research"))
    extract.set_defaults(func=_extract)
    heads = sub.add_parser("heads")
    heads.add_argument("--config", required=True)
    heads.add_argument("--head", required=True, choices=("A", "C", "S", "R"))
    heads.add_argument("--seed", required=True, type=int)
    heads.add_argument("--model-size", default="3b")
    heads.add_argument("--manifest", default="")
    heads.add_argument("--force", action="store_true")
    heads.set_defaults(func=_heads)
    compare = sub.add_parser("compare")
    compare.add_argument("--config", required=True)
    compare.add_argument("--model-size", default="3b")
    compare.set_defaults(func=_compare)
    args = parser.parse_args()
    np.seterr(all="raise")
    args.func(args)


if __name__ == "__main__":
    main()
