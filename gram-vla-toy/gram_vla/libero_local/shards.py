"""Float16 feature shards with a manifest and resume."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def shard_dir(root: Path) -> Path:
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def existing_ids(root: Path) -> set[str]:
    found = set()
    for manifest in sorted(Path(root).glob("shard-*.json")):
        payload = json.loads(manifest.read_text())
        found.update(payload["ids"])
    return found


def write_shard(root: Path, ids: list[str], features: np.ndarray, origin: str) -> Path:
    if features.ndim != 2 or features.shape[0] != len(ids):
        raise ValueError("shard rows must match ids")
    if not np.isfinite(features).all():
        raise ValueError("shard contains a non-finite value")
    root = shard_dir(root)
    index = len(list(root.glob("shard-*.npy")))
    array = np.ascontiguousarray(features.astype(np.float16))
    digest = hashlib.sha256(array.tobytes()).hexdigest()
    stem = f"shard-{index:05d}"
    np.save(root / f"{stem}.npy", array)
    payload = {
        "ids": ids,
        "rows": int(array.shape[0]),
        "dim": int(array.shape[1]),
        "sha256": digest,
        "dtype": "float16",
        "origin": origin,
    }
    (root / f"{stem}.json").write_text(json.dumps(payload, indent=2))
    return root / f"{stem}.npy"


def load_aligned(root: Path, ids: list[str]) -> tuple[np.ndarray, str]:
    """Return float32 features in ``ids`` order and the shared origin tag."""
    by_id: dict[str, np.ndarray] = {}
    origins = set()
    dim = None
    for manifest_path in sorted(Path(root).glob("shard-*.json")):
        payload = json.loads(manifest_path.read_text())
        array = np.load(manifest_path.with_suffix(".npy"))
        digest = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
        if digest != payload["sha256"] or array.shape[0] != len(payload["ids"]):
            raise ValueError(f"shard manifest does not match {manifest_path.name}")
        origins.add(payload["origin"])
        dim = int(array.shape[1]) if dim is None else dim
        if int(array.shape[1]) != dim:
            raise ValueError("feature dimension changed between shards")
        for row_id, row in zip(payload["ids"], array, strict=True):
            if row_id in by_id:
                raise ValueError(f"duplicate feature id {row_id}")
            by_id[row_id] = row.astype(np.float32)
    if origins != {"qwen"} and origins != {"fixture"}:
        raise ValueError(f"mixed or unknown feature origins: {origins}")
    missing = [row_id for row_id in ids if row_id not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} manifest rows have no feature, first {missing[0]}")
    stacked = np.stack([by_id[row_id] for row_id in ids], axis=0)
    return stacked, next(iter(origins))
