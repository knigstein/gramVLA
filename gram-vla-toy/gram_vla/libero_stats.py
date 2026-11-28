"""Offline axis-type statistics for an already downloaded LIBERO-Object log.

The script does not train and does not fetch data. It reads a local action
array if one is already on disk and otherwise records that the file is absent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CANDIDATES = (
    Path("data/libero_object"),
    Path.home() / "data" / "libero_object",
    Path.home() / ".cache" / "libero_object",
)


def _bimodality(values: np.ndarray) -> float:
    centered = values - values.mean()
    moment2 = float(np.mean(centered**2))
    if moment2 <= 0:
        return 0.0
    moment3 = float(np.mean(centered**3))
    moment4 = float(np.mean(centered**4))
    skew = moment3 / moment2**1.5
    kurtosis = moment4 / moment2**2
    return float((skew**2 + 1.0) / kurtosis)


def summarize(actions: np.ndarray) -> list[dict]:
    """``actions`` has shape (N, D)."""
    rows = []
    for axis in range(actions.shape[1]):
        values = actions[:, axis].astype(np.float64)
        quantiles = np.quantile(values, [0.001, 0.01, 0.5, 0.99, 0.999])
        low, high = float(values.min()), float(values.max())
        span = max(high - low, 1e-8)
        near_edge = (values <= low + 0.01 * span) | (values >= high - 0.01 * span)
        levels = np.unique(np.round(values, 5))
        two_levels = 0.0
        if levels.size >= 2:
            first, last = levels[0], levels[-1]
            two_levels = float(np.mean((np.abs(values - first) < 1e-4) | (np.abs(values - last) < 1e-4)))
        lag = float(np.corrcoef(values[:-1], values[1:])[0, 1]) if values.size > 2 else None
        q01, q99 = float(quantiles[1]), float(quantiles[3])
        midpoint = 0.5 * (low + high)
        rows.append(
            {
                "axis": axis,
                "quantiles": {
                    "0.1": float(quantiles[0]),
                    "1": float(quantiles[1]),
                    "50": float(quantiles[2]),
                    "99": float(quantiles[3]),
                    "99.9": float(quantiles[4]),
                },
                "edge_fraction": float(np.mean(near_edge)),
                "bimodality": _bimodality(values),
                "lag1": lag,
                "two_level_fraction": two_levels,
                "asymmetric": abs((q01 + q99) / 2 - midpoint) > 0.1 * span,
            }
        )
    return rows


def assign_type(row: dict) -> str:
    if row["bimodality"] > 0.555 or row["two_level_fraction"] >= 0.95:
        return "antipodal"
    if row["asymmetric"]:
        return "empirical"
    return "semicircle"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LIBERO-Object axis statistics from a local file.")
    parser.add_argument("--actions", default=None, help="NumPy .npy array of shape (N, D).")
    parser.add_argument("--out", default="runs/v3/axes/libero_stats.json")
    args = parser.parse_args(argv)
    path = Path(args.actions) if args.actions else next((item for item in CANDIDATES if item.exists()), None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if path is None or not Path(path).exists():
        payload = {"status": "absent", "note": "No local LIBERO-Object action file was found."}
    else:
        actions = np.load(path)
        rows = summarize(actions)
        for row in rows:
            row["axis_type"] = assign_type(row)
        payload = {"status": "ok", "source": str(path), "axes": rows}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(payload["status"], flush=True)


if __name__ == "__main__":
    main()
