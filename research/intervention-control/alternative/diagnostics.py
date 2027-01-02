"""Post hoc A2/A3 decomposition. Replays branch decisions without PyTorch."""
import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path

import numpy as np

from arm import Arm, DT, EDITS, PROBES, perp, position
from endpoint import solve_endpoint
from readiness import GAP, branches, draw, outcomes, selectors, write

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def unpack(code):
    return np.unpackbits(np.frombuffer(bytes.fromhex(code), dtype=np.uint8), bitorder="big")


def terms(poses, axis, steps):
    n = len(poses)
    start = np.repeat(poses.reshape(-1, 3), len(EDITS), axis=0)
    v = (np.repeat(axis, 2, axis=0)[:, None, :]*EDITS[None, :, None]).reshape(-1, 2)
    horizon = steps*DT
    F = horizon*Arm(start).project(v[:, None])[:, 0]
    G = horizon*v
    q = start.copy()
    for _ in range(steps):
        q += DT*Arm(q).choices(v)[0][:, 0]
    D = position(q)-position(start)
    r, _, _ = solve_endpoint(start, position(start)+G, horizon)

    def dot(a, b):
        return np.sum(a*b, axis=1)

    f = F-G
    b = D-F
    metrics = dict(E2=dot(D-G, D-G), S2=dot(f, f), B2=dot(b, b), C=2*dot(f, b),
                   R2=r*r, R2low=np.maximum(r-GAP, 0.)**2, D2=dot(D, D), G2=dot(G, G))
    np.testing.assert_allclose(metrics["E2"], metrics["S2"]+metrics["B2"]+metrics["C"],
                               rtol=0, atol=1e-15)
    # Counts are over both branches, prior to policy selection.
    saturated = metrics["S2"] > 1e-18
    flags = dict(branch_queries=len(r), projected_exact_unreachable=int(np.sum(~saturated & (r>GAP))),
                 projected_limited_reached=int(np.sum(saturated & (r<=1e-9))))
    return {k: a.reshape(n, 2, -1).sum(2) for k, a in metrics.items()}, flags


def chosen(values, decisions, expected):
    v = {k: a[np.arange(len(a)), decisions] for k, a in values.items()}
    for field, num, den in (("P", "B2", "D2"), ("E", "E2", "G2"), ("R", "R2", "G2"),
                            ("R_low", "R2low", "G2")):
        result = np.sqrt(v[num].sum()/v[den].sum())
        np.testing.assert_allclose(result, float(expected[field]), rtol=0, atol=1e-12)
    v["P"] = np.sqrt(v["B2"]/v["D2"])
    return v


def summarize(group):
    count = sum(len(a) for a, b, x, y in group)
    diff = sum(np.sum(a != b) for a, b, x, y in group)
    opposite = sum(np.sum((x["P"] < y["P"]-1e-10) & (x["E2"] > y["E2"]+1e-12)
                          & (x["R2low"] > y["R2"]+1e-12)) for a, b, x, y in group)
    den = sum(x["G2"].sum() for _, _, x, _ in group)
    delta = {"delta_"+k: sum(np.sum(x[k]-y[k]) for _, _, x, y in group)/den
             for k in ("E2", "S2", "B2", "C", "R2")}
    minimum = min(np.sqrt(x["R2low"].sum()/y["R2"].sum()) for _, _, x, y in group)
    return dict(comparisons=count, different=diff, opposite=opposite, **delta,
                delta_controller_gap=delta["delta_E2"]-delta["delta_R2"], min_R_ratio_bound=minimum)


def replay(folder, settings, policies):
    a3 = "NetP" in policies
    rows = read(folder/"models.csv")
    source = read(folder/("actions.csv" if a3 else "preparation.csv"))
    scores = {(int(r["seed"]), int(r.get("pair", 0)), r["method"], r["condition"]): r for r in rows}
    pairs = sorted({p for s, p, name, cond in scores if name in policies})
    groups = defaultdict(list)
    flags = defaultdict(lambda: defaultdict(int))
    for row in source:
        seed = int(row["seed"])
        q, axis = draw(seed)
        sha = hashlib.sha256(np.column_stack((q, axis)).tobytes()).hexdigest()
        if sha != row["scene_hash" if a3 else "sha256"]:
            raise ValueError("Scene mismatch")
        poses, _ = branches(q)
        if not a3:
            calibration, _ = outcomes(poses, axis, PROBES, 3, check_bounds=False)
            choices = selectors(poses, axis, calibration)
        for condition, steps in settings.items():
            v, check = terms(poses, perp(axis) if condition == "rotated" else axis, steps)
            for key, value in check.items():
                flags[condition][key] += value
            for pair in pairs:
                a, b = (unpack(row[f"{pair}_{name}"]) if a3 else choices[name] for name in policies)
                x, y = (chosen(v, decisions, scores[seed, pair, name, condition])
                        for name, decisions in zip(policies, (a, b)))
                groups[condition].append((a, b, x, y))
    return [dict(comparison="/".join(policies), condition=c, **summarize(g), **flags[c])
            for c, g in groups.items()]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--a2", type=Path, default=HERE/"a2")
    cli.add_argument("--a3", type=Path, default=HERE/"a3")
    cli.add_argument("--out", type=Path, default=HERE/"diagnostics.csv")
    args = cli.parse_args()
    controls = replay(args.a2, dict(primary=6, long=12, rotated=6), ("Forecast", "Goal"))
    learned = replay(args.a3, dict(primary=6, rotated=6), ("NetP", "NetG"))
    write(args.out, controls+learned)
