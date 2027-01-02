"""Split-first paired comparisons for A1. Uses the stored CSVs only."""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = np.arange(72001, 72013)
STUDENTS = ["Net71001", "Net71002", "Net71003"]
CONTROLS = ["IK", "Yoshikawa", "Radius", "Axis", "Absolute", "Delta"]
METHODS = CONTROLS + ["Net"]
FIELDS = ["goal", "pred", "goal_mm", "pred_mm", "end_mm", "movement_mm", "gain", "feasible"]
PREP = ["track", "effort", "secondary", "active", "limited"]
BOOTSTRAP = np.random.default_rng(1079).integers(0, len(SEEDS), (20000, len(SEEDS)))


def data(path, fields):
    """Net metrics are the per-field medians over the three network initializations."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    index = {(int(r["seed"]), r["method"], r["axis"], float(r.get("magnitude", 0))): r
             for r in rows}
    assert len(index) == len(rows)
    levels = sorted({k[-1] for k in index})
    assert len(rows) == len(SEEDS)*(len(CONTROLS)+len(STUDENTS))*2*len(levels)
    table = {}
    for level in levels:
        for axis in ["cross", "along"]:
            for name in METHODS:
                arms = STUDENTS if name == "Net" else [name]
                metrics = {}
                for f in fields:
                    values = [[float(index[s, a, axis, level][f]) for a in arms] for s in SEEDS]
                    metrics[f] = np.median(values, axis=1)
                    assert np.isfinite(metrics[f]).all()
                table[axis, level, name] = metrics
    return table


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(table):
    rows = []
    for (axis, level, name), x in table.items():
        record = dict(axis=axis, amplitude=level or "all", method=name)
        rows.append(dict(**record, **{k: np.median(v) for k, v in x.items()}))
    return rows


def interval(values):
    replicate = np.median(values[BOOTSTRAP], axis=1)
    return np.percentile(replicate, (2.5, 97.5))


def paired(table):
    rows = []
    for axis in ("cross", "along"):
        for name in ("Delta", "Net"):
            x = table[axis, 0, name]
            for baseline in CONTROLS:
                if name == baseline:
                    continue
                ref = table[axis, 0, baseline]
                comparisons = ["goal", "pred", "goal_mm", "pred_mm", "end_mm", "effort"]
                ratios = {f: x[f]/ref[f] for f in comparisons}
                lo, hi = interval(ratios["goal"])
                rows.append(dict(axis=axis, method=name, reference=baseline,
                                 **{f+"_ratio": np.median(v) for f, v in ratios.items()},
                                 goal_low=lo, goal_high=hi,
                                 track_diff_mm=np.median(x["track"]-ref["track"])*1000,
                                 improved=(ratios["goal"] < 1.).sum(),
                                 better05=(ratios["goal"] <= .95).sum(),
                                 better10=(ratios["goal"] <= .90).sum()))
    return rows


def indicators(table):
    primary = {k: table["cross", 0, k] for k in METHODS}
    y = primary["Delta"]
    rows = []
    for i, seed in enumerate(SEEDS):
        ref = primary["IK"]
        ratio = {k: y["goal"][i]/primary[k]["goal"][i] for k in CONTROLS[:-1]}
        delta_mm = 1000*(y["track"][i]-ref["track"][i])
        joint = ratio["IK"] <= .90 and ratio["Yoshikawa"] <= .95 and delta_mm <= .5
        alternatives = all(ratio[k] <= .95 for k in ("Axis", "Radius", "Absolute"))
        net = primary["Net"]["goal"][i]/ref["goal"][i]
        rows.append(dict(seed=seed, **ratio, track_delta_mm=delta_mm,
                         joint=int(joint), alternatives_joint=int(alternatives),
                         net_ik=net, net_ok=int(net <= .95)))
    return rows


def main(out):
    table = data(out/"models.csv", FIELDS+PREP)
    sizes = data(out/"amplitudes.csv", FIELDS)
    write(out/"summary.csv", aggregate(table))
    write(out/"by_amplitude.csv", aggregate(sizes))
    write(out/"pairs.csv", paired(table))
    flags = indicators(table)
    write(out/"decisions.csv", flags)
    for name in ("joint", "alternatives_joint", "net_ok"):
        print(name, sum(r[name] for r in flags), "/", len(flags))
    print("axis candidate reference    goal ratio and 95% CI     change track (mm) effort ratio")
    for row in paired(table):
        print("{axis:5} {method:5} {reference:10}   {goal_ratio:.4f} [{goal_low:.4f},{goal_high:.4f}]"
              "   {track_diff_mm:+.5f}     {effort_ratio:.3f}".format(**row))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE/"results")
    main(p.parse_args().out)
