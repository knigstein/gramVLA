"""Summarize the archived run-level measurements without loading a model."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
FRACTIONS = (1, 5, 10, 25, 50, 75, 90, 100)
HEADS = ("C2", "Q0.25", "Bias640", "Bias896", "C6")


def read(name):
    with (HERE / "evidence" / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def select(rows, **filters):
    result = {}
    for row in rows:
        if all(row[key] == value for key, value in filters.items()):
            key = (int(row["data"]), int(row["seed"]))
            if key in result:
                raise ValueError(f"Duplicate run {key} for {filters}")
            result[key] = row
    if not result:
        raise ValueError(f"No rows for {filters}")
    return result


def ratios(candidate, reference, field, base_field=None):
    if candidate.keys() != reference.keys():
        raise ValueError("Unmatched conditions")
    return {
        key: float(row[field]) / float(reference[key][base_field or field])
        for key, row in candidate.items()
    }


def split_medians(values):
    groups = defaultdict(list)
    for (split, _), value in values.items():
        groups[split].append(value)
    if any(len(group) != 3 for group in groups.values()):
        raise ValueError("Expected three paired seeds per split")
    return {split: median(group) for split, group in sorted(groups.items())}


def summary(values):
    return median(split_medians(values).values())


def swap(rows, probe, mask):
    q = select(rows, head=f"Q0.25_{mask}", probe=probe)
    c = select(rows, head=f"C2_{mask}", probe=probe)
    return {field: ratios(q, c, field) for field in
            ("rel", "rmse", "goal", "start_adjusted", "rms", "mae", "angle")}


def main():
    e4, e9, e9c, e11 = [read(name) for name in ("e4", "e9", "e9c", "e11")]
    c, q = (select(e4, head=h, probe="full") for h in ("C2", "Q0.25"))
    pred, goal = ratios(q, c, "rel"), ratios(q, c, "goal_gap")
    opposite = sum(pred[k] < 1 < goal[k] for k in pred)
    print("E4   Full patch    Q0.25 / C2")
    print(f"Prediction {summary(pred):.4f}   target {summary(goal):.4f}   "
          f"lower prediction error and higher target error {opposite}/{len(q)}")

    print("\nE9   Q0.25 / C2    Last column counts paired runs with rel < 1 < goal")
    print("probe               rel    rmse    goal     end     rms     mae   angle   count")
    for mask in ("open", "m12"):
        for direction in ("AB", "BA"):
            for percent in FRACTIONS:
                probe = f"{mask}-{direction}-{percent}"
                r = swap(e9, probe, mask)
                opposite = sum(r["rel"][k] < 1 < r["goal"][k] for k in r["rel"])
                print(f"{probe:<15}", *(f"{summary(v):7.4f}" for v in r.values()),
                      f"  {opposite:2}/{len(r['rel'])}")
    primary = swap(e9, "m12-AB-10", "m12")
    splits = {field: split_medians(values) for field, values in primary.items()}
    thresholds = {"angle": .80, "goal": .90, "mae": 1.05, "rel": .90}
    angle_ok = sum(value <= thresholds["angle"] for value in splits["angle"].values())
    joint_ok = sum(all(splits[k][s] <= limit for k, limit in thresholds.items())
                   for s in splits["angle"])
    print(f"E9 m12, A to B, 10%   splits passing angle: {angle_ok}   joint: {joint_ok}")
    print("E9 open attention, A to B, full patch")
    r = swap(e9, "open-AB-100", "open")
    for level, aggregate in (("pairs", lambda x: x), ("splits", split_medians)):
        values = {key: aggregate(series) for key, series in r.items()}
        for field, series in values.items():
            print(f"  {level} with lower {field}: {sum(x < 1 for x in series.values())}/{len(series)}")
        n = sum(values["rel"][k] < 1 and values["rmse"][k] < 1
                and values["start_adjusted"][k] > 1 for k in values["rel"])
        print(f"  {level} with both prediction errors lower and endpoint error higher: {n}")

    print("\nE9c   A to B, open attention    Adjusted / original, fixed 10% target")
    for h in ("C2_open", "Q0.25_open"):
        base, adj = (select(e9c, head=h, probe="AB", window=w)
                     for w in ("original", "adjusted"))
        fraction = summary({k: float(row["fraction"]) for k, row in adj.items()})
        values = {f: ratios(adj, base, f) for f in ("goal", "rel", "rmse", "length")}
        wins = sum(v < 1 for v in values["goal"].values())
        print(f"{h}   patch {fraction:.2%}   target improved {wins}/{len(adj)}",
              *(f"{f} {summary(v):.4f}" for f, v in values.items()))

    print("\nE11   A to B, 10% patch    Through head / linear")
    passing = {}
    for head in HEADS:
        rows = select(e11, head=head, probe="AB10")
        comparison = ratios(rows, rows, "through_head", "linear")
        wins = sum(x < 1 for x in comparison.values())
        cutoff = {"Bias896": .75, "Bias640": .85}.get(head, .90)
        passing[head] = {s for s, x in split_medians(comparison).items() if x <= cutoff}
        print(f"{head:<9} {summary(comparison):.4f}   improved {wins}/{len(rows)}"
              f"   splits at or below {cutoff:.2f}: {len(passing[head])}")
    print("Splits meeting both Bias thresholds:", len(passing["Bias896"] & passing["Bias640"]))


if __name__ == "__main__":
    main()
