"""Descriptive training-step sensitivity analysis for the published matched pairs."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(rows, max_gap):
    gains = defaultdict(list)
    for row in rows:
        gap = int(row["step_reference"]) - int(row["step_candidate"])
        if abs(gap) <= max_gap:
            gain = 1 - float(row["rel_fd_candidate"]) / float(row["rel_fd_reference"])
            gains[row["seed"]].append(gain)
    values = [median(group) for group in gains.values()]
    if not values:
        return "0 pairs"
    count = sum(map(len, gains.values()))
    wins = sum(value > 0 for value in values)
    return f"{count} pairs, {wins}/{len(values)} positive, median {median(values):.2%}"


def main():
    groups = defaultdict(list)
    with Path(__file__).with_name("pairs.csv").open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            groups[row["comparison"]].append(row)

    for comparison, rows in groups.items():
        earlier = sum(int(r["step_candidate"]) < int(r["step_reference"]) for r in rows)
        print(f"{comparison}: candidate earlier in {earlier}/{len(rows)} pairs")
        for gap in (0, 250, 500):
            print(f"  |step difference| <= {gap}: {summarize(rows, gap)}")


if __name__ == "__main__":
    main()
