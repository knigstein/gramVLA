"""Recompute the summaries in Tables 2, 4 and 13 from matched pairs (Python 3.8+)."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


def summarize(rows):
    by_seed = defaultdict(list)
    for row in rows:
        ref = float(row["val_mae_reference"])
        cand = float(row["val_mae_candidate"])
        if abs(ref - cand) / cand > 0.05:
            raise ValueError(f"MAE tolerance exceeded in {row}")
        gain = 1 - float(row["rel_fd_candidate"]) / float(row["rel_fd_reference"])
        by_seed[row["seed"]].append((gain, ref, cand, *(
            float(row[f"{key}_{side}"])
            for key in ("trunk_dir_rel", "align_ratio", "energy_fluct",
                        "energy_mean", "rank_participation")
            for side in ("reference", "candidate")
        )))

    # Median within seed for each column. Compute gain before aggregation.
    summaries = [tuple(map(median, zip(*group))) for group in by_seed.values()]
    (gain, mae_a, mae_b, dir_a, dir_b, align_a, align_b, fluct_a, fluct_b,
     mean_a, mean_b, rank_a, rank_b) = zip(*summaries)
    q1, q2, q3 = quantiles(gain, method="inclusive")

    def decreases(a, b):
        return f"{sum(x > y for x, y in zip(a, b))}/{len(a)}"

    def pair(a, b):
        return f"{median(a):.4f}/{median(b):.4f}"

    return (len(rows), f"{sum(g > 0 for g in gain)}/{len(gain)}",
            f"{q2:.2%}", f"{q1:.2%}", f"{q3:.2%}", pair(mae_a, mae_b),
            pair(dir_a, dir_b), decreases(dir_a, dir_b),
            pair(align_a, align_b), decreases(align_a, align_b),
            pair(fluct_a, fluct_b), pair(mean_a, mean_b), pair(rank_a, rank_b),
            decreases(fluct_a, fluct_b))


def main():
    groups = defaultdict(list)
    with Path(__file__).with_name("pairs.csv").open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            groups[row["comparison"]].append(row)
    print("comparison | pairs | positive | median | Q1 | Q3 | MAE | "
          "dirrel | decreases | r_align | decreases | "
          "energy_fluct | energy_mean | rank_participation | fluct_decreases")
    for name, rows in groups.items():
        print(name, *summarize(rows), sep=" | ")


if __name__ == "__main__":
    main()
