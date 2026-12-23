"""Render the five paper figures from the Fourier codes and experiment archives."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch

BLUE = "#2166ac"
ORANGE = "#ad461d"
INK = "#202833"
GRAY = "#657181"
RULE = "#d9dfe6"
PALE = "#eef4fa"

FIGURES = {
    "overview": "fig1.pdf",
    "results": "fig2.pdf",
    "mechanism": "fig3.pdf",
    "robustness": "fig4.pdf",
    "finite": "fig5.pdf",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def by_head(blocks):
    return {(b["reference"], b["candidate"], b["rank"]): b for b in blocks}


def spread(values):
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return {"median": median, "q25": q25, "q75": q75}


def interval(axis, summary, color, marker, *, x=None, y=None, scale=1):
    value = summary["median"] * scale
    errors = [[value - summary["q25"] * scale], [summary["q75"] * scale - value]]
    options = dict(fmt=marker, color=color, capsize=2.5, markersize=4.5, linewidth=1.25)
    if x is None:
        axis.errorbar(value, y, xerr=errors, **options)
    else:
        axis.errorbar(x, value, yerr=errors, **options)


def title(axis, label):
    axis.set_title(label, loc="left", fontweight="bold", pad=8)


def overview():
    """Draw the intervention, the code geometry and paired run medians."""
    with (Path(__file__).parent / "supplement/pairs.csv").open(encoding="utf-8") as f:
        pairs = [r for r in csv.DictReader(f) if r["comparison"] == "A→C (r=6)"]
    seeds = sorted({int(row["seed"]) for row in pairs})
    errors = np.array([
        [np.median([float(row["rel_fd_" + side]) for row in pairs
                    if int(row["seed"]) == seed]) for side in ("reference", "candidate")]
        for seed in seeds
    ])

    fig = plt.figure(figsize=(7.1, 2.43))
    for left, label in [(0.005, "(a) Intervention"), (0.347, "(b) Smooth head C"),
                        (0.70, "(c) Prediction error")]:
        fig.text(left, 0.94, label, weight="bold", fontsize=8.8)
    diagram = fig.add_axes([0.01, 0.03, 0.29, 0.865])
    diagram.set(xlim=(0, 1), ylim=(0, 1))
    diagram.set_axis_off()
    for x, label in [(0.17, "Robot"), (0.39, "A"), (0.59, "B"), (0.82, "Instr.")]:
        diagram.text(x, 0.94, label, ha="center", va="center", fontsize=7.5)
        diagram.plot([x, x], [0.39, 0.895], color=GRAY, lw=0.8, zorder=0)
    for y, label in [(0.835, "Block 1"), (0.71, "Block 2"), (0.46, "Block 3"),
                     (0.335, "Block 4")]:
        diagram.add_patch(FancyBboxPatch(
            (0.06, y-0.04), 0.87, 0.08, boxstyle="round,pad=0.01",
            facecolor=PALE, edgecolor=BLUE, lw=0.65))
        diagram.text(0.495, y, label, ha="center", va="center")
    diagram.plot([0.82, 0.82], [0.515, 0.652], color=ORANGE, lw=1.8)
    diagram.plot(0.82, 0.585, "o", color=ORANGE, markersize=5)
    diagram.text(0.40, 0.585, r"Shift $h_A$ toward $h_B$", fontsize=7.7,
                 ha="center", va="center", color=ORANGE, backgroundcolor="white")
    diagram.annotate("", (0.495, 0.175), (0.495, 0.29),
                     arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9))
    diagram.text(0.495, 0.115, "Action head", ha="center", va="center",
                 bbox=dict(facecolor=PALE, edgecolor=BLUE, linewidth=0.6, pad=2.5))
    diagram.text(0.495, 0.003, r"Command $(x,y)$", ha="center", va="bottom", fontsize=7.4)

    phases = np.linspace(0, np.pi, 33)
    weights = np.array([1.0, 0.5, 0.25])
    difference = phases[:, None] - phases
    gram = sum(w**2 * np.cos(k * difference) for k, w in enumerate(weights, 1)) / sum(weights**2)
    matrix = fig.add_axes([0.347, 0.252, 0.197, 0.575])
    img = matrix.pcolormesh(gram, vmin=-1, vmax=1, cmap="RdBu")
    matrix.invert_yaxis()
    matrix.set(xticks=[0.5, 16.5, 32.5], yticks=[0.5, 16.5, 32.5],
               xticklabels=["0", "16", "32"], yticklabels=["0", "16", "32"])
    matrix.tick_params(length=0, pad=2, labelsize=7.4)
    fig.colorbar(img, cax=fig.add_axes([0.563, 0.252, 0.015, 0.575]), ticks=[-1, 0, 1])
    fig.text(0.347, 0.864, "Cosine similarity of codes", fontsize=7.5)
    fig.text(0.479, 0.092, "Both axes index action bins", ha="center", fontsize=7.2)
    fig.text(0.479, 0.03, f"Adjacent bins: mean ≈ {np.diag(gram, 1).mean():.2f}",
             ha="center", fontsize=7.3)
    axis = fig.add_axes([0.75, 0.235, 0.23, 0.60])
    axis.set_axisbelow(True)
    axis.grid(axis="y")
    axis.plot([0, 1], errors.T, color="#98aabc", lw=0.85)
    for i, color in enumerate((ORANGE, BLUE)):
        axis.plot(np.full(len(seeds), i), errors[:, i], "o", markersize=4.1,
                  markeredgecolor="white", markeredgewidth=0.35, color=color)
    axis.set(xlim=(-0.17, 1.17), ylim=(0.40, 0.9), yticks=np.arange(0.4, 0.91, 0.1))
    axis.set_xticks([0, 1], ["Dense A", "Smooth C"])
    axis.tick_params(length=0, pad=3)
    fig.text(0.848, 0.869, "Relative error · lower is better", fontsize=7.25, ha="center")
    fig.text(0.855, 0.033, f"{len(seeds)} seeds · {len(pairs)} matched pairs",
             ha="center", fontsize=7.3)
    return fig


def results(first, second, controls):
    figure, (gain, mae) = plt.subplots(
        1, 2, figsize=(6.35, 2.8), width_ratios=[1.5, 1], layout="constrained"
    )
    rows = [
        ("A", "C", 2), ("A", "C", 6), ("A", "S", 6),
        ("R", "C", 6), ("R", "S", 6), ("L", "C", 6), ("L", "S", 6),
        ("S", "C", 6), ("A", "R", 6), ("A", "L", 6),
    ]
    for row, key in enumerate(rows):
        if key in first:
            summary = spread([s["median_gain"] for s in first[key]["seeds"]])
        else:
            summary = second[key]["gain_fd"]
        color = {"C": BLUE, "S": ORANGE}.get(key[1], GRAY)
        interval(gain, summary, color, "s" if key[1] == "S" else "o", y=row, scale=100)
    gain.axvline(0, color=GRAY, linewidth=0.8, linestyle="--")
    gain.set(yticks=range(len(rows)), yticklabels=[f"{a} → {b} ({r})" for a, b, r in rows],
             xlabel="Relative gain (%)", xlim=(-38, 68))
    gain.invert_yaxis()
    gain.grid(axis="x")
    title(gain, "(a) Prediction at matched MAE")

    summary = controls["match_gaps"]
    for row, (name, key, side) in enumerate((
        ("C", "P_perm→C (r=6)", "best_candidate"),
        ("S", "P_perm→S (r=6)", "best_candidate"),
        ("A", "A→P_perm (r=6)", "best_reference"),
        ("R", "R→P_perm (r=6)", "best_reference"),
        (r"$P_{\mathrm{perm}}$", "P_perm→C (r=6)", "best_reference"),
    )):
        interval(mae, summary[key][side], BLUE if name == "C" else ORANGE if name == "S" else GRAY,
                 "s" if name == "S" else "o", y=row)
        mae.text(0.00225, row, name, va="center", color=INK)
    mae.set(xscale="log", xlim=(0.002, 0.42), yticks=[], xlabel="Best validation MAE")
    mae.set_xticks([0.005, 0.02, 0.1, 0.3], labels=["0.005", "0.02", "0.1", "0.3"])
    mae.invert_yaxis()
    mae.grid(axis="x")
    title(mae, "(b) Permutation control")
    return figure


def mechanism(first, second, controls):
    figure, axes = plt.subplots(
        1, 3, figsize=(6.35, 2.45), width_ratios=[1, 1, 1], layout="constrained"
    )
    c = first["A", "C", 6]["metrics"]
    s = second["A", "S", 6]["metrics"]
    for axis, key, heading, label in (
        (axes[0], "trunk_dir_rel", "(a) Trunk fluctuation", "Directional fluctuation ratio"),
        (axes[1], "align_ratio", "(b) Head sensitivity", "Alignment ratio"),
    ):
        for row, (metrics, color, marker) in enumerate(((c, BLUE, "o"), (s, ORANGE, "s"))):
            metric = metrics[key]
            axis.plot(
                [metric[side]["median"] for side in ("reference", "candidate")], [row, row],
                color=color, alpha=0.4, linewidth=1.4
            )
            interval(axis, metric["reference"], GRAY, "D", y=row + 0.10)
            interval(axis, metric["candidate"], color, marker, y=row - 0.10)
        axis.set(yticks=[0, 1], yticklabels=["A → C", "A → S"], ylim=(1.55, -0.55), xlabel=label)
        title(axis, heading)
        axis.grid(axis="x")
    smooth = axes[2]
    for row, head in enumerate(("C", "S", "R")):
        stat = controls["code_drift"]["final"][head]["x"]["adjacent_cosine"]
        interval(smooth, stat, {"C": BLUE, "S": ORANGE, "R": GRAY}[head], "s" if head == "S" else "o", y=row)
    smooth.set(yticks=[0, 1, 2], yticklabels=["C", "S", "R"], xlim=(0, 1.05),
               xlabel="Adjacent-row cosine", xticks=[0, 0.5, 1])
    smooth.invert_yaxis()
    smooth.grid(axis="x")
    title(smooth, "(c) Code locality")
    return figure


def robustness(blocks):
    directions = ["instr_swap", "obj_shift", "gram_dir", "random_unit"]
    labels = ["Instruction\nswap", "Object\nshift", "Lens\ngradient", "Random\nunit"]
    figure, axes = plt.subplots(
        1, 3, figsize=(6.35, 2.15), width_ratios=[1, 1, 0.07], layout="constrained"
    )
    for axis, rank, panel in zip(axes[:2], [2, 6], ["a", "b"], strict=True):
        results = blocks["A", "C", rank]["directions"]
        gains = np.asarray([[results[str(layer)][d]["gain"]["median"] * 100 for d in directions]
                            for layer in range(1, 4)])
        img = axis.pcolormesh(
            np.arange(5) - 0.5, np.arange(4) - 0.5, gains,
            cmap="RdBu", norm=TwoSlopeNorm(vmin=-125, vcenter=0, vmax=60),
        )
        axis.invert_yaxis()
        for i, row in enumerate(gains):
            for j, gain in enumerate(row):
                wins = results[str(i + 1)][directions[j]]["wins"]
                axis.text(j, i, f"{gain:+.1f}%\n{wins}/10", ha="center", va="center",
                          color="white" if gain >= 40 or gain <= -82 else INK)
        axis.set(xticks=range(4), xticklabels=labels, yticks=range(3),
                 yticklabels=["Block 1", "Block 2", "Block 3"] if rank == 2 else [])
        axis.tick_params(length=0)
        axis.spines[["left", "bottom"]].set_visible(False)
        title(axis, f"({panel}) A → C, rank {rank}")
    figure.colorbar(img, cax=axes[2], label="Relative gain (%)", ticks=[-120, -60, 0, 60])
    return figure


def finite(blocks):
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(6.35, 2.65), layout="constrained")
    panels = (
        ("grid1", "(a) Instruction token replacement", "Replacement fraction", [0.01, 0.2, 0.5, 0.75, 1]),
        ("grid2", "(b) Targeted steering", "Target action shift", [0.02, 0.1, 0.2, 0.35]),
    )
    for axis, (grid, heading, xlabel, ticks) in zip(axes, panels, strict=True):
        for key, color, marker in ((("A", "C", 6), BLUE, "o"), (("R", "S", 6), ORANGE, "s")):
            points = blocks[key][grid]
            sorted_steps = sorted(points, key=float)
            for side, head, linestyle in zip(("reference", "candidate"), key[:2], ("--", "-"), strict=True):
                values = [points[step]["metrics"]["rel_lens"][side]["median"] for step in sorted_steps]
                axis.plot(list(map(float, sorted_steps)), values, color=color, marker=marker,
                          linestyle=linestyle, label=f"{head} ({key[0]} → {key[1]})")
        title(axis, heading)
        axis.set(xlabel=xlabel, xticks=ticks)
        axis.xaxis.set_major_formatter("{x:g}")
        axis.grid(axis="y")
    axes[0].set(ylabel="Relative prediction error", ylim=(0.3, 1.02))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    return figure


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "mathtext.fontset": "dejavusans",
        "axes.titlesize": 8.5, "axes.labelsize": 8, "axes.labelcolor": INK,
        "axes.edgecolor": GRAY, "axes.linewidth": 0.65, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "text.color": INK, "grid.color": RULE, "grid.linewidth": 0.6,
        "lines.linewidth": 1.5, "lines.markersize": 3.5, "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
    })


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=root / "gram-vla-toy/runs")
    parser.add_argument("--output", type=Path, default=root / "paper/generated_figures")
    parser.add_argument("--figure", choices=FIGURES, help="Render only the named figure")
    args = parser.parse_args()
    configure_style()
    block2 = load(args.runs / "v4/block2/block2_results.json") if args.figure != "overview" else {}
    if args.figure in (None, "results", "mechanism"):
        first = by_head(load(args.runs / "v4/decomp/block1_decomp.json")["comparisons"])
        second = by_head(block2["part1"])
        controls = load(args.runs / "v5_tier1_controls/tier1_results.json")
    plots = {
        "overview": overview,
        "results": lambda: results(first, second, controls),
        "mechanism": lambda: mechanism(first, second, controls),
        "robustness": lambda: robustness(by_head(block2["part2"])),
        "finite": lambda: finite(by_head(block2["part3"])),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name in (args.figure,) if args.figure else FIGURES:
        figure = plots[name]()
        figure.savefig(args.output / FIGURES[name], metadata={"CreationDate": None})
        plt.close(figure)


if __name__ == "__main__":
    main()
