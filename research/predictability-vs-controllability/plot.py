"""Rebuild the E9 chart from the measurements published with this note."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from summarize import FRACTIONS, HERE, read, split_medians, summary, swap

INK, GRAY, RULE = "#142e46", "#495f72", "#dfe7ec"
BLUE, ORANGE = "#095c98", "#ad4313"
SERIES = (("rel", BLUE, "o", "Prediction error"), ("goal", ORANGE, "D", "Target-shift error"))


def main():
    rows = read("e9")
    path = [swap(rows, f"open-AB-{pct}", "open") for pct in FRACTIONS]
    plt.rcParams.update({
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": RULE, "font.family": "DejaVu Sans",
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
    })
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.95), facecolor="white")
    fig.subplots_adjust(left=.075, right=.969, bottom=.165, top=.74, wspace=.34)
    fig.text(.04, .908, "Patching the instruction token", weight="bold", fontsize=17)
    fig.text(.04, .836, "E9    /    A → B    /    Open attention    /    Ratios below 1 favor the parabolic head (Q0.25).",
             fontsize=11, color=GRAY)
    handles = [Line2D([], [], marker=m, lw=2, color=c, label=label, markersize=6)
               for _, c, m, label in SERIES]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.975, .98),
               frameon=False, ncol=2, fontsize=11, columnspacing=1.5)

    a.set_title("A    Effect of patch size", loc="left", pad=10, weight="bold", fontsize=12)
    a.set_xlim(-2, 117)
    a.set_xticks([1, 10, 25, 50, 75, 100])
    a.set_ylim(.36, 1.47)
    a.set_yticks([.4, .6, .8, 1, 1.2, 1.4])
    a.grid(axis="y", color=RULE, lw=.8)
    a.axhline(1, color=GRAY, lw=1, ls="--")
    a.set_xlabel("Interpolation toward instruction B (%)", labelpad=9)
    a.set_ylabel("Error ratio   Q0.25 / C2", labelpad=10)
    for k, color, marker, _ in SERIES:
        ys = [summary(r[k]) for r in path]
        a.plot(FRACTIONS, ys, marker=marker, lw=2.4, color=color, ms=5.5,
               markeredgecolor="white", markeredgewidth=.6)
        a.text(103, ys[-1], f"{ys[-1]:.2f}", va="center", fontsize=10.5, color=color, weight="bold")

    b.set_title("B    Full patch on each scene split", loc="left", pad=10, weight="bold", fontsize=12)
    full = path[-1]
    pred, target = (split_medians(full[key]) for key, *_ in SERIES)
    b.set_yticks(range(len(pred)), list(pred))
    b.set_ylim(len(pred)-.5, -.5)
    b.set_xlim(.25, 2.5)
    b.set_xticks([.5, 1., 1.5, 2., 2.5])
    b.set_xlabel("Error ratio   Q0.25 / C2", labelpad=9)
    b.set_ylabel("Scene split", labelpad=10)
    b.grid(axis="x", color=RULE, lw=.8)
    b.axvline(1, color=GRAY, lw=1, ls="--")
    for i, key in enumerate(pred):
        b.plot([pred[key], target[key]], [i, i], lw=1.6, c="#aabac5", zorder=1)
    for k, color, marker, _ in SERIES:
        b.scatter(list(split_medians(full[k]).values()), range(len(pred)), s=54,
                  c=color, marker=marker, linewidths=.7, edgecolor="white", zorder=2)
    fig.savefig(HERE / "patching.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
