"""Redraw the finite-intervention figure from the Block 2 result archive."""

import argparse
from pathlib import Path

from plot_figures import FIGURES, by_head, configure_style, finite, load


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=root / "gram-vla-toy/runs/v4/block2/block2_results.json"
    )
    parser.add_argument("--output", type=Path, default=root / "paper/generated_figures" / FIGURES["finite"])
    args = parser.parse_args()

    configure_style()
    figure = finite(by_head(load(args.results)["part3"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
