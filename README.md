# Gram-VLA

Gram-VLA studies output heads for an action transformer. We test how the geometry of discrete bin codes affects the accuracy of predictions about how an intervention on the model’s internal state changes its action.

[Paper, version 1.2](paper/main.pdf) · [Experimental results](#results) · [Reproduction guide](docs/reproduction.md)

## Results

In a synthetic target-selection task, we intervene on the instruction token state after the second block. We estimate the mean Jacobian on separate calibration scenes and measure prediction error on test scenes. We match checkpoints within a 5% tolerance on the validation MAE of the expected action.

| Comparison with dense head A | Candidate rank | Median reduction in relative error | Seeds with an improvement |
|---|---:|---:|---:|
| Fixed harmonic head C | 2 | 54.70% | 10/10 |
| Fixed harmonic head C | 6 | 35.44% | 10/10 |
| Trainable head S with the same harmonic initialization | 6 | 34.34% | 10/10 |

We measure the improvement in relative prediction error against the central finite difference. We first take the median across matched checkpoint pairs within each seed, then the median across seeds.

In the baseline probe, the randomly initialized factorized head R and the unconstrained low-rank head L both underperform the dense head at the median. Permuting the codes preserves the spectrum of head C but degrades validation MAE enough that there are no matched pairs with C or S. At the third layer, along the predictor’s gradient direction, the smooth heads show a negative median improvement. The model takes coordinates as input and produces a single two-dimensional action. The ten seeds capture training variability for one fixed scene split.

| Experiment series | Report | Per-seed data |
|---|---|---|
| Block 1 · head matching and error decomposition | [Report](reports/block1_results_for_analysis.md) | [JSON](reports/block1_seeds.json) |
| Block 2 · smooth initialization, layers, directions, and finite steps | [Report](reports/block2_results_for_analysis.md) | [JSON](reports/block2_seeds.json) |
| Additional controls · permutation, code drift, RMS, and entropy | [Report](reports/tier1_results_for_analysis.md) | [JSON](reports/tier1_seeds.json) |

## Quick start

Run these commands from the repository root. The smoke run trains A, B, and C for 20 steps each on CPU and saves results under the local `gram-vla-toy/runs/` directory. The project generates the synthetic scenes itself.

```bash
cd gram-vla-toy
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=4

python -m pytest -q -rs
python -m gram_vla.train --config configs/smoke.toml --device cpu --runs-dir runs/smoke
```

See the [reproduction guide](docs/reproduction.md) for the full command sequence, environment versions, output files, and paper build instructions.

## Repository layout

| Path | Contents |
|---|---|
| [paper/](paper/) | Paper PDF, LaTeX source, bibliography, and five original figures |
| [reports/](reports/) | Archived reports and compact per-seed results |
| [docs/](docs/) | Reproduction and build commands |
| [gram_vla/](gram-vla-toy/gram_vla/) | Scene generation, models, training, and intervention analysis |
| [configs/](gram-vla-toy/configs/) | Training and comparison settings |
| [tests/](gram-vla-toy/tests/) | Model, metric, and reproduction tests |

The early LIBERO pilots are in [libero_local](gram-vla-toy/gram_vla/libero_local/), [libero_rgb](gram-vla-toy/gram_vla/libero_rgb/), and the [Kaggle package](gram-vla-toy/packaging/gramvla_kaggle_overfit/README_KAGGLE.md). The paper’s main results use synthetic scenes. Full checkpoints, datasets, and run logs are stored locally.
