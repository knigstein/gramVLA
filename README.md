# Gram-VLA

[Paper v1.7 · Russian PDF](paper/main.pdf) · [Results](#results) · [Quick start](#quick-start) · [Reproduction guide](docs/reproduction.md)

**Can the geometry of a transformer’s output head make the effects of internal interventions easier to predict?** Gram-VLA studies this question in a synthetic target-selection task. A model receives object coordinates and an instruction, then predicts a distribution over discrete bins for each of two action coordinates. We use the expected coordinates as the action.

## Results

We perturb the instruction token after block 2 in the direction of an instruction swap. A mean Jacobian estimated on separate calibration scenes predicts the response on 128 test scenes. We compare checkpoints from the same seed within a 5% tolerance on validation mean absolute error (MAE).

| Output head compared with dense head A | Rank | Matched pairs | Median reduction in relative prediction error | Seeds improved |
|---|---:|---:|---:|---:|
| C · fixed harmonic codes | 2 | 58 | 54.70% | 10/10 |
| C · fixed harmonic codes | 6 | 65 | 35.44% | 10/10 |
| S · trainable codes with harmonic initialization | 6 | 84 | 34.34% | 10/10 |

These percentages measure how accurately the model’s **response to intervention** can be predicted. We use a central finite difference as the reference, take the median paired improvement within each seed, then take the median across seeds. [Figure 2](paper/figures/fig2.pdf) shows all ten comparisons from Table 2.

At rank 6, C and S reduce the median root mean square prediction error by 35.49% and 36.65%, respectively, with improvements in 7 of 10 seeds for each. The [supplement](paper/supplement/) contains the matched pairs and scripts to reproduce Tables 2, 4 and 13, the RMSE analysis and the training-step comparison.

**Limits.** The ten seeds share one scene split. At rank 6, only one A–C pair and four A–S pairs match at the same training step. Matching on MAE leaves training stage as a potential confound. The advantage persists for a full instruction swap in the five comparisons tested, but the median gain turns negative at block 3 along the predictor gradient. Permuting the codes preserves the spectrum while degrading action MAE enough to prevent matched comparisons with C or S.

### Experiment archives

| Experiment series | Report | Per-seed data |
|---|---|---|
| Block 1 · head matching and error decomposition | [Report](reports/block1_results_for_analysis.md) | [JSON](reports/block1_seeds.json) |
| Block 2 · smooth initialization, layers, directions, and finite steps | [Report](reports/block2_results_for_analysis.md) | [JSON](reports/block2_seeds.json) |
| Additional controls · permutation, code drift, RMS, and entropy | [Report](reports/tier1_results_for_analysis.md) | [JSON](reports/tier1_seeds.json) |

## Follow-up research

[Predictability and controllability in Gram-VLA](research/predictability-vs-controllability/) · [По-русски](research/predictability-vs-controllability/README.ru.md)

Can we predict the effect of an instruction patch accurately and still miss the requested action? This exploratory study compares semicircular and parabolic motor heads, separates prediction error from target error, and proposes a test of reachability under a fixed intervention budget. The note includes run-level measurements and a script to reproduce the comparisons.

[Intervention prediction and motor reachability · E13–E22](research/intervention-control/README.md) · [Reproduction](research/intervention-control/reproduce.md)

Across 252 new synthetic training runs, this study examines how an intervention budget affects target recovery. It includes an analytic counterexample, RGB feedback tests, bounds on small nonlinear interventions, residual branch experiments and a separate manipulator simulation. The linked report is in Russian.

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

See the [reproduction guide](docs/reproduction.md) for the full command sequence, environment versions, output files, and figure generation.

## Repository layout

| Path | Contents |
|---|---|
| [paper/](paper/) | PDF, LaTeX source, vector figures, plotting scripts, and analysis supplement |
| [reports/](reports/) | Archived reports and compact per-seed results |
| [docs/](docs/) | Experiment and plotting instructions |
| [gram_vla/](gram-vla-toy/gram_vla/) | Scene generation, models, training, and intervention analysis |
| [configs/](gram-vla-toy/configs/) | Training and comparison settings |
| [tests/](gram-vla-toy/tests/) | Model, metric, and reproduction tests |

The early LIBERO pilots are in [libero_local](gram-vla-toy/gram_vla/libero_local/), [libero_rgb](gram-vla-toy/gram_vla/libero_rgb/), and the [Kaggle package](gram-vla-toy/packaging/gramvla_kaggle_overfit/README_KAGGLE.md). The paper’s main results use synthetic scenes. Full checkpoints, datasets, and run logs are stored locally.
