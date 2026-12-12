# Reproducing Gram-VLA

[Back to the README](../README.md) · [Paper](../paper/main.pdf)

## Environment

The package supports Python 3.11 and later. The archived measurements were collected on CPU in FP32 with Python 3.12, PyTorch 2.15.0, NumPy 2.5.5, and four threads. See [pyproject.toml](../gram-vla-toy/pyproject.toml) for the dependencies.

Use a fresh checkout for a full reproduction. The commands below write to fixed directories under `runs/`. For a quick check, use the smoke run in the [README](../README.md#quick-start).

```bash
cd gram-vla-toy
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' 'torch==2.15.0' 'numpy==2.5.5'
export OMP_NUM_THREADS=4
python -m pytest -q -rs
```

In a clean checkout, some tests are skipped until the recorded checkpoints, Block 1 summary, and LIBERO-Object tables are available. Pass `-rs` to show the reasons for skips.

## Main experiments

Run the commands from `gram-vla-toy/` in Bash. Each run trains for 5,000 steps and saves a checkpoint every 250 steps. The v2 configuration trains A and C, and the v3 configuration trains R and L. The v3 comparison reuses the A and C checkpoints from v2.

```bash
(
  set -e
  for series in v2_matched v3_matched_rank; do
    if [[ "$series" == v2_matched ]]; then
      heads=(A C)
    else
      heads=(R L)
    fi

    for seed in {1..10}; do
      for rank in 2 6; do
        for head in "${heads[@]}"; do
          python -m gram_vla.train --config "configs/$series.toml" \
            --head "$head" --rank "$rank" --seed "$seed" --device cpu
        done
      done
    done
    python -m gram_vla.matched --config "configs/$series.toml"
  done

  python -m gram_vla.decomp --config configs/v4_decomp.toml
  python -m gram_vla.block2 --config configs/v4_block2.toml
  python -m gram_vla.tier1
)
```

The [v2 configuration](../gram-vla-toy/configs/v2_matched.toml) enables `legacy_rank2_code_scale`. For rank-2 C, the model normalizes the full three-harmonic table and uses its first two columns. When loading historical checkpoints, the loader uses the table stored in each checkpoint.

| Stage | Main local output under `gram-vla-toy/` |
|---|---|
| v2 matching | `runs/v2/matched/comparison/matched.json` |
| v3 matching | `runs/v3/matched_rank/comparison/e1.json` |
| Block 1 · error decomposition | `runs/v4/decomp/block1_decomp.json` |
| Block 2 · head S and stress tests | `runs/v4/block2/block2_results.json` |
| Additional controls | `runs/v5_tier1_controls/tier1_results.json` |

Compare the new reports with the [archived summaries](../README.md#results). Runtime and the number of skipped tests depend on the environment.

## Building the paper

Install TeX Live with XeLaTeX, BibTeX, `latexmk`, and the Libertinus and CMU fonts. Run this command from the repository root.

```bash
(cd paper && latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build main.tex)
```

The command writes to `paper/build/main.pdf`. The repository contains [the published PDF](../paper/main.pdf) and the [original figures](../paper/figures/).

After running all three analysis series, you can plot alternative figures from the full JSON outputs. The script writes them separately from the paper figures. Run this command from the repository root.

```bash
gram-vla-toy/.venv/bin/python paper/plot_figures.py
```

The alternative figures appear in `paper/generated_figures/`. For the arXiv source archive, include `paper/main.tex`, `paper/references.bib`, and the contents of `paper/figures/`. Put `main.tex` and `references.bib` at the archive root and the figures under `figures/`. Select XeLaTeX. For a Russian-language submission, place the complete English version first in the combined manuscript. [TeX submission guidelines](https://info.arxiv.org/help/submit_tex.html) · [Guidelines for non-English submissions](https://info.arxiv.org/help/faq/multilang.html)

## Optional LIBERO-Object test

This test covers the RGB pilot. Download only the metadata and frame tables at the revision pinned in the [configuration](../gram-vla-toy/configs/libero_rgb_pilot.toml). Run the following from `gram-vla-toy/` in Bash.

```bash
(
  set -e
  revision=e5907374380b8f96511957e6ba5582be52a1e179
  dataset_url="https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/resolve/$revision/libero_object"
  for item in meta/info.json meta/tasks.parquet meta/episodes/chunk-000/file-{000,001}.parquet data/chunk-000/file-{000,001}.parquet; do
    dest="data/libero_nvidia_v3/libero_object/$item"
    mkdir -p "$(dirname "$dest")"
    curl -fsSL --retry 2 "$dataset_url/$item" -o "$dest"
  done
  python -m pytest -q -rs
)
```
