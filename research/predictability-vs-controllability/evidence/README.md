# Measurements and methods

[Research note](../README.md) · [Записка по-русски](../README.ru.md)

These four CSVs contain model-level measurements from completed Gram-VLA experiments. Each row summarizes a condition evaluated on 512 paired test scenes. We kept the original experiment IDs, split IDs, seeds and numeric precision. The scripts rebuild the comparisons and the chart from these measurements. The archive excludes weights, training logs and individual scene responses.

## Reproduce the comparisons

From the repository root, run the following command with Python 3.11 or later. It uses only the standard library.

~~~bash
python3 research/predictability-vs-controllability/summarize.py
~~~

To redraw the figure, use the [project environment](../../../docs/reproduction.md) with Matplotlib installed. This command replaces the PNG in this directory's parent.

~~~bash
python3 research/predictability-vs-controllability/plot.py
~~~

## What the files cover

| File | Models, splits and seeds | Conditions retained |
|---|---|---|
| [e4.csv](e4.csv) | 30 models, splits 301–305, seeds 41–55 | Full A → B patch, ordinary attention, C2 and Q0.25. The original primary condition used a 10% patch. |
| [e9.csv](e9.csv) | 96 models, splits 801–808, seeds 141–164 | Both directions, both attention settings, eight fixed fractions from 1% to 100%. The additional amplitude-matched condition is omitted. |
| [e9c.csv](e9c.csv) | Same 96 models as E9, new test scenes | Original and adjusted patch fractions, both directions and both attention settings. The desired shift stays at 10%. |
| [e11.csv](e11.csv) | 75 models, splits 1001–1005, seeds 191–205 | Two predictors on each frozen model, both directions, patches of 1%, 10%, 50% and 100%. |

The IDs in `data` identify the training split. E9c uses that ID plus 30,000 to sample fresh test scenes. In `probe`, AB means moving from A to B, BA the reverse. For example, `open-AB-100` is the full A → B patch with ordinary attention. In E9c, `window` distinguishes the original patch from the adjusted one.

## Model and intervention

We used the [point task](../../../gram-vla-toy/gram_vla/data.py) and the [four-block transformer](../../../gram-vla-toy/gram_vla/model.py) with width 64. Each training split contains 4,096 training scenes, 512 validation scenes, 128 calibration scenes and 512 test scenes, each with both instructions. The correct action is 0.45 times the vector from robot to target. We evaluated each model at AdamW step 5,000. The baseline training settings come from [v2_matched.toml](../../../gram-vla-toy/configs/v2_matched.toml). Unlike the paper's checkpoint matching analysis, this note compares models at a common step.

Each axis uses 33 equally spaced bins in $[-1,1]$. For bin value $a$, the C2 code is proportional to $(\cos\theta,\sin\theta)$ with $\theta=\pi(a+1)/2$. Q0.25 uses $(-a,-0.25a^2)$ rescaled to the same centered Frobenius norm. In E11, C6 uses three harmonics. Bias640 and Bias896 use logits $-s a t-\beta a^2$ with one active coordinate $t$ per axis, fixed $\beta$ from the head name and linear-code energy matched to C2.

With `open` attention all four positions can read each other. With `m12`, a mask blocks the three coordinate tokens from reading the instruction token in blocks 1 and 2, during training and evaluation. We patch only the instruction token after block 2 and recompute blocks 3 and 4. The donor state comes from the same scene with the other instruction. Equal fractions do not generally yield equal hidden-state perturbation norms.

## Metrics and aggregation

- `rel` is the Euclidean norm of the prediction residual divided by the norm of the observed change, stacking both axes and all scenes. `rmse` divides the residual norm by the square root of the scene count instead. `rms` is the same scale measure for the observed change itself.
- `goal` (`goal_gap` in E4) divides the norm of the difference between the observed and desired shifts by the norm of the desired shift. `start_adjusted` measures RMS distance between the patched action and the correct interpolated command. At full replacement that command is the destination instruction's correct action.
- `angle` is the mean unsigned angle in degrees between the observed and desired shifts, with equal weight per scene. `mae` is mean absolute error on ordinary actions across both instructions. `fraction` is the actual interpolation coefficient. `length` is the mean norm of the hidden-state change.
- We first form a ratio within each matched split and initialization. We then take the median of three ratios per split and the median over splits. Counts of improved pairs use the original ratios. Fractions, directions and seeds on a shared split are dependent observations. Ratios below 1 indicate smaller values, which favor the numerator only for errors.

For example, the full-patch Q0.25 / C2 target-shift error ratio in E9 is 1.3368. The absolute endpoint error ratio is 1.3347. They differ because the model can start with a nonzero action error.

## Which comparisons were planned?

**E9.** The primary comparison was the 10% A → B patch under `m12`. The threshold was a 20% reduction in mean angle on at least seven of eight splits. Seven passed. The joint criterion also required a target-shift error ratio ≤ 0.90, ordinary MAE ratio ≤ 1.05 and prediction error ratio ≤ 0.90. Six splits passed all four. The full-patch analysis highlighted in the note is secondary.

**E9c.** For each model and direction, let $d$ be the observed 10% shift and $v$ the requested 10% shift on the validation set. The test patch fraction is $0.1\,\mathrm{clip}(\langle d,v\rangle/\lVert d\rVert_2^2,0,5)$. We hold the requested shift fixed and rerun the model with that fraction. This calibration requires labeled examples.

**E11.** Let $z$ denote initial logits and $v$ the forecast change in logits from the patch using the mean Jacobian on calibration scenes. For bin vector $a$ define $m(z)=a^\top\mathrm{softmax}(z)$. The columns `linear` and `through_head` are relative prediction errors for the respective forecasts

$$
\widehat D_{\mathrm{lin}}=\nabla m(z)^\top v,\qquad
\widehat D_{\mathrm{head}}=m(z+v)-m(z).
$$

Both are scored against a single measured response. The `scaled_` columns use one scalar per predictor fitted on validation scenes. The main comparison in the note uses unscaled errors. The 75 wins count any reduction. The planned effect thresholds at 10% were 25% for Bias896, 15% for Bias640 and 10% for each remaining head, on at least four of five splits. Both Bias heads passed jointly on all five splits. Q0.25 passed on four, C2 on three and C6 on none.
