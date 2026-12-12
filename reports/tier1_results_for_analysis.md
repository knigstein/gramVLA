# Tier 1. Row permutation, S code drift, and the RMS slice

The new checkpoints and report are in `runs/v5_tier1_controls`. The run preserved `runs/v0`–`runs/v3`, `runs/v4/decomp`, and `runs/v4/block2`. Training ran on CPU in FP32 with `OMP_NUM_THREADS=4`. `P_perm` followed `configs/v3_matched_rank.toml` for 5,000 steps with checkpoints every 250 steps, `data_seed=0`, the same splits (4096/512/128/512), AdamW, soft NLL, and no Gram penalty. The frozen head uses the same `P_x`, `P_y`, and `Ψ_6` as `C` for the same seed. The 33 rows of `Ψ_6` were permuted once with NumPy’s `default_rng(1000 + seed)`.

Match each candidate checkpoint to the reference checkpoint with the nearest validation MAE within 5%, breaking ties in favor of the earlier step. Exclude weak signals with finite-difference RMS below 1e-4. Take the median across pairs within each seed, then the median, IQR, and min–max across ten seeds. Gain is (reference error − candidate error) / reference error. A win requires a strictly lower candidate error.

`rel_eval = ||D − s_pred|| / ||D||`. Block 1 used `rel_fd = ||FD − s_pred|| / ||FD||` for its comparison with `matched.py`. The probe is `instr_swap` at layer l=2, with `δ = unit(h_2(B) − h_2(A))` at token 3, `J = ∂u/∂h_2`, and `N(u) = u`. `J_bar` is the float64 mean over the full calibration set alone (256 rows, both instructions). Load `C` from `runs/v2/matched`. `runs/v3/matched_rank` stores `R` and `L` and reuses `A` and `C` from v2. Load `S` from `runs/v4/block2/runs_s`.

## 1. Checks

- The full pytest suite before training reported `75 passed, 1 skipped in 4.68s`. A repeat check before additional training reported `7 passed in 1.36s`.
- The maximum difference between the singular values of `W_perm` and `W_C` was 2.66e-15. The maximum difference between their multisets of row norms was 0.000000. Both matrices have rank 6. The head has no trainable factors, and the initial trunk matches `C` for the same seed.
- Mean adjacent-row cosine was 0.9906 for `C` (IQR 0.9906–0.9906, range 0.9906–0.9906) and 0.2978 for `P_perm` (IQR 0.2492–0.3400, range 0.1611–0.3587). The mean off-diagonal cosine of `Ψ_6` is 0.2699. Random adjacency is near that level, while the smooth ordering of `C` stays near 0.9906.
- After training, the maximum change in codes and `P` from initialization was 0.000000. The trunk changed, with a minimum change of 0.064707 in the token-type embedding.
- `J_bar` used n_cal = 256 for the new probes. Reproducing the Block 1 RMS slice for `A→C (r=6)` gave a median difference of 0.000000.
- Recomputing `S` drift on the same checkpoints as Block 2’s `code_drift_frob` gave a maximum absolute difference of 0.000000 across 395 arms.
- Total `P_perm` training time across ten seeds was 140.9 s according to `profile.json`. The final run found `step_05000.pt` and skipped training. It spent 39.1 s on probes and reporting and added 45 probes.

## 2. P_perm, r=6, layer l=2, instr_swap

The primary gain uses `rel_eval` on pairs matched by the `matched.py` protocol. The table also gives `rel_fd` gains.

| Pair | Pairs per seed | Wins (rel_eval) | Gain (rel_eval) | Wins (rel_fd) | Gain (rel_fd) | val MAE ref | val MAE cand |
|---|---:|---:|---|---:|---|---|---|
| P_perm→C (r=6) | 0.0 | 0/10 | — | 0/10 | — | — | — |
| P_perm→S (r=6) | 0.0 | 0/10 | — | 0/10 | — | — | — |
| A→P_perm (r=6) | 0.0 | 0/10 | — | 0/10 | — | — | — |
| R→P_perm (r=6) | 0.5 | 2/10 | -0.2338 (IQR -0.3985–0.3798, -2.8379–0.4417) | 2/10 | -0.2338 (IQR -0.3985–0.3798, -2.8379–0.4417) | 0.2547 (IQR 0.2403–0.2556, 0.2393–0.2596) | 0.2537 (IQR 0.2501–0.2540, 0.2423–0.2648) |

H1b measures relative trunk fluctuation. H1a uses `align_ratio = align_fluct / align_mean`. A lower candidate value counts as a win. `sd_p(a)` is the coefficient of variation across scenes of the predictive standard deviation. The H1a and H1b analysis covers only `P_perm→C`, with smooth `C` as the candidate.

H1a and H1b could not be evaluated for `P_perm→C` because no seed yielded a pair within the 5% validation MAE tolerance.

The `rel_eval` medians (reference / candidate) are P_perm→C (r=6) — / —, P_perm→S (r=6) — / —, A→P_perm (r=6) — / —, and R→P_perm (r=6) 0.7306 / 0.9014.

The table shows the best validation MAE across the checkpoint grid and the minimum relative gap to the reference. A pair requires a gap ≤ 0.05. Even the best `P_perm` errors remain outside the tolerance against `C`, `S`, and `A`, leaving no transport comparison for those three pairs.

| Pair | Best val MAE ref | Best val MAE cand | Minimum gap |
|---|---|---|---|
| P_perm→C (r=6) | 0.2472 (IQR 0.2408–0.2549, 0.1415–0.2674) | 0.0043 (IQR 0.0043–0.0045, 0.0041–0.0057) | 8.1581 (IQR 7.3703–9.6237, 3.5512–10.1556) |
| P_perm→S (r=6) | 0.2472 (IQR 0.2408–0.2549, 0.1415–0.2674) | 0.0050 (IQR 0.0045–0.0053, 0.0043–0.0057) | 8.2662 (IQR 7.6920–9.2269, 4.1504–10.4400) |
| A→P_perm (r=6) | 0.0076 (IQR 0.0073–0.0078, 0.0070–0.0081) | 0.2472 (IQR 0.2408–0.2549, 0.1415–0.2674) | 0.7068 (IQR 0.6908–0.7578, 0.5467–0.7875) |
| R→P_perm (r=6) | 0.0076 (IQR 0.0071–0.0091, 0.0070–0.0098) | 0.2472 (IQR 0.2408–0.2549, 0.1415–0.2674) | 0.0468 (IQR 0.0156–0.1224, 0.0029–0.3594) |

## 3. Code drift and adjacent-row smoothness

For each axis, compute `||C_j − Ψ_6||_F / ||Ψ_6||_F`, the mean cosine between adjacent code rows, and `||r(C) − r(Ψ)||_2 / ||r(Ψ)||_2`, where `r` is the vector of 33 row norms. Since `C` is frozen, its drift is zero and its cosine equals that of `Ψ_6`. Each unique step counts as a matched checkpoint if it belongs to a pair within 5% validation MAE and with RMS ≥ 1e-4. Take the median over those steps within each seed, then summarize across ten seeds. Report the final step, `step_05000.pt`, separately.

### Final step

| Head | Axis | Drift | Adjacent-row cosine | Relative row-norm difference |
|---|---|---|---|---|
| S | x | 0.0923 (IQR 0.0864–0.0953, 0.0822–0.1002) | 0.9888 (IQR 0.9886–0.9888, 0.9885–0.9891) | 0.0231 (IQR 0.0224–0.0260, 0.0196–0.0302) |
| S | y | 0.0891 (IQR 0.0881–0.0928, 0.0790–0.0965) | 0.9888 (IQR 0.9887–0.9889, 0.9883–0.9890) | 0.0242 (IQR 0.0215–0.0266, 0.0179–0.0274) |
| R | x | 1.4382 (IQR 1.4078–1.4684, 1.3374–1.4815) | 0.3586 (IQR 0.2822–0.4285, 0.2702–0.5138) | 0.1156 (IQR 0.1075–0.1278, 0.0935–0.1518) |
| R | y | 1.4108 (IQR 1.3993–1.4313, 1.3130–1.4795) | 0.3482 (IQR 0.3237–0.3856, 0.2178–0.4882) | 0.1307 (IQR 0.1262–0.1378, 0.0916–0.1548) |
| C | x | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | 0.9906 (IQR 0.9906–0.9906, 0.9906–0.9906) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) |
| C | y | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | 0.9906 (IQR 0.9906–0.9906, 0.9906–0.9906) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) |

### Matched checkpoints

`S` uses checkpoints from `A→S`, `R→S`, `L→S`, and `S→C`. `R` uses `A→R`, `R→C`, and `R→S`. `C` uses `A→C`, `R→C`, `L→C`, and `S→C`. All pairs have r=6.

| Head | Axis | Drift | Adjacent-row cosine | Relative row-norm difference |
|---|---|---|---|---|
| S | x | 0.0796 (IQR 0.0783–0.0818, 0.0742–0.0900) | 0.9892 (IQR 0.9891–0.9892, 0.9890–0.9894) | 0.0237 (IQR 0.0225–0.0251, 0.0200–0.0285) |
| S | y | 0.0806 (IQR 0.0786–0.0823, 0.0729–0.0883) | 0.9892 (IQR 0.9890–0.9892, 0.9886–0.9893) | 0.0245 (IQR 0.0224–0.0262, 0.0183–0.0277) |
| R | x | 1.4338 (IQR 1.4095–1.4658, 1.3363–1.4806) | 0.3375 (IQR 0.2576–0.4046, 0.2491–0.5001) | 0.1164 (IQR 0.1078–0.1298, 0.0913–0.1513) |
| R | y | 1.4089 (IQR 1.3982–1.4286, 1.3130–1.4787) | 0.3282 (IQR 0.3033–0.3679, 0.1945–0.4661) | 0.1297 (IQR 0.1239–0.1349, 0.0949–0.1543) |
| C | x | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | 0.9906 (IQR 0.9906–0.9906, 0.9906–0.9906) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) |
| C | y | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | 0.9906 (IQR 0.9906–0.9906, 0.9906–0.9906) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) |

The table compares S drift with both axes stacked on the Block 2 pairs (median of per-seed medians) against the published `code_drift_frob` median.

| Pair | Recomputed | Block 2 | |Δ| |
|---|---|---:|---:|
| A→S (r=6) | 0.0711 (IQR 0.0681–0.0728, 0.0639–0.0770) | 0.0711 | 0.000000 |
| R→S (r=6) | 0.0712 (IQR 0.0537–0.0780, 0.0399–0.0901) | 0.0712 | 0.000000 |
| L→S (r=6) | 0.0712 (IQR 0.0647–0.0772, 0.0367–0.0882) | 0.0712 | 0.000000 |
| S→C (r=6) | 0.0839 (IQR 0.0798–0.0864, 0.0762–0.0909) | 0.0839 | 0.000000 |

## 4. RMS slice 0.8–1.25

A seed enters this slice if it has a matched pair with `rms_cand / rms_ref` in `[0.8, 1.25]`. Gains use `rel_fd`, as in Block 1. A win requires a positive per-seed median. The table gives eligible seeds, wins, and the median of per-seed medians with IQR and min–max.

| Pair | Seeds | Wins | Gain (rel_fd) |
|---|---:|---:|---|
| A→S (r=6) | 7/10 | 7/10 | 0.3453 (IQR 0.2959–0.3773, 0.1849–0.3917) |
| R→S (r=6) | 5/10 | 5/10 | 0.3927 (IQR 0.3858–0.4531, 0.3303–0.5671) |
| L→S (r=6) | 6/10 | 6/10 | 0.4504 (IQR 0.3647–0.5207, 0.2547–0.5912) |
| S→C (r=6) | 10/10 | 9/10 | 0.0215 (IQR 0.0123–0.0267, -0.0046–0.0329) |
| P_perm→C (r=6) | 0/10 | 0/10 | — |

## 5. val_NLL and predictive entropy

Use the same pairs as in the gain analysis (5% validation MAE tolerance and RMS ≥ 1e-4). Read `val_NLL` from `metrics.csv` at the checkpoint step. `H(p)` is the entropy `−∑ p log p` in nats, averaged over both axes on the same validation split as `val_NLL`. Take the median across pairs within each seed.

| Pair | val_NLL ref | val_NLL cand | H(p) ref | H(p) cand |
|---|---|---|---|---|
| A→C (r=6) | 0.6485 (IQR 0.6373–0.6792, 0.5926–0.8768) | 0.7075 (IQR 0.6549–0.7574, 0.6174–0.7964) | 0.7361 (IQR 0.6923–0.7668, 0.6332–1.0732) | 0.9131 (IQR 0.7929–1.0330, 0.7432–1.0744) |
| R→C (r=6) | 0.6252 (IQR 0.6063–0.7047, 0.5949–0.7850) | 0.7025 (IQR 0.6570–0.8963, 0.6255–1.0601) | 0.6939 (IQR 0.6769–0.7940, 0.6267–0.9096) | 0.8558 (IQR 0.8094–1.1993, 0.7815–1.3908) |
| L→C (r=6) | 0.6380 (IQR 0.5987–0.6754, 0.5843–0.8357) | 0.6549 (IQR 0.6316–0.8238, 0.6004–1.1169) | 0.6823 (IQR 0.6571–0.7268, 0.6273–0.9486) | 0.8263 (IQR 0.7691–1.0850, 0.7259–1.4530) |
| A→S (r=6) | 0.6521 (IQR 0.6305–0.6655, 0.6133–0.7441) | 0.6739 (IQR 0.6533–0.6958, 0.6160–0.7438) | 0.7257 (IQR 0.6959–0.7404, 0.6332–0.8931) | 0.8169 (IQR 0.7896–0.8687, 0.7352–0.9656) |
| R→S (r=6) | 0.6246 (IQR 0.6085–0.6522, 0.5949–0.6821) | 0.6529 (IQR 0.6253–0.7535, 0.6100–0.9943) | 0.6905 (IQR 0.6697–0.7252, 0.6267–0.7976) | 0.7871 (IQR 0.7468–0.9952, 0.6906–1.3212) |
| S→C (r=6) | 0.5883 (IQR 0.5860–0.5913, 0.5766–0.6093) | 0.5883 (IQR 0.5801–0.5969, 0.5734–0.6088) | 0.6708 (IQR 0.6573–0.6865, 0.6343–0.7026) | 0.6872 (IQR 0.6594–0.6948, 0.6531–0.7289) |
| P_perm→C (r=6) | — | — | — | — |

## 6. Findings

The same 8-of-10 rule as in Blocks 1 and 2 applies. An effect meets the criterion when the candidate’s median gain is positive and at least 8 of 10 seeds have a gain > 0.

P_perm→C (r=6), rel_eval. No matched pairs because validation MAE fell outside the 5% tolerance.
P_perm→S (r=6), rel_eval. No matched pairs because validation MAE fell outside the 5% tolerance.
A→P_perm (r=6), rel_eval. No matched pairs because validation MAE fell outside the 5% tolerance.
R→P_perm (r=6), rel_eval. The effect fell short of the criterion, with wins in 2 of 5 seeds with a pair and a median gain of -0.2338.

At the final step, the adjacent-row cosine for `S` stays near that of `Ψ_6` and `C`, while `R` is much lower. The x-axis medians are 0.9888 for S, 0.9906 for C, and 0.3586 for R. The x-axis drift is 0.0923 for `S` and 1.4382 for `R`.

Raw pairs, seeds, and checkpoints are in `runs/v5_tier1_controls/tier1_results.json`.
