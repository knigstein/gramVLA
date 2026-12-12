# Block 2. Smooth heads, layers, directions, and finite steps

The new checkpoints and report are in `runs/v4/block2`. The run preserved `runs/v0`–`runs/v3` and `runs/v4/decomp`. Training ran on CPU in FP32 with `OMP_NUM_THREADS=4`. Head S followed `configs/v3_matched_rank.toml` for 5,000 steps with checkpoints every 250 steps, the same splits (`data_seed=0`, 4096/512/128/512), AdamW, soft NLL, and no Gram penalty.

Match each candidate checkpoint to the reference checkpoint with the nearest validation MAE within 5%, breaking ties in favor of the earlier step. Exclude weak signals with RMS below 1e-4. Take the median across pairs within each seed, then the median, IQR, and min–max across ten seeds. Gain is (reference error − candidate error) / reference error.

`rel_eval = ||D − s_pred|| / ||D||` is the error of the standard mean-Jacobian predictor. `rel_l2 = ||D − D_hat|| / ||D||`, where `D = <J^T y, δ>` and `D_hat = <J_bar^T y, δ>`. `J_bar` is the float64 mean over the full calibration set alone (256 rows, both instructions). Intervene at token 3 for the instruction or token 1 for the shift of object A. Always read out the action from token 3. As in Block 1, `N(u) = u`.

## 1. Checks

- pytest: `73 passed, 1 skipped in 4.48s`.
- Reproducing `instr_swap` at layer l=2 against Block 1’s `rel_total` passed the 1e-4 tolerance with a maximum absolute difference of 0.000000 across 492 arms.
- For obj_shift, step object A (token 1) by +0.08 along one axis. Use −0.08 if `coord + 0.08` would exceed +1, then clamp the result to [−1, 1]. Probe x and y separately. Across 128 test scenes and both axes, 0.0391 (10/256) of steps were negative.
- On Grid 2, `alpha` reached the cap of `5 * rms(h_2)` in 0.4040 (238365/590080) of all probes. Fractions by target shift were 0.02 → 0.0005, 0.05 → 0.0286, 0.10 → 0.2279, 0.20 → 0.7899, and 0.35 → 0.9728.
- `J_bar` uses only calibration data, with n_cal = 256 at every checkpoint checked.
- The four random unit vectors generated with seed 20260302 are shared across all heads and scenes.
- The first run trained S in 161 s across ten seeds. The repeat run found `step_05000.pt` and skipped training. Metrics and stress tests took 894 s. There were 492 metric checkpoints and 563 probe checkpoints.

S code drift is `||C − Ψ||_F / ||Ψ||_F` with `C` and `Ψ` stacked across x and y. At initialization, the smooth basis `Ψ` was copied to both axes. Values in parentheses give the mean of the two per-axis ratios from `code_drift()`.

## 2. Part 1. Head S, r=6

The primary gain uses `rel_eval` on pairs selected by the `matched.py` protocol (5% validation MAE tolerance and finite-difference RMS ≥ 1e-4). The table also gives gains in `rel_fd`, the metric Block 1 checked against `matched.json`.

| Pair | Pairs per seed | Wins (rel_eval) | Gain (rel_eval) | Wins (rel_fd) | Gain (rel_fd) | val MAE ref | val MAE cand | S drift |
|---|---:|---:|---|---:|---|---|---|---|
| A→S (r=6) | 9.0 | 10/10 | 0.3434 (IQR 0.2946–0.3708, 0.1849–0.3917) | 10/10 | 0.3434 (IQR 0.2946–0.3708, 0.1849–0.3917) | 0.0092 (IQR 0.0085–0.0100, 0.0079–0.0106) | 0.0092 (IQR 0.0084–0.0099, 0.0082–0.0105) | 0.0711 (0.0710) |
| R→S (r=6) | 8.0 | 10/10 | 0.3891 (IQR 0.3681–0.4431, 0.3240–0.5671) | 10/10 | 0.3891 (IQR 0.3681–0.4431, 0.3240–0.5671) | 0.0096 (IQR 0.0080–0.0102, 0.0076–0.0159) | 0.0098 (IQR 0.0080–0.0101, 0.0076–0.0165) | 0.0712 (0.0712) |
| L→S (r=6) | 8.0 | 10/10 | 0.4515 (IQR 0.3692–0.4797, 0.2280–0.5900) | 10/10 | 0.4515 (IQR 0.3692–0.4797, 0.2281–0.5901) | 0.0089 (IQR 0.0079–0.0109, 0.0076–0.0143) | 0.0087 (IQR 0.0080–0.0112, 0.0076–0.0145) | 0.0712 (0.0712) |
| S→C (r=6) | 15.5 | 9/10 | 0.0216 (IQR 0.0124–0.0268, -0.0046–0.0329) | 9/10 | 0.0215 (IQR 0.0123–0.0267, -0.0046–0.0329) | 0.0068 (IQR 0.0064–0.0069, 0.0061–0.0075) | 0.0066 (IQR 0.0064–0.0070, 0.0061–0.0075) | 0.0839 (0.0839) |

H1b measures relative trunk fluctuation. H1a uses `align_ratio = align_fluct / align_mean`. A lower candidate value counts as a win. `sd_p(a)` is the coefficient of variation across scenes of the predictive standard deviation.

| Pair | trunk_frob ref | trunk_frob cand | wins | trunk_dir ref | trunk_dir cand | wins | align_fluct ref | align_fluct cand | align_mean ref | align_mean cand | align_ratio ref | align_ratio cand | wins | sd_p CV ref | sd_p CV cand |
|---|---|---|---:|---|---|---:|---|---|---|---|---|---|---:|---|---|
| A→S (r=6) | 1.0932 (IQR 1.0069–1.1653, 0.8843–1.2102) | 0.8146 (IQR 0.7337–0.8890, 0.6311–0.9191) | 9/10 | 0.8348 (IQR 0.8209–0.8433, 0.7953–0.8622) | 0.7148 (IQR 0.6858–0.7446, 0.6747–0.7636) | 10/10 | 1.4773 | 3.6462 | 0.7119 | 3.7451 | 2.0321 | 0.9931 | 10/10 | 0.3201 | 0.1500 |
| R→S (r=6) | 0.9707 (IQR 0.8936–1.1428, 0.7261–1.5279) | 0.8310 (IQR 0.5894–0.8963, 0.5062–0.9409) | 9/10 | 0.8496 (IQR 0.8212–0.9023, 0.7310–0.9659) | 0.7178 (IQR 0.6747–0.7489, 0.6502–0.7715) | 10/10 | 1.7069 | 3.6336 | 1.0414 | 3.6848 | 1.7732 | 1.0093 | 10/10 | 0.7367 | 0.1510 |
| L→S (r=6) | 0.9116 (IQR 0.8857–1.0033, 0.7020–1.2998) | 0.8313 (IQR 0.7311–0.8966, 0.4298–0.9409) | 9/10 | 0.8644 (IQR 0.8554–0.8792, 0.8344–0.9283) | 0.7181 (IQR 0.6890–0.7437, 0.6566–0.7715) | 10/10 | 2.0238 | 3.6544 | 1.3992 | 3.7210 | 1.4971 | 0.9925 | 10/10 | 0.6945 | 0.1519 |
| S→C (r=6) | 0.8492 (IQR 0.7967–0.9058, 0.7241–0.9423) | 0.8677 (IQR 0.7932–0.9158, 0.7173–0.9431) | 3/10 | 0.7150 (IQR 0.6924–0.7370, 0.6711–0.7672) | 0.7116 (IQR 0.6870–0.7307, 0.6709–0.7678) | 9/10 | 3.7182 | 3.5191 | 3.8134 | 3.7873 | 0.9894 | 0.9563 | 10/10 | 0.1381 | 0.1394 |

The `rel_eval` medians (reference / candidate) are A→S (r=6) 0.8081 / 0.5488, R→S (r=6) 0.8775 / 0.5539, L→S (r=6) 0.9494 / 0.5515, and S→C (r=6) 0.5497 / 0.5366.

## 3. Part 2. Layers and four directions

The probe uses 128 test scenes and stacks the x and y action axes into one L2 norm. `instr_swap` uses `δ = unit(h_l(B) − h_l(A))` at token 3. `obj_shift` applies two shifts to object A, with `δ` at token 1 and the Jacobian from token 1 to token 3. `gram_dir` uses `δ = unit(J_bar^T y)` separately for each axis, with `J_bar` from calibration data only. `random_unit` stacks four shared random unit vectors. A seed has a signal if at least one matched pair has RMS > 1e-4 in both arms.

| Pair | l | Direction | Seeds with signal | Wins | Median | IQR | min–max | rel ref | rel cand |
|---|---:|---|---:|---:|---:|---|---|---:|---:|
| A→C (r=2) | 1 | instr_swap | 10/10 | 10/10 | 0.2910 | 0.1392–0.4617 | 0.0132–0.5301 | 0.9479 | 0.6950 |
| A→C (r=2) | 1 | obj_shift | 10/10 | 10/10 | 0.2934 | 0.2853–0.3033 | 0.2799–0.3282 | 0.9690 | 0.6781 |
| A→C (r=2) | 1 | gram_dir | 10/10 | 10/10 | 0.3969 | 0.3872–0.4067 | 0.3139–0.4545 | 0.5731 | 0.3553 |
| A→C (r=2) | 1 | random_unit | 10/10 | 10/10 | 0.3486 | 0.3250–0.4119 | 0.0530–0.4710 | 0.8542 | 0.5561 |
| A→C (r=2) | 2 | instr_swap | 10/10 | 10/10 | 0.5470 | 0.5204–0.5749 | 0.2706–0.5999 | 0.7949 | 0.3618 |
| A→C (r=2) | 2 | obj_shift | 10/10 | 10/10 | 0.2847 | 0.2607–0.2988 | 0.2145–0.4026 | 0.9339 | 0.6662 |
| A→C (r=2) | 2 | gram_dir | 10/10 | 10/10 | 0.2928 | 0.2643–0.2997 | 0.1740–0.3429 | 0.4527 | 0.3340 |
| A→C (r=2) | 2 | random_unit | 10/10 | 9/10 | 0.3320 | 0.3014–0.3799 | -0.0103–0.4518 | 0.7477 | 0.4952 |
| A→C (r=2) | 3 | instr_swap | 10/10 | 10/10 | 0.5686 | 0.5292–0.6160 | 0.4390–0.6540 | 0.6092 | 0.2734 |
| A→C (r=2) | 3 | obj_shift | 10/10 | 10/10 | 0.2632 | 0.1970–0.2946 | 0.0055–0.4052 | 0.8978 | 0.6620 |
| A→C (r=2) | 3 | gram_dir | 10/10 | 0/10 | -0.6880 | -1.2476–-0.3202 | -1.7903–-0.0587 | 0.1531 | 0.2711 |
| A→C (r=2) | 3 | random_unit | 10/10 | 8/10 | 0.1665 | 0.1175–0.3002 | -0.0775–0.3930 | 0.3881 | 0.3455 |
| A→C (r=6) | 1 | instr_swap | 10/10 | 10/10 | 0.1153 | 0.0632–0.2749 | 0.0441–0.3392 | 0.9503 | 0.8398 |
| A→C (r=6) | 1 | obj_shift | 10/10 | 10/10 | 0.1886 | 0.1750–0.2018 | 0.1511–0.2122 | 0.9666 | 0.7916 |
| A→C (r=6) | 1 | gram_dir | 10/10 | 10/10 | 0.2202 | 0.1793–0.2926 | 0.1248–0.3809 | 0.5851 | 0.4540 |
| A→C (r=6) | 1 | random_unit | 10/10 | 10/10 | 0.2534 | 0.1871–0.2744 | 0.0397–0.3206 | 0.8593 | 0.6469 |
| A→C (r=6) | 2 | instr_swap | 10/10 | 10/10 | 0.3544 | 0.3202–0.3852 | 0.2251–0.4080 | 0.8099 | 0.5350 |
| A→C (r=6) | 2 | obj_shift | 10/10 | 10/10 | 0.2019 | 0.1660–0.2258 | 0.1401–0.2548 | 0.9374 | 0.7498 |
| A→C (r=6) | 2 | gram_dir | 10/10 | 9/10 | 0.0846 | 0.0721–0.1618 | -0.0102–0.2045 | 0.4487 | 0.4141 |
| A→C (r=6) | 2 | random_unit | 10/10 | 10/10 | 0.2004 | 0.1701–0.2675 | 0.0723–0.3864 | 0.7504 | 0.5824 |
| A→C (r=6) | 3 | instr_swap | 10/10 | 10/10 | 0.3769 | 0.3355–0.4311 | 0.2399–0.5823 | 0.5998 | 0.3832 |
| A→C (r=6) | 3 | obj_shift | 10/10 | 10/10 | 0.1532 | 0.1061–0.2100 | 0.0160–0.2634 | 0.9016 | 0.7641 |
| A→C (r=6) | 3 | gram_dir | 10/10 | 0/10 | -1.2239 | -1.5194–-0.6249 | -2.1589–-0.2756 | 0.1487 | 0.3298 |
| A→C (r=6) | 3 | random_unit | 10/10 | 4/10 | -0.0224 | -0.2819–0.1167 | -0.6137–0.2525 | 0.3942 | 0.4519 |
| R→C (r=6) | 1 | instr_swap | 10/10 | 10/10 | 0.1501 | 0.1063–0.2774 | 0.0565–0.3542 | 0.9887 | 0.8416 |
| R→C (r=6) | 1 | obj_shift | 10/10 | 10/10 | 0.2112 | 0.1860–0.2752 | 0.1634–0.3143 | 1.0006 | 0.7899 |
| R→C (r=6) | 1 | gram_dir | 10/10 | 9/10 | 0.2196 | 0.1196–0.3323 | -0.2483–0.3732 | 0.5639 | 0.4504 |
| R→C (r=6) | 1 | random_unit | 10/10 | 10/10 | 0.2510 | 0.2113–0.2983 | 0.1878–0.3471 | 0.8865 | 0.6467 |
| R→C (r=6) | 2 | instr_swap | 10/10 | 10/10 | 0.4021 | 0.3828–0.4329 | 0.3294–0.5601 | 0.9006 | 0.5364 |
| R→C (r=6) | 2 | obj_shift | 10/10 | 10/10 | 0.2245 | 0.2105–0.2450 | 0.1564–0.3299 | 0.9572 | 0.7405 |
| R→C (r=6) | 2 | gram_dir | 10/10 | 8/10 | 0.0973 | 0.0188–0.1480 | -0.1273–0.4383 | 0.4647 | 0.4161 |
| R→C (r=6) | 2 | random_unit | 10/10 | 10/10 | 0.2611 | 0.2049–0.3455 | 0.1307–0.4832 | 0.8112 | 0.5904 |
| R→C (r=6) | 3 | instr_swap | 10/10 | 10/10 | 0.5168 | 0.4749–0.5631 | 0.2945–0.6586 | 0.7436 | 0.3790 |
| R→C (r=6) | 3 | obj_shift | 10/10 | 10/10 | 0.1636 | 0.1152–0.1963 | 0.0272–0.2992 | 0.9008 | 0.7685 |
| R→C (r=6) | 3 | gram_dir | 10/10 | 3/10 | -0.2054 | -0.4834–0.0328 | -0.8919–0.2777 | 0.2574 | 0.3215 |
| R→C (r=6) | 3 | random_unit | 10/10 | 9/10 | 0.3815 | 0.2219–0.4051 | -0.0600–0.4260 | 0.6342 | 0.4279 |
| L→C (r=6) | 1 | instr_swap | 10/10 | 10/10 | 0.1490 | 0.0968–0.3337 | 0.0375–0.6960 | 1.0038 | 0.8399 |
| L→C (r=6) | 1 | obj_shift | 10/10 | 10/10 | 0.2081 | 0.2000–0.2423 | 0.1510–0.3032 | 0.9916 | 0.7897 |
| L→C (r=6) | 1 | gram_dir | 10/10 | 9/10 | 0.3992 | 0.3392–0.4267 | -0.0282–0.4829 | 0.7474 | 0.4399 |
| L→C (r=6) | 1 | random_unit | 10/10 | 10/10 | 0.2905 | 0.2618–0.3281 | 0.1249–0.4062 | 0.8939 | 0.6395 |
| L→C (r=6) | 2 | instr_swap | 10/10 | 10/10 | 0.4571 | 0.3743–0.4947 | 0.2712–0.5211 | 0.9501 | 0.5417 |
| L→C (r=6) | 2 | obj_shift | 10/10 | 10/10 | 0.2498 | 0.2143–0.2605 | 0.1218–0.2871 | 0.9668 | 0.7407 |
| L→C (r=6) | 2 | gram_dir | 10/10 | 9/10 | 0.3285 | 0.2105–0.3681 | -0.2199–0.4143 | 0.5904 | 0.4281 |
| L→C (r=6) | 2 | random_unit | 10/10 | 10/10 | 0.3175 | 0.2463–0.4175 | 0.1520–0.5587 | 0.8675 | 0.5946 |
| L→C (r=6) | 3 | instr_swap | 10/10 | 10/10 | 0.5403 | 0.5020–0.5950 | 0.3753–0.6544 | 0.8032 | 0.3801 |
| L→C (r=6) | 3 | obj_shift | 10/10 | 10/10 | 0.1924 | 0.1085–0.2204 | 0.0570–0.2502 | 0.8952 | 0.7616 |
| L→C (r=6) | 3 | gram_dir | 10/10 | 3/10 | -0.1692 | -0.2867–0.0358 | -0.4798–0.2018 | 0.2899 | 0.3229 |
| L→C (r=6) | 3 | random_unit | 10/10 | 10/10 | 0.3310 | 0.2826–0.4416 | 0.1749–0.5374 | 0.6575 | 0.4426 |
| R→S (r=6) | 1 | instr_swap | 10/10 | 10/10 | 0.1102 | 0.0867–0.2793 | 0.0615–0.3599 | 0.9699 | 0.8524 |
| R→S (r=6) | 1 | obj_shift | 10/10 | 10/10 | 0.2053 | 0.1705–0.2366 | 0.1566–0.3014 | 0.9969 | 0.8025 |
| R→S (r=6) | 1 | gram_dir | 10/10 | 9/10 | 0.1897 | 0.1208–0.3278 | -0.3533–0.4131 | 0.5684 | 0.4533 |
| R→S (r=6) | 1 | random_unit | 10/10 | 10/10 | 0.2343 | 0.2187–0.2788 | 0.1842–0.3050 | 0.8812 | 0.6544 |
| R→S (r=6) | 2 | instr_swap | 10/10 | 10/10 | 0.3891 | 0.3681–0.4431 | 0.3240–0.5671 | 0.8775 | 0.5539 |
| R→S (r=6) | 2 | obj_shift | 10/10 | 10/10 | 0.2222 | 0.1959–0.2413 | 0.1563–0.3008 | 0.9549 | 0.7492 |
| R→S (r=6) | 2 | gram_dir | 10/10 | 7/10 | 0.0746 | -0.0019–0.1618 | -0.3610–0.4743 | 0.4519 | 0.4159 |
| R→S (r=6) | 2 | random_unit | 10/10 | 10/10 | 0.2519 | 0.1860–0.3500 | 0.1526–0.4666 | 0.8104 | 0.5924 |
| R→S (r=6) | 3 | instr_swap | 10/10 | 10/10 | 0.5004 | 0.4673–0.5633 | 0.3362–0.6167 | 0.7687 | 0.3841 |
| R→S (r=6) | 3 | obj_shift | 10/10 | 10/10 | 0.1626 | 0.1358–0.1836 | 0.0341–0.3017 | 0.8991 | 0.7483 |
| R→S (r=6) | 3 | gram_dir | 10/10 | 2/10 | -0.1421 | -0.6649–-0.0267 | -0.8462–0.1460 | 0.2438 | 0.3183 |
| R→S (r=6) | 3 | random_unit | 10/10 | 10/10 | 0.3267 | 0.1936–0.3716 | 0.0324–0.3883 | 0.6285 | 0.4493 |
| L→S (r=6) | 1 | instr_swap | 10/10 | 10/10 | 0.1653 | 0.0877–0.3072 | 0.0328–0.4335 | 0.9943 | 0.8520 |
| L→S (r=6) | 1 | obj_shift | 10/10 | 10/10 | 0.1948 | 0.1868–0.2336 | 0.1452–0.2510 | 0.9933 | 0.8031 |
| L→S (r=6) | 1 | gram_dir | 10/10 | 9/10 | 0.3370 | 0.2868–0.4599 | -0.0489–0.5083 | 0.7045 | 0.4535 |
| L→S (r=6) | 1 | random_unit | 10/10 | 10/10 | 0.2732 | 0.2325–0.3118 | 0.0846–0.4078 | 0.8982 | 0.6469 |
| L→S (r=6) | 2 | instr_swap | 10/10 | 10/10 | 0.4515 | 0.3692–0.4797 | 0.2280–0.5900 | 0.9494 | 0.5515 |
| L→S (r=6) | 2 | obj_shift | 10/10 | 10/10 | 0.2434 | 0.2131–0.2639 | 0.1171–0.2809 | 0.9681 | 0.7490 |
| L→S (r=6) | 2 | gram_dir | 10/10 | 9/10 | 0.3264 | 0.1423–0.3678 | -0.2146–0.4669 | 0.5913 | 0.4177 |
| L→S (r=6) | 2 | random_unit | 10/10 | 10/10 | 0.2981 | 0.2364–0.3357 | 0.1780–0.5480 | 0.8247 | 0.5923 |
| L→S (r=6) | 3 | instr_swap | 10/10 | 10/10 | 0.5332 | 0.4882–0.5654 | 0.4014–0.6135 | 0.7748 | 0.3840 |
| L→S (r=6) | 3 | obj_shift | 10/10 | 10/10 | 0.2003 | 0.1145–0.2217 | 0.0567–0.2439 | 0.8935 | 0.7491 |
| L→S (r=6) | 3 | gram_dir | 10/10 | 4/10 | -0.1315 | -0.3361–0.0538 | -0.5176–0.1225 | 0.2903 | 0.3202 |
| L→S (r=6) | 3 | random_unit | 10/10 | 10/10 | 0.3202 | 0.2595–0.3884 | 0.0257–0.4730 | 0.6292 | 0.4525 |
| A→S (r=6) | 1 | instr_swap | 10/10 | 10/10 | 0.1024 | 0.0638–0.2490 | 0.0495–0.3486 | 0.9497 | 0.8475 |
| A→S (r=6) | 1 | obj_shift | 10/10 | 10/10 | 0.1747 | 0.1724–0.1942 | 0.1449–0.2000 | 0.9675 | 0.8039 |
| A→S (r=6) | 1 | gram_dir | 10/10 | 10/10 | 0.2161 | 0.1580–0.2602 | 0.1430–0.3807 | 0.5778 | 0.4584 |
| A→S (r=6) | 1 | random_unit | 10/10 | 10/10 | 0.2356 | 0.2188–0.2549 | 0.0343–0.2998 | 0.8549 | 0.6497 |
| A→S (r=6) | 2 | instr_swap | 10/10 | 10/10 | 0.3434 | 0.2946–0.3708 | 0.1849–0.3917 | 0.8081 | 0.5488 |
| A→S (r=6) | 2 | obj_shift | 10/10 | 10/10 | 0.1949 | 0.1655–0.2150 | 0.1384–0.2597 | 0.9333 | 0.7514 |
| A→S (r=6) | 2 | gram_dir | 10/10 | 9/10 | 0.0728 | 0.0399–0.1462 | -0.0108–0.2001 | 0.4437 | 0.4153 |
| A→S (r=6) | 2 | random_unit | 10/10 | 10/10 | 0.1865 | 0.1286–0.2504 | 0.0948–0.4112 | 0.7665 | 0.5862 |
| A→S (r=6) | 3 | instr_swap | 10/10 | 10/10 | 0.3742 | 0.3059–0.4092 | 0.2587–0.5293 | 0.6062 | 0.3831 |
| A→S (r=6) | 3 | obj_shift | 10/10 | 10/10 | 0.1818 | 0.1169–0.2151 | 0.0373–0.2738 | 0.9010 | 0.7565 |
| A→S (r=6) | 3 | gram_dir | 10/10 | 0/10 | -1.3101 | -1.7491–-0.7035 | -2.0293–-0.6053 | 0.1426 | 0.3216 |
| A→S (r=6) | 3 | random_unit | 10/10 | 4/10 | -0.0421 | -0.2998–0.0456 | -0.5615–0.2446 | 0.3866 | 0.4536 |

## 4. Part 3. Finite step sizes at the instruction token, layer l=2

The true response comes from a forward pass through blocks 3–4 and the head. `rel_err_lens = ||Δ_true − α D_hat|| / ||Δ_true||` and `rel_err_nonlin = ||Δ_true − α D|| / ||Δ_true||`. `cos` is the cosine between the true response and the lens prediction. `med_shift` is the median absolute component of the true shift. On Grid 2, use the absolute value of the targeted action component.

Grid 1 uses `α = f ||h_2(B) − h_2(A)||` and `δ = unit(h_2(B) − h_2(A))`. At f=1, the intervention replaces the entire instruction token state.

| Pair | f | Wins | Gain | lens ref | lens cand | nonlin ref | nonlin cand | cos ref | cos cand | shift ref | shift cand |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A→C (r=2) | 0.01 | 10/10 | 0.5511 | 0.7991 | 0.3622 | 0.0254 | 0.0043 | 0.7294 | 0.9772 | 0.0013 | 0.0014 |
| A→C (r=2) | 0.05 | 10/10 | 0.5450 | 0.8055 | 0.3697 | 0.1203 | 0.0221 | 0.7204 | 0.9773 | 0.0067 | 0.0072 |
| A→C (r=2) | 0.10 | 10/10 | 0.5432 | 0.8160 | 0.3771 | 0.2061 | 0.0456 | 0.7044 | 0.9768 | 0.0135 | 0.0148 |
| A→C (r=2) | 0.20 | 10/10 | 0.5329 | 0.8398 | 0.3922 | 0.3129 | 0.0962 | 0.6757 | 0.9738 | 0.0300 | 0.0304 |
| A→C (r=2) | 0.35 | 10/10 | 0.5103 | 0.8634 | 0.4269 | 0.3961 | 0.1549 | 0.6411 | 0.9711 | 0.0589 | 0.0571 |
| A→C (r=2) | 0.50 | 10/10 | 0.4984 | 0.8891 | 0.4500 | 0.4882 | 0.2084 | 0.6050 | 0.9699 | 0.0936 | 0.0840 |
| A→C (r=2) | 0.75 | 10/10 | 0.4729 | 0.9101 | 0.4800 | 0.5802 | 0.2680 | 0.5611 | 0.9673 | 0.1574 | 0.1363 |
| A→C (r=2) | 1.00 | 10/10 | 0.4292 | 0.9164 | 0.5158 | 0.5822 | 0.3339 | 0.5410 | 0.9537 | 0.2340 | 0.1859 |
| A→C (r=6) | 0.01 | 10/10 | 0.3768 | 0.8150 | 0.5287 | 0.0268 | 0.0091 | 0.7030 | 0.9238 | 0.0012 | 0.0015 |
| A→C (r=6) | 0.05 | 10/10 | 0.3672 | 0.8258 | 0.5404 | 0.1279 | 0.0446 | 0.6897 | 0.9227 | 0.0063 | 0.0074 |
| A→C (r=6) | 0.10 | 10/10 | 0.3580 | 0.8373 | 0.5567 | 0.2184 | 0.0908 | 0.6746 | 0.9172 | 0.0130 | 0.0150 |
| A→C (r=6) | 0.20 | 10/10 | 0.3302 | 0.8530 | 0.5916 | 0.3288 | 0.1693 | 0.6573 | 0.9067 | 0.0282 | 0.0314 |
| A→C (r=6) | 0.35 | 10/10 | 0.2811 | 0.8745 | 0.6269 | 0.4099 | 0.2673 | 0.6193 | 0.8926 | 0.0560 | 0.0598 |
| A→C (r=6) | 0.50 | 10/10 | 0.2480 | 0.8903 | 0.6538 | 0.5007 | 0.3957 | 0.5775 | 0.8855 | 0.0890 | 0.0985 |
| A→C (r=6) | 0.75 | 10/10 | 0.1944 | 0.9146 | 0.7256 | 0.5924 | 0.5161 | 0.5401 | 0.8690 | 0.1523 | 0.1890 |
| A→C (r=6) | 1.00 | 10/10 | 0.2026 | 0.9200 | 0.7286 | 0.5871 | 0.5154 | 0.5338 | 0.8583 | 0.2333 | 0.2657 |
| R→C (r=6) | 0.01 | 10/10 | 0.4193 | 0.9178 | 0.5328 | 0.0234 | 0.0109 | 0.3968 | 0.9266 | 0.0008 | 0.0015 |
| R→C (r=6) | 0.05 | 10/10 | 0.4086 | 0.9218 | 0.5460 | 0.1144 | 0.0511 | 0.3943 | 0.9229 | 0.0040 | 0.0076 |
| R→C (r=6) | 0.10 | 10/10 | 0.3937 | 0.9237 | 0.5645 | 0.2201 | 0.0973 | 0.3908 | 0.9173 | 0.0082 | 0.0153 |
| R→C (r=6) | 0.20 | 10/10 | 0.3726 | 0.9398 | 0.5954 | 0.3402 | 0.1582 | 0.3519 | 0.9067 | 0.0180 | 0.0327 |
| R→C (r=6) | 0.35 | 10/10 | 0.3473 | 0.9650 | 0.6321 | 0.5015 | 0.2749 | 0.2790 | 0.8927 | 0.0361 | 0.0609 |
| R→C (r=6) | 0.50 | 10/10 | 0.3140 | 0.9771 | 0.6693 | 0.6276 | 0.4026 | 0.2310 | 0.8703 | 0.0605 | 0.1040 |
| R→C (r=6) | 0.75 | 10/10 | 0.2421 | 0.9727 | 0.7339 | 0.8146 | 0.5131 | 0.2374 | 0.8529 | 0.1262 | 0.1926 |
| R→C (r=6) | 1.00 | 10/10 | 0.2401 | 0.9662 | 0.7327 | 0.8369 | 0.5168 | 0.2567 | 0.8509 | 0.1871 | 0.2707 |
| L→C (r=6) | 0.01 | 10/10 | 0.4739 | 0.9669 | 0.5377 | 0.0341 | 0.0116 | 0.3967 | 0.9238 | 0.0007 | 0.0015 |
| L→C (r=6) | 0.05 | 10/10 | 0.4678 | 0.9729 | 0.5500 | 0.1596 | 0.0531 | 0.3762 | 0.9211 | 0.0038 | 0.0077 |
| L→C (r=6) | 0.10 | 10/10 | 0.4514 | 0.9824 | 0.5715 | 0.2617 | 0.1026 | 0.3209 | 0.9145 | 0.0077 | 0.0158 |
| L→C (r=6) | 0.20 | 10/10 | 0.4007 | 0.9943 | 0.6037 | 0.3981 | 0.1747 | 0.2993 | 0.9032 | 0.0162 | 0.0333 |
| L→C (r=6) | 0.35 | 10/10 | 0.3517 | 1.0005 | 0.6386 | 0.5802 | 0.2659 | 0.2293 | 0.8883 | 0.0340 | 0.0612 |
| L→C (r=6) | 0.50 | 10/10 | 0.3268 | 0.9932 | 0.6621 | 0.7169 | 0.3711 | 0.1835 | 0.8790 | 0.0551 | 0.1082 |
| L→C (r=6) | 0.75 | 10/10 | 0.2736 | 0.9939 | 0.7271 | 0.7811 | 0.5128 | 0.1601 | 0.8592 | 0.1118 | 0.1967 |
| L→C (r=6) | 1.00 | 10/10 | 0.2639 | 0.9896 | 0.7360 | 0.7682 | 0.5198 | 0.1753 | 0.8572 | 0.1691 | 0.2771 |
| R→S (r=6) | 0.01 | 10/10 | 0.4013 | 0.9047 | 0.5524 | 0.0231 | 0.0135 | 0.4522 | 0.9236 | 0.0008 | 0.0015 |
| R→S (r=6) | 0.05 | 10/10 | 0.3873 | 0.9071 | 0.5692 | 0.1159 | 0.0685 | 0.4357 | 0.9205 | 0.0039 | 0.0075 |
| R→S (r=6) | 0.10 | 10/10 | 0.3719 | 0.9189 | 0.5858 | 0.2219 | 0.1259 | 0.4028 | 0.9092 | 0.0080 | 0.0152 |
| R→S (r=6) | 0.20 | 10/10 | 0.3515 | 0.9450 | 0.6241 | 0.3507 | 0.2013 | 0.3451 | 0.8997 | 0.0176 | 0.0321 |
| R→S (r=6) | 0.35 | 10/10 | 0.3186 | 0.9662 | 0.6563 | 0.4984 | 0.2809 | 0.2914 | 0.8812 | 0.0353 | 0.0621 |
| R→S (r=6) | 0.50 | 10/10 | 0.2943 | 0.9756 | 0.6795 | 0.6343 | 0.4024 | 0.2366 | 0.8744 | 0.0586 | 0.1059 |
| R→S (r=6) | 0.75 | 10/10 | 0.2368 | 0.9772 | 0.7483 | 0.8087 | 0.5218 | 0.2251 | 0.8501 | 0.1169 | 0.1934 |
| R→S (r=6) | 1.00 | 10/10 | 0.2226 | 0.9724 | 0.7515 | 0.8285 | 0.5285 | 0.2498 | 0.8473 | 0.1780 | 0.2741 |

Grid 2 uses `δ = unit(J_bar_2^T y)` for each axis. Compute `α = target_da / max(|D_hat for that axis|, 1e-6)` with a cap of `α ≤ 5 rms(h_2)`, where `rms = ||h_2||_2 / sqrt(d)`.

| Pair | target | Wins | Gain | lens ref | lens cand | nonlin ref | nonlin cand | cos ref | cos cand | shift ref | shift cand | cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A→C (r=2) | 0.02 | 10/10 | 0.3420 | 0.5443 | 0.3478 | 0.2989 | 0.0257 | 0.8994 | 0.9841 | 0.0269 | 0.0287 | 0.0005 |
| A→C (r=2) | 0.05 | 10/10 | 0.3009 | 0.5167 | 0.3415 | 0.5064 | 0.0603 | 0.8761 | 0.9834 | 0.0510 | 0.0710 | 0.0228 |
| A→C (r=2) | 0.10 | 10/10 | 0.4205 | 0.5670 | 0.3321 | 0.7405 | 0.1103 | 0.8289 | 0.9822 | 0.0758 | 0.1374 | 0.1711 |
| A→C (r=2) | 0.20 | 10/10 | 0.5279 | 0.6302 | 0.3037 | 0.8663 | 0.1802 | 0.8007 | 0.9797 | 0.1053 | 0.2168 | 0.7330 |
| A→C (r=2) | 0.35 | 10/10 | 0.5770 | 0.6948 | 0.2943 | 0.9373 | 0.1894 | 0.7868 | 0.9772 | 0.1105 | 0.2223 | 0.9719 |
| A→C (r=6) | 0.02 | 9/10 | 0.1604 | 0.5479 | 0.4393 | 0.3142 | 0.0869 | 0.9005 | 0.9607 | 0.0274 | 0.0324 | 0.0001 |
| A→C (r=6) | 0.05 | 9/10 | 0.1031 | 0.5239 | 0.4381 | 0.4994 | 0.1470 | 0.8654 | 0.9583 | 0.0517 | 0.0808 | 0.0192 |
| A→C (r=6) | 0.10 | 10/10 | 0.2044 | 0.5719 | 0.4412 | 0.7345 | 0.2388 | 0.8234 | 0.9558 | 0.0779 | 0.1503 | 0.2044 |
| A→C (r=6) | 0.20 | 10/10 | 0.3610 | 0.6321 | 0.4352 | 0.8730 | 0.3050 | 0.8091 | 0.9390 | 0.0987 | 0.2004 | 0.7950 |
| A→C (r=6) | 0.35 | 10/10 | 0.4134 | 0.6685 | 0.4279 | 0.8976 | 0.3172 | 0.7954 | 0.9323 | 0.1026 | 0.2052 | 0.9721 |
| R→C (r=6) | 0.02 | 10/10 | 0.2552 | 0.5951 | 0.4312 | 0.3376 | 0.0977 | 0.8274 | 0.9654 | 0.0227 | 0.0316 | 0.0004 |
| R→C (r=6) | 0.05 | 10/10 | 0.3151 | 0.6154 | 0.4284 | 0.4840 | 0.1587 | 0.7885 | 0.9672 | 0.0457 | 0.0787 | 0.0292 |
| R→C (r=6) | 0.10 | 10/10 | 0.4600 | 0.8448 | 0.4442 | 0.8131 | 0.2401 | 0.6156 | 0.9544 | 0.0620 | 0.1477 | 0.2484 |
| R→C (r=6) | 0.20 | 10/10 | 0.5509 | 0.9854 | 0.4333 | 1.0131 | 0.3022 | 0.4770 | 0.9392 | 0.0738 | 0.2065 | 0.8082 |
| R→C (r=6) | 0.35 | 10/10 | 0.5546 | 0.9578 | 0.4331 | 1.0025 | 0.3126 | 0.4673 | 0.9334 | 0.0740 | 0.2109 | 0.9726 |
| L→C (r=6) | 0.02 | 10/10 | 0.2413 | 0.6161 | 0.4575 | 0.3728 | 0.1204 | 0.8084 | 0.9604 | 0.0231 | 0.0321 | 0.0007 |
| L→C (r=6) | 0.05 | 10/10 | 0.2891 | 0.6345 | 0.4478 | 0.4950 | 0.1693 | 0.7785 | 0.9571 | 0.0473 | 0.0797 | 0.0311 |
| L→C (r=6) | 0.10 | 10/10 | 0.4389 | 0.7963 | 0.4474 | 0.7036 | 0.2491 | 0.6458 | 0.9501 | 0.0644 | 0.1501 | 0.2337 |
| L→C (r=6) | 0.20 | 10/10 | 0.5634 | 0.9066 | 0.4179 | 0.8791 | 0.3067 | 0.5484 | 0.9401 | 0.0771 | 0.2051 | 0.7961 |
| L→C (r=6) | 0.35 | 10/10 | 0.5708 | 0.9172 | 0.4169 | 0.9114 | 0.3158 | 0.5488 | 0.9327 | 0.0807 | 0.2076 | 0.9705 |
| R→S (r=6) | 0.02 | 10/10 | 0.2336 | 0.5903 | 0.4754 | 0.3496 | 0.1807 | 0.8250 | 0.9533 | 0.0222 | 0.0327 | 0.0006 |
| R→S (r=6) | 0.05 | 10/10 | 0.2648 | 0.6121 | 0.4734 | 0.4777 | 0.2168 | 0.7908 | 0.9500 | 0.0452 | 0.0792 | 0.0315 |
| R→S (r=6) | 0.10 | 10/10 | 0.4123 | 0.8517 | 0.4732 | 0.8316 | 0.2819 | 0.6045 | 0.9401 | 0.0623 | 0.1486 | 0.2578 |
| R→S (r=6) | 0.20 | 10/10 | 0.5390 | 0.9886 | 0.4487 | 1.0018 | 0.3245 | 0.4554 | 0.9294 | 0.0718 | 0.2013 | 0.8195 |
| R→S (r=6) | 0.35 | 10/10 | 0.5593 | 0.9689 | 0.4482 | 0.9899 | 0.3310 | 0.4519 | 0.9225 | 0.0719 | 0.2040 | 0.9769 |

## 5. Findings

- The 8-of-10 rule was set before inspecting the signs. An effect meets the criterion when the candidate’s median gain is positive and at least 8 of 10 seeds have a gain > 0. Gain is (reference error − candidate error) / reference error, so lower candidate error gives a positive gain.
- The smoothness and freezing comparisons below use gain in rel_eval.
- A→S (r=6) meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3434.
  - On the same pairs, rel_fd gives 10/10 wins and a median gain of 0.3434 under the `matched.py` protocol.
- R→S (r=6) meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3891.
  - On the same pairs, rel_fd gives 10/10 wins and a median gain of 0.3891 under the `matched.py` protocol.
- L→S (r=6) meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.4515.
  - On the same pairs, rel_fd gives 10/10 wins and a median gain of 0.4515 under the `matched.py` protocol.
- S→C (r=6) meets the 8-of-10 rule, with wins in 9/10 seeds with a pair and a median gain of 0.0216. The gain is an order of magnitude smaller than S’s gain over A/R/L (0.34–0.45). Freezing the smooth head adds little accuracy over training it.
  - On the same pairs, rel_fd gives 9/10 wins and a median gain of 0.0215 under the `matched.py` protocol.
- The results below list the layer–direction combinations that meet the 8-of-10 rule for gain in rel_l2. The Part 2 table covers all combinations.
- Of the 84 layer–direction combinations, 74 meet the 8-of-10 rule.
- A→C (r=2), l=1, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2910.
- A→C (r=2), l=1, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2934.
- A→C (r=2), l=1, gram_dir meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3969.
- A→C (r=2), l=1, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3486.
- A→C (r=2), l=2, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.5470.
- A→C (r=2), l=2, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2847.
- A→C (r=2), l=2, gram_dir meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2928.
- A→C (r=2), l=2, random_unit meets the rule with wins in 9/10 seeds with a pair and a median gain of 0.3320.
- A→C (r=2), l=3, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.5686.
- A→C (r=2), l=3, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2632.
- A→C (r=2), l=3, random_unit meets the rule with wins in 8/10 seeds with a pair and a median gain of 0.1665.
- A→C (r=6), l=1, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1153.
- A→C (r=6), l=1, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1886.
- A→C (r=6), l=1, gram_dir meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2202.
- A→C (r=6), l=1, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2534.
- A→C (r=6), l=2, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3544.
- A→C (r=6), l=2, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2019.
- A→C (r=6), l=2, gram_dir meets the rule with wins in 9/10 seeds with a pair and a median gain of 0.0846.
- A→C (r=6), l=2, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2004.
- A→C (r=6), l=3, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3769.
- A→C (r=6), l=3, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1532.
- R→C (r=6), l=1, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1501.
- R→C (r=6), l=1, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2112.
- R→C (r=6), l=1, gram_dir meets the rule with wins in 9/10 seeds with a pair and a median gain of 0.2196.
- R→C (r=6), l=1, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2510.
- R→C (r=6), l=2, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.4021.
- R→C (r=6), l=2, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2245.
- R→C (r=6), l=2, gram_dir meets the rule with wins in 8/10 seeds with a pair and a median gain of 0.0973.
- R→C (r=6), l=2, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2611.
- R→C (r=6), l=3, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.5168.
- R→C (r=6), l=3, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1636.
- R→C (r=6), l=3, random_unit meets the rule with wins in 9/10 seeds with a pair and a median gain of 0.3815.
- L→C (r=6), l=1, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1490.
- L→C (r=6), l=1, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2081.
- L→C (r=6), l=1, gram_dir meets the rule with wins in 9/10 seeds with a pair and a median gain of 0.3992.
- L→C (r=6), l=1, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2905.
- L→C (r=6), l=2, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.4571.
- L→C (r=6), l=2, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2498.
- L→C (r=6), l=2, gram_dir meets the rule with wins in 9/10 seeds with a pair and a median gain of 0.3285.
- L→C (r=6), l=2, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3175.
- L→C (r=6), l=3, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.5403.
- L→C (r=6), l=3, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1924.
- L→C (r=6), l=3, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3310.
- R→S (r=6), l=1, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1102.
- R→S (r=6), l=1, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2053.
- R→S (r=6), l=1, gram_dir meets the rule with wins in 9/10 seeds with a pair and a median gain of 0.1897.
- R→S (r=6), l=1, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2343.
- R→S (r=6), l=2, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3891.
- R→S (r=6), l=2, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2222.
- R→S (r=6), l=2, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2519.
- R→S (r=6), l=3, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.5004.
- R→S (r=6), l=3, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1626.
- R→S (r=6), l=3, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3267.
- L→S (r=6), l=1, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1653.
- L→S (r=6), l=1, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1948.
- L→S (r=6), l=1, gram_dir meets the rule with wins in 9/10 seeds with a pair and a median gain of 0.3370.
- L→S (r=6), l=1, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2732.
- L→S (r=6), l=2, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.4515.
- L→S (r=6), l=2, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2434.
- L→S (r=6), l=2, gram_dir meets the rule with wins in 9/10 seeds with a pair and a median gain of 0.3264.
- L→S (r=6), l=2, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2981.
- L→S (r=6), l=3, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.5332.
- L→S (r=6), l=3, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2003.
- L→S (r=6), l=3, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3202.
- A→S (r=6), l=1, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1024.
- A→S (r=6), l=1, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1747.
- A→S (r=6), l=1, gram_dir meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2161.
- A→S (r=6), l=1, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.2356.
- A→S (r=6), l=2, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3434.
- A→S (r=6), l=2, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1949.
- A→S (r=6), l=2, gram_dir meets the rule with wins in 9/10 seeds with a pair and a median gain of 0.0728.
- A→S (r=6), l=2, random_unit meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1865.
- A→S (r=6), l=3, instr_swap meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.3742.
- A→S (r=6), l=3, obj_shift meets the rule with wins in 10/10 seeds with a pair and a median gain of 0.1818.
- For finite steps, apply the same 8-of-10 rule to rel_err_lens at each grid point.
- A→C (r=2), Grid 1 f, meets the 8-of-10 rule at 0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00, covering every point from the start through 1.00. The candidate’s median rel_err_nonlin is at least half its rel_err_lens at 0.75, 1.00.
- A→C (r=2), Grid 2 target_da, meets the 8-of-10 rule at 0.02, 0.05, 0.10, 0.20, 0.35, covering every point from the start through 0.35. The candidate’s median rel_err_nonlin is at least half its rel_err_lens at 0.20, 0.35.
- A→C (r=6), Grid 1 f, meets the 8-of-10 rule at 0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00, covering every point from the start through 1.00. The candidate’s median rel_err_nonlin is at least half its rel_err_lens at 0.50, 0.75, 1.00.
- A→C (r=6), Grid 2 target_da, meets the 8-of-10 rule at 0.02, 0.05, 0.10, 0.20, 0.35, covering every point from the start through 0.35. The candidate’s median rel_err_nonlin is at least half its rel_err_lens at 0.10, 0.20, 0.35.
- R→C (r=6), Grid 1 f, meets the 8-of-10 rule at 0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00, covering every point from the start through 1.00. The candidate’s median rel_err_nonlin is at least half its rel_err_lens at 0.50, 0.75, 1.00.
- R→C (r=6), Grid 2 target_da, meets the 8-of-10 rule at 0.02, 0.05, 0.10, 0.20, 0.35, covering every point from the start through 0.35. The candidate’s median rel_err_nonlin is at least half its rel_err_lens at 0.10, 0.20, 0.35.
- L→C (r=6), Grid 1 f, meets the 8-of-10 rule at 0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00, covering every point from the start through 1.00. The candidate’s median rel_err_nonlin is at least half its rel_err_lens at 0.50, 0.75, 1.00.
- L→C (r=6), Grid 2 target_da, meets the 8-of-10 rule at 0.02, 0.05, 0.10, 0.20, 0.35, covering every point from the start through 0.35. The candidate’s median rel_err_nonlin is at least half its rel_err_lens at 0.10, 0.20, 0.35.
- R→S (r=6), Grid 1 f, meets the 8-of-10 rule at 0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00, covering every point from the start through 1.00. The candidate’s median rel_err_nonlin is at least half its rel_err_lens at 0.50, 0.75, 1.00.
- R→S (r=6), Grid 2 target_da, meets the 8-of-10 rule at 0.02, 0.05, 0.10, 0.20, 0.35, covering every point from the start through 0.35. The candidate’s median rel_err_nonlin is at least half its rel_err_lens at 0.10, 0.20, 0.35.
- On Grid 2, the α cap rarely applies at target_da=0.02 (fraction 0.0005) and applies to most probes at 0.20 (0.79) and 0.35 (0.97). The median actual shift for C and S plateaus near 0.21, so the 0.20 and 0.35 grid points yield the same capped step.

The reported values are medians across seeds of the medians across pairs within each seed. Raw pairs are in `runs/v4/block2/block2_results.json`.
