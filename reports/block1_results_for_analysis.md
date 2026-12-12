# Block 1. Decomposing mean-Jacobian prediction error

This post-hoc analysis used frozen checkpoints and ran without training. It wrote new files to `runs/v4/decomp/` and preserved `runs/v0`, `runs/v1`, `runs/v2`, and `runs/v3`.

## 1. Definitions of N(u), W_eff, and s_pred

The final normalization before the head is the identity, `N(u) = u`, and has neither an `eps` nor a learned gain Γ. Each block contains a `LayerNorm` with `eps = 1e-05` and `elementwise_affine = True` (learned γ and β of size 64). This pre-normalization belongs to the residual block, so it contributes to the map `h_2 → u` and its Jacobian `J`. The separate factor `DN(u)` before the head is the identity.

The chain rule with `DN = I` gives the following.

- `D(δ) = ⟨Jᵀ y, δ⟩`
- `D_hat(δ) = ⟨J_barᵀ y, δ⟩`
- `E_fluct(δ) = ⟨(J − J_bar)ᵀ y, δ⟩`
- `E_rad(δ) = 0`
- The identity `D = D_hat + E_fluct + E_rad` holds algebraically.

`J = ∂u / ∂h_2` at the instruction token, where `u` is the final trunk state. `J_bar` is the float64 mean of `J` over the entire calibration set, including both instruction tokens. The analysis uses `δ = unit(h_2(B) − h_2(A))` on the same 128 test scenes as `matched.py`. Compute `y = W_effᵀ (p ⊙ (c − â))` separately for the x and y axes.

The effective logit matrices in `z = W u` are listed below.

| Head | `W_eff` | Trainable parameters |
| :-- | :-- | :-- |
| A | 33×64 matrices `W_x` and `W_y`, with no bias terms | All rows independently |
| C | `Ψ_{:,:r} Pᵀ`, shared across both axes | None. `P` is fixed and orthonormal. |
| R | `C_a P_aᵀ`, with `C` of shape 2×33×r | Bin codes. `P` is fixed. |
| L | `U_x V_xᵀ`, `U_y V_yᵀ` | Both factors, with rank at most r |

Rank-2 C checkpoints store a 33×6 `psi` buffer containing three harmonics normalized jointly within each bin. The logits use the first r columns of that table. Constructing a single-harmonic code separately gives different values.

The standard `s_pred` in `evaluate.py` comes from `estimate_transport`, which averages the rows of `W J` over calibration examples in float32. `predict_per_example` contracts those rows with the same weights `p ⊙ (c − â)` and with `δ`. For a head linear in `u`, this gives `⟨J_codeᵀ y, δ⟩`, where averaging `W J` implicitly averages the Jacobian `J_code`. `D_hat` explicitly averages `J` in float64. Across all probes, the maximum `|s_pred − D_hat|` is `1.81e-07`, and the maximum `|W J_bar − rows_bar|` is `6.09e-07`. Since `N = Id`, the post-normalization Jacobian `J_tilde = ∂N(u)/∂h` equals `J`. One column therefore covers both pre- and post-normalization values.

The RMSNorm formula from the analysis setup (`D_hat + E_fluct + E_rad` with `c_rad` and `1/r`) would divide by `rms(u)` and subtract a radial projection. The model in `model.py` uses identity normalization. The quantities `rms(u)`, `sd_p(a)`, `||y||`, and `|⟨u_hat, y⟩| / ||y||` below describe scale independently of the decomposition.

## 2. Checks

- Reproduction of six median gains from `matched.json` and `e1.json` passed the `1e-4` tolerance (`True`). The maximum difference was `0.000` at the pair, seed, and aggregate median levels.
- Maximum `|D − (D_hat + E_fluct + E_rad)|` = `1.67e-15` (threshold `1e-5`).
- Maximum `|D − FD(ε=0.03)|` = `1.64e-04` (threshold `5e-3`).
- Pytest: 64 passed, 1 skipped in 3.54s.
- Head S has no checkpoints at 250-step intervals. `runs/v1` stores only the best `checkpoint.pt` per run (40 S directories, 1,000 steps, `val_every` of 100, and `checkpoint_every` unset). `runs/v2` and `runs/v3` contain no S directories. A matched comparison would require additional training, which was outside this run.

Aggregation follows `matched.py`. First take the median across matched pairs within each seed (5% validation MAE tolerance and a signal RMS of at least `1e-4` for both arms). Then compute the median, IQR, and min–max across seeds. The gain is `(rel_ref − rel_cand) / rel_ref`, where `rel` is the standard stacked L2 error `||FD − s_pred|| / ||FD||`. A win requires a strictly lower error for the candidate.

## 3. Matched pairs

| Pair | Seeds with a pair | Wins | Median | IQR | min–max | val MAE ref | val MAE cand | RMS 0.8–1.25 (seeds, wins, median) |
| :-- | --: | --: | --: | :-- | :-- | --: | --: | :-- |
| A→C (r=2) | 10/10 | 10/10 | 0.5470 | 0.5204–0.5749 | 0.2706–0.5999 | 0.0108 | 0.0108 | 6/10, 6/10, 0.5290 |
| A→C (r=6) | 10/10 | 10/10 | 0.3544 | 0.3202–0.3852 | 0.2251–0.4080 | 0.0094 | 0.0092 | 6/10, 6/10, 0.3491 |
| R→C (r=6) | 10/10 | 10/10 | 0.4021 | 0.3828–0.4329 | 0.3294–0.5601 | 0.0093 | 0.0094 | 7/10, 7/10, 0.4016 |
| L→C (r=6) | 10/10 | 10/10 | 0.4571 | 0.3743–0.4947 | 0.2712–0.5211 | 0.0094 | 0.0094 | 7/10, 7/10, 0.4536 |
| A→R (r=6) | 10/10 | 0/10 | -0.1297 | -0.1695–-0.0797 | -0.4113–-0.0331 | 0.0109 | 0.0109 | 8/10, 0/10, -0.1504 |
| A→L (r=6) | 10/10 | 1/10 | -0.2045 | -0.2994–-0.1212 | -0.4004–0.0279 | 0.0109 | 0.0110 | 7/10, 1/10, -0.1206 |

IQR and min–max summarize the ten per-seed medians. Validation MAE is the median across seeds of the per-seed median validation MAE for matched checkpoints. The RMS slice includes a seed if at least one pair has `rms_cand / rms_ref` in `[0.8, 1.25]`. A win in this slice requires a positive per-seed median over those pairs.

## 4. Error decomposition

Each cell gives the median across seeds, with IQR and min–max in parentheses. The `rel_*` metrics use stacked L2 norms. `rel_total = ||D − D_hat|| / ||D||`, `rel_eval = ||D − s_pred|| / ||D||`, `rel_fluct = ||E_fluct|| / ||D||`, and `rel_rad = ||E_rad|| / ||D||`. `shift` and `cov` average the norms from the bias analysis across x and y. `rad_mean = ||E[rad_vec]|| = 0`.

| Pair | Arm | rel_total | rel_eval | rel_fluct | rel_rad | cos(E_fluct, E_rad) | shift | cov | rad_mean |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| A→C (r=2) | A | 0.7949 (IQR 0.7700–0.8219, 0.7497–0.8664) | 0.7949 (IQR 0.7700–0.8219, 0.7497–0.8664) | 0.7949 (IQR 0.7700–0.8219, 0.7497–0.8664) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0003 (IQR 0.0001–0.0003, 9.03e-05–0.0005) | 0.0130 (IQR 0.0115–0.0147, 0.0081–0.0193) | 0 |
| A→C (r=2) | C | 0.3618 (IQR 0.3471–0.3928, 0.2898–0.5573) | 0.3618 (IQR 0.3471–0.3928, 0.2898–0.5573) | 0.3618 (IQR 0.3471–0.3928, 0.2898–0.5573) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0017 (IQR 0.0009–0.0019, 0.0005–0.0046) | 0.0048 (IQR 0.0039–0.0056, 0.0030–0.0064) | 0 |
| A→C (r=6) | A | 0.8099 (IQR 0.7868–0.8351, 0.7554–0.8516) | 0.8099 (IQR 0.7868–0.8351, 0.7554–0.8516) | 0.8099 (IQR 0.7868–0.8351, 0.7554–0.8516) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0003 (IQR 0.0002–0.0003, 9.88e-05–0.0004) | 0.0132 (IQR 0.0118–0.0151, 0.0079–0.0180) | 0 |
| A→C (r=6) | C | 0.5350 (IQR 0.4954–0.5618, 0.4677–0.5872) | 0.5350 (IQR 0.4954–0.5618, 0.4677–0.5872) | 0.5350 (IQR 0.4954–0.5618, 0.4677–0.5872) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0012 (IQR 0.0009–0.0019, 0.0005–0.0021) | 0.0098 (IQR 0.0087–0.0116, 0.0066–0.0173) | 0 |
| R→C (r=6) | R | 0.9006 (IQR 0.8492–0.9688, 0.7866–1.0866) | 0.9006 (IQR 0.8492–0.9688, 0.7866–1.0866) | 0.9006 (IQR 0.8492–0.9688, 0.7866–1.0866) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0009 (IQR 0.0006–0.0011, 0.0004–0.0017) | 0.0138 (IQR 0.0102–0.0182, 0.0074–0.0308) | 0 |
| R→C (r=6) | C | 0.5364 (IQR 0.4785–0.5680, 0.4427–0.5856) | 0.5364 (IQR 0.4785–0.5680, 0.4427–0.5856) | 0.5364 (IQR 0.4785–0.5680, 0.4427–0.5856) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0014 (IQR 0.0012–0.0017, 0.0005–0.0019) | 0.0107 (IQR 0.0091–0.0111, 0.0068–0.0168) | 0 |
| L→C (r=6) | L | 0.9501 (IQR 0.8321–1.0414, 0.7712–1.1153) | 0.9501 (IQR 0.8321–1.0414, 0.7712–1.1153) | 0.9501 (IQR 0.8321–1.0414, 0.7712–1.1153) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0006 (IQR 0.0005–0.0008, 0.0004–0.0017) | 0.0124 (IQR 0.0111–0.0165, 0.0102–0.0215) | 0 |
| L→C (r=6) | C | 0.5417 (IQR 0.4904–0.5676, 0.4513–0.5864) | 0.5417 (IQR 0.4904–0.5676, 0.4513–0.5864) | 0.5417 (IQR 0.4904–0.5676, 0.4513–0.5864) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0014 (IQR 0.0011–0.0016, 0.0009–0.0021) | 0.0108 (IQR 0.0091–0.0112, 0.0065–0.0160) | 0 |
| A→R (r=6) | A | 0.7880 (IQR 0.7748–0.8225, 0.7584–0.8551) | 0.7880 (IQR 0.7748–0.8225, 0.7584–0.8551) | 0.7880 (IQR 0.7748–0.8225, 0.7584–0.8551) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0003 (IQR 0.0002–0.0003, 9.76e-05–0.0006) | 0.0123 (IQR 0.0111–0.0152, 0.0095–0.0197) | 0 |
| A→R (r=6) | R | 0.8675 (IQR 0.8608–0.9394, 0.8460–1.0919) | 0.8675 (IQR 0.8608–0.9394, 0.8460–1.0919) | 0.8675 (IQR 0.8608–0.9394, 0.8460–1.0919) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0009 (IQR 0.0006–0.0015, 0.0004–0.0022) | 0.0128 (IQR 0.0100–0.0185, 0.0070–0.0345) | 0 |
| A→L (r=6) | A | 0.7938 (IQR 0.7849–0.8257, 0.7497–0.8382) | 0.7938 (IQR 0.7849–0.8257, 0.7497–0.8382) | 0.7938 (IQR 0.7849–0.8257, 0.7497–0.8382) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0003 (IQR 0.0002–0.0003, 9.88e-05–0.0004) | 0.0125 (IQR 0.0109–0.0158, 0.0092–0.0192) | 0 |
| A→L (r=6) | L | 0.9650 (IQR 0.8466–1.0582, 0.8079–1.0992) | 0.9650 (IQR 0.8466–1.0582, 0.8079–1.0992) | 0.9650 (IQR 0.8466–1.0582, 0.8079–1.0992) | 0.0000 (IQR 0.0000–0.0000, 0.0000–0.0000) | — | 0.0007 (IQR 0.0004–0.0008, 0.0003–0.0014) | 0.0125 (IQR 0.0111–0.0174, 0.0099–0.0223) | 0 |

The table uses “—” for undefined `cos`, since the second argument `E_rad` has zero norm. The identity gives exact zeros for `rel_rad` and `rad_mean`.

## 5. H1a, H1b, H1c

A win in this section requires the candidate’s per-seed median to be strictly lower than the reference’s. For H1b, lower relative Jacobian variance indicates a more stable trunk. For H1a, a smaller `align_fluct / align_mean` means that `y` aligns less with fluctuations relative to the mean transport. Post-normalization and pre-normalization columns agree because `N = Id`.

### H1b. Trunk variance

| Pair | Arm | trunk_frob_rel | trunk_dir_rel | Candidate wins (Frobenius) | Candidate wins (directional) |
| :-- | :-- | --: | --: | --: | --: |
| A→C (r=2) | A | 1.0656 (IQR 0.9914–1.1325, 0.9044–1.1733) | 0.8325 (IQR 0.8065–0.8400, 0.7913–0.8653) | — | — |
| A→C (r=2) | C | 0.6635 (IQR 0.5978–0.7741, 0.5485–0.9931) | 0.6637 (IQR 0.6448–0.6784, 0.6180–0.7460) | 9/10 | 10/10 |
| A→C (r=6) | A | 1.0566 (IQR 0.9725–1.1362, 0.9335–1.2102) | 0.8291 (IQR 0.8165–0.8395, 0.8009–0.8638) | — | — |
| A→C (r=6) | C | 0.7943 (IQR 0.7544–0.8646, 0.5847–0.8983) | 0.7074 (IQR 0.6824–0.7377, 0.6688–0.7716) | 10/10 | 10/10 |
| R→C (r=6) | R | 0.9499 (IQR 0.8504–1.1391, 0.7145–1.5151) | 0.8454 (IQR 0.8061–0.9004, 0.7361–0.9601) | — | — |
| R→C (r=6) | C | 0.8367 (IQR 0.5526–0.9133, 0.4273–0.9244) | 0.7086 (IQR 0.6742–0.7439, 0.5889–0.7724) | 9/10 | 10/10 |
| L→C (r=6) | L | 0.9222 (IQR 0.8867–1.0033, 0.7135–1.2827) | 0.8670 (IQR 0.8591–0.8774, 0.8293–0.9340) | — | — |
| L→C (r=6) | C | 0.8319 (IQR 0.6389–0.9028, 0.4327–0.9390) | 0.7189 (IQR 0.6753–0.7387, 0.6340–0.7785) | 9/10 | 10/10 |
| A→R (r=6) | A | 1.0752 (IQR 0.9918–1.1259, 0.9206–1.1786) | 0.8312 (IQR 0.8097–0.8508, 0.7998–0.8627) | — | — |
| A→R (r=6) | R | 0.9477 (IQR 0.8624–1.1305, 0.7288–1.5467) | 0.8417 (IQR 0.8187–0.9050, 0.7330–0.9643) | 7/10 | 4/10 |
| A→L (r=6) | A | 1.0324 (IQR 0.9728–1.1408, 0.9217–1.1904) | 0.8313 (IQR 0.8072–0.8487, 0.7973–0.8611) | — | — |
| A→L (r=6) | L | 0.8991 (IQR 0.8720–1.0240, 0.7061–1.2875) | 0.8679 (IQR 0.8555–0.8787, 0.8328–0.9341) | 7/10 | 2/10 |

### H1a. Geometry of y

Energy is the fraction of `||v||²` projected onto the top r right singular vectors of `W`. For C, R, and L, these vectors span the full row space. For A, the JSON also gives the energy at full numerical row rank. Rank is the participation ratio of the covariance of `{y}` across test scenes, averaged across axes.

| Pair | Arm | align_fluct | align_mean | align_fluct/align_mean | Wins by ratio | Rank of y | Energy of v_fluct | Energy of v_mean | Wins by fluctuation energy |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| A→C (r=2) | A | 1.4885 (IQR 1.4366–1.6046, 1.2932–1.7475) | 0.7480 (IQR 0.7417–0.7718, 0.5873–0.8159) | 2.0293 (IQR 1.8857–2.1328, 1.7408–2.5893) | — | 13.1893 (IQR 12.9797–13.3735, 10.7253–13.6866) | 0.3895 (IQR 0.3552–0.3986, 0.3126–0.4255) | 0.4566 (IQR 0.4479–0.4643, 0.4044–0.4668) | — |
| A→C (r=2) | C | 2.6583 (IQR 2.4659–3.0830, 2.3046–3.6112) | 4.6920 (IQR 4.6274–4.7273, 4.5224–4.7953) | 0.5620 (IQR 0.5251–0.6507, 0.4999–0.8434) | 10/10 | 1.4298 (IQR 1.4149–1.4346, 1.3786–1.4945) | 0.4502 (IQR 0.4413–0.4536, 0.4332–0.4625) | 0.4438 (IQR 0.4341–0.4508, 0.4304–0.4610) | 0/10 |
| A→C (r=6) | A | 1.4661 (IQR 1.3891–1.6549, 1.2801–1.6917) | 0.7121 (IQR 0.6952–0.7405, 0.6051–0.8682) | 2.0420 (IQR 1.9359–2.2239, 1.8084–2.5475) | — | 12.7418 (IQR 12.5077–13.1780, 10.1876–13.6866) | 0.4587 (IQR 0.4509–0.4641, 0.4448–0.4725) | 0.4730 (IQR 0.4686–0.4752, 0.4412–0.4809) | — |
| A→C (r=6) | C | 3.4962 (IQR 3.4212–3.5951, 3.3509–3.7702) | 3.7193 (IQR 3.6470–3.8055, 3.4994–3.9420) | 0.9609 (IQR 0.9212–0.9865, 0.8868–1.0023) | 10/10 | 2.1765 (IQR 2.1652–2.1893, 2.1281–2.2586) | 0.4642 (IQR 0.4615–0.4667, 0.4579–0.4710) | 0.4595 (IQR 0.4527–0.4650, 0.4353–0.4666) | 3/10 |
| R→C (r=6) | R | 1.7631 (IQR 1.7009–2.0372, 1.3256–2.2651) | 1.0603 (IQR 1.0223–1.2098, 0.8926–1.3359) | 1.7789 (IQR 1.6529–1.9898, 1.5120–2.1351) | — | 3.1334 (IQR 2.9231–3.5172, 2.3366–3.8070) | 0.4590 (IQR 0.4522–0.4641, 0.4455–0.4688) | 0.4115 (IQR 0.3631–0.4354, 0.3130–0.4488) | — |
| R→C (r=6) | C | 3.5019 (IQR 3.4059–3.6214, 3.3901–3.7601) | 3.6942 (IQR 3.5851–3.8090, 3.0976–3.8786) | 0.9705 (IQR 0.9471–0.9961, 0.8975–1.2220) | 10/10 | 2.1838 (IQR 2.0944–2.1902, 1.9913–2.2347) | 0.4631 (IQR 0.4589–0.4659, 0.4518–0.4713) | 0.4535 (IQR 0.4416–0.4660, 0.3716–0.4689) | 4/10 |
| L→C (r=6) | L | 2.0465 (IQR 1.9375–2.2243, 1.3236–2.4584) | 1.3847 (IQR 1.2787–1.4418, 1.0400–1.5719) | 1.5040 (IQR 1.3913–1.7326, 1.2591–1.9879) | — | 3.5847 (IQR 3.3769–3.8323, 2.5552–4.1340) | 0.4606 (IQR 0.4578–0.4670, 0.4488–0.4707) | 0.4219 (IQR 0.3973–0.4360, 0.3342–0.4549) | — |
| L→C (r=6) | C | 3.5057 (IQR 3.4014–3.6325, 3.3836–3.7715) | 3.6830 (IQR 3.5505–3.8082, 3.3608–3.8758) | 0.9621 (IQR 0.9328–0.9895, 0.8800–1.1066) | 10/10 | 2.2185 (IQR 2.1227–2.2427, 2.0073–2.2484) | 0.4622 (IQR 0.4592–0.4656, 0.4578–0.4715) | 0.4559 (IQR 0.4506–0.4668, 0.3816–0.4694) | 4/10 |
| A→R (r=6) | A | 1.4773 (IQR 1.4079–1.5909, 1.2867–1.7674) | 0.7260 (IQR 0.7135–0.7407, 0.6089–0.8726) | 2.0320 (IQR 1.9042–2.2019, 1.6832–2.5346) | — | 13.0096 (IQR 12.4689–13.2108, 11.4692–13.7583) | 0.4584 (IQR 0.4535–0.4633, 0.4444–0.4718) | 0.4723 (IQR 0.4669–0.4776, 0.4502–0.4803) | — |
| A→R (r=6) | R | 1.7993 (IQR 1.6783–2.0870, 1.2722–2.2764) | 1.0630 (IQR 0.9780–1.2278, 0.7850–1.3624) | 1.8607 (IQR 1.6893–2.0137, 1.5040–2.2204) | 8/10 | 3.1324 (IQR 2.9446–3.5912, 2.6822–3.8732) | 0.4592 (IQR 0.4530–0.4627, 0.4490–0.4659) | 0.4130 (IQR 0.3744–0.4356, 0.3037–0.4463) | 5/10 |
| A→L (r=6) | A | 1.4717 (IQR 1.3975–1.6083, 1.3265–1.7015) | 0.7422 (IQR 0.7202–0.7575, 0.6009–0.8426) | 2.0156 (IQR 1.9098–2.1529, 1.7408–2.5856) | — | 13.1105 (IQR 12.5594–13.3432, 11.4692–13.6005) | 0.4586 (IQR 0.4555–0.4616, 0.4400–0.4675) | 0.4708 (IQR 0.4661–0.4785, 0.4502–0.4798) | — |
| A→L (r=6) | L | 2.0515 (IQR 1.9383–2.2502, 1.2423–2.4253) | 1.3983 (IQR 1.3081–1.4339, 0.9719–1.5330) | 1.5022 (IQR 1.3529–1.6936, 1.2794–2.0654) | 9/10 | 3.3690 (IQR 3.1678–3.9722, 3.0490–4.0460) | 0.4621 (IQR 0.4560–0.4633, 0.4532–0.4696) | 0.4237 (IQR 0.3906–0.4461, 0.3238–0.4556) | 4/10 |

### H1c. Scale and radial term

Compute the median and CV across scenes for each checkpoint, then take medians across pairs within each seed and across seeds. The table summarizes the scene-level medians and CVs after this aggregation.

| Pair | Arm | rms(u) median | rms(u) CV | sd_p(a) median | sd_p(a) CV | ||y|| median | ||y|| CV | Radial fraction median | Radial fraction CV |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| A→C (r=2) | A | 18.1720 (IQR 16.2729–19.1339, 15.0506–21.2505) | 0.1291 (IQR 0.1209–0.1335, 0.1007–0.1453) | 0.0331 (IQR 0.0307–0.0349, 0.0294–0.0360) | 0.3451 (IQR 0.2675–0.4119, 0.2320–0.4953) | 0.0090 (IQR 0.0085–0.0094, 0.0081–0.0096) | 0.2513 (IQR 0.2312–0.2858, 0.2182–0.3077) | 0.0048 (IQR 0.0044–0.0054, 0.0040–0.0059) | 0.6373 (IQR 0.6101–0.7414, 0.6075–0.8000) |
| A→C (r=2) | C | 46.1075 (IQR 40.6010–53.6021, 32.7677–59.9649) | 0.1497 (IQR 0.1413–0.1537, 0.1357–0.1548) | 0.0434 (IQR 0.0402–0.0469, 0.0385–0.0520) | 0.0893 (IQR 0.0858–0.0927, 0.0846–0.1038) | 0.0026 (IQR 0.0022–0.0030, 0.0020–0.0038) | 0.1904 (IQR 0.1805–0.1970, 0.1791–0.2234) | 0.0002 (IQR 0.0001–0.0005, 1.31e-05–0.0008) | 0.7916 (IQR 0.7517–0.9491, 0.7000–4.6560) |
| A→C (r=6) | A | 18.1225 (IQR 16.9051–21.3356, 12.3459–22.2031) | 0.1214 (IQR 0.1185–0.1316, 0.0992–0.1476) | 0.0308 (IQR 0.0302–0.0326, 0.0284–0.0443) | 0.3166 (IQR 0.2728–0.4022, 0.2362–0.4658) | 0.0085 (IQR 0.0084–0.0089, 0.0077–0.0111) | 0.2581 (IQR 0.2401–0.2832, 0.2302–0.3467) | 0.0048 (IQR 0.0045–0.0053, 0.0042–0.0062) | 0.6082 (IQR 0.5676–0.7216, 0.5122–0.8060) |
| A→C (r=6) | C | 27.5627 (IQR 21.9398–34.8917, 20.3589–38.2128) | 0.0957 (IQR 0.0907–0.0997, 0.0819–0.1177) | 0.0370 (IQR 0.0325–0.0415, 0.0315–0.0433) | 0.1465 (IQR 0.1412–0.1506, 0.1353–0.1574) | 0.0030 (IQR 0.0023–0.0038, 0.0022–0.0041) | 0.3012 (IQR 0.2944–0.3134, 0.2796–0.3264) | 0.0036 (IQR 0.0028–0.0048, 0.0023–0.0056) | 0.4871 (IQR 0.4709–0.5480, 0.4638–0.6629) |
| R→C (r=6) | R | 9.7082 (IQR 8.6244–11.5911, 8.3863–12.7061) | 0.1585 (IQR 0.1444–0.1798, 0.1100–0.1988) | 0.0309 (IQR 0.0302–0.0343, 0.0291–0.0405) | 0.6959 (IQR 0.6282–0.9199, 0.4232–1.0963) | 0.0115 (IQR 0.0113–0.0131, 0.0108–0.0158) | 0.4687 (IQR 0.3926–0.6484, 0.3329–0.9504) | 0.0079 (IQR 0.0061–0.0090, 0.0052–0.0113) | 0.8659 (IQR 0.8203–0.9189, 0.6784–0.9909) |
| R→C (r=6) | C | 30.4575 (IQR 17.1996–33.4785, 12.1971–34.7112) | 0.0925 (IQR 0.0828–0.1086, 0.0681–0.1135) | 0.0347 (IQR 0.0333–0.0507, 0.0322–0.0638) | 0.1458 (IQR 0.1401–0.1501, 0.1341–0.1646) | 0.0026 (IQR 0.0024–0.0057, 0.0023–0.0096) | 0.3025 (IQR 0.2902–0.3161, 0.2736–0.3358) | 0.0037 (IQR 0.0032–0.0043, 0.0025–0.0056) | 0.5016 (IQR 0.4413–0.5585, 0.4081–0.6881) |
| L→C (r=6) | L | 9.2982 (IQR 8.4738–10.1471, 6.3566–10.9584) | 0.1670 (IQR 0.1357–0.1830, 0.1060–0.2340) | 0.0304 (IQR 0.0293–0.0337, 0.0278–0.0415) | 0.6592 (IQR 0.5598–0.7932, 0.3951–0.9672) | 0.0117 (IQR 0.0111–0.0123, 0.0107–0.0147) | 0.5521 (IQR 0.4805–0.6235, 0.3587–0.8668) | 0.0086 (IQR 0.0077–0.0104, 0.0075–0.0108) | 0.7958 (IQR 0.6853–0.8882, 0.5619–1.0590) |
| L→C (r=6) | C | 32.4127 (IQR 20.7619–36.1824, 11.9466–38.6119) | 0.0958 (IQR 0.0806–0.1058, 0.0735–0.1177) | 0.0338 (IQR 0.0320–0.0445, 0.0306–0.0681) | 0.1466 (IQR 0.1410–0.1509, 0.1350–0.1577) | 0.0025 (IQR 0.0022–0.0044, 0.0021–0.0109) | 0.3051 (IQR 0.2934–0.3126, 0.2734–0.3264) | 0.0046 (IQR 0.0036–0.0051, 0.0028–0.0063) | 0.5372 (IQR 0.4537–0.5875, 0.4039–0.5994) |
| A→R (r=6) | A | 17.6133 (IQR 15.8033–20.1265, 14.6177–21.6280) | 0.1276 (IQR 0.1211–0.1406, 0.1021–0.1476) | 0.0314 (IQR 0.0310–0.0336, 0.0293–0.0420) | 0.3125 (IQR 0.2775–0.4350, 0.2419–0.5013) | 0.0087 (IQR 0.0084–0.0092, 0.0081–0.0109) | 0.2490 (IQR 0.2398–0.2655, 0.2340–0.2950) | 0.0048 (IQR 0.0044–0.0052, 0.0040–0.0057) | 0.6268 (IQR 0.5965–0.7454, 0.5729–0.8357) |
| A→R (r=6) | R | 10.2985 (IQR 9.6970–10.7309, 7.7945–11.2026) | 0.1648 (IQR 0.1503–0.1761, 0.1018–0.2058) | 0.0321 (IQR 0.0314–0.0326, 0.0303–0.0359) | 0.7321 (IQR 0.6522–0.8597, 0.4839–1.1190) | 0.0124 (IQR 0.0119–0.0126, 0.0116–0.0146) | 0.5346 (IQR 0.4010–0.6342, 0.3072–0.6871) | 0.0075 (IQR 0.0062–0.0077, 0.0051–0.0114) | 0.9187 (IQR 0.8156–0.9818, 0.6986–1.0691) |
| A→L (r=6) | A | 17.6978 (IQR 16.3320–18.7903, 15.4610–20.3737) | 0.1252 (IQR 0.1219–0.1346, 0.0927–0.1524) | 0.0331 (IQR 0.0313–0.0348, 0.0290–0.0396) | 0.2890 (IQR 0.2522–0.3820, 0.2362–0.5393) | 0.0090 (IQR 0.0086–0.0096, 0.0080–0.0103) | 0.2504 (IQR 0.2317–0.2743, 0.1996–0.3183) | 0.0050 (IQR 0.0044–0.0056, 0.0037–0.0063) | 0.6328 (IQR 0.6260–0.6492, 0.5832–0.7390) |
| A→L (r=6) | L | 9.3886 (IQR 7.7679–9.7921, 6.9522–12.4387) | 0.1614 (IQR 0.1405–0.1895, 0.1097–0.2560) | 0.0310 (IQR 0.0308–0.0324, 0.0304–0.0347) | 0.6626 (IQR 0.5491–0.7833, 0.5257–0.9682) | 0.0120 (IQR 0.0116–0.0122, 0.0112–0.0131) | 0.5667 (IQR 0.4375–0.6164, 0.4169–0.6837) | 0.0083 (IQR 0.0078–0.0099, 0.0069–0.0103) | 0.8433 (IQR 0.7600–0.9113, 0.6085–1.0836) |

## 6. Findings

The summary rule was set before inspecting the signs. A comparison supports a hypothesis if the candidate median moves in the predicted direction and at least 8 of 10 seeds agree. For H1b and the alignment ratio, the prediction is a lower value for C when C is the candidate. A→R and A→L lack C and do not count toward H1a or H1b as evidence for the smooth head.

H1c. All checkpoints give `E_rad = 0`, `rel_rad = 0`, and `rad_mean = 0`. Since the normalization before the head is the identity, its radial term contributes zero to lens error and to C’s gain. Any differences in `rms(u)`, `sd_p(a)`, or `||y||` between arms describe scale independently of the `D` decomposition.

H1b comparisons with C as the candidate require both a lower median and agreement in at least 8 of 10 seeds.
A→C (r=2), trunk_frob_rel had a median of 0.6635 for C versus 1.0656 for the reference. C was lower in 9/10 seeds, which supports the hypothesis.
A→C (r=2), trunk_dir_rel had a median of 0.6637 for C versus 0.8325 for the reference. C was lower in 10/10 seeds, which supports the hypothesis.
A→C (r=6), trunk_frob_rel had a median of 0.7943 for C versus 1.0566 for the reference. C was lower in 10/10 seeds, which supports the hypothesis.
A→C (r=6), trunk_dir_rel had a median of 0.7074 for C versus 0.8291 for the reference. C was lower in 10/10 seeds, which supports the hypothesis.
R→C (r=6), trunk_frob_rel had a median of 0.8367 for C versus 0.9499 for the reference. C was lower in 9/10 seeds, which supports the hypothesis.
R→C (r=6), trunk_dir_rel had a median of 0.7086 for C versus 0.8454 for the reference. C was lower in 10/10 seeds, which supports the hypothesis.
L→C (r=6), trunk_frob_rel had a median of 0.8319 for C versus 0.9222 for the reference. C was lower in 9/10 seeds, which supports the hypothesis.
L→C (r=6), trunk_dir_rel had a median of 0.7189 for C versus 0.8670 for the reference. C was lower in 10/10 seeds, which supports the hypothesis.

H1a requires a lower `align_fluct/align_mean` for C under the same 8-of-10 rule. The construction of `W_eff` bounds the participation rank of y by r for C, R, and L, so the lower rank for C relative to A follows from the design.
A→C (r=2), align_ratio had a median of 0.5620 for C versus 2.0293 for the reference. C was lower in 10/10 seeds, which supports the hypothesis.
A→C (r=2), energy_fluct had a median of 0.4502 for C versus 0.3895 for the reference. C was lower in 0/10 seeds, which falls short of the support criterion.
A→C (r=6), align_ratio had a median of 0.9609 for C versus 2.0420 for the reference. C was lower in 10/10 seeds, which supports the hypothesis.
A→C (r=6), energy_fluct had a median of 0.4642 for C versus 0.4587 for the reference. C was lower in 3/10 seeds, which falls short of the support criterion.
R→C (r=6), align_ratio had a median of 0.9705 for C versus 1.7789 for the reference. C was lower in 10/10 seeds, which supports the hypothesis.
R→C (r=6), energy_fluct had a median of 0.4631 for C versus 0.4590 for the reference. C was lower in 4/10 seeds, which falls short of the support criterion.
L→C (r=6), align_ratio had a median of 0.9621 for C versus 1.5040 for the reference. C was lower in 10/10 seeds, which supports the hypothesis.
L→C (r=6), energy_fluct had a median of 0.4622 for C versus 0.4606 for the reference. C was lower in 4/10 seeds, which falls short of the support criterion.

The A→R and A→L controls compare a dense head with low-rank heads that lack a smooth basis. The gains in Section 3 reproduce the earlier results. The same tables include their mechanism metrics as control results.

## 7. Per-seed anomalies

The identity and finite-difference checks passed on the matched pairs. Only one per-seed median reversed sign. For A→L (r=6), seed 4 had a median gain of +0.0279 against a group median of −0.2045. Its magnitude is below 0.05, and the other nine seeds in this comparison were negative. All ten seeds had positive gains in each comparison with C as the candidate.

Raw values by seed, pair, and axis are in `block1_decomp.json`.
