Arm metrics (test split, seed-level value = mean over 30 test trajectories; mean ± sd over 3 seeds)

| Arm | mse_first_k | spectrum_log_mse | pdf_js | pdf_w1 | tail_prob_abs_error | autocorr_rel_error | mse_full | Δ vs A0 (%) | diverged |
|---|---|---|---|---|---|---|---|---|---|
| A0_none | 9.036 ± 1.4 | 81.57 ± 12 | 0.3683 ± 0.027 | 4.436 ± 0.35 | 0.6632 ± 0.048 | 0.4064 ± 0.039 | 2.313e+06 ± 4e+06 | +0.0 ± 0.0 | 0 |
| A1_qcbm | 10.3 ± 2.3 | 87.84 ± 18 | 0.3757 ± 0.038 | 4.539 ± 0.46 | 0.6771 ± 0.063 | 0.4187 ± 0.1 | 1.742e+06 ± 3e+06 | -15.3 ± 27.0 | 0 |
| A2_empirical | 8.25 ± 0.92 | 84.73 ± 12 | 0.3609 ± 0.025 | 4.368 ± 0.31 | 0.6523 ± 0.044 | 0.4508 ± 0.093 | 2.616e+05 ± 3.8e+05 | +7.4 ± 16.0 | 0 |
| A5_uniform | 9.597 ± 2.1 | 84.66 ± 18 | 0.3644 ± 0.044 | 4.385 ± 0.57 | 0.6556 ± 0.078 | 0.4031 ± 0.11 | 1.375e+06 ± 1.4e+06 | -7.6 ± 26.8 | 0 |

Training diagnostics (per seed)

| Arm | best val one-step MSE | prior share of final loss | train s | prior JS vs test hist | prior params |
|---|---|---|---|---|---|
| A0_none | 0.00533, 0.00525, 0.00541 | 0.00e+00, 0.00e+00, 0.00e+00 | 437, 405, 398 | nan, nan, nan | 0 |
| A1_qcbm | 0.00523, 0.00533, 0.00547 | 4.15e-02, 4.12e-02, 3.86e-02 | 2335, 2550, 2789 | 0.0627, 0.0618, 0.0630 | 240 |
| A2_empirical | 0.00523, 0.00533, 0.00549 | 4.75e-02, 4.71e-02, 4.53e-02 | 2692, 2488, 2809 | 0.0000, 0.0000, 0.0000 | 0 |
| A5_uniform | 0.00523, 0.00535, 0.00554 | 2.48e-03, 2.43e-03, 2.36e-03 | 3957, 3238, 2992 | 0.1509, 0.1509, 0.1509 | 0 |

Paired comparisons (difference = first − second, per seed; lower is better)

| Comparison | Metric | per-seed differences | mean | sd | verdict |
|---|---|---|---|---|---|
| A1_qcbm − A0_none | mse_first_k | -1.376, +2.852, +2.314 | +1.264 | 2.3 | no clear separation |
| A1_qcbm − A0_none | spectrum_log_mse | -13.93, +19.27, +13.48 | +6.273 | 17.7 | no clear separation |
| A1_qcbm − A0_none | pdf_js | -0.04311, +0.0381, +0.02725 | +0.007416 | 0.0441 | no clear separation |
| A1_qcbm − A0_none | pdf_w1 | -0.5104, +0.5209, +0.2984 | +0.103 | 0.543 | no clear separation |
| A1_qcbm − A0_none | tail_prob_abs_error | -0.07048, +0.07033, +0.04192 | +0.01393 | 0.0745 | no clear separation |
| A1_qcbm − A0_none | autocorr_rel_error | -0.1446, +0.1035, +0.07816 | +0.01235 | 0.136 | no clear separation |
| A1_qcbm − A0_none | mse_full | -3.011e+04, +6.335e+04, -1.747e+06 | -5.712e+05 | 1.02e+06 | no clear separation |
| A1_qcbm − A2_empirical | mse_first_k | +0.6704, +2.112, +3.367 | +2.05 | 1.35 | no clear separation |
| A1_qcbm − A2_empirical | spectrum_log_mse | -0.8764, -6.436, +16.64 | +3.109 | 12 | no clear separation |
| A1_qcbm − A2_empirical | pdf_js | +0.005894, +0.006773, +0.03191 | +0.01486 | 0.0148 | no clear separation |
| A1_qcbm − A2_empirical | pdf_w1 | +0.06008, +0.07513, +0.3793 | +0.1715 | 0.18 | no clear separation |
| A1_qcbm − A2_empirical | tail_prob_abs_error | +0.01007, +0.01171, +0.05264 | +0.02481 | 0.0241 | no clear separation |
| A1_qcbm − A2_empirical | autocorr_rel_error | -0.04162, -0.03446, -0.02006 | -0.03205 | 0.011 | separation: first arm lower (better) |
| A1_qcbm − A2_empirical | mse_full | -249, -6.348e+05, +5.075e+06 | +1.48e+06 | 3.13e+06 | no clear separation |
| A1_qcbm − A5_uniform | mse_first_k | +0.6456, +0.5065, +0.9551 | +0.7024 | 0.23 | separation: first arm higher (worse) |
| A1_qcbm − A5_uniform | spectrum_log_mse | +5.966, -9.893, +13.49 | +3.188 | 11.9 | no clear separation |
| A1_qcbm − A5_uniform | pdf_js | +0.02208, -0.000217, +0.01195 | +0.01127 | 0.0112 | no clear separation |
| A1_qcbm − A5_uniform | pdf_w1 | +0.3231, -0.01535, +0.1535 | +0.1537 | 0.169 | no clear separation |
| A1_qcbm − A5_uniform | tail_prob_abs_error | +0.04527, -0.001576, +0.0209 | +0.02153 | 0.0234 | no clear separation |
| A1_qcbm − A5_uniform | autocorr_rel_error | +0.02236, +0.009807, +0.01477 | +0.01564 | 0.00632 | separation: first arm higher (worse) |
| A1_qcbm − A5_uniform | mse_full | +850.3, -2.636e+06, +3.734e+06 | +3.663e+05 | 3.2e+06 | no clear separation |
| A2_empirical − A0_none | mse_first_k | -2.046, +0.7397, -1.053 | -0.7863 | 1.41 | no clear separation |
| A2_empirical − A0_none | spectrum_log_mse | -13.05, +25.71, -3.164 | +3.164 | 20.1 | no clear separation |
| A2_empirical − A0_none | pdf_js | -0.049, +0.03133, -0.004659 | -0.007443 | 0.0402 | no clear separation |
| A2_empirical − A0_none | pdf_w1 | -0.5705, +0.4458, -0.08091 | -0.06852 | 0.508 | no clear separation |
| A2_empirical − A0_none | tail_prob_abs_error | -0.08055, +0.05862, -0.01072 | -0.01088 | 0.0696 | no clear separation |
| A2_empirical − A0_none | autocorr_rel_error | -0.1029, +0.1379, +0.09822 | +0.0444 | 0.129 | no clear separation |
| A2_empirical − A0_none | mse_full | -2.986e+04, +6.981e+05, -6.822e+06 | -2.051e+06 | 4.15e+06 | no clear separation |
