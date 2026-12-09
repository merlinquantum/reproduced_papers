# E1 photonic prior (MerLin adaptation), reduced scope

## Prior fit: JS divergence to the test histogram

| Seed | Photonic | QCBM | Ratio | Within 2x tolerance |
|---|---|---|---|---|
| 0 | 0.0735 | 0.0627 | 1.17 | yes |
| 1 | 0.0923 | 0.0618 | 1.49 | yes |
| 2 | 0.0672 | 0.0630 | 1.07 | yes |

## Test `mse_first_k`: seed values

| Arm | seed 0 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|
| A1P_photonic | 8.816 | 8.507 | 11.39 | 9.572 | 1.584 |
| A1_qcbm | 7.992 | 10.39 | 12.52 | 10.3 | 2.264 |
| A0_none | 9.368 | 7.536 | 10.2 | 9.036 | 1.365 |
| A2_empirical | 7.322 | 8.275 | 9.151 | 8.25 | 0.9151 |
| A5_uniform | 7.347 | 9.881 | 11.56 | 9.597 | 2.123 |

| Paired difference | mean | sd | same sign | verdict |
|---|---|---|---|---|
| A1P_photonic - A1_qcbm | -0.7273 | 1.395 | no | no clear separation |
| A1P_photonic - A0_none | 0.5362 | 0.9486 | no | no clear separation |
| A1P_photonic - A2_empirical | 1.322 | 1.016 | yes | no clear separation |
| A1P_photonic - A5_uniform | -0.02492 | 1.427 | no | no clear separation |

## Test `spectrum_log_mse`: seed values

| Arm | seed 0 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|
| A1P_photonic | 74.02 | 108 | 144.5 | 108.8 | 35.26 |
| A1_qcbm | 70 | 88.34 | 105.2 | 87.84 | 17.6 |
| A0_none | 83.92 | 69.07 | 91.72 | 81.57 | 11.5 |
| A2_empirical | 70.87 | 94.78 | 88.55 | 84.73 | 12.4 |
| A5_uniform | 64.03 | 98.24 | 91.7 | 84.66 | 18.16 |

| Paired difference | mean | sd | same sign | verdict |
|---|---|---|---|---|
| A1P_photonic - A1_qcbm | 21 | 17.69 | yes | no clear separation |
| A1P_photonic - A0_none | 27.27 | 32.94 | no | no clear separation |
| A1P_photonic - A2_empirical | 24.11 | 28.05 | yes | no clear separation |
| A1P_photonic - A5_uniform | 24.19 | 24.8 | yes | no clear separation |

## Test `pdf_js`: seed values

| Arm | seed 0 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|
| A1P_photonic | 0.3543 | 0.3734 | 0.4111 | 0.3796 | 0.02888 |
| A1_qcbm | 0.3386 | 0.3749 | 0.4136 | 0.3757 | 0.03753 |
| A0_none | 0.3817 | 0.3368 | 0.3864 | 0.3683 | 0.02738 |
| A2_empirical | 0.3327 | 0.3681 | 0.3817 | 0.3609 | 0.02532 |
| A5_uniform | 0.3165 | 0.3751 | 0.4017 | 0.3644 | 0.04358 |

| Paired difference | mean | sd | same sign | verdict |
|---|---|---|---|---|
| A1P_photonic - A1_qcbm | 0.003884 | 0.01026 | no | no clear separation |
| A1P_photonic - A0_none | 0.0113 | 0.03404 | no | no clear separation |
| A1P_photonic - A2_empirical | 0.01874 | 0.01227 | yes | no clear separation |
| A1P_photonic - A5_uniform | 0.01516 | 0.02037 | no | no clear separation |

## Test `pdf_w1`: seed values

| Arm | seed 0 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|
| A1P_photonic | 4.242 | 4.569 | 4.965 | 4.592 | 0.3621 |
| A1_qcbm | 4.071 | 4.558 | 4.988 | 4.539 | 0.4586 |
| A0_none | 4.582 | 4.037 | 4.689 | 4.436 | 0.3495 |
| A2_empirical | 4.011 | 4.483 | 4.608 | 4.368 | 0.3149 |
| A5_uniform | 3.748 | 4.574 | 4.834 | 4.385 | 0.567 |

| Paired difference | mean | sd | same sign | verdict |
|---|---|---|---|---|
| A1P_photonic - A1_qcbm | 0.05307 | 0.1034 | no | no clear separation |
| A1P_photonic - A0_none | 0.1561 | 0.4478 | no | no clear separation |
| A1P_photonic - A2_empirical | 0.2246 | 0.1356 | yes | no clear separation |
| A1P_photonic - A5_uniform | 0.2068 | 0.2578 | no | no clear separation |

## Test `tail_prob_abs_error`: seed values

| Arm | seed 0 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|
| A1P_photonic | 0.6367 | 0.6789 | 0.7346 | 0.6834 | 0.04912 |
| A1_qcbm | 0.6131 | 0.6791 | 0.7391 | 0.6771 | 0.06303 |
| A0_none | 0.6836 | 0.6087 | 0.6972 | 0.6632 | 0.04763 |
| A2_empirical | 0.603 | 0.6674 | 0.6865 | 0.6523 | 0.04371 |
| A5_uniform | 0.5678 | 0.6806 | 0.7182 | 0.6556 | 0.07827 |

| Paired difference | mean | sd | same sign | verdict |
|---|---|---|---|---|
| A1P_photonic - A1_qcbm | 0.006312 | 0.01512 | no | no clear separation |
| A1P_photonic - A0_none | 0.02024 | 0.0604 | no | no clear separation |
| A1P_photonic - A2_empirical | 0.03112 | 0.01843 | yes | no clear separation |
| A1P_photonic - A5_uniform | 0.02784 | 0.03666 | no | no clear separation |

## Test `autocorr_rel_error`: seed values

| Arm | seed 0 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|
| A1P_photonic | 0.3345 | 0.5234 | 0.4981 | 0.452 | 0.1026 |
| A1_qcbm | 0.3021 | 0.4725 | 0.4816 | 0.4187 | 0.1011 |
| A0_none | 0.4467 | 0.3691 | 0.4034 | 0.4064 | 0.03888 |
| A2_empirical | 0.3437 | 0.507 | 0.5016 | 0.4508 | 0.09275 |
| A5_uniform | 0.2798 | 0.4627 | 0.4668 | 0.4031 | 0.1068 |

| Paired difference | mean | sd | same sign | verdict |
|---|---|---|---|---|
| A1P_photonic - A1_qcbm | 0.03326 | 0.01716 | yes | no clear separation |
| A1P_photonic - A0_none | 0.04562 | 0.1399 | no | no clear separation |
| A1P_photonic - A2_empirical | 0.001212 | 0.01346 | no | no clear separation |
| A1P_photonic - A5_uniform | 0.04891 | 0.01551 | yes | separation: first arm higher (worse) |

## Test `mse_full`: seed values

| Arm | seed 0 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|
| A1P_photonic | 6833 | 1.908e+07 | 1.906e+10 | 6.361e+09 | 1.1e+10 |
| A1_qcbm | 1337 | 6.472e+04 | 5.159e+06 | 1.742e+06 | 2.959e+06 |
| A0_none | 3.144e+04 | 1368 | 6.905e+06 | 2.313e+06 | 3.977e+06 |
| A2_empirical | 1586 | 6.995e+05 | 8.371e+04 | 2.616e+05 | 3.814e+05 |
| A5_uniform | 486.6 | 2.701e+06 | 1.425e+06 | 1.375e+06 | 1.351e+06 |

| Paired difference | mean | sd | same sign | verdict |
|---|---|---|---|---|
| A1P_photonic - A1_qcbm | 6.359e+09 | 1.1e+10 | yes | no clear separation |
| A1P_photonic - A0_none | 6.359e+09 | 1.1e+10 | no | no clear separation |
| A1P_photonic - A2_empirical | 6.361e+09 | 1.1e+10 | yes | no clear separation |
| A1P_photonic - A5_uniform | 6.36e+09 | 1.1e+10 | yes | no clear separation |

## Paper-text loss, prior weight 1e4, seed 0 (preliminary)

| Run | Test `mse_first_k` | Test `spectrum_log_mse` | Diverged rollouts | Prior JS to test histogram |
|---|---|---|---|---|
| DP3: photonic prior | 1.403e+10 | 4277 | 0 | 0.0735 |
| D3: QCBM prior | 4.731e+06 | 1214 | 0 | 0.06273 |
| D4: exact histogram | 3.608 | 49.29 | 0 | 8.647e-06 |
