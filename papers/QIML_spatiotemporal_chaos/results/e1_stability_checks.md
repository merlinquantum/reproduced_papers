# E1 undertraining checks: no-prior forecaster stability (seed 0, preliminary)

| Run | Epochs / LR step / λ_unitary | Best val one-step MSE (epoch) | Test one-step: model / persistence / extrapolation | Field MSE 1-100 (zero field) | Mean RMS at steps 1 / 100 / 500 (data) | K spectral radius | Jacobian spectral radius | Bounded | Beats zero field |
|---|---|---|---|---|---|---|---|---|---|
| A0_none/seed0 | 30 / 10 / 0 | 0.00533 (30) | 0.00523 / 0.00827 / 0.00021 | 9.37 (1.78) | 1.34 / 4.9 / 391 (1.32) | 1.105 | 1.18–1.56 | no | no |
| D1_A0_e100/seed0 | 100 / 10 / 0 | 0.00301 (100) | 0.00295 / 0.00827 / 0.00021 | 5.5 (1.78) | 1.34 / 3.4 / 75.4 (1.32) | 1.108 | 1.10–1.25 | no | no |
| U1_A0_long/seed0 | 100 / 40 / 0 | 0.00141 (100) | 0.00137 / 0.00827 / 0.00021 | 2.69 (1.78) | 1.34 / 1.88 / 4.02 (1.32) | 1.123 | 1.09–1.19 | no | no |
| U2_A0_unitary/seed0 | 30 / 10 / 1 | 0.00551 (30) | 0.00539 / 0.00827 / 0.00021 | 11.4 (1.78) | 1.34 / 5.55 / 1.35e+03 (1.32) | 1.066 | 1.17–1.46 | no | no |
| U3_A0_long_unitary/seed0 | 100 / 40 / 1 | 0.00144 (100) | 0.00141 / 0.00827 / 0.00021 | 2.68 (1.78) | 1.34 / 1.86 / 4.75 (1.32) | 1.017 | 1.11–1.28 | no | no |

Bounded: mean rollout RMS at step 500 <= 2 x data RMS. Beats zero field: field MSE over steps 1-100 below predicting zero on the same test trajectories.
