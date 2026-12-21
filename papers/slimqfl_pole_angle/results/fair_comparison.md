# Phase 5 fair comparison (last-10 mean test accuracy, %, seeds 0-4, mean +- std)

## Learning-rate tuning (validation split, ideal channel, seeds 0-2)

| Tuning sweep | lr | validation mean | validation std | test mean (info only) | runs |
|---|---:|---:|---:|---:|---|
| tune_slimqfl | 0.003 | 58.86 | 4.96 | 57.52 | 3/3 |
| tune_slimqfl | 0.01 | 62.07 | 0.64 | 60.69 | 3/3 |
| tune_slimqfl | 0.03 **selected** | 62.70 | 0.59 | 61.13 | 3/3 |
| tune_slimqfl | 0.1 | 62.96 | 0.66 | 61.92 | 3/3 |
| tune_vanilla_qfl | 0.003 | 58.03 | 6.36 | 57.00 | 3/3 |
| tune_vanilla_qfl | 0.01 | 60.85 | 2.72 | 59.28 | 3/3 |
| tune_vanilla_qfl | 0.03 **selected** | 62.12 | 2.25 | 60.30 | 3/3 |
| tune_vanilla_qfl | 0.1 | 62.41 | 0.50 | 61.13 | 3/3 |
| tune_classical_fl | 0.003 | 36.39 | 9.32 | 36.86 | 3/3 |
| tune_classical_fl | 0.01 | 52.19 | 22.16 | 51.61 | 3/3 |
| tune_classical_fl | 0.03 | 71.08 | 18.72 | 70.48 | 3/3 |
| tune_classical_fl | 0.1 | 76.19 | 19.29 | 76.24 | 3/3 |
| tune_classical_fl | 0.3 **selected** | 77.93 | 18.57 | 78.39 | 3/3 |
| tune_logistic_fl | 0.003 | 72.66 | 0.46 | 73.27 | 3/3 |
| tune_logistic_fl | 0.01 | 82.46 | 0.79 | 82.46 | 3/3 |
| tune_logistic_fl | 0.03 | 83.59 | 0.76 | 83.93 | 3/3 |
| tune_logistic_fl | 0.1 | 85.58 | 1.25 | 85.32 | 3/3 |
| tune_logistic_fl | 0.3 **selected** | 87.20 | 1.23 | 86.64 | 3/3 |

## Systems

| System | Role | Provenance | Scope | Setting (lr) | Runs | -40 dB | -20 dB | Params | Wall-clock / run (s) | Status |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| SlimQFL (paper) | paper-reported | paper-reported (Fig. 6, digitised +-3) | paper | 0.01 | n/a | 75 | 52 | n/a | n/a | reference only |
| Vanilla QFL (paper) | paper-reported | paper-reported (Fig. 6, digitised +-3) | paper | 0.01 | n/a | 75 | 42 | n/a | n/a | reference only |
| SlimQFL-Pole (paper) | paper-reported | paper-reported (Fig. 6, digitised +-3) | paper | 0.01 | n/a | 42 | 35 | n/a | n/a | reference only |
| Classical FL (paper; architecture not stated) | paper-reported | paper-reported (Fig. 6, digitised +-3) | paper | 0.01 | n/a | 47 | 43 | 56 | n/a | reference only |
| SlimQFL | paper method (QSNN) | local | paper-accurate (inferred protocol), simulated | tuned (0.03) | 10/10 | 61.3 +- 1.3 | 60.5 +- 1.2 | 40 | 23 | COMMENSURABLE |
| SlimQFL | paper method (QSNN) | local | paper-accurate (inferred protocol), simulated | lr 0.01 (0.01) | 10/10 | 60.3 +- 1.4 | 58.2 +- 3.3 | 40 | n/a | COMMENSURABLE |
| Vanilla QFL | paper baseline (QSNN) | local | paper-accurate (inferred protocol), simulated | tuned (0.03) | 10/10 | 60.5 +- 2.1 | 59.5 +- 2.1 | 36 | 18 | COMMENSURABLE |
| Vanilla QFL | paper baseline (QSNN) | local | paper-accurate (inferred protocol), simulated | lr 0.01 (0.01) | 10/10 | 59.7 +- 3.0 | 57.9 +- 4.3 | 36 | n/a | COMMENSURABLE |
| SlimQFL-Pole | paper baseline (QSNN) | local | paper-accurate (inferred protocol), simulated | tuned (0.03) | 10/10 | 37.0 +- 2.7 | 37.0 +- 2.7 | 4 | 11 | COMMENSURABLE |
| SlimQFL-Pole | paper baseline (QSNN) | local | paper-accurate (inferred protocol), simulated | lr 0.01 (0.01) | 10/10 | 33.6 +- 5.5 | 33.6 +- 5.5 | 4 | n/a | COMMENSURABLE |
| Classical FL, MLP 16-3-4 | additional fair baseline | local | paper-accurate (inferred protocol), simulated | tuned (0.3) | 10/10 | 81.5 +- 13.4 | 79.9 +- 13.9 | 67 | 5 | COMMENSURABLE |
| Classical FL, MLP 16-3-4 | additional fair baseline | local | paper-accurate (inferred protocol), simulated | lr 0.01 (0.01) | 10/10 | 59.3 +- 19.2 | 46.1 +- 15.2 | 67 | n/a | COMMENSURABLE |
| Classical SlimFL, MLP 16-3-4 | additional control (C1 mechanism) | local | paper-accurate (inferred protocol), simulated | tuned (0.3) | 10/10 | 81.6 +- 13.2 | 79.9 +- 13.7 | 67 | 5 | COMMENSURABLE |
| Classical SlimFL, MLP 16-3-4 | additional control (C1 mechanism) | local | paper-accurate (inferred protocol), simulated | lr 0.01 (0.01) | 10/10 | 59.2 +- 19.3 | 49.9 +- 15.7 | 67 | n/a | COMMENSURABLE |
| Logistic regression FL | additional fair baseline | local | paper-accurate (inferred protocol), simulated | tuned (0.3) | 10/10 | 86.7 +- 0.6 | 85.8 +- 0.7 | 68 | 4 | COMMENSURABLE |
| Logistic regression FL | additional fair baseline | local | paper-accurate (inferred protocol), simulated | lr 0.01 (0.01) | 10/10 | 82.4 +- 1.3 | 78.6 +- 4.3 | 68 | n/a | COMMENSURABLE |
| SlimQFL (MerLin adaptation) | photonic adaptation (Phase 4) | local | reduced-scope validation, simulated | lr 0.01 (0.01) | 10/10 | 59.5 +- 4.2 | 57.3 +- 4.7 | 40 | 165 | COMMENSURABLE with lr 0.01 results; PARTIALLY_COMMENSURABLE with tuned results (unequal tuning budget) |
| Vanilla QFL (MerLin adaptation) | photonic adaptation (Phase 4) | local | reduced-scope validation, simulated | lr 0.01 (0.01) | 10/10 | 59.4 +- 4.8 | 54.8 +- 3.8 | 36 | 82 | COMMENSURABLE with lr 0.01 results; PARTIALLY_COMMENSURABLE with tuned results (unequal tuning budget) |
| SlimQFL-Pole (MerLin adaptation) | photonic adaptation (Phase 4) | local | reduced-scope validation, simulated | lr 0.01 (0.01) | 10/10 | 44.3 +- 7.0 | 44.3 +- 7.0 | 4 | 45 | COMMENSURABLE with lr 0.01 results; PARTIALLY_COMMENSURABLE with tuned results (unequal tuning budget) |

## Paired comparisons, tuned (pp; 95 % CI; t and Wilcoxon p)

| Comparison | Difference | Class |
|---|---|---|
| slimqfl - vanilla_qfl @ -40 dB | +0.9 [-0.7, +2.5] (t p=0.21, W p=0.312, 4/5 > 0) | tie |
| slimqfl - slimqfl_pole @ -40 dB | +24.3 [+21.0, +27.6] (t p=3.38e-05, W p=0.0625, 5/5 > 0) | positive |
| slimqfl - classical_fl @ -40 dB | -20.2 [-35.6, -4.8] (t p=0.0219, W p=0.125, 1/5 > 0) | negative |
| slimqfl - logistic_fl @ -40 dB | -25.4 [-26.6, -24.1] (t p=6.11e-07, W p=0.0625, 0/5 > 0) | negative |
| vanilla_qfl - logistic_fl @ -40 dB | -26.2 [-28.9, -23.6] (t p=1.06e-05, W p=0.0625, 0/5 > 0) | negative |
| slimqfl - vanilla_qfl @ -20 dB | +1.0 [-0.3, +2.3] (t p=0.11, W p=0.0625, 5/5 > 0) | tie |
| slimqfl - slimqfl_pole @ -20 dB | +23.5 [+19.8, +27.2] (t p=6.22e-05, W p=0.0625, 5/5 > 0) | positive |
| slimqfl - classical_fl @ -20 dB | -19.5 [-36.0, -2.9] (t p=0.0312, W p=0.125, 1/5 > 0) | negative |
| slimqfl - logistic_fl @ -20 dB | -25.3 [-27.0, -23.7] (t p=1.86e-06, W p=0.0625, 0/5 > 0) | negative |
| vanilla_qfl - logistic_fl @ -20 dB | -26.3 [-29.2, -23.4] (t p=1.49e-05, W p=0.0625, 0/5 > 0) | negative |
| robustness margin: (SlimQFL - Vanilla) drop | +0.1 [-0.5, +0.7] (t p=0.705, W p=0.625, 1/5 > 0) | tie |
| robustness margin: quantum slimming - classical slimming | +0.2 [-2.5, +2.8] (t p=0.874, W p=0.625, 1/5 > 0) | tie |

C1/C2 Phase 1 rule (tuned): criterion not met at the primary threshold.

## Paired comparisons, lr 0.01 (pp; 95 % CI; t and Wilcoxon p)

| Comparison | Difference | Class |
|---|---|---|
| slimqfl - vanilla_qfl @ -40 dB | +0.6 [-1.9, +3.1] (t p=0.533, W p=0.812, 2/5 > 0) | tie |
| slimqfl - slimqfl_pole @ -40 dB | +26.7 [+18.7, +34.8] (t p=0.000764, W p=0.0625, 5/5 > 0) | positive |
| slimqfl - classical_fl @ -40 dB | +1.0 [-22.2, +24.3] (t p=0.908, W p=0.812, 2/5 > 0) | tie |
| slimqfl - logistic_fl @ -40 dB | -22.0 [-24.6, -19.5] (t p=1.71e-05, W p=0.0625, 0/5 > 0) | negative |
| vanilla_qfl - logistic_fl @ -40 dB | -22.7 [-26.7, -18.6] (t p=9.75e-05, W p=0.0625, 0/5 > 0) | negative |
| slimqfl - vanilla_qfl @ -20 dB | +0.3 [-2.3, +2.9] (t p=0.756, W p=1, 3/5 > 0) | tie |
| slimqfl - slimqfl_pole @ -20 dB | +24.6 [+14.7, +34.5] (t p=0.00232, W p=0.0625, 5/5 > 0) | positive |
| slimqfl - classical_fl @ -20 dB | +12.1 [-5.8, +29.9] (t p=0.134, W p=0.188, 4/5 > 0) | inconclusive |
| slimqfl - logistic_fl @ -20 dB | -20.4 [-26.3, -14.6] (t p=0.000638, W p=0.0625, 0/5 > 0) | negative |
| vanilla_qfl - logistic_fl @ -20 dB | -20.7 [-27.7, -13.7] (t p=0.00118, W p=0.0625, 0/5 > 0) | negative |
| robustness margin: (SlimQFL - Vanilla) drop | -0.3 [-1.1, +0.5] (t p=0.354, W p=0.438, 1/5 > 0) | tie |
| robustness margin: quantum slimming - classical slimming | -4.1 [-8.5, +0.2] (t p=0.0578, W p=0.125, 1/5 > 0) | inconclusive |

C1/C2 Phase 1 rule (lr 0.01): criterion not met at the primary threshold.
