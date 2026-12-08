# SlimQFL reproduction: result tables (metric `last10_mean_test_accuracy`, mean +- sample std over seeds, %)

- `e1_main`: sweep status COMPLETED (90 planned runs)
- `a1_ideal`: sweep status COMPLETED (40 planned runs)
- `s1_sensitivity`: sweep status COMPLETED (50 planned runs)
- `s2_severe_outage`: sweep status COMPLETED (45 planned runs)
- `e1_std_encoding`: sweep status COMPLETED (105 planned runs)
- `fig7_scaling`: sweep status COMPLETED (60 planned runs)
- `e5_medical`: sweep status COMPLETED (60 planned runs)

## E1 (Fig. 6): mini-MNIST, u_whole 8, Algorithm-2 aggregation

| Method | -40 dB (paper) | -30 dB (paper) | -20 dB (paper) | drop -40 -> -20 |
|---|---:|---:|---:|---:|
| slimqfl | 60.3 +- 1.4 (75) | 60.2 +- 1.4 (65) | 58.2 +- 3.3 (52) | -2.1 [-4.6, +0.3] (t p=0.0739, W p=0.125, 1/5 > 0) |
| vanilla_qfl | 59.7 +- 3.0 (75) | 59.7 +- 3.0 (55) | 57.9 +- 4.3 (42) | -1.8 [-3.7, -0.0] (t p=0.05, W p=0.0625, 0/5 > 0) |
| slimqfl_pole | 33.6 +- 5.5 (42) | 33.6 +- 5.5 (39) | 33.6 +- 5.5 (35) | -0.0 [-0.0, +0.0] (t p=0.79, W p=0.688, 2/5 > 0) |
| classical_fl | 59.3 +- 19.2 (47) | 59.0 +- 19.2 (40) | 46.1 +- 15.2 (43) | -13.2 [-21.7, -4.6] (t p=0.013, W p=0.0625, 0/5 > 0) |
| classical_slimfl | 59.2 +- 19.3 | 59.1 +- 19.2 | 49.9 +- 15.7 | -9.3 [-16.5, -2.2] (t p=0.0224, W p=0.125, 0/5 > 0) |
| logistic_fl | 82.4 +- 1.3 | 82.2 +- 1.2 | 78.6 +- 4.3 | -3.8 [-7.8, +0.2] (t p=0.0583, W p=0.0625, 0/5 > 0) |

Paired differences (percentage points, 95 % t-interval, paired t-test, exact Wilcoxon):

- slimqfl - vanilla_qfl @ -40 dB: +0.6 [-1.9, +3.1] (t p=0.533, W p=0.812, 2/5 > 0)
- slimqfl - classical_fl @ -40 dB: +1.0 [-22.2, +24.3] (t p=0.908, W p=0.812, 2/5 > 0)
- vanilla_qfl - classical_fl @ -40 dB: +0.4 [-20.5, +21.3] (t p=0.959, W p=1, 2/5 > 0)
- vanilla_qfl - logistic_fl @ -40 dB: -22.7 [-26.7, -18.6] (t p=9.75e-05, W p=0.0625, 0/5 > 0)
- classical_slimfl - classical_fl @ -40 dB: -0.0 [-0.3, +0.2] (t p=0.67, W p=0.625, 1/5 > 0)
- slimqfl - slimqfl_pole @ -40 dB: +26.7 [+18.7, +34.8] (t p=0.000764, W p=0.0625, 5/5 > 0)
- slimqfl - vanilla_qfl @ -30 dB: +0.6 [-1.9, +3.0] (t p=0.562, W p=0.812, 2/5 > 0)
- slimqfl - classical_fl @ -30 dB: +1.3 [-21.9, +24.4] (t p=0.888, W p=1, 2/5 > 0)
- vanilla_qfl - classical_fl @ -30 dB: +0.7 [-20.2, +21.6] (t p=0.932, W p=1, 2/5 > 0)
- vanilla_qfl - logistic_fl @ -30 dB: -22.5 [-26.6, -18.4] (t p=0.000109, W p=0.0625, 0/5 > 0)
- classical_slimfl - classical_fl @ -30 dB: +0.1 [-0.1, +0.4] (t p=0.204, W p=0.375, 3/5 > 0)
- slimqfl - slimqfl_pole @ -30 dB: +26.7 [+18.7, +34.6] (t p=0.000748, W p=0.0625, 5/5 > 0)
- slimqfl - vanilla_qfl @ -20 dB: +0.3 [-2.3, +2.9] (t p=0.756, W p=1, 3/5 > 0)
- slimqfl - classical_fl @ -20 dB: +12.1 [-5.8, +29.9] (t p=0.134, W p=0.188, 4/5 > 0)
- vanilla_qfl - classical_fl @ -20 dB: +11.7 [-4.0, +27.5] (t p=0.108, W p=0.188, 4/5 > 0)
- vanilla_qfl - logistic_fl @ -20 dB: -20.7 [-27.7, -13.7] (t p=0.00118, W p=0.0625, 0/5 > 0)
- classical_slimfl - classical_fl @ -20 dB: +3.8 [-0.1, +7.6] (t p=0.0526, W p=0.0625, 5/5 > 0)
- slimqfl - slimqfl_pole @ -20 dB: +24.6 [+14.7, +34.5] (t p=0.00232, W p=0.0625, 5/5 > 0)
- robustness-margin difference, quantum slimming minus classical slimming: -4.1 [-8.5, +0.2] (t p=0.0578, W p=0.125, 1/5 > 0)

Reception (mean over seeds): fraction of rounds with a global update; fraction of messages received per group.

- slimqfl @ -40: updated 1.00; received angle 0.974, pole 1.000
- slimqfl @ -30: updated 1.00; received angle 0.773, pole 0.999
- slimqfl @ -20: updated 0.56; received angle 0.078, pole 0.992
- vanilla_qfl @ -40: updated 1.00; received angle 0.974
- vanilla_qfl @ -30: updated 1.00; received angle 0.773
- vanilla_qfl @ -20: updated 0.56; received angle 0.078
- slimqfl_pole @ -40: updated 1.00; received pole 1.000
- slimqfl_pole @ -30: updated 1.00; received pole 0.999
- slimqfl_pole @ -20: updated 1.00; received pole 0.992
- classical_fl @ -40: updated 1.00; received body 0.974, head 0.974
- classical_fl @ -30: updated 1.00; received body 0.773, head 0.773
- classical_fl @ -20: updated 0.56; received body 0.078, head 0.078
- classical_slimfl @ -40: updated 1.00; received body 0.974, head 1.000
- classical_slimfl @ -30: updated 1.00; received body 0.773, head 0.999
- classical_slimfl @ -20: updated 0.56; received body 0.078, head 0.992
- logistic_fl @ -40: updated 1.00; received head 0.974
- logistic_fl @ -30: updated 1.00; received head 0.773
- logistic_fl @ -20: updated 0.56; received head 0.078

Untrained QSNN (seeded init, round 0) test accuracy over all QSNN runs: 25.6 +- 3.5 %

## A1: ideal channel (every message received)

| Method | last-10 mean | final round |
|---|---:|---:|
| slimqfl | 60.3 +- 1.4 | 60.3 +- 1.4 |
| vanilla_qfl | 59.7 +- 3.0 | 59.7 +- 2.9 |
| vanilla_qfl_2l | 60.2 +- 2.4 | 60.3 +- 2.4 |
| slimqfl_joint | 60.9 +- 1.0 | 60.9 +- 1.0 |
| slimqfl_pole | 33.6 +- 5.5 | 33.6 +- 5.5 |
| classical_fl | 59.3 +- 19.2 | 59.4 +- 19.3 |
| classical_slimfl | 59.2 +- 19.3 | 59.4 +- 19.3 |
| logistic_fl | 82.3 +- 1.3 | 82.4 +- 1.2 |

- slimqfl - vanilla_qfl (ideal): +0.7 [-1.8, +3.1] (t p=0.5, W p=1, 2/5 > 0)
- slimqfl - vanilla_qfl_2l (ideal): +0.1 [-2.0, +2.2] (t p=0.93, W p=0.812, 2/5 > 0)
- slimqfl - slimqfl_joint (ideal): -0.6 [-1.8, +0.6] (t p=0.241, W p=0.312, 1/5 > 0)
- vanilla_qfl_2l - vanilla_qfl (ideal): +0.6 [-0.5, +1.7] (t p=0.21, W p=0.312, 3/5 > 0)
- slimqfl - classical_fl (ideal): +1.0 [-22.2, +24.3] (t p=0.907, W p=0.812, 2/5 > 0)
- slimqfl - logistic_fl (ideal): -22.0 [-24.6, -19.5] (t p=1.76e-05, W p=0.0625, 0/5 > 0)

## S1: threshold and aggregation sensitivity

| Setting | SlimQFL | Vanilla QFL | SlimQFL - Vanilla (paired) |
|---|---:|---:|---|
| u_whole 6, -30 dB | 60.3 +- 1.4 | 59.6 +- 3.0 | +0.7 [-1.8, +3.2] (t p=0.504, W p=1, 2/5 > 0) |
| u_whole 6, -20 dB | 60.2 +- 1.3 | 59.5 +- 2.8 | +0.7 [-1.8, +3.2] (t p=0.484, W p=0.625, 1/5 > 0) |
| u_whole 8, -30 dB | 60.2 +- 1.4 | 59.7 +- 3.0 | +0.6 [-1.9, +3.0] (t p=0.562, W p=0.812, 2/5 > 0) |
| u_whole 8, -20 dB | 58.2 +- 3.3 | 57.9 +- 4.3 | +0.3 [-2.3, +2.9] (t p=0.756, W p=1, 3/5 > 0) |
| u_whole 10, -30 dB | 60.2 +- 1.6 | 59.6 +- 2.8 | +0.6 [-1.6, +2.8] (t p=0.501, W p=1, 3/5 > 0) |
| u_whole 10, -20 dB | 25.6 +- 3.9 | 25.6 +- 3.9 | +0.0 [+0.0, +0.0] (t p=nan, W p=nan, 0/5 > 0) |

- SlimQFL per-group aggregation @ -30 dB: 60.2 +- 1.4; minus Algorithm 2: +0.0 [+0.0, +0.0] (t p=nan, W p=nan, 0/5 > 0); minus Vanilla QFL: +0.6 [-1.9, +3.0] (t p=0.562, W p=0.812, 2/5 > 0)
- SlimQFL per-group aggregation @ -20 dB: 58.4 +- 3.0; minus Algorithm 2: +0.2 [-1.0, +1.5] (t p=0.666, W p=1, 2/5 > 0); minus Vanilla QFL: +0.5 [-3.3, +4.3] (t p=0.723, W p=1, 2/5 > 0)

## S2: severe outage at -20 dB (plan amendment, gap diagnosis H2)

| u_whole | Vanilla QFL | SlimQFL (Algorithm 2) | SlimQFL (per group) | per group - Vanilla (paired) | Algorithm 2 - Vanilla (paired) |
|---|---:|---:|---:|---|---|
| 9 | 38.1 +- 5.6 | 39.4 +- 6.6 | 44.8 +- 6.0 | +6.8 [+0.8, +12.7] (t p=0.0338, W p=0.125, 4/5 > 0) | +1.4 [-0.4, +3.1] (t p=0.0928, W p=0.125, 4/5 > 0) |
| 9.5 | 27.4 +- 5.0 | 27.6 +- 5.2 | 34.5 +- 4.8 | +7.0 [-0.7, +14.7] (t p=0.0648, W p=0.0625, 5/5 > 0) | +0.2 [-0.1, +0.4] (t p=0.104, W p=0.125, 4/5 > 0) |
| 10 | 25.6 +- 3.9 | 25.6 +- 3.9 | 33.6 +- 5.5 | +7.9 [-0.6, +16.5] (t p=0.0605, W p=0.0625, 5/5 > 0) | +0.0 [+0.0, +0.0] (t p=nan, W p=nan, 0/5 > 0) |

Reference: SlimQFL-Pole at -20 dB (E1) 33.6 +- 5.5; untrained QSNN floor in the E1 section.

## E1 with standardised encoding (plan amendment, gap diagnosis G1)

`dataset.feature_scaling = mnist_standardise`; otherwise as E1.

| Method | -40 dB (paper) | -30 dB (paper) | -20 dB (paper) | minus unit encoding @ -40 dB (paired) |
|---|---:|---:|---:|---|
| slimqfl | 65.6 +- 2.0 (75) | 65.6 +- 1.9 (65) | 63.6 +- 3.0 (52) | +5.3 [+3.6, +7.0] (t p=0.00102, W p=0.0625, 5/5 > 0) |
| vanilla_qfl | 65.4 +- 2.1 (75) | 65.4 +- 1.9 (55) | 63.6 +- 2.2 (42) | +5.7 [+4.1, +7.4] (t p=0.000624, W p=0.0625, 5/5 > 0) |
| slimqfl_pole | 28.4 +- 12.8 (42) | 28.4 +- 12.8 (39) | 28.4 +- 12.8 (35) | -5.1 [-22.6, +12.3] (t p=0.459, W p=0.625, 1/5 > 0) |
| classical_fl | 55.8 +- 19.8 (47) | 55.5 +- 19.6 (40) | 47.1 +- 16.6 (43) | -3.4 [-13.7, +6.8] (t p=0.404, W p=0.625, 1/5 > 0) |
| classical_slimfl | 55.8 +- 19.8 | 55.6 +- 19.7 | 49.9 +- 16.4 | -3.5 [-13.7, +6.8] (t p=0.402, W p=0.625, 1/5 > 0) |
| logistic_fl | 80.7 +- 1.5 | 80.5 +- 1.5 | 77.7 +- 3.5 | -1.7 [-2.2, -1.2] (t p=0.00071, W p=0.0625, 0/5 > 0) |

- slimqfl - vanilla_qfl @ -40 dB: +0.2 [-0.7, +1.0] (t p=0.586, W p=0.812, 3/5 > 0)
- slimqfl - classical_fl @ -40 dB: +9.8 [-13.1, +32.7] (t p=0.301, W p=0.438, 3/5 > 0)
- vanilla_qfl - logistic_fl @ -40 dB: -15.3 [-17.8, -12.7] (t p=7.59e-05, W p=0.0625, 0/5 > 0)
- classical_slimfl - classical_fl @ -40 dB: -0.1 [-0.3, +0.2] (t p=0.554, W p=1, 2/5 > 0)
- slimqfl - vanilla_qfl @ -30 dB: +0.3 [-0.6, +1.1] (t p=0.456, W p=0.438, 4/5 > 0)
- slimqfl - classical_fl @ -30 dB: +10.1 [-12.7, +32.9] (t p=0.287, W p=0.438, 3/5 > 0)
- vanilla_qfl - logistic_fl @ -30 dB: -15.1 [-17.5, -12.8] (t p=5.83e-05, W p=0.0625, 0/5 > 0)
- classical_slimfl - classical_fl @ -30 dB: +0.1 [-0.2, +0.4] (t p=0.495, W p=0.625, 2/5 > 0)
- slimqfl - vanilla_qfl @ -20 dB: +0.0 [-1.8, +1.8] (t p=0.99, W p=0.812, 3/5 > 0)
- slimqfl - classical_fl @ -20 dB: +16.5 [-2.5, +35.5] (t p=0.0737, W p=0.125, 4/5 > 0)
- vanilla_qfl - logistic_fl @ -20 dB: -14.1 [-19.3, -8.9] (t p=0.00164, W p=0.0625, 0/5 > 0)
- classical_slimfl - classical_fl @ -20 dB: +2.8 [+0.5, +5.1] (t p=0.0289, W p=0.0625, 5/5 > 0)

- u_whole 9, -20 dB: Vanilla 37.0 +- 10.8; SlimQFL Algorithm 2 38.1 +- 10.7; SlimQFL per group 51.5 +- 4.0
- per group - Vanilla: +14.5 [+0.2, +28.9] (t p=0.0483, W p=0.0625, 5/5 > 0)
- Algorithm 2 - Vanilla: +1.1 [-0.4, +2.5] (t p=0.113, W p=0.0625, 5/5 > 0)

## E2-E4 (Fig. 7): SlimQFL at -20 dB

| federated.num_devices | ours | paper (~epoch 200) |
|---|---:|---:|
| 2 | 47.1 +- 6.4 | 52 |
| 5 | 55.8 +- 4.6 | 63 |
| 10 | 58.2 +- 3.3 | 72 |
| 20 | 59.6 +- 2.7 | 82 |

| training.local_iterations | ours | paper (~epoch 200) |
|---|---:|---:|
| 2 | 46.6 +- 6.0 | 47 |
| 5 | 55.3 +- 5.5 | 42 |
| 10 | 58.2 +- 3.3 | 55 |
| 20 | 60.1 +- 1.4 | 72 |

| training.batch_size | ours | paper (~epoch 200) |
|---|---:|---:|
| 4 | 60.6 +- 1.6 | 72 |
| 8 | 60.4 +- 1.4 | 80 |
| 16 | 60.1 +- 1.4 | 63 |
| 32 | 58.2 +- 3.3 | 75 |

## E5 (Tables 4-6): Medical MNIST AbdomenCT vs HeadCT

| Method | -40 dB (paper) | -30 dB (paper) | -20 dB (paper) |
|---|---:|---:|---:|
| slimqfl | 100.0 +- 0.0 (97.10) | 100.0 +- 0.0 (97.20) | 100.0 +- 0.0 (97.08) |
| slimqfl_pole | 91.3 +- 8.5 (96.03) | 91.3 +- 8.5 (96.31) | 91.3 +- 8.5 (87.01) |
| vanilla_qfl | 100.0 +- 0.0 (97.05) | 100.0 +- 0.0 (97.06) | 100.0 +- 0.0 (97.00) |
| classical_fl | 100.0 +- 0.0 (99.98) | 100.0 +- 0.0 (99.97) | 100.0 +- 0.0 (99.97) |

