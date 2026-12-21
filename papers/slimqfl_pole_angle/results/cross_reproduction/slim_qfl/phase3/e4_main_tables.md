# e4_main: COMPLETE SWEEP (12/12 runs)

Endpoint = mean test accuracy over rounds 191-200; mean +- sample std over seeds.

| Method | Setting | n / expected | Mean | Std | Paper (figure reading) | Whole rate | Pole rate |
|---|---|---|---:|---:|---:|---:|---:|
| slimqfl | training.batch_size=4 | 3 / 3 | 0.7349 | 0.0260 | 0.72 | 0.9702 | 0.9998 |
| slimqfl | training.batch_size=8 | 3 / 3 | 0.7279 | 0.0102 | 0.80 | 0.9702 | 0.9998 |
| slimqfl | training.batch_size=16 | 3 / 3 | 0.7050 | 0.0211 | 0.63 | 0.9702 | 0.9998 |
| slimqfl | training.batch_size=32 | 3 / 3 | 0.6851 | 0.0341 | 0.75 | 0.9702 | 0.9998 |

Paired differences (same seed; 95 % t-CI; paired t-test p):

| Comparison | Setting | n | Mean diff | 95 % CI | p |
|---|---|---:|---:|---|---:|
| training.batch_size last - first | 32 vs 4 | 3 | -0.0499 | [-0.1107, 0.0110] | 0.0719 |
| training.batch_size pairwise | 4 vs 8 | 3 | 0.0071 | [-0.0323, 0.0465] | 0.5200 |
| training.batch_size pairwise | 4 vs 16 | 3 | 0.0300 | [0.0108, 0.0491] | 0.0214 |
| training.batch_size pairwise | 4 vs 32 | 3 | 0.0499 | [-0.0110, 0.1107] | 0.0719 |
| training.batch_size pairwise | 8 vs 16 | 3 | 0.0229 | [-0.0053, 0.0510] | 0.0729 |
| training.batch_size pairwise | 8 vs 32 | 3 | 0.0428 | [-0.0256, 0.1111] | 0.1148 |
| training.batch_size pairwise | 16 vs 32 | 3 | 0.0199 | [-0.0283, 0.0681] | 0.2175 |

Scaling over training.batch_size: monotone increasing means = False; max |mean gap| = 0.0499; mean seed std = 0.0229.
