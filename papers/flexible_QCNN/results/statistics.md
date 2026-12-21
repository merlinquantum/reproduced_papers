## C2 - Table III, exact QCNNFS (= linear CPNN) vs paper

| Pair | Stride | Ours, 128-image subsets (mean, 95 % CI, 5 seeds) | Ours, full test pair | Paper (95 % Wilson CI, n = 128) | Diff. (pp) | CIs overlap |
|---|---|---|---|---|---:|---|
| 3-6 | (1, 1) | 97.81 [96.55, 99.08] | 98.23 | 92.97 [87.18, 96.26] | +4.84 | no |
| 3-6 | (1, 2) | 96.09 [93.72, 98.47] | 97.13 | 89.84 [83.39, 93.97] | +6.25 | yes |
| 3-6 | (2, 1) | 97.34 [95.72, 98.97] | 96.78 | 89.84 [83.39, 93.97] | +7.50 | no |
| 6-9 | (1, 1) | 93.44 [88.28, 98.60] | 93.05 | 89.06 [82.47, 93.37] | +4.38 | yes |
| 6-9 | (1, 2) | 81.25 [76.91, 85.59] | 80.01 | 88.28 [81.56, 92.77] | -7.03 | yes |
| 6-9 | (2, 1) | 97.50 [95.91, 99.09] | 97.87 | 96.88 [92.25, 98.78] | +0.62 | yes |

## C3 - stride effect, paired over seeds (exact model)

| Split | Pair | Comparison | Mean diff. (pp) | 95 % CI (pp) | Excludes 0 |
|---|---|---|---:|---|---|
| test_subset | 6-9 | 1-1 minus 1-2 | +12.19 | [+7.21, +17.16] | yes |
| test_subset | 6-9 | 1-1 minus 2-1 | -4.06 | [-7.97, -0.16] | yes |
| test_subset | 6-9 | 1-2 minus 2-1 | -16.25 | [-20.33, -12.17] | yes |
| test_subset | 3-6 | 1-1 minus 1-2 | +1.72 | [+0.28, +3.16] | yes |
| test_subset | 3-6 | 1-1 minus 2-1 | +0.47 | [-1.15, +2.09] | no |
| test_subset | 3-6 | 1-2 minus 2-1 | -1.25 | [-2.87, +0.37] | no |
| test | 6-9 | 1-1 minus 1-2 | +13.04 | [+12.50, +13.57] | yes |
| test | 6-9 | 1-1 minus 2-1 | -4.83 | [-5.43, -4.23] | yes |
| test | 6-9 | 1-2 minus 2-1 | -17.86 | [-17.96, -17.77] | yes |
| test | 3-6 | 1-1 minus 1-2 | +1.10 | [+0.93, +1.26] | yes |
| test | 3-6 | 1-1 minus 2-1 | +1.45 | [+1.32, +1.58] | yes |
| test | 3-6 | 1-2 minus 2-1 | +0.36 | [+0.21, +0.50] | yes |

## C6 - Fig. 6 stability (mean +- std over seeds)

| Pair | Model | Activation | Val log-loss roughness, epochs 51-150 | Final val - train loss |
|---|---|---|---|---|
| 3-6 | ccnn | leaky_relu | 0.0904 +- 0.0630 | +0.0082 +- 0.0022 |
| 3-6 | ccnn | none | 0.0218 +- 0.0053 | +0.0049 +- 0.0005 |
| 3-6 | cpnn | leaky_relu | 0.1310 +- 0.0812 | +0.0081 +- 0.0065 |
| 3-6 | cpnn | none | 0.0988 +- 0.1197 | +0.0076 +- 0.0017 |
| 6-9 | ccnn | leaky_relu | 0.0308 +- 0.0291 | -0.0068 +- 0.0015 |
| 6-9 | ccnn | none | 0.0501 +- 0.0852 | -0.0053 +- 0.0028 |
| 6-9 | cpnn | leaky_relu | 0.0632 +- 0.0518 | +0.0045 +- 0.0084 |
| 6-9 | cpnn | none | 0.0758 +- 0.1013 | -0.0046 +- 0.0049 |
