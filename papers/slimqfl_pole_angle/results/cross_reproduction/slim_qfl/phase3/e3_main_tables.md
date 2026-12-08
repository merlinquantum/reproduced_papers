# e3_main: COMPLETE SWEEP (12/12 runs)

Endpoint = mean test accuracy over rounds 191-200; mean +- sample std over seeds.

| Method | Setting | n / expected | Mean | Std | Paper (figure reading) | Whole rate | Pole rate |
|---|---|---|---:|---:|---:|---:|---:|
| slimqfl | training.local_iterations=2 | 3 / 3 | 0.5268 | 0.0876 | 0.47 | 0.9702 | 0.9998 |
| slimqfl | training.local_iterations=5 | 3 / 3 | 0.6267 | 0.0540 | 0.42 | 0.9702 | 0.9998 |
| slimqfl | training.local_iterations=10 | 3 / 3 | 0.6851 | 0.0341 | 0.55 | 0.9702 | 0.9998 |
| slimqfl | training.local_iterations=20 | 3 / 3 | 0.7047 | 0.0211 | 0.70 | 0.9702 | 0.9998 |

Paired differences (same seed; 95 % t-CI; paired t-test p):

| Comparison | Setting | n | Mean diff | 95 % CI | p |
|---|---|---:|---:|---|---:|
| training.local_iterations last - first | 20 vs 2 | 3 | 0.1779 | [-0.0540, 0.4098] | 0.0808 |
| training.local_iterations pairwise | 2 vs 5 | 3 | -0.0999 | [-0.1974, -0.0024] | 0.0478 |
| training.local_iterations pairwise | 2 vs 10 | 3 | -0.1583 | [-0.3594, 0.0428] | 0.0772 |
| training.local_iterations pairwise | 2 vs 20 | 3 | -0.1779 | [-0.4098, 0.0540] | 0.0808 |
| training.local_iterations pairwise | 5 vs 10 | 3 | -0.0584 | [-0.1620, 0.0452] | 0.1362 |
| training.local_iterations pairwise | 5 vs 20 | 3 | -0.0780 | [-0.2154, 0.0594] | 0.1345 |
| training.local_iterations pairwise | 10 vs 20 | 3 | -0.0196 | [-0.0683, 0.0291] | 0.2253 |

Scaling over training.local_iterations: monotone increasing means = True; max |mean gap| = 0.1779; mean seed std = 0.0492.
