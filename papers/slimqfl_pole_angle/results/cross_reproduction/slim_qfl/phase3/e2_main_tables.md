# e2_main: COMPLETE SWEEP (12/12 runs)

Endpoint = mean test accuracy over rounds 191-200; mean +- sample std over seeds.

| Method | Setting | n / expected | Mean | Std | Paper (figure reading) | Whole rate | Pole rate |
|---|---|---|---:|---:|---:|---:|---:|
| slimqfl | federated.num_devices=2 | 3 / 3 | 0.6602 | 0.0430 | 0.52 | 0.9658 | 1.0000 |
| slimqfl | federated.num_devices=5 | 3 / 3 | 0.6839 | 0.0283 | 0.64 | 0.9703 | 1.0000 |
| slimqfl | federated.num_devices=10 | 3 / 3 | 0.6851 | 0.0341 | 0.71 | 0.9702 | 0.9998 |
| slimqfl | federated.num_devices=20 | 3 / 3 | 0.6992 | 0.0183 | 0.82 | 0.9702 | 0.9997 |

Paired differences (same seed; 95 % t-CI; paired t-test p):

| Comparison | Setting | n | Mean diff | 95 % CI | p |
|---|---|---:|---:|---|---:|
| federated.num_devices last - first | 20 vs 2 | 3 | 0.0389 | [-0.0362, 0.1141] | 0.1555 |
| federated.num_devices pairwise | 2 vs 5 | 3 | -0.0237 | [-0.0608, 0.0134] | 0.1112 |
| federated.num_devices pairwise | 2 vs 10 | 3 | -0.0249 | [-0.0615, 0.0118] | 0.1001 |
| federated.num_devices pairwise | 2 vs 20 | 3 | -0.0389 | [-0.1141, 0.0362] | 0.1555 |
| federated.num_devices pairwise | 5 vs 10 | 3 | -0.0012 | [-0.0343, 0.0319] | 0.8886 |
| federated.num_devices pairwise | 5 vs 20 | 3 | -0.0153 | [-0.0620, 0.0314] | 0.2945 |
| federated.num_devices pairwise | 10 vs 20 | 3 | -0.0141 | [-0.0581, 0.0300] | 0.3028 |

Scaling over federated.num_devices: monotone increasing means = True; max |mean gap| = 0.0389; mean seed std = 0.0309.
