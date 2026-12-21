# a1_main: COMPLETE SWEEP (15/15 runs)

Endpoint = mean test accuracy over rounds 191-200; mean +- sample std over seeds.

| Method | Setting | n / expected | Mean | Std | Paper (figure reading) | Whole rate | Pole rate |
|---|---|---|---:|---:|---:|---:|---:|
| slimqfl | - | 5 / 5 | 0.6911 | 0.0538 | - | 1.0000 | 1.0000 |
| vanilla_qfl | - | 5 / 5 | 0.6827 | 0.0336 | - | 1.0000 | 1.0000 |
| joint_qfl | - | 5 / 5 | 0.6922 | 0.0538 | - | 1.0000 | 1.0000 |

Paired differences (same seed; 95 % t-CI; paired t-test p):

| Comparison | Setting | n | Mean diff | 95 % CI | p |
|---|---|---:|---:|---|---:|
| slimqfl - vanilla_qfl | all | 5 | 0.0084 | [-0.0196, 0.0365] | 0.4501 |
| joint_qfl - vanilla_qfl | all | 5 | 0.0095 | [-0.0178, 0.0369] | 0.3885 |
| slimqfl - joint_qfl | all | 5 | -0.0011 | [-0.0031, 0.0009] | 0.2112 |
