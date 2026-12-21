# s1_main: COMPLETE SWEEP (24/24 runs)

Endpoint = mean test accuracy over rounds 191-200; mean +- sample std over seeds.

| Method | Setting | n / expected | Mean | Std | Paper (figure reading) | Whole rate | Pole rate |
|---|---|---|---:|---:|---:|---:|---:|
| slimqfl | channel.threshold_whole=6.0 channel.noise_power_db=-30.0 | 3 / 3 | 0.6837 | 0.0327 | - | 0.9382 | 0.9985 |
| slimqfl | channel.threshold_whole=6.0 channel.noise_power_db=-20.0 | 3 / 3 | 0.6811 | 0.0371 | - | 0.5350 | 0.9920 |
| slimqfl | channel.threshold_whole=10.0 channel.noise_power_db=-30.0 | 3 / 3 | 0.6826 | 0.0422 | - | 0.3632 | 0.9985 |
| slimqfl | channel.threshold_whole=10.0 channel.noise_power_db=-20.0 | 3 / 3 | 0.4169 | 0.0777 | - | 0.0000 | 0.9920 |
| vanilla_qfl | channel.threshold_whole=6.0 channel.noise_power_db=-30.0 | 3 / 3 | 0.6831 | 0.0298 | - | 0.9382 | 0.9382 |
| vanilla_qfl | channel.threshold_whole=6.0 channel.noise_power_db=-20.0 | 3 / 3 | 0.6748 | 0.0301 | - | 0.5350 | 0.5350 |
| vanilla_qfl | channel.threshold_whole=10.0 channel.noise_power_db=-30.0 | 3 / 3 | 0.6710 | 0.0319 | - | 0.3632 | 0.3632 |
| vanilla_qfl | channel.threshold_whole=10.0 channel.noise_power_db=-20.0 | 3 / 3 | 0.2950 | 0.1531 | - | 0.0000 | 0.0000 |
| slimqfl | channel.threshold_whole=8.0 channel.noise_power_db=-30.0 | 5 / 5 | 0.6872 | 0.0524 | - | 0.7701 | 0.9988 |
| slimqfl | channel.threshold_whole=8.0 channel.noise_power_db=-20.0 | 5 / 5 | 0.6348 | 0.0377 | - | 0.0807 | 0.9920 |
| vanilla_qfl | channel.threshold_whole=8.0 channel.noise_power_db=-30.0 | 5 / 5 | 0.6808 | 0.0319 | - | 0.7701 | 0.7701 |
| vanilla_qfl | channel.threshold_whole=8.0 channel.noise_power_db=-20.0 | 5 / 5 | 0.6323 | 0.0254 | - | 0.0807 | 0.0807 |

Paired differences (same seed; 95 % t-CI; paired t-test p):

| Comparison | Setting | n | Mean diff | 95 % CI | p |
|---|---|---:|---:|---|---:|
| slimqfl - vanilla_qfl | channel.threshold_whole=6.0 channel.noise_power_db=-30.0 | 3 | 0.0005 | [-0.0325, 0.0336] | 0.9499 |
| slimqfl - vanilla_qfl | channel.threshold_whole=6.0 channel.noise_power_db=-20.0 | 3 | 0.0062 | [-0.0298, 0.0423] | 0.5340 |
| slimqfl - vanilla_qfl | channel.threshold_whole=8.0 channel.noise_power_db=-30.0 | 5 | 0.0064 | [-0.0258, 0.0387] | 0.6091 |
| slimqfl - vanilla_qfl | channel.threshold_whole=8.0 channel.noise_power_db=-20.0 | 5 | 0.0024 | [-0.0225, 0.0274] | 0.7991 |
| slimqfl - vanilla_qfl | channel.threshold_whole=10.0 channel.noise_power_db=-30.0 | 3 | 0.0116 | [-0.0147, 0.0379] | 0.1991 |
| slimqfl - vanilla_qfl | channel.threshold_whole=10.0 channel.noise_power_db=-20.0 | 3 | 0.1219 | [-0.1249, 0.3686] | 0.1675 |
