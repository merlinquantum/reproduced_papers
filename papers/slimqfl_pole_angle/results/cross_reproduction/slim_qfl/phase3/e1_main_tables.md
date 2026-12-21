# e1_main: COMPLETE SWEEP (75/75 runs)

Endpoint = mean test accuracy over rounds 191-200; mean +- sample std over seeds.

| Method | Setting | n / expected | Mean | Std | Paper (figure reading) | Whole rate | Pole rate |
|---|---|---|---:|---:|---:|---:|---:|
| slimqfl | channel.noise_power_db=-40.0 | 5 / 5 | 0.6905 | 0.0526 | 0.76 | 0.9729 | 0.9998 |
| slimqfl | channel.noise_power_db=-30.0 | 5 / 5 | 0.6872 | 0.0524 | 0.64 | 0.7701 | 0.9988 |
| slimqfl | channel.noise_power_db=-20.0 | 5 / 5 | 0.6348 | 0.0377 | 0.53 | 0.0807 | 0.9920 |
| slimqfl_pole | channel.noise_power_db=-40.0 | 5 / 5 | 0.4099 | 0.0724 | 0.42 | 0.0000 | 0.9998 |
| slimqfl_pole | channel.noise_power_db=-30.0 | 5 / 5 | 0.4099 | 0.0724 | 0.38 | 0.0000 | 0.9988 |
| slimqfl_pole | channel.noise_power_db=-20.0 | 5 / 5 | 0.4099 | 0.0724 | 0.35 | 0.0000 | 0.9920 |
| vanilla_qfl | channel.noise_power_db=-40.0 | 5 / 5 | 0.6836 | 0.0333 | 0.76 | 0.9729 | 0.9729 |
| vanilla_qfl | channel.noise_power_db=-30.0 | 5 / 5 | 0.6808 | 0.0319 | 0.55 | 0.7701 | 0.7701 |
| vanilla_qfl | channel.noise_power_db=-20.0 | 5 / 5 | 0.6323 | 0.0254 | 0.42 | 0.0807 | 0.0807 |
| classical_mlp3 | channel.noise_power_db=-40.0 | 5 / 5 | 0.6358 | 0.1487 | 0.46 | 0.9729 | 0.9729 |
| classical_mlp3 | channel.noise_power_db=-30.0 | 5 / 5 | 0.6341 | 0.1525 | 0.40 | 0.7701 | 0.7701 |
| classical_mlp3 | channel.noise_power_db=-20.0 | 5 / 5 | 0.5048 | 0.1698 | 0.43 | 0.0807 | 0.0807 |
| classical_mlp2 | channel.noise_power_db=-40.0 | 5 / 5 | 0.4826 | 0.1519 | 0.46 | 0.9729 | 0.9729 |
| classical_mlp2 | channel.noise_power_db=-30.0 | 5 / 5 | 0.4975 | 0.1423 | 0.40 | 0.7701 | 0.7701 |
| classical_mlp2 | channel.noise_power_db=-20.0 | 5 / 5 | 0.3940 | 0.1492 | 0.43 | 0.0807 | 0.0807 |

Paired differences (same seed; 95 % t-CI; paired t-test p):

| Comparison | Setting | n | Mean diff | 95 % CI | p |
|---|---|---:|---:|---|---:|
| slimqfl - slimqfl_pole | sigma^2=-20.0 dB | 5 | 0.2249 | [0.1274, 0.3223] | 0.0030 |
| slimqfl - slimqfl_pole | sigma^2=-30.0 dB | 5 | 0.2773 | [0.1535, 0.4011] | 0.0034 |
| slimqfl - slimqfl_pole | sigma^2=-40.0 dB | 5 | 0.2806 | [0.1569, 0.4044] | 0.0033 |
| slimqfl - slimqfl_pole | average over channels | 5 | 0.2609 | [0.1462, 0.3756] | 0.0032 |
| slimqfl - vanilla_qfl | sigma^2=-20.0 dB | 5 | 0.0024 | [-0.0225, 0.0274] | 0.7991 |
| slimqfl - vanilla_qfl | sigma^2=-30.0 dB | 5 | 0.0064 | [-0.0258, 0.0387] | 0.6091 |
| slimqfl - vanilla_qfl | sigma^2=-40.0 dB | 5 | 0.0070 | [-0.0228, 0.0367] | 0.5520 |
| slimqfl - vanilla_qfl | average over channels | 5 | 0.0053 | [-0.0229, 0.0334] | 0.6302 |
| slimqfl - classical_mlp3 | sigma^2=-20.0 dB | 5 | 0.1299 | [-0.0634, 0.3233] | 0.1354 |
| slimqfl - classical_mlp3 | sigma^2=-30.0 dB | 5 | 0.0531 | [-0.1252, 0.2314] | 0.4547 |
| slimqfl - classical_mlp3 | sigma^2=-40.0 dB | 5 | 0.0547 | [-0.1206, 0.2300] | 0.4352 |
| slimqfl - classical_mlp3 | average over channels | 5 | 0.0793 | [-0.0989, 0.2574] | 0.2843 |
| slimqfl - classical_mlp2 | sigma^2=-20.0 dB | 5 | 0.2408 | [0.0564, 0.4252] | 0.0222 |
| slimqfl - classical_mlp2 | sigma^2=-30.0 dB | 5 | 0.1898 | [0.0445, 0.3351] | 0.0222 |
| slimqfl - classical_mlp2 | sigma^2=-40.0 dB | 5 | 0.2079 | [0.0437, 0.3722] | 0.0246 |
| slimqfl - classical_mlp2 | average over channels | 5 | 0.2128 | [0.0596, 0.3660] | 0.0182 |
| vanilla_qfl - classical_mlp3 | sigma^2=-20.0 dB | 5 | 0.1275 | [-0.0771, 0.3321] | 0.1586 |
| vanilla_qfl - classical_mlp3 | sigma^2=-30.0 dB | 5 | 0.0467 | [-0.1467, 0.2400] | 0.5394 |
| vanilla_qfl - classical_mlp3 | sigma^2=-40.0 dB | 5 | 0.0477 | [-0.1403, 0.2358] | 0.5198 |
| vanilla_qfl - classical_mlp3 | average over channels | 5 | 0.0740 | [-0.1176, 0.2655] | 0.3441 |
| slimqfl: -40 dB minus -20 dB | drop | 5 | 0.0557 | [0.0228, 0.0886] | 0.0093 |
| slimqfl_pole: -40 dB minus -20 dB | drop | 5 | -0.0000 | [-0.0001, 0.0001] | 0.9156 |
| vanilla_qfl: -40 dB minus -20 dB | drop | 5 | 0.0512 | [0.0213, 0.0812] | 0.0090 |
| classical_mlp3: -40 dB minus -20 dB | drop | 5 | 0.1310 | [0.0584, 0.2036] | 0.0074 |
| classical_mlp2: -40 dB minus -20 dB | drop | 5 | 0.0886 | [-0.0170, 0.1942] | 0.0803 |
