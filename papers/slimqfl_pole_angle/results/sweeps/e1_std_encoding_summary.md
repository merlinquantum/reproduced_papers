Sweep `e1_std_encoding`: COMPLETE SWEEP (105/105 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed, tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| e1_slimqfl_original channel.noise_power_db=-40.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.6561 | 0.0203 | 0.6566 | 0.0198 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-30.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.6563 | 0.0192 | 0.6563 | 0.0198 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.6361 | 0.0298 | 0.6345 | 0.0282 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-40.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.6543 | 0.0215 | 0.6548 | 0.0218 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-30.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.6537 | 0.0188 | 0.6543 | 0.0201 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.6361 | 0.0218 | 0.6335 | 0.0205 | COMPLETE |
| e1_slimqfl_pole_original channel.noise_power_db=-40.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.2843 | 0.1280 | 0.2902 | 0.1267 | COMPLETE |
| e1_slimqfl_pole_original channel.noise_power_db=-30.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.2843 | 0.1280 | 0.2903 | 0.1267 | COMPLETE |
| e1_slimqfl_pole_original channel.noise_power_db=-20.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.2844 | 0.1279 | 0.2903 | 0.1264 | COMPLETE |
| e1_classical_fl_classical channel.noise_power_db=-40.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.5584 | 0.1977 | 0.5604 | 0.1993 | COMPLETE |
| e1_classical_fl_classical channel.noise_power_db=-30.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.5554 | 0.1962 | 0.5605 | 0.1987 | COMPLETE |
| e1_classical_fl_classical channel.noise_power_db=-20.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.4714 | 0.1659 | 0.4907 | 0.1790 | COMPLETE |
| e1_classical_slimfl_classical channel.noise_power_db=-40.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.5579 | 0.1976 | 0.5593 | 0.1988 | COMPLETE |
| e1_classical_slimfl_classical channel.noise_power_db=-30.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.5562 | 0.1969 | 0.5599 | 0.1987 | COMPLETE |
| e1_classical_slimfl_classical channel.noise_power_db=-20.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.4991 | 0.1636 | 0.5029 | 0.1688 | COMPLETE |
| e1_logistic_fl_classical channel.noise_power_db=-40.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.8068 | 0.0153 | 0.8075 | 0.0150 | COMPLETE |
| e1_logistic_fl_classical channel.noise_power_db=-30.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.8048 | 0.0152 | 0.8063 | 0.0140 | COMPLETE |
| e1_logistic_fl_classical channel.noise_power_db=-20.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.7770 | 0.0346 | 0.7774 | 0.0319 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 channel.u_whole=9.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.3702 | 0.1084 | 0.3720 | 0.1058 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=9.0 dataset.feature_scaling=mnist_standardise | 5 | 5 | 0.3808 | 0.1068 | 0.3827 | 0.1038 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=9.0 dataset.feature_scaling=mnist_standardise federated.aggregation=per_group | 5 | 5 | 0.5155 | 0.0399 | 0.5169 | 0.0395 | COMPLETE |

