Sweep `s1_sensitivity`: COMPLETE SWEEP (50/50 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed, tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| e1_slimqfl_original channel.noise_power_db=-30.0 channel.u_whole=6.0 | 5 | 5 | 0.6030 | 0.0139 | 0.6038 | 0.0135 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=6.0 | 5 | 5 | 0.6025 | 0.0129 | 0.6017 | 0.0141 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-30.0 channel.u_whole=10.0 | 5 | 5 | 0.6022 | 0.0157 | 0.6005 | 0.0192 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=10.0 | 5 | 5 | 0.2563 | 0.0385 | 0.2563 | 0.0385 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-30.0 channel.u_whole=6.0 | 5 | 5 | 0.5964 | 0.0300 | 0.5967 | 0.0297 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 channel.u_whole=6.0 | 5 | 5 | 0.5955 | 0.0283 | 0.5962 | 0.0303 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-30.0 channel.u_whole=10.0 | 5 | 5 | 0.5962 | 0.0284 | 0.5962 | 0.0303 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 channel.u_whole=10.0 | 5 | 5 | 0.2563 | 0.0385 | 0.2563 | 0.0385 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-30.0 federated.aggregation=per_group | 5 | 5 | 0.6024 | 0.0138 | 0.6030 | 0.0147 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 federated.aggregation=per_group | 5 | 5 | 0.5838 | 0.0304 | 0.5822 | 0.0301 | COMPLETE |

