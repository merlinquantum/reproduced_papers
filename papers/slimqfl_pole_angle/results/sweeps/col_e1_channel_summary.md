Sweep `col_e1_channel`: COMPLETE SWEEP (40/40 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed, tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| e1_slimqfl_original channel.noise_power_db=-30.0 model.encoder_layout=column | 5 | 5 | 0.7111 | 0.0096 | 0.7125 | 0.0089 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 model.encoder_layout=column | 5 | 5 | 0.6926 | 0.0223 | 0.6889 | 0.0225 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-30.0 model.encoder_layout=column | 5 | 5 | 0.6943 | 0.0150 | 0.6953 | 0.0134 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 model.encoder_layout=column | 5 | 5 | 0.6903 | 0.0118 | 0.6860 | 0.0121 | COMPLETE |
| e1_slimqfl_pole_original channel.noise_power_db=-40.0 model.encoder_layout=column | 5 | 5 | 0.3367 | 0.1220 | 0.3388 | 0.1213 | COMPLETE |
| e1_slimqfl_pole_original channel.noise_power_db=-30.0 model.encoder_layout=column | 5 | 5 | 0.3367 | 0.1220 | 0.3387 | 0.1214 | COMPLETE |
| e1_slimqfl_pole_original channel.noise_power_db=-20.0 model.encoder_layout=column | 5 | 5 | 0.3369 | 0.1221 | 0.3388 | 0.1214 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 federated.aggregation=per_group model.encoder_layout=column | 5 | 5 | 0.6987 | 0.0342 | 0.6945 | 0.0345 | COMPLETE |

