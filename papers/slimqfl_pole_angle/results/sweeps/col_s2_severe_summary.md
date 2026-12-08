Sweep `col_s2_severe`: COMPLETE SWEEP (15/15 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed, tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 channel.u_whole=9.0 model.encoder_layout=column | 5 | 5 | 0.4589 | 0.0918 | 0.4630 | 0.0872 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=9.0 model.encoder_layout=column | 5 | 5 | 0.4655 | 0.0918 | 0.4702 | 0.0862 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=9.0 federated.aggregation=per_group model.encoder_layout=column | 5 | 5 | 0.4896 | 0.1190 | 0.4942 | 0.1145 | COMPLETE |

