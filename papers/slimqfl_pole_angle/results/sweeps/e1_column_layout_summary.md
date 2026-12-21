Sweep `e1_column_layout`: COMPLETE SWEEP (10/10 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed against e1_main (row layout), tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| e1_slimqfl_original channel.noise_power_db=-40.0 model.encoder_layout=column | 5 | 5 | 0.7125 | 0.0079 | 0.7128 | 0.0077 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-40.0 model.encoder_layout=column | 5 | 5 | 0.6951 | 0.0140 | 0.6947 | 0.0146 | COMPLETE |

