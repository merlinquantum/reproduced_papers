Sweep `col_p5_tuned`: COMPLETE SWEEP (30/30 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed, tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| e1_slimqfl_original channel.noise_power_db=-40.0 model.encoder_layout=column training.lr=0.03 | 5 | 5 | 0.7187 | 0.0148 | 0.7185 | 0.0148 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 model.encoder_layout=column training.lr=0.03 | 5 | 5 | 0.7159 | 0.0097 | 0.7095 | 0.0166 | COMPLETE |
| e1_slimqfl_pole_original channel.noise_power_db=-40.0 model.encoder_layout=column training.lr=0.03 | 5 | 5 | 0.3922 | 0.0672 | 0.3930 | 0.0660 | COMPLETE |
| e1_slimqfl_pole_original channel.noise_power_db=-20.0 model.encoder_layout=column training.lr=0.03 | 5 | 5 | 0.3920 | 0.0672 | 0.3929 | 0.0662 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-40.0 model.encoder_layout=column training.lr=0.1 | 5 | 5 | 0.7308 | 0.0176 | 0.7303 | 0.0173 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 model.encoder_layout=column training.lr=0.1 | 5 | 5 | 0.7003 | 0.0195 | 0.6911 | 0.0364 | COMPLETE |

