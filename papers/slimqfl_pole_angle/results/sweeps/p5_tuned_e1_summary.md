Sweep `p5_tuned_e1`: COMPLETE SWEEP (60/60 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed, tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| e1_slimqfl_original channel.noise_power_db=-40.0 training.lr=0.03 | 5 | 5 | 0.6134 | 0.0125 | 0.6135 | 0.0125 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 training.lr=0.03 | 5 | 5 | 0.6046 | 0.0123 | 0.6001 | 0.0180 | COMPLETE |
| e1_slimqfl_pole_original channel.noise_power_db=-40.0 training.lr=0.03 | 5 | 5 | 0.3701 | 0.0266 | 0.3677 | 0.0274 | COMPLETE |
| e1_slimqfl_pole_original channel.noise_power_db=-20.0 training.lr=0.03 | 5 | 5 | 0.3697 | 0.0271 | 0.3671 | 0.0286 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-40.0 training.lr=0.03 | 5 | 5 | 0.6047 | 0.0207 | 0.6050 | 0.0207 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 training.lr=0.03 | 5 | 5 | 0.5949 | 0.0211 | 0.5949 | 0.0198 | COMPLETE |
| e1_classical_fl_classical channel.noise_power_db=-40.0 training.lr=0.3 | 5 | 5 | 0.8152 | 0.1336 | 0.8169 | 0.1339 | COMPLETE |
| e1_classical_fl_classical channel.noise_power_db=-20.0 training.lr=0.3 | 5 | 5 | 0.7991 | 0.1389 | 0.7965 | 0.1446 | COMPLETE |
| e1_classical_slimfl_classical channel.noise_power_db=-40.0 training.lr=0.3 | 5 | 5 | 0.8161 | 0.1321 | 0.8157 | 0.1319 | COMPLETE |
| e1_classical_slimfl_classical channel.noise_power_db=-20.0 training.lr=0.3 | 5 | 5 | 0.7992 | 0.1368 | 0.7952 | 0.1483 | COMPLETE |
| e1_logistic_fl_classical channel.noise_power_db=-40.0 training.lr=0.3 | 5 | 5 | 0.8671 | 0.0062 | 0.8675 | 0.0061 | COMPLETE |
| e1_logistic_fl_classical channel.noise_power_db=-20.0 training.lr=0.3 | 5 | 5 | 0.8577 | 0.0068 | 0.8599 | 0.0070 | COMPLETE |

