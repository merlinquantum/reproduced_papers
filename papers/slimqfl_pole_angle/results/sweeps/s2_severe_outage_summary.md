Sweep `s2_severe_outage`: COMPLETE SWEEP (45/45 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed, tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 channel.u_whole=9.0 | 5 | 5 | 0.3806 | 0.0556 | 0.3825 | 0.0541 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 channel.u_whole=9.5 | 5 | 5 | 0.2743 | 0.0503 | 0.2743 | 0.0503 | COMPLETE |
| e1_vanilla_qfl_original channel.noise_power_db=-20.0 channel.u_whole=10.0 | 5 | 5 | 0.2563 | 0.0385 | 0.2563 | 0.0385 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=9.0 | 5 | 5 | 0.3942 | 0.0661 | 0.3959 | 0.0650 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=9.5 | 5 | 5 | 0.2761 | 0.0517 | 0.2761 | 0.0517 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=10.0 | 5 | 5 | 0.2563 | 0.0385 | 0.2563 | 0.0385 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=9.0 federated.aggregation=per_group | 5 | 5 | 0.4483 | 0.0605 | 0.4493 | 0.0603 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=9.5 federated.aggregation=per_group | 5 | 5 | 0.3446 | 0.0483 | 0.3453 | 0.0488 | COMPLETE |
| e1_slimqfl_original channel.noise_power_db=-20.0 channel.u_whole=10.0 federated.aggregation=per_group | 5 | 5 | 0.3358 | 0.0548 | 0.3364 | 0.0551 | COMPLETE |

