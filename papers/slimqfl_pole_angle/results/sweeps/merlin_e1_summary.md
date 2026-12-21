Sweep `merlin_e1`: COMPLETE SWEEP (60/60 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed, tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| e1_slimqfl_merlin channel.noise_power_db=-40.0 | 5 | 5 | 0.5949 | 0.0416 | 0.5952 | 0.0418 | COMPLETE |
| e1_slimqfl_merlin channel.noise_power_db=-30.0 | 5 | 5 | 0.5943 | 0.0406 | 0.5946 | 0.0407 | COMPLETE |
| e1_slimqfl_merlin channel.noise_power_db=-20.0 | 5 | 5 | 0.5726 | 0.0470 | 0.5720 | 0.0464 | COMPLETE |
| e1_vanilla_qfl_merlin channel.noise_power_db=-40.0 | 5 | 5 | 0.5941 | 0.0481 | 0.5948 | 0.0477 | COMPLETE |
| e1_vanilla_qfl_merlin channel.noise_power_db=-30.0 | 5 | 5 | 0.5942 | 0.0474 | 0.5952 | 0.0475 | COMPLETE |
| e1_vanilla_qfl_merlin channel.noise_power_db=-20.0 | 5 | 5 | 0.5482 | 0.0377 | 0.5507 | 0.0398 | COMPLETE |
| e1_slimqfl_pole_merlin channel.noise_power_db=-40.0 | 5 | 5 | 0.4432 | 0.0698 | 0.4443 | 0.0691 | COMPLETE |
| e1_slimqfl_pole_merlin channel.noise_power_db=-30.0 | 5 | 5 | 0.4432 | 0.0698 | 0.4443 | 0.0691 | COMPLETE |
| e1_slimqfl_pole_merlin channel.noise_power_db=-20.0 | 5 | 5 | 0.4432 | 0.0699 | 0.4443 | 0.0691 | COMPLETE |
| e1_vanilla_qfl_merlin channel.noise_power_db=-20.0 channel.u_whole=9.0 | 5 | 5 | 0.3028 | 0.0895 | 0.3033 | 0.0900 | COMPLETE |
| e1_slimqfl_merlin channel.noise_power_db=-20.0 channel.u_whole=9.0 | 5 | 5 | 0.2989 | 0.0985 | 0.2997 | 0.0989 | COMPLETE |
| e1_slimqfl_merlin channel.noise_power_db=-20.0 channel.u_whole=9.0 federated.aggregation=per_group | 5 | 5 | 0.4862 | 0.0541 | 0.4869 | 0.0538 | COMPLETE |

