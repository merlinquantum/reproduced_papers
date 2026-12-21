Sweep `fig7_scaling`: COMPLETE SWEEP (60/60 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed, tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| e2_slimqfl_original federated.num_devices=2 | 5 | 5 | 0.4714 | 0.0643 | 0.4726 | 0.0646 | COMPLETE |
| e2_slimqfl_original federated.num_devices=5 | 5 | 5 | 0.5581 | 0.0459 | 0.5611 | 0.0434 | COMPLETE |
| e2_slimqfl_original federated.num_devices=10 | 5 | 5 | 0.5817 | 0.0331 | 0.5808 | 0.0327 | COMPLETE |
| e2_slimqfl_original federated.num_devices=20 | 5 | 5 | 0.5957 | 0.0265 | 0.5987 | 0.0310 | COMPLETE |
| e3_slimqfl_original training.local_iterations=2 | 5 | 5 | 0.4665 | 0.0595 | 0.4695 | 0.0589 | COMPLETE |
| e3_slimqfl_original training.local_iterations=5 | 5 | 5 | 0.5529 | 0.0552 | 0.5529 | 0.0539 | COMPLETE |
| e3_slimqfl_original training.local_iterations=10 | 5 | 5 | 0.5817 | 0.0331 | 0.5808 | 0.0327 | COMPLETE |
| e3_slimqfl_original training.local_iterations=20 | 5 | 5 | 0.6014 | 0.0139 | 0.5995 | 0.0143 | COMPLETE |
| e4_slimqfl_original training.batch_size=4 | 5 | 5 | 0.6063 | 0.0156 | 0.6051 | 0.0138 | COMPLETE |
| e4_slimqfl_original training.batch_size=8 | 5 | 5 | 0.6040 | 0.0138 | 0.5991 | 0.0233 | COMPLETE |
| e4_slimqfl_original training.batch_size=16 | 5 | 5 | 0.6014 | 0.0139 | 0.5995 | 0.0144 | COMPLETE |
| e4_slimqfl_original training.batch_size=32 | 5 | 5 | 0.5817 | 0.0331 | 0.5808 | 0.0327 | COMPLETE |

