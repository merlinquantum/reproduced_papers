Sweep `tune_slimqfl`: COMPLETE SWEEP (12/12 runs). Metric `last10_mean_validation_accuracy` (maximize, validation (1,000 training-pool images disjoint from device data), mean of rounds 191-200 (global model after each round)), mean over seeds 0-2, tie tolerance 0.005.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| a1_slimqfl_original training.lr=0.003 | 3 | 3 | 0.5886 | 0.0496 | 0.5757 | 0.0554 | COMPLETE |
| a1_slimqfl_original training.lr=0.01 | 3 | 3 | 0.6207 | 0.0064 | 0.6070 | 0.0170 | COMPLETE |
| a1_slimqfl_original training.lr=0.03 | 3 | 3 | 0.6270 | 0.0059 | 0.6116 | 0.0157 | COMPLETE |
| a1_slimqfl_original training.lr=0.1 | 3 | 3 | 0.6296 | 0.0066 | 0.6196 | 0.0098 | COMPLETE |

Tied within tolerance: ['a1_slimqfl_original training.lr=0.03', 'a1_slimqfl_original training.lr=0.1']
Selected: a1_slimqfl_original training.lr=0.03 (selected by the predeclared rule)
