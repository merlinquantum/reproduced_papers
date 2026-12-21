Sweep `tune_vanilla_qfl`: COMPLETE SWEEP (12/12 runs). Metric `last10_mean_validation_accuracy` (maximize, validation (1,000 training-pool images disjoint from device data), mean of rounds 191-200 (global model after each round)), mean over seeds 0-2, tie tolerance 0.005.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| a1_vanilla_qfl_original training.lr=0.003 | 3 | 3 | 0.5803 | 0.0636 | 0.5704 | 0.0694 | COMPLETE |
| a1_vanilla_qfl_original training.lr=0.01 | 3 | 3 | 0.6085 | 0.0272 | 0.5930 | 0.0399 | COMPLETE |
| a1_vanilla_qfl_original training.lr=0.03 | 3 | 3 | 0.6212 | 0.0225 | 0.6032 | 0.0300 | COMPLETE |
| a1_vanilla_qfl_original training.lr=0.1 | 3 | 3 | 0.6241 | 0.0050 | 0.6119 | 0.0127 | COMPLETE |

Tied within tolerance: ['a1_vanilla_qfl_original training.lr=0.03', 'a1_vanilla_qfl_original training.lr=0.1']
Selected: a1_vanilla_qfl_original training.lr=0.03 (selected by the predeclared rule)
