Sweep `tune_vanilla_qfl_column`: COMPLETE SWEEP (12/12 runs). Metric `last10_mean_validation_accuracy` (maximize, validation (1,000 training-pool images disjoint from device data), mean of rounds 191-200 (global model after each round)), mean over seeds 0-2, tie tolerance 0.005.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| a1_vanilla_qfl_original model.encoder_layout=column training.lr=0.003 | 3 | 3 | 0.6227 | 0.0290 | 0.6412 | 0.0333 | COMPLETE |
| a1_vanilla_qfl_original model.encoder_layout=column training.lr=0.01 | 3 | 3 | 0.6878 | 0.0064 | 0.6880 | 0.0150 | COMPLETE |
| a1_vanilla_qfl_original model.encoder_layout=column training.lr=0.03 | 3 | 3 | 0.7038 | 0.0289 | 0.7142 | 0.0158 | COMPLETE |
| a1_vanilla_qfl_original model.encoder_layout=column training.lr=0.1 | 3 | 3 | 0.7213 | 0.0384 | 0.7242 | 0.0187 | COMPLETE |

Tied within tolerance: ['a1_vanilla_qfl_original model.encoder_layout=column training.lr=0.1']
Selected: a1_vanilla_qfl_original model.encoder_layout=column training.lr=0.1 (selected by the predeclared rule)
