Sweep `tune_slimqfl_column`: COMPLETE SWEEP (12/12 runs). Metric `last10_mean_validation_accuracy` (maximize, validation (1,000 training-pool images disjoint from device data), mean of rounds 191-200 (global model after each round)), mean over seeds 0-2, tie tolerance 0.005.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| a1_slimqfl_original model.encoder_layout=column training.lr=0.003 | 3 | 3 | 0.6432 | 0.0452 | 0.6528 | 0.0503 | COMPLETE |
| a1_slimqfl_original model.encoder_layout=column training.lr=0.01 | 3 | 3 | 0.7019 | 0.0274 | 0.7097 | 0.0065 | COMPLETE |
| a1_slimqfl_original model.encoder_layout=column training.lr=0.03 | 3 | 3 | 0.7125 | 0.0207 | 0.7172 | 0.0152 | COMPLETE |
| a1_slimqfl_original model.encoder_layout=column training.lr=0.1 | 3 | 3 | 0.7169 | 0.0219 | 0.7186 | 0.0185 | COMPLETE |

Tied within tolerance: ['a1_slimqfl_original model.encoder_layout=column training.lr=0.03', 'a1_slimqfl_original model.encoder_layout=column training.lr=0.1']
Selected: a1_slimqfl_original model.encoder_layout=column training.lr=0.03 (selected by the predeclared rule)
