Sweep `tune_logistic_fl`: COMPLETE SWEEP (12/12 runs). Metric `last10_mean_validation_accuracy` (maximize, validation (1,000 training-pool images disjoint from device data), mean of rounds 191-200 (global model after each round)), mean over seeds 0-2, tie tolerance 0.005.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| a1_logistic_fl_classical training.lr=0.003 | 3 | 3 | 0.7266 | 0.0046 | 0.7374 | 0.0057 | COMPLETE |
| a1_logistic_fl_classical training.lr=0.01 | 3 | 3 | 0.8246 | 0.0079 | 0.8247 | 0.0045 | COMPLETE |
| a1_logistic_fl_classical training.lr=0.03 | 3 | 3 | 0.8359 | 0.0076 | 0.8396 | 0.0052 | COMPLETE |
| a1_logistic_fl_classical training.lr=0.1 | 3 | 3 | 0.8558 | 0.0125 | 0.8533 | 0.0078 | COMPLETE |

Tied within tolerance: ['a1_logistic_fl_classical training.lr=0.1']
Selected: a1_logistic_fl_classical training.lr=0.1 (selected by the predeclared rule)
