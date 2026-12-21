Sweep `tune_classical_fl`: COMPLETE SWEEP (12/12 runs). Metric `last10_mean_validation_accuracy` (maximize, validation (1,000 training-pool images disjoint from device data), mean of rounds 191-200 (global model after each round)), mean over seeds 0-2, tie tolerance 0.005.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| a1_classical_fl_classical training.lr=0.003 | 3 | 3 | 0.3639 | 0.0932 | 0.3696 | 0.0988 | COMPLETE |
| a1_classical_fl_classical training.lr=0.01 | 3 | 3 | 0.5219 | 0.2216 | 0.5173 | 0.2191 | COMPLETE |
| a1_classical_fl_classical training.lr=0.03 | 3 | 3 | 0.7108 | 0.1872 | 0.7077 | 0.1960 | COMPLETE |
| a1_classical_fl_classical training.lr=0.1 | 3 | 3 | 0.7619 | 0.1929 | 0.7626 | 0.1945 | COMPLETE |

Tied within tolerance: ['a1_classical_fl_classical training.lr=0.1']
Selected: a1_classical_fl_classical training.lr=0.1 (selected by the predeclared rule)
