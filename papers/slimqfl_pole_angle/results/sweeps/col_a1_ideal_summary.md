Sweep `col_a1_ideal`: COMPLETE SWEEP (20/20 runs). Metric `last10_mean_test_accuracy` (maximize, test (full test set of the selected classes), mean of rounds 191-200 (global model after each round)), mean and sample std over seeds 0-4; paired differences per seed, tie tolerance 0.0.

| Candidate | Successful runs | Expected runs | Metric mean | Metric std | Test acc mean | Test acc std | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| a1_slimqfl_original model.encoder_layout=column | 5 | 5 | 0.7124 | 0.0081 | 0.7127 | 0.0080 | COMPLETE |
| a1_vanilla_qfl_original model.encoder_layout=column | 5 | 5 | 0.6945 | 0.0141 | 0.6946 | 0.0142 | COMPLETE |
| a1_vanilla_qfl_2l_original model.encoder_layout=column | 5 | 5 | 0.7020 | 0.0118 | 0.7021 | 0.0122 | COMPLETE |
| a1_slimqfl_joint_original model.encoder_layout=column | 5 | 5 | 0.7173 | 0.0135 | 0.7176 | 0.0135 | COMPLETE |

