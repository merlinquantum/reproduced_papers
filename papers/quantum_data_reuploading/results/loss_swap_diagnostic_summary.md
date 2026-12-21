### loss_swap_diagnostic

Diagnostic for the Bloch-sphere gap: rule (a) with L = 2 and rule (b) with L = 3, trained with binary cross-entropy on the raw output (threshold 0) instead of MSE against 0/1 labels; seeds 0-4 pair with the MSE sweeps bloch_abs_z_depth and bloch_upper_middle_lower_depth.

Coverage: **COMPLETE SWEEP** (10 of 10 planned runs). Values are mean ± sample standard deviation over seeds; accuracy is on the test split under each epoch-selection rule.

| Candidate | Runs | Params | Final epoch | Best validation (primary) | Best test (reference rule, leaky) | Paper |
|---|---:|---:|---|---|---|---:|
| rule_a_L2_bce | 5/5 | 36 | 0.977 ± 0.011 | 0.963 ± 0.016 | 0.977 ± 0.011 | 0.99 |
| rule_b_L3_bce | 5/5 | 52 | 0.946 ± 0.014 | 0.952 ± 0.018 | 0.955 ± 0.020 | 0.99 |
