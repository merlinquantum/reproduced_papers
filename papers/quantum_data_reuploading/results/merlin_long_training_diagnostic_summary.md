### merlin_long_training_diagnostic

Diagnostic: MerLin dual-rail adaptation trained for 5000 epochs instead of 1000, rule (a) at L = 2 and rule (b) at L = 3, seeds 0-4 paired with the 1000-epoch adaptation sweeps and the gate-model sweeps.

Coverage: **COMPLETE SWEEP** (10 of 10 planned runs). Values are mean ± sample standard deviation over seeds; accuracy is on the test split under each epoch-selection rule.

| Candidate | Runs | Params | Final epoch | Best validation (primary) | Best test (reference rule, leaky) | Paper |
|---|---:|---:|---|---|---|---:|
| rule_a_L2_5000ep | 5/5 | 27 | 0.929 ± 0.013 | 0.943 ± 0.018 | 0.950 ± 0.018 | n/a |
| rule_b_L3_5000ep | 5/5 | 39 | 0.827 ± 0.107 | 0.859 ± 0.102 | 0.864 ± 0.098 | n/a |
