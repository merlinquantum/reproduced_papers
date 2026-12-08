### classical_bloch_abs_z_depth

Phase 5 classical control on bloch_abs_z: parameter-matched tanh network on exact features, parameter budget of the gate model at L = [1, 2, 3], seeds 0-4 paired with the gate-model sweep; oracle-feature context, not an advantage test.

Coverage: **COMPLETE SWEEP** (15 of 15 planned runs). Values are mean ± sample standard deviation over seeds; accuracy is on the test split under each epoch-selection rule.

| Candidate | Runs | Params | Final epoch | Best validation (primary) | Best test (reference rule, leaky) | Paper |
|---|---:|---:|---|---|---|---:|
| L1 | 5/5 | 21 | 0.955 ± 0.041 | 0.958 ± 0.038 | 0.962 ± 0.036 | n/a |
| L2 | 5/5 | 36 | 0.981 ± 0.017 | 0.978 ± 0.016 | 0.983 ± 0.015 | n/a |
| L3 | 5/5 | 51 | 0.980 ± 0.014 | 0.982 ± 0.011 | 0.987 ± 0.008 | n/a |
