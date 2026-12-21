### classical_bloch_upper_middle_lower_depth

Phase 5 classical control on bloch_upper_middle_lower: parameter-matched tanh network on exact features, parameter budget of the gate model at L = [1, 2, 3], seeds 0-4 paired with the gate-model sweep; oracle-feature context, not an advantage test.

Coverage: **COMPLETE SWEEP** (15 of 15 planned runs). Values are mean ± sample standard deviation over seeds; accuracy is on the test split under each epoch-selection rule.

| Candidate | Runs | Params | Final epoch | Best validation (primary) | Best test (reference rule, leaky) | Paper |
|---|---:|---:|---|---|---|---:|
| L1 | 5/5 | 21 | 0.834 ± 0.201 | 0.848 ± 0.174 | 0.851 ± 0.176 | n/a |
| L2 | 5/5 | 36 | 0.978 ± 0.013 | 0.982 ± 0.010 | 0.986 ± 0.009 | n/a |
| L3 | 5/5 | 51 | 0.974 ± 0.008 | 0.981 ± 0.004 | 0.985 ± 0.001 | n/a |
