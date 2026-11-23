### bloch_upper_middle_lower_depth

E3 rule (b): r_z >= 0.5 or -0.5 <= r_z < 0, test accuracy versus L = 1..3 (the paper shows L = 2, 3; L = 1 is an extension).

Coverage: **COMPLETE SWEEP** (15 of 15 planned runs). Values are mean ± sample standard deviation over seeds; accuracy is on the test split under each epoch-selection rule.

| Candidate | Runs | Params | Final epoch | Best validation (primary) | Best test (reference rule, leaky) | Paper |
|---|---:|---:|---|---|---|---:|
| L1 | 5/5 | 20 | 0.510 ± 0.031 | 0.646 ± 0.024 | 0.654 ± 0.020 | n/a |
| L2 | 5/5 | 36 | 0.533 ± 0.026 | 0.626 ± 0.039 | 0.636 ± 0.030 | 0.53 |
| L3 | 5/5 | 52 | 0.885 ± 0.023 | 0.906 ± 0.020 | 0.910 ± 0.022 | 0.99 |
