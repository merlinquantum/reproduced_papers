### bloch_abs_z_depth

E3 rule (a): abs(r_z) >= 0.5 on the Bloch sphere, test accuracy versus L = 1..3 (the paper shows L = 1, 2; L = 3 is an extension).

Coverage: **COMPLETE SWEEP** (15 of 15 planned runs). Values are mean ± sample standard deviation over seeds; accuracy is on the test split under each epoch-selection rule.

| Candidate | Runs | Params | Final epoch | Best validation (primary) | Best test (reference rule, leaky) | Paper |
|---|---:|---:|---|---|---|---:|
| L1 | 5/5 | 20 | 0.486 ± 0.036 | 0.588 ± 0.084 | 0.592 ± 0.079 | 0.47 |
| L2 | 5/5 | 36 | 0.928 ± 0.015 | 0.934 ± 0.027 | 0.940 ± 0.026 | 0.99 |
| L3 | 5/5 | 52 | 0.931 ± 0.009 | 0.933 ± 0.023 | 0.942 ± 0.019 | n/a |
