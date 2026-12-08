### classical_purity_depth

Phase 5 classical control on purity: parameter-matched tanh network on exact features, parameter budget of the gate model at L = [1, 2, 3, 4], seeds 0-4 paired with the gate-model sweep; oracle-feature context, not an advantage test.

Coverage: **COMPLETE SWEEP** (20 of 20 planned runs). Values are mean ± sample standard deviation over seeds; accuracy is on the test split under each epoch-selection rule.

| Candidate | Runs | Params | Final epoch | Best validation (primary) | Best test (reference rule, leaky) | Paper |
|---|---:|---:|---|---|---|---:|
| L1 | 5/5 | 21 | 0.664 ± 0.102 | 0.671 ± 0.087 | 0.688 ± 0.092 | n/a |
| L2 | 5/5 | 36 | 0.823 ± 0.140 | 0.821 ± 0.127 | 0.834 ± 0.127 | n/a |
| L3 | 5/5 | 51 | 0.925 ± 0.020 | 0.928 ± 0.021 | 0.931 ± 0.023 | n/a |
| L4 | 5/5 | 66 | 0.941 ± 0.020 | 0.940 ± 0.020 | 0.947 ± 0.015 | n/a |
