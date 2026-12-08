### classical_entanglement_entropy_depth

Phase 5 classical control on entanglement_entropy: parameter-matched tanh network on exact features, parameter budget of the gate model at L = [1, 2, 3, 4], seeds 0-4 paired with the gate-model sweep; oracle-feature context, not an advantage test.

Coverage: **COMPLETE SWEEP** (20 of 20 planned runs). Values are mean ± sample standard deviation over seeds; accuracy is on the test split under each epoch-selection rule.

| Candidate | Runs | Params | Final epoch | Best validation (primary) | Best test (reference rule, leaky) | Paper |
|---|---:|---:|---|---|---|---:|
| L1 | 5/5 | 69 | 0.741 ± 0.067 | 0.745 ± 0.077 | 0.755 ± 0.073 | n/a |
| L2 | 5/5 | 137 | 0.883 ± 0.034 | 0.886 ± 0.040 | 0.893 ± 0.034 | n/a |
| L3 | 5/5 | 188 | 0.832 ± 0.040 | 0.825 ± 0.037 | 0.839 ± 0.033 | n/a |
| L4 | 5/5 | 256 | 0.800 ± 0.014 | 0.804 ± 0.017 | 0.817 ± 0.009 | n/a |
