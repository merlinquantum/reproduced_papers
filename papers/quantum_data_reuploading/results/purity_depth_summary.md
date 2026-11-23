### purity_depth

E1: purity classification, test accuracy versus layers L = 1..4 (Sec. 5.2, Figs. 6a, 7), signal qubit starting in |0>.

Coverage: **COMPLETE SWEEP** (20 of 20 planned runs). Values are mean ± sample standard deviation over seeds; accuracy is on the test split under each epoch-selection rule.

| Candidate | Runs | Params | Final epoch | Best validation (primary) | Best test (reference rule, leaky) | Paper |
|---|---:|---:|---|---|---|---:|
| L1 | 5/5 | 20 | 0.504 ± 0.037 | 0.559 ± 0.019 | 0.570 ± 0.014 | 0.51 |
| L2 | 5/5 | 36 | 0.618 ± 0.015 | 0.638 ± 0.011 | 0.660 ± 0.010 | 0.61 |
| L3 | 5/5 | 52 | 0.908 ± 0.104 | 0.900 ± 0.109 | 0.911 ± 0.106 | 0.95 |
| L4 | 5/5 | 68 | 0.960 ± 0.013 | 0.956 ± 0.014 | 0.964 ± 0.015 | 0.98 |
