### polynomial_fitting

E4: restricted Fig. 3 circuit fit to lambda (L = 1), cos(lambda) (L = 2) and the quartic (L = 4) on the 201-point grid, 10000 epochs (Sec. 5.1, Fig. 5a); the paper reports plots only.

Coverage: **COMPLETE SWEEP** (15 of 15 planned runs). Values are mean ± sample standard deviation over seeds; MSE is on the training grid.

| Candidate | Runs | Layers | Final MSE | Best-epoch MSE | Degree-L least-squares MSE |
|---|---|---|---|---|---|
| cos_L2 | 5/5 | 2 | 0.000010 ± 0.000002 | 0.000010 ± 0.000000 | 0.000010 ± 0.000000 |
| lambda_L1 | 5/5 | 1 | 0.000003 ± 0.000008 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| quartic_L4 | 5/5 | 4 | 0.000011 ± 0.000024 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
