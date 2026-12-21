### purity_regression_depth

E5b: lowest reachable training MSE when fitting the continuous purity with L = 2, 3, 4 layers, six random restarts (seeds 0-5) per depth; replaces the invalid first attempt that trained 18 models inside one run directory.

Coverage: **COMPLETE SWEEP** (18 of 18 planned runs). Values are mean ± sample standard deviation over seeds; MSE is on the training grid.

| Candidate | Runs | Layers | Final MSE | Best-epoch MSE | Lowest final MSE | Unexplained variance (final) |
|---|---|---|---|---|---|---|
| L2 | 6/6 | 2 | 0.013281 ± 0.000569 | 0.013281 ± 0.000568 | 1.259e-02 | 0.7839 ± 0.0269 |
| L3 | 6/6 | 3 | 0.000952 ± 0.001563 | 0.000955 ± 0.001565 | 5.980e-05 | 0.0562 ± 0.0925 |
| L4 | 6/6 | 4 | 0.000063 ± 0.000033 | 0.000063 ± 0.000033 | 2.966e-05 | 0.0037 ± 0.0019 |
