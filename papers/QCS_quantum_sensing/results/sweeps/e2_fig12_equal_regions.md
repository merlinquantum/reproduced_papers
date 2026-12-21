# Sweep `e2_fig12_equal_regions`

- Source directory (disposable): `outdir/sweeps/e2_fig12_equal_regions_20261208-135859`
- Purpose: E2 / Fig. 12b, equal-width regions: task complexity R = 1..6 at N = L = 64, S = 1. QCS trained with the reduced budget (3 x 2 x 40 epochs); QS = exact Bayes error of the analytic Ramsey sensor at N = 64.
- Declared metric: Primary: bayes_error_val_selected for QCS and bayes_error_ramsey_N64 for QS (exact Bayes error %), minimize, mean and sample std over seeds 0,1,2 for QCS.
- Selection rule: {"reason": "scaling sweep over task complexity R; no hyperparameter is chosen.", "rule": "none"}
- Completeness: COMPLETE SWEEP; 24/24 runs; problems: none
- Selected candidates: none (scaling sweep over task complexity R; no hyperparameter is chosen.)
- Label: COMPLETE SWEEP
- Code: commit `['bd0976559f98f9710419b79a9ce1d1f60205f4b5']`, paper code sha256 `3e663ddab076…`
- Values: mean ± sample std over seeds (n = seeds); errors in %.

| Candidate | Runs | Status | bayes_error_authors | bayes_error_ramsey_N64 | bayes_error_val_selected | test_error_authors | test_error_val_selected | validation_error_val_selected |
|---|---|---|---|---|---|---|---|---|
| R6_qcs_L64_S1 | 3/3 | COMPLETE | 17.72 ± 0.27 (n = 3) | — | 17.65 ± 0.27 (n = 3) | 17.88 ± 0.38 (n = 3) | 17.96 ± 0.36 (n = 3) | 17.29 ± 0.27 (n = 3) |
| R5_qcs_L64_S1 | 3/3 | COMPLETE | 17.25 ± 0.07 (n = 3) | — | 17.41 ± 0.07 (n = 3) | 17.26 ± 0.12 (n = 3) | 17.40 ± 0.15 (n = 3) | 17.09 ± 0.04 (n = 3) |
| R4_qcs_L64_S1 | 3/3 | COMPLETE | 17.09 ± 0.46 (n = 3) | — | 17.09 ± 0.46 (n = 3) | 16.99 ± 0.26 (n = 3) | 16.99 ± 0.26 (n = 3) | 16.91 ± 0.57 (n = 3) |
| R3_qcs_L64_S1 | 3/3 | COMPLETE | 11.22 ± 1.21 (n = 3) | — | 11.19 ± 1.17 (n = 3) | 11.10 ± 1.09 (n = 3) | 11.16 ± 1.18 (n = 3) | 11.26 ± 1.19 (n = 3) |
| R2_qcs_L64_S1 | 3/3 | COMPLETE | 9.17 ± 1.83 (n = 3) | — | 9.17 ± 1.83 (n = 3) | 9.09 ± 1.76 (n = 3) | 9.09 ± 1.76 (n = 3) | 9.14 ± 1.83 (n = 3) |
| R1_qcs_L64_S1 | 3/3 | COMPLETE | 3.55 ± 0.62 (n = 3) | — | 3.54 ± 0.61 (n = 3) | 3.56 ± 0.62 (n = 3) | 3.56 ± 0.62 (n = 3) | 3.56 ± 0.53 (n = 3) |
| R1_qs_ramsey_bayes | 1/1 | COMPLETE | — | 6.37 ± — (n = 1) | — | — | — | — |
| R2_qs_ramsey_bayes | 1/1 | COMPLETE | — | 18.99 ± — (n = 1) | — | — | — | — |
| R3_qs_ramsey_bayes | 1/1 | COMPLETE | — | 30.79 ± — (n = 1) | — | — | — | — |
| R4_qs_ramsey_bayes | 1/1 | COMPLETE | — | 39.21 ± — (n = 1) | — | — | — | — |
| R5_qs_ramsey_bayes | 1/1 | COMPLETE | — | 43.78 ± — (n = 1) | — | — | — | — |
| R6_qs_ramsey_bayes | 1/1 | COMPLETE | — | 45.58 ± — (n = 1) | — | — | — | — |
