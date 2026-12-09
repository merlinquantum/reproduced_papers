# Sweep `e3_fig13_unequal_regions`

- Source directory (disposable): `outdir/sweeps/e3_fig13_unequal_regions_20261208-152948`
- Purpose: E3 / Fig. 13, unequal regions: task complexity R = 1..6 at N = L = 64, S = 1. QCS trained with the reduced budget (3 x 2 x 40 epochs); QS = exact Bayes error of the analytic Ramsey sensor at N = 64.
- Declared metric: Primary: bayes_error_val_selected for QCS and bayes_error_ramsey_N64 for QS (exact Bayes error %), minimize, mean and sample std over seeds 0,1,2 for QCS.
- Selection rule: {"reason": "scaling sweep over task complexity R; no hyperparameter is chosen.", "rule": "none"}
- Completeness: COMPLETE SWEEP; 24/24 runs; problems: none
- Selected candidates: none (scaling sweep over task complexity R; no hyperparameter is chosen.)
- Label: COMPLETE SWEEP
- Code: commit `['bd0976559f98f9710419b79a9ce1d1f60205f4b5']`, paper code sha256 `bc7d0bc7f6b6…`
- Values: mean ± sample std over seeds (n = seeds); errors in %.

| Candidate | Runs | Status | bayes_error_authors | bayes_error_ramsey_N64 | bayes_error_val_selected | test_error_authors | test_error_val_selected | validation_error_val_selected |
|---|---|---|---|---|---|---|---|---|
| R6_qcs_L64_S1 | 3/3 | COMPLETE | 20.05 ± 1.09 (n = 3) | — | 20.05 ± 1.09 (n = 3) | 19.94 ± 0.96 (n = 3) | 19.94 ± 0.96 (n = 3) | 19.89 ± 1.28 (n = 3) |
| R5_qcs_L64_S1 | 3/3 | COMPLETE | 16.33 ± 1.02 (n = 3) | — | 16.33 ± 1.01 (n = 3) | 16.10 ± 1.06 (n = 3) | 16.10 ± 1.06 (n = 3) | 16.26 ± 1.10 (n = 3) |
| R4_qcs_L64_S1 | 3/3 | COMPLETE | 14.19 ± 0.40 (n = 3) | — | 14.19 ± 0.40 (n = 3) | 14.31 ± 0.45 (n = 3) | 14.31 ± 0.45 (n = 3) | 14.41 ± 0.29 (n = 3) |
| R3_qcs_L64_S1 | 3/3 | COMPLETE | 12.74 ± 1.66 (n = 3) | — | 12.74 ± 1.66 (n = 3) | 12.85 ± 1.46 (n = 3) | 12.85 ± 1.46 (n = 3) | 12.58 ± 1.57 (n = 3) |
| R2_qcs_L64_S1 | 3/3 | COMPLETE | 7.38 ± 0.86 (n = 3) | — | 7.38 ± 0.86 (n = 3) | 7.29 ± 0.80 (n = 3) | 7.29 ± 0.80 (n = 3) | 7.54 ± 0.93 (n = 3) |
| R1_qcs_L64_S1 | 3/3 | COMPLETE | 3.55 ± 0.62 (n = 3) | — | 3.54 ± 0.61 (n = 3) | 3.56 ± 0.62 (n = 3) | 3.56 ± 0.62 (n = 3) | 3.56 ± 0.53 (n = 3) |
| R1_qs_ramsey_bayes | 1/1 | COMPLETE | — | 6.37 ± — (n = 1) | — | — | — | — |
| R2_qs_ramsey_bayes | 1/1 | COMPLETE | — | 8.85 ± — (n = 1) | — | — | — | — |
| R3_qs_ramsey_bayes | 1/1 | COMPLETE | — | 21.22 ± — (n = 1) | — | — | — | — |
| R4_qs_ramsey_bayes | 1/1 | COMPLETE | — | 30.20 ± — (n = 1) | — | — | — | — |
| R5_qs_ramsey_bayes | 1/1 | COMPLETE | — | 36.71 ± — (n = 1) | — | — | — | — |
| R6_qs_ramsey_bayes | 1/1 | COMPLETE | — | 40.97 ± — (n = 1) | — | — | — | — |
