# Sweep `p5_c2_trained_qs`

- Source directory (disposable): `outdir/sweeps/p5_c2_trained_qs_20261208-191224`
- Purpose: Phase 5 control B-C2 (LOG.md, Phase 5 Comparison Plan; Phase 1 plan item (b)): trained L = 1 QS at N = 64 across task complexity R, same budget as the E2/E3 QCS.
- Declared metric: bayes_error_val_selected (exact Bayes error % of the validation-selected top-3), minimize, mean and sample std over seeds 0,1,2. Compared with the E2/E3 QCS L = 64 and the Ramsey QS at the same R. Separation: A beats B when mean_B - mean_A > std_A + std_B.
- Selection rule: {"reason": "control evaluation; no hyperparameter is chosen.", "rule": "none"}
- Completeness: COMPLETE SWEEP; 36/36 runs; problems: none
- Selected candidates: none (control evaluation; no hyperparameter is chosen.)
- Label: COMPLETE SWEEP
- Code: commit `['bd0976559f98f9710419b79a9ce1d1f60205f4b5']`, paper code sha256 `ccb6a611e418…`
- Values: mean ± sample std over seeds (n = seeds); errors in %.

| Candidate | Runs | Status | bayes_error_authors | bayes_error_val_selected | test_error_authors | test_error_val_selected | validation_error_val_selected |
|---|---|---|---|---|---|---|---|
| R1_equal_qs_trained_L1_S64 | 3/3 | COMPLETE | 6.35 ± 0.00 (n = 3) | 6.34 ± 0.00 (n = 3) | 6.34 ± 0.14 (n = 3) | 6.46 ± 0.28 (n = 3) | 6.47 ± 0.31 (n = 3) |
| R2_equal_qs_trained_L1_S64 | 3/3 | COMPLETE | 18.97 ± 0.00 (n = 3) | 18.98 ± 0.01 (n = 3) | 19.21 ± 0.25 (n = 3) | 19.27 ± 0.19 (n = 3) | 19.18 ± 0.23 (n = 3) |
| R3_equal_qs_trained_L1_S64 | 3/3 | COMPLETE | 30.77 ± 0.10 (n = 3) | 30.77 ± 0.10 (n = 3) | 33.62 ± 2.06 (n = 3) | 33.62 ± 2.06 (n = 3) | 33.41 ± 1.44 (n = 3) |
| R4_equal_qs_trained_L1_S64 | 3/3 | COMPLETE | 39.23 ± 0.01 (n = 3) | 39.23 ± 0.01 (n = 3) | 42.86 ± 0.23 (n = 3) | 42.89 ± 0.29 (n = 3) | 42.90 ± 0.28 (n = 3) |
| R5_equal_qs_trained_L1_S64 | 3/3 | COMPLETE | 43.79 ± 0.01 (n = 3) | 43.79 ± 0.00 (n = 3) | 45.06 ± 0.05 (n = 3) | 45.12 ± 0.09 (n = 3) | 44.76 ± 0.19 (n = 3) |
| R6_equal_qs_trained_L1_S64 | 3/3 | COMPLETE | 45.56 ± 0.01 (n = 3) | 45.56 ± 0.02 (n = 3) | 46.15 ± 0.19 (n = 3) | 46.20 ± 0.17 (n = 3) | 45.82 ± 0.15 (n = 3) |
| R1_unequal_qs_trained_L1_S64 | 3/3 | COMPLETE | 6.35 ± 0.00 (n = 3) | 6.34 ± 0.00 (n = 3) | 6.34 ± 0.14 (n = 3) | 6.46 ± 0.28 (n = 3) | 6.47 ± 0.31 (n = 3) |
| R2_unequal_qs_trained_L1_S64 | 3/3 | COMPLETE | 8.86 ± 0.01 (n = 3) | 8.84 ± 0.00 (n = 3) | 8.90 ± 0.09 (n = 3) | 8.95 ± 0.07 (n = 3) | 9.28 ± 0.17 (n = 3) |
| R3_unequal_qs_trained_L1_S64 | 3/3 | COMPLETE | 21.22 ± 0.01 (n = 3) | 21.22 ± 0.01 (n = 3) | 21.44 ± 0.21 (n = 3) | 21.49 ± 0.12 (n = 3) | 21.42 ± 0.15 (n = 3) |
| R4_unequal_qs_trained_L1_S64 | 3/3 | COMPLETE | 30.25 ± 0.01 (n = 3) | 30.25 ± 0.01 (n = 3) | 30.16 ± 0.12 (n = 3) | 30.24 ± 0.15 (n = 3) | 30.40 ± 0.28 (n = 3) |
| R5_unequal_qs_trained_L1_S64 | 3/3 | COMPLETE | 36.76 ± 0.02 (n = 3) | 36.75 ± 0.02 (n = 3) | 37.86 ± 0.45 (n = 3) | 37.89 ± 0.45 (n = 3) | 37.88 ± 0.33 (n = 3) |
| R6_unequal_qs_trained_L1_S64 | 3/3 | COMPLETE | 41.03 ± 0.05 (n = 3) | 41.00 ± 0.01 (n = 3) | 42.10 ± 0.05 (n = 3) | 42.19 ± 0.10 (n = 3) | 41.73 ± 0.14 (n = 3) |
