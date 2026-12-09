# Sweep `p5_count_bayes`

- Source directory (disposable): `outdir/sweeps/p5_count_bayes_20261208-191224`
- Purpose: Phase 5 control B-C34 (LOG.md, Phase 5 Comparison Plan): replace the MLP read-out of the saved Fig. 3 QS and QCS models by the plug-in Bayes-optimal classifier on the S-shot counts; evaluation only, no training.
- Declared metric: count_bayes_test_error (exact expected test error % over shot noise, mean over the 3 validation-selected models of a run), minimize, mean and sample std over seeds 0,1,2. Separation: A beats B when mean_B - mean_A > std_A + std_B.
- Selection rule: {"reason": "control evaluation; no hyperparameter is chosen.", "rule": "none"}
- Completeness: COMPLETE SWEEP; 30/30 runs; problems: none
- Selected candidates: none (control evaluation; no hyperparameter is chosen.)
- Label: COMPLETE SWEEP
- Code: commit `['bd0976559f98f9710419b79a9ce1d1f60205f4b5']`, paper code sha256 `ccb6a611e418…`
- Values: mean ± sample std over seeds (n = seeds); errors in %.

| Candidate | Runs | Status | count_bayes_test_error | count_bayes_validation_error | mlp_test_error_same_models |
|---|---|---|---|---|---|
| binary_qs_ramsey_countbayes | 3/3 | COMPLETE | 32.73 ± 0.00 (n = 3) | 33.68 ± 0.00 (n = 3) | 37.80 ± 1.79 (n = 3) |
| binary_qs_general_angle2_countbayes | 3/3 | COMPLETE | 35.36 ± 0.30 (n = 3) | 36.13 ± 0.31 (n = 3) | 38.43 ± 0.77 (n = 3) |
| binary_qs_general_angle1_countbayes | 3/3 | COMPLETE | 43.92 ± 0.49 (n = 3) | 44.21 ± 0.35 (n = 3) | 45.81 ± 0.62 (n = 3) |
| binary_qcs_ent_fixed_countbayes | 3/3 | COMPLETE | 11.72 ± 1.90 (n = 3) | 12.20 ± 1.89 (n = 3) | 11.83 ± 1.78 (n = 3) |
| binary_qcs_ent_trained_countbayes | 3/3 | COMPLETE | 6.14 ± 1.09 (n = 3) | 6.48 ± 1.08 (n = 3) | 6.21 ± 0.96 (n = 3) |
| 4class_qs_ramsey_countbayes | 3/3 | COMPLETE | 23.10 ± 0.00 (n = 3) | 23.67 ± 0.00 (n = 3) | 28.79 ± 0.88 (n = 3) |
| 4class_qs_general_angle2_countbayes | 3/3 | COMPLETE | 27.06 ± 0.88 (n = 3) | 27.57 ± 0.91 (n = 3) | 33.31 ± 1.36 (n = 3) |
| 4class_qs_general_angle1_countbayes | 3/3 | COMPLETE | 44.04 ± 0.55 (n = 3) | 44.49 ± 0.55 (n = 3) | 47.33 ± 0.86 (n = 3) |
| 4class_qcs_ent_fixed_countbayes | 3/3 | COMPLETE | 9.48 ± 0.20 (n = 3) | 9.67 ± 0.22 (n = 3) | 9.33 ± 0.22 (n = 3) |
| 4class_qcs_ent_trained_countbayes | 3/3 | COMPLETE | 12.07 ± 3.99 (n = 3) | 12.41 ± 4.02 (n = 3) | 11.93 ± 3.88 (n = 3) |
