# Sweep `e4e5_fig3_qcs_vs_qs`

- Source directory (disposable): `outdir/sweeps/e4e5_fig3_qcs_vs_qs_20261208-134242`
- Purpose: E4/E5 (Fig. 3) and E18 (Fig. 14): 2-qubit QNN QCS vs entangled-probe QS (angle factor 1 = authors' code, 2 = paper text) vs uncoupled Ramsey QS, binary Logspirals at N = 32 and 4-class Logspirals at N = 64. All candidates use the same reduced training budget (3 x 2 x 40 epochs).
- Declared metric: Primary: test_error_val_selected (test error %, top-3 candidates ranked on validation accuracy), minimize, mean and sample std over seeds 0,1,2. Also reported: test_error_authors (authors' test-ranked top-k).
- Selection rule: {"reason": "comparison sweep between different sensors at equal N; no hyperparameter is chosen. Differences are called separated only when means differ by more than the sum of the two seed stds.", "rule": "none"}
- Completeness: COMPLETE SWEEP; 24/24 runs; problems: none
- Selected candidates: none (comparison sweep between different sensors at equal N; no hyperparameter is chosen. Differences are called separated only when means differ by more than the sum of the two seed stds.)
- Label: COMPLETE SWEEP
- Code: commit `['bd0976559f98f9710419b79a9ce1d1f60205f4b5']`, paper code sha256 `3e663ddab076…`
- Values: mean ± sample std over seeds (n = seeds); errors in %.

| Candidate | Runs | Status | test_error_authors | test_error_val_selected | validation_error_val_selected |
|---|---|---|---|---|---|
| 4class_qcs_L64_S1 | 3/3 | COMPLETE | 55.40 ± 0.72 (n = 3) | 55.46 ± 0.81 (n = 3) | 55.42 ± 0.68 (n = 3) |
| binary_qcs_L32_S1 | 3/3 | COMPLETE | 33.72 ± 0.43 (n = 3) | 33.83 ± 0.36 (n = 3) | 34.00 ± 0.57 (n = 3) |
| binary_qs_general_angle1 | 3/3 | COMPLETE | 45.80 ± 0.63 (n = 3) | 45.81 ± 0.62 (n = 3) | 45.94 ± 0.66 (n = 3) |
| binary_qs_general_angle2 | 3/3 | COMPLETE | 38.21 ± 0.97 (n = 3) | 38.43 ± 0.77 (n = 3) | 38.88 ± 1.04 (n = 3) |
| binary_qs_ramsey | 3/3 | COMPLETE | 37.80 ± 1.79 (n = 3) | 37.80 ± 1.79 (n = 3) | 37.91 ± 1.54 (n = 3) |
| 4class_qs_general_angle1 | 3/3 | COMPLETE | 47.30 ± 0.82 (n = 3) | 47.33 ± 0.86 (n = 3) | 48.18 ± 0.76 (n = 3) |
| 4class_qs_general_angle2 | 3/3 | COMPLETE | 33.20 ± 1.27 (n = 3) | 33.31 ± 1.36 (n = 3) | 33.61 ± 1.31 (n = 3) |
| 4class_qs_ramsey | 3/3 | COMPLETE | 28.79 ± 0.88 (n = 3) | 28.79 ± 0.88 (n = 3) | 29.35 ± 1.05 (n = 3) |
