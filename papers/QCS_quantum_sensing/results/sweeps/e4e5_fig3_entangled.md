# Sweep `e4e5_fig3_entangled`

- Source directory (disposable): `outdir/sweeps/e4e5_fig3_entangled_20261208-142630`
- Purpose: E4/E5 (Fig. 3) and E18 (Fig. 14), second attempt after the gap diagnosis: the paper's 2-qubit QNN QCS has an entangling preparation unitary and an entangling unitary after every layer (authors' notebook cell 29, ent_gates = ent_prep = True), which the first sweep's product-state QCS lacked. Compares QCS with fixed (authors' code) and trained (paper text) entanglers, the product-state ablation, and the three QS baselines, all on the same code state and the same reduced budget (3 x 2 x 40 epochs).
- Declared metric: Primary: test_error_val_selected (test error %, top-3 candidates ranked on validation accuracy), minimize, mean and sample std over seeds 0,1,2. Also reported: test_error_authors.
- Selection rule: {"reason": "comparison sweep between sensors at equal N; no hyperparameter is chosen. Differences are called separated only when means differ by more than the sum of the two seed stds.", "rule": "none"}
- Completeness: COMPLETE SWEEP; 36/36 runs; problems: none
- Selected candidates: none (comparison sweep between sensors at equal N; no hyperparameter is chosen. Differences are called separated only when means differ by more than the sum of the two seed stds.)
- Label: COMPLETE SWEEP
- Code: commit `['bd0976559f98f9710419b79a9ce1d1f60205f4b5']`, paper code sha256 `bc7d0bc7f6b6…`
- Values: mean ± sample std over seeds (n = seeds); errors in %.

| Candidate | Runs | Status | test_error_authors | test_error_val_selected | validation_error_val_selected |
|---|---|---|---|---|---|
| 4class_qcs_ent_fixed | 3/3 | COMPLETE | 9.33 ± 0.22 (n = 3) | 9.33 ± 0.22 (n = 3) | 9.63 ± 0.38 (n = 3) |
| 4class_qcs_ent_trained | 3/3 | COMPLETE | 11.93 ± 3.88 (n = 3) | 11.93 ± 3.88 (n = 3) | 12.32 ± 4.04 (n = 3) |
| binary_qcs_ent_fixed | 3/3 | COMPLETE | 11.83 ± 1.78 (n = 3) | 11.83 ± 1.78 (n = 3) | 12.23 ± 1.94 (n = 3) |
| binary_qcs_ent_trained | 3/3 | COMPLETE | 6.18 ± 0.92 (n = 3) | 6.21 ± 0.96 (n = 3) | 6.45 ± 0.92 (n = 3) |
| 4class_qcs_product | 3/3 | COMPLETE | 55.40 ± 0.72 (n = 3) | 55.46 ± 0.81 (n = 3) | 55.42 ± 0.68 (n = 3) |
| binary_qcs_product | 3/3 | COMPLETE | 33.72 ± 0.43 (n = 3) | 33.83 ± 0.36 (n = 3) | 34.00 ± 0.57 (n = 3) |
| binary_qs_general_angle1 | 3/3 | COMPLETE | 45.80 ± 0.63 (n = 3) | 45.81 ± 0.62 (n = 3) | 45.94 ± 0.66 (n = 3) |
| binary_qs_general_angle2 | 3/3 | COMPLETE | 38.21 ± 0.97 (n = 3) | 38.43 ± 0.77 (n = 3) | 38.88 ± 1.04 (n = 3) |
| binary_qs_ramsey | 3/3 | COMPLETE | 37.80 ± 1.79 (n = 3) | 37.80 ± 1.79 (n = 3) | 37.91 ± 1.54 (n = 3) |
| 4class_qs_general_angle1 | 3/3 | COMPLETE | 47.30 ± 0.82 (n = 3) | 47.33 ± 0.86 (n = 3) | 48.18 ± 0.76 (n = 3) |
| 4class_qs_general_angle2 | 3/3 | COMPLETE | 33.20 ± 1.27 (n = 3) | 33.31 ± 1.36 (n = 3) | 33.61 ± 1.31 (n = 3) |
| 4class_qs_ramsey | 3/3 | COMPLETE | 28.79 ± 0.88 (n = 3) | 28.79 ± 0.88 (n = 3) | 29.35 ± 1.05 (n = 3) |
