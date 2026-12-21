# Sweep `p4_merlin_fig3`

- Source directory (disposable): `outdir/sweeps/p4_merlin_fig3_20261208-172727`
- Purpose: Phase 4 MerLin ADAPTATION (mapping M3, PARTIAL_MERLIN_TRANSLATION): photonic QCS vs photonic QS on binary (N = 32) and 4-class (N = 64) Logspirals; 2 photons, 4 modes, PNR detection; reduced-scope validation (1 restart x 2 rounds x 40 epochs, top-1).
- Declared metric: test_error_val_selected (test error % of the validation-best candidate of the single restart), minimize, mean and sample std over seeds 0,1,2. Compared with the qubit per-restart reference of e4e5_fig3_entangled (see the LOG Phase 4 Adaptation Plan).
- Selection rule: {"reason": "comparison of photonic QCS and QS at equal N; no hyperparameter is chosen.", "rule": "none"}
- Completeness: COMPLETE SWEEP; 12/12 runs; problems: none
- Selected candidates: none (comparison of photonic QCS and QS at equal N; no hyperparameter is chosen.)
- Label: COMPLETE SWEEP
- Code: commit `['bd0976559f98f9710419b79a9ce1d1f60205f4b5']`, paper code sha256 `6a60d0507130…`
- Values: mean ± sample std over seeds (n = seeds); errors in %.

| Candidate | Runs | Status | test_error_authors | test_error_val_selected | validation_error_val_selected |
|---|---|---|---|---|---|
| 4class_merlin_qcs_L64_S1 | 3/3 | COMPLETE | 16.78 ± 0.38 (n = 3) | 16.78 ± 0.38 (n = 3) | 17.14 ± 1.45 (n = 3) |
| binary_merlin_qcs_L32_S1 | 3/3 | COMPLETE | 12.80 ± 1.03 (n = 3) | 12.80 ± 1.03 (n = 3) | 12.65 ± 0.94 (n = 3) |
| 4class_merlin_qs_L1_S64 | 3/3 | COMPLETE | 25.31 ± 1.89 (n = 3) | 25.31 ± 1.89 (n = 3) | 25.74 ± 1.60 (n = 3) |
| binary_merlin_qs_L1_S32 | 3/3 | COMPLETE | 34.30 ± 1.91 (n = 3) | 34.30 ± 1.91 (n = 3) | 34.44 ± 1.68 (n = 3) |
