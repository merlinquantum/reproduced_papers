# Sweep `e1_fig2_qcs_layers`

- Source directory (disposable): `outdir/sweeps/e1_fig2_qcs_layers_20261208-125617`
- Purpose: E1 / Fig. 2f: single-qubit QSP sensor, error vs L at fixed N = 64 (S = 64/L) and vs N at S = 1 (N = L = 8, 16, 32, 64). RED-tier reduced training budget (3 restarts x 2 rounds x 40 epochs instead of 10 x 6 x 250).
- Declared metric: Primary: bayes_error_val_selected (exact Bayes error %, top-3 candidates ranked on validation accuracy, end of each round), minimize, mean and sample std over seeds 0,1,2. Also reported: test_error_val_selected, test_error_authors, bayes_error_authors.
- Selection rule: {"reason": "scaling sweep: every (L, S) point is reported; no hyperparameter is chosen. Two points are called separated only when their means differ by more than the larger seed std.", "rule": "none"}
- Completeness: COMPLETE SWEEP; 30/30 runs; problems: none
- Selected candidates: none (scaling sweep: every (L, S) point is reported; no hyperparameter is chosen. Two points are called separated only when their means differ by more than the larger seed std.)
- Label: COMPLETE SWEEP
- Code: commit `['bd0976559f98f9710419b79a9ce1d1f60205f4b5']`, paper code sha256 `3e663ddab076…`
- Values: mean ± sample std over seeds (n = seeds); errors in %.

| Candidate | Runs | Status | bayes_error_authors | bayes_error_val_selected | test_error_authors | test_error_val_selected | validation_error_val_selected |
|---|---|---|---|---|---|---|---|
| L64_S1 | 3/3 | COMPLETE | 20.05 ± 1.09 (n = 3) | 20.05 ± 1.09 (n = 3) | 19.94 ± 0.96 (n = 3) | 19.94 ± 0.96 (n = 3) | 19.89 ± 1.28 (n = 3) |
| L32_S2 | 3/3 | COMPLETE | 19.72 ± 0.14 (n = 3) | 19.67 ± 0.15 (n = 3) | 19.67 ± 0.40 (n = 3) | 19.79 ± 0.44 (n = 3) | 19.32 ± 0.12 (n = 3) |
| L32_S1 | 3/3 | COMPLETE | 22.40 ± 0.81 (n = 3) | 22.44 ± 0.80 (n = 3) | 22.22 ± 0.87 (n = 3) | 22.26 ± 0.84 (n = 3) | 22.11 ± 0.80 (n = 3) |
| L16_S4 | 3/3 | COMPLETE | 26.70 ± 0.31 (n = 3) | 26.77 ± 0.25 (n = 3) | 26.78 ± 0.23 (n = 3) | 26.84 ± 0.14 (n = 3) | 26.59 ± 0.33 (n = 3) |
| L16_S1 | 3/3 | COMPLETE | 33.36 ± 1.00 (n = 3) | 33.37 ± 1.02 (n = 3) | 33.56 ± 0.81 (n = 3) | 33.69 ± 1.04 (n = 3) | 33.12 ± 0.76 (n = 3) |
| L8_S8 | 3/3 | COMPLETE | 34.50 ± 0.48 (n = 3) | 34.19 ± 0.62 (n = 3) | 35.05 ± 0.24 (n = 3) | 35.07 ± 0.28 (n = 3) | 34.77 ± 0.31 (n = 3) |
| L8_S1 | 3/3 | COMPLETE | 42.08 ± 0.13 (n = 3) | 42.04 ± 0.01 (n = 3) | 42.34 ± 0.17 (n = 3) | 42.53 ± 0.02 (n = 3) | 41.83 ± 0.06 (n = 3) |
| L4_S16 | 3/3 | COMPLETE | 37.51 ± 0.92 (n = 3) | 37.51 ± 0.92 (n = 3) | 38.42 ± 1.21 (n = 3) | 38.42 ± 1.21 (n = 3) | 38.06 ± 1.02 (n = 3) |
| L2_S32 | 3/3 | COMPLETE | 37.61 ± 0.33 (n = 3) | 37.62 ± 0.32 (n = 3) | 39.80 ± 0.66 (n = 3) | 39.90 ± 0.77 (n = 3) | 39.51 ± 0.77 (n = 3) |
| L1_S64 | 3/3 | COMPLETE | 41.03 ± 0.05 (n = 3) | 41.00 ± 0.01 (n = 3) | 42.10 ± 0.05 (n = 3) | 42.19 ± 0.10 (n = 3) | 41.73 ± 0.14 (n = 3) |
