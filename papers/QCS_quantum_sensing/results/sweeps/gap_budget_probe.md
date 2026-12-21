# Sweep `gap_budget_probe`

- Source directory (disposable): `outdir/sweeps/gap_budget_probe_20261208-155834`
- Purpose: Gap diagnosis: test whether the E1 (Fig. 2, N = L = 64) and E5 (4-class Fig. 3, fixed entanglers) gaps to the paper shrink with more training per restart, all else fixed. Budget per restart rises from 2 x 40 = 80 epochs to 4 x 100 = 400 epochs (E1) or 2 x 100 = 200 epochs (E5). The number of restarts falls to 1 so that the probe stays within about 1 h of wall time.
- Declared metric: E1: bayes_error_val_selected; E5: test_error_val_selected. Each is the error of the validation-selected candidate of a single restart, so the comparison is with the per-restart candidates of the reduced sweeps. Mean and sample std over seeds 0,1,2.
- Selection rule: {"reason": "diagnostic probe; the hypothesis is supported if the probe mean falls below the reduced-sweep mean by more than the sum of the seed stds.", "rule": "none"}
- Completeness: COMPLETE SWEEP; 6/6 runs; problems: none
- Selected candidates: none (diagnostic probe; the hypothesis is supported if the probe mean falls below the reduced-sweep mean by more than the sum of the seed stds.)
- Label: COMPLETE SWEEP
- Code: commit `['bd0976559f98f9710419b79a9ce1d1f60205f4b5']`, paper code sha256 `bc7d0bc7f6b6…`
- Values: mean ± sample std over seeds (n = seeds); errors in %.

| Candidate | Runs | Status | bayes_error_authors | bayes_error_val_selected | test_error_authors | test_error_val_selected | validation_error_val_selected |
|---|---|---|---|---|---|---|---|
| 4class_qcs_ent_fixed_long | 3/3 | COMPLETE | — | — | 26.48 ± 5.29 (n = 3) | 26.48 ± 5.29 (n = 3) | 26.45 ± 5.24 (n = 3) |
| L64_S1_long | 3/3 | COMPLETE | 18.61 ± 3.13 (n = 3) | 18.61 ± 3.13 (n = 3) | 18.72 ± 3.02 (n = 3) | 18.72 ± 3.02 (n = 3) | 18.49 ± 3.27 (n = 3) |
