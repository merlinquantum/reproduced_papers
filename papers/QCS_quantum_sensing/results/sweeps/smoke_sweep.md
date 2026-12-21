# Sweep `smoke_sweep`

- Source directory (disposable): `outdir/sweeps/smoke_sweep_20261208-125308`
- Purpose: Infrastructure check of utils/run_sweep.py on the lightweight default (V5, not evidence).
- Declared metric: test_error_val_selected (%), minimize; validation-ranked top-k; mean and sample std over seeds
- Selection rule: {"reason": "infrastructure check", "rule": "none"}
- Completeness: COMPLETE SWEEP; 3/3 runs; problems: none
- Selected candidates: none (infrastructure check)
- Label: COMPLETE SWEEP
- Code: commit `['bd0976559f98f9710419b79a9ce1d1f60205f4b5']`, paper code sha256 `3e663ddab076…`
- Values: mean ± sample std over seeds (n = seeds); errors in %.

| Candidate | Runs | Status | bayes_error_authors | bayes_error_ramsey_N64 | bayes_error_val_selected | test_error_authors | test_error_val_selected | validation_error_val_selected |
|---|---|---|---|---|---|---|---|---|
| L8_S8 | 2/2 | COMPLETE | 45.15 ± 3.43 (n = 2) | — | 45.15 ± 3.43 (n = 2) | 48.70 ± 1.91 (n = 2) | 48.70 ± 1.91 (n = 2) | 48.65 ± 1.98 (n = 2) |
| ramsey_N64 | 1/1 | COMPLETE | — | 40.97 ± — (n = 1) | — | — | — | — |
