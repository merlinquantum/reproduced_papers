# p4r_m1_bas_dual_rail

COMPLETE SWEEP: 20 of 20 runs completed (seeds [0, 1, 2, 3, 4]).

| Candidate | Successful / expected | final.mmd_to_training (mean ± std) | final.mmd_to_target (mean ± std) | final.kl_target_to_model (mean ± std) | final.total_variation (mean ± std) | final.valid_rate (mean ± std) | total_measurements (mean ± std) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| adam_n2000 | 5 / 5 | 0.01933 ± 0.0037 | 0.01933 ± 0.0037 | 0.5256 ± 0.087 | 0.3881 ± 0.045 | 0.6119 ± 0.045 | 2e+06 ± 0 | COMPLETE |
| adam_n20000 | 5 / 5 | 0.009517 ± 0.0036 | 0.009517 ± 0.0036 | 0.3276 ± 0.1 | 0.2672 ± 0.074 | 0.7344 ± 0.076 | 2e+07 ± 0 | COMPLETE |
| adam_exact | 5 / 5 | 0.01053 ± 0.0061 | 0.01053 ± 0.0061 | 0.3816 ± 0.15 | 0.3048 ± 0.091 | 0.6961 ± 0.091 | 0 ± 0 | COMPLETE |
| lbfgsb_exact | 5 / 5 | 0.005492 ± 0.003 | 0.005492 ± 0.003 | 0.2747 ± 0.1 | 0.2201 ± 0.061 | 0.7799 ± 0.061 | 0 ± 0 | COMPLETE |
