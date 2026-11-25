# s4_e5_gaussian_mixture_lr

COMPLETE SWEEP: 15 of 15 runs completed (seeds [0, 1, 2, 3, 4]).

| Candidate | Successful / expected | final.mmd_to_training (mean ± std) | final.mmd_to_validation (mean ± std) | final.mmd_to_test (mean ± std) | final.mmd_to_target (mean ± std) | final.kl_target_to_model (mean ± std) | final.total_variation (mean ± std) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| lr_0.01 | 5 / 5 | 0.0003491 ± 6.6e-05 | 0.0006678 ± 5.5e-05 | 0.0006908 ± 4.4e-05 | 0.0003619 ± 7.1e-05 | 0.2042 ± 0.05 | 0.2026 ± 0.028 | COMPLETE |
| lr_0.03 | 5 / 5 | 0.0003613 ± 5.9e-05 | 0.0007195 ± 8.4e-05 | 0.0007665 ± 8.5e-05 | 0.0004018 ± 7.7e-05 | 0.1391 ± 0.077 | 0.1709 ± 0.055 | COMPLETE |
| lr_0.1 | 5 / 5 | 0.0005553 ± 8.8e-05 | 0.0009711 ± 0.00014 | 0.0008402 ± 0.00011 | 0.0005777 ± 9.4e-05 | 0.1946 ± 0.067 | 0.2059 ± 0.034 | COMPLETE |

Selection rule: {'select': True, 'metric': 'final.mmd_to_validation', 'direction': 'minimize', 'split': 'validation', 'relative_tie_tolerance': 0.05}
Selected: ['lr_0.01'] 
