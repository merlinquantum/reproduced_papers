# p5_tune_rbm_mixture_h27

COMPLETE SWEEP: 18 of 18 runs completed (seeds [5, 6, 7]).

| Candidate | Successful / expected | final.mmd_to_training (mean ± std) | final.mmd_to_validation (mean ± std) | final.mmd_to_test (mean ± std) | final.mmd_to_target (mean ± std) | final.kl_target_to_model (mean ± std) | final.total_variation (mean ± std) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| lr0.001_b0.0 | 3 / 3 | 0.0001393 ± 2.4e-05 | 0.0004917 ± 6.8e-05 | 0.0004858 ± 4.4e-05 | 0.0001141 ± 1.9e-05 | 0.003073 ± 0.00029 | 0.02709 ± 0.0013 | COMPLETE |
| lr0.001_b0.9 | 3 / 3 | 3.438e-05 ± 3.8e-06 | 0.0003859 ± 7.1e-06 | 0.0003765 ± 6e-06 | 4.496e-05 ± 3.8e-06 | 0.0008756 ± 9e-05 | 0.01637 ± 0.00078 | COMPLETE |
| lr0.01_b0.0 | 3 / 3 | 0.0005827 ± 0.00012 | 0.0009855 ± 0.00032 | 0.0008881 ± 0.00022 | 0.0006343 ± 7e-05 | 0.004484 ± 0.00046 | 0.03953 ± 0.0025 | COMPLETE |
| lr0.01_b0.9 | 3 / 3 | 1.591e-05 ± 6.9e-07 | 0.0003624 ± 7.7e-06 | 0.0003546 ± 2.5e-06 | 3.334e-05 ± 3.3e-06 | 0.0006605 ± 5.1e-05 | 0.0144 ± 0.00057 | COMPLETE |
| lr0.1_b0.0 | 3 / 3 | 0.003551 ± 0.0017 | 0.003541 ± 0.0014 | 0.003628 ± 0.0015 | 0.003204 ± 0.0016 | 0.0262 ± 0.0096 | 0.09459 ± 0.022 | COMPLETE |
| lr0.1_b0.9 | 3 / 3 | 1.663e-05 ± 1.6e-06 | 0.0003635 ± 1.4e-05 | 0.0003582 ± 7.7e-06 | 3.469e-05 ± 1.8e-06 | 0.0007289 ± 6.8e-05 | 0.01523 ± 0.00075 | COMPLETE |

Selection rule: {'select': True, 'metric': 'final.mmd_to_validation', 'direction': 'minimize', 'split': 'validation', 'relative_tie_tolerance': 0.05}
Selected: ['lr0.01_b0.9', 'lr0.1_b0.9'] Tied within the declared tolerance; no single winner is declared.
