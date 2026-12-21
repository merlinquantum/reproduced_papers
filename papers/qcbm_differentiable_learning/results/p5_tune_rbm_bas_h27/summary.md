# p5_tune_rbm_bas_h27

COMPLETE SWEEP: 18 of 18 runs completed (seeds [5, 6, 7]).

| Candidate | Successful / expected | final.mmd_to_training (mean ± std) | final.mmd_to_target (mean ± std) | final.kl_target_to_model (mean ± std) | final.total_variation (mean ± std) | final.valid_rate (mean ± std) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| lr0.001_b0.0 | 3 / 3 | 0.00303 ± 0.00079 | 0.00303 ± 0.00079 | 0.2436 ± 0.035 | 0.214 ± 0.027 | 0.786 ± 0.027 | COMPLETE |
| lr0.001_b0.9 | 3 / 3 | 0.002772 ± 0.00092 | 0.002772 ± 0.00092 | 0.2306 ± 0.042 | 0.204 ± 0.033 | 0.796 ± 0.033 | COMPLETE |
| lr0.01_b0.0 | 3 / 3 | 0.01005 ± 0.0015 | 0.01005 ± 0.0015 | 0.03347 ± 0.0023 | 0.08599 ± 0.0023 | 0.9825 ± 0.00068 | COMPLETE |
| lr0.01_b0.9 | 3 / 3 | 2.107e-05 ± 3.6e-05 | 2.107e-05 ± 3.6e-05 | 0.001468 ± 6.3e-05 | 0.003202 ± 0.003 | 0.9986 ± 1.7e-05 | COMPLETE |
| lr0.1_b0.0 | 3 / 3 | 0.122 ± 0.044 | 0.122 ± 0.044 | 0.2817 ± 0.11 | 0.3009 ± 0.035 | 0.9769 ± 0.0022 | COMPLETE |
| lr0.1_b0.9 | 3 / 3 | 0.002058 ± 0.002 | 0.002058 ± 0.002 | 0.004734 ± 0.0023 | 0.02939 ± 0.024 | 0.9986 ± 0.00093 | COMPLETE |

Selection rule: {'select': True, 'metric': 'final.mmd_to_training', 'direction': 'minimize', 'split': 'training', 'relative_tie_tolerance': 0.05}
Selected: ['lr0.01_b0.9'] 
