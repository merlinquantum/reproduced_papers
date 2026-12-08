# p5_tune_rbm_bas_h30

COMPLETE SWEEP: 18 of 18 runs completed (seeds [5, 6, 7]).

| Candidate | Successful / expected | final.mmd_to_training (mean ± std) | final.mmd_to_target (mean ± std) | final.kl_target_to_model (mean ± std) | final.total_variation (mean ± std) | final.valid_rate (mean ± std) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| lr0.001_b0.0 | 3 / 3 | 0.001421 ± 0.00038 | 0.001421 ± 0.00038 | 0.159 ± 0.021 | 0.146 ± 0.018 | 0.854 ± 0.018 | COMPLETE |
| lr0.001_b0.9 | 3 / 3 | 0.001948 ± 0.00016 | 0.001948 ± 0.00016 | 0.1913 ± 0.0088 | 0.173 ± 0.0072 | 0.827 ± 0.0072 | COMPLETE |
| lr0.01_b0.0 | 3 / 3 | 0.01457 ± 0.0023 | 0.01457 ± 0.0023 | 0.04063 ± 0.0041 | 0.1027 ± 0.0072 | 0.9826 ± 0.002 | COMPLETE |
| lr0.01_b0.9 | 3 / 3 | 3.01e-05 ± 4.8e-05 | 3.01e-05 ± 4.8e-05 | 0.00139 ± 4e-05 | 0.003745 ± 0.0032 | 0.9987 ± 4.3e-05 | COMPLETE |
| lr0.1_b0.0 | 3 / 3 | 0.1134 ± 0.039 | 0.1134 ± 0.039 | 0.3336 ± 0.11 | 0.256 ± 0.027 | 0.9767 ± 0.009 | COMPLETE |
| lr0.1_b0.9 | 3 / 3 | 0.0009709 ± 0.0017 | 0.0009709 ± 0.0017 | 0.002992 ± 0.0024 | 0.01559 ± 0.024 | 0.9986 ± 0.00036 | COMPLETE |

Selection rule: {'select': True, 'metric': 'final.mmd_to_training', 'direction': 'minimize', 'split': 'training', 'relative_tie_tolerance': 0.05}
Selected: ['lr0.01_b0.9'] 
