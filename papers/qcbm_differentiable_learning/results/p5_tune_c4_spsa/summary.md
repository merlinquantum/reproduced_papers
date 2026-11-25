# p5_tune_c4_spsa

COMPLETE SWEEP: 3 of 3 runs completed (seeds [5]).

| Candidate | Successful / expected | final.mmd_to_training (mean ± std) | final.mmd_to_target (mean ± std) | final.kl_target_to_model (mean ± std) | final.total_variation (mean ± std) | final.valid_rate (mean ± std) | total_measurements (mean ± std) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| a_0.03 | 1 / 1 | 0.1247 ± nan | 0.1247 ± nan | 3.746 ± nan | 0.9627 ± nan | 0.03731 ± nan | 1.118e+08 ± nan | COMPLETE |
| a_0.1 | 1 / 1 | 0.114 ± nan | 0.114 ± nan | 3.493 ± nan | 0.9512 ± nan | 0.04881 ± nan | 1.118e+08 ± nan | COMPLETE |
| a_0.3 | 1 / 1 | 0.09475 ± nan | 0.09475 ± nan | 3.184 ± nan | 0.915 ± nan | 0.08496 ± nan | 1.118e+08 ± nan | COMPLETE |

Selection rule: {'select': True, 'metric': 'final.mmd_to_target', 'direction': 'minimize', 'split': 'training', 'relative_tie_tolerance': 0.05}
Selected: ['a_0.3'] 
