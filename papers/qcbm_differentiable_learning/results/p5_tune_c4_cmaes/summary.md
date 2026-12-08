# p5_tune_c4_cmaes

COMPLETE SWEEP: 3 of 3 runs completed (seeds [5]).

| Candidate | Successful / expected | final.mmd_to_training (mean ± std) | final.mmd_to_target (mean ± std) | final.kl_target_to_model (mean ± std) | final.total_variation (mean ± std) | final.valid_rate (mean ± std) | total_measurements (mean ± std) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| sigma_0.1 | 1 / 1 | 0.03513 ± nan | 0.03513 ± nan | 0.9045 ± nan | 0.556 ± nan | 0.444 ± nan | 1e+09 ± nan | COMPLETE |
| sigma_0.3 | 1 / 1 | 0.002292 ± nan | 0.002292 ± nan | 0.1328 ± nan | 0.1229 ± nan | 0.8771 ± nan | 1e+09 ± nan | COMPLETE |
| sigma_1.0 | 1 / 1 | 0.00101 ± nan | 0.00101 ± nan | 0.09865 ± nan | 0.09365 ± nan | 0.9063 ± nan | 1e+09 ± nan | COMPLETE |

Selection rule: {'select': True, 'metric': 'final.mmd_to_target', 'direction': 'minimize', 'split': 'training', 'relative_tie_tolerance': 0.05}
Selected: ['sigma_1.0'] 
