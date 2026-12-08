# p5_tune_c4_adam

COMPLETE SWEEP: 3 of 3 runs completed (seeds [5]).

| Candidate | Successful / expected | final.mmd_to_training (mean ± std) | final.mmd_to_target (mean ± std) | final.kl_target_to_model (mean ± std) | final.total_variation (mean ± std) | final.valid_rate (mean ± std) | total_measurements (mean ± std) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| lr_0.01 | 1 / 1 | 0.02239 ± nan | 0.02239 ± nan | 0.646 ± nan | 0.4706 ± nan | 0.5294 ± nan | 1.118e+09 ± nan | COMPLETE |
| lr_0.03 | 1 / 1 | 0.01551 ± nan | 0.01551 ± nan | 0.4804 ± nan | 0.3778 ± nan | 0.6222 ± nan | 1.118e+09 ± nan | COMPLETE |
| lr_0.1 | 1 / 1 | 0.0029 ± nan | 0.0029 ± nan | 0.1258 ± nan | 0.1183 ± nan | 0.8866 ± nan | 1.118e+09 ± nan | COMPLETE |

Selection rule: {'select': True, 'metric': 'final.mmd_to_target', 'direction': 'minimize', 'split': 'training', 'relative_tie_tolerance': 0.05}
Selected: ['lr_0.1'] 
