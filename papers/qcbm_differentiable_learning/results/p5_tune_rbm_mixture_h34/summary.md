# p5_tune_rbm_mixture_h34

COMPLETE SWEEP: 18 of 18 runs completed (seeds [5, 6, 7]).

| Candidate | Successful / expected | final.mmd_to_training (mean ± std) | final.mmd_to_validation (mean ± std) | final.mmd_to_test (mean ± std) | final.mmd_to_target (mean ± std) | final.kl_target_to_model (mean ± std) | final.total_variation (mean ± std) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| lr0.001_b0.0 | 3 / 3 | 0.0001603 ± 8.4e-06 | 0.0006223 ± 1.4e-05 | 0.00048 ± 9.8e-06 | 0.0001634 ± 9.6e-06 | 0.003794 ± 8.9e-05 | 0.03062 ± 0.00046 | COMPLETE |
| lr0.001_b0.9 | 3 / 3 | 4.033e-05 ± 1.7e-06 | 0.0003943 ± 3.9e-06 | 0.0003813 ± 8.3e-06 | 4.913e-05 ± 1.1e-06 | 0.000869 ± 4.6e-05 | 0.01616 ± 0.00025 | COMPLETE |
| lr0.01_b0.0 | 3 / 3 | 0.0006661 ± 0.00036 | 0.001286 ± 0.00038 | 0.0009698 ± 0.00039 | 0.0008231 ± 0.00041 | 0.007126 ± 0.0037 | 0.04782 ± 0.012 | COMPLETE |
| lr0.01_b0.9 | 3 / 3 | 4.231e-05 ± 4.4e-05 | 0.0004347 ± 0.00012 | 0.0003692 ± 3e-05 | 7.515e-05 ± 7e-05 | 0.00084 ± 0.00033 | 0.01638 ± 0.0034 | COMPLETE |
| lr0.1_b0.0 | 3 / 3 | 0.004598 ± 0.00093 | 0.005211 ± 0.0014 | 0.004891 ± 0.0007 | 0.004717 ± 0.001 | 0.04134 ± 0.0057 | 0.1172 ± 0.011 | COMPLETE |
| lr0.1_b0.9 | 3 / 3 | 1.617e-05 ± 1.1e-06 | 0.0003609 ± 6e-06 | 0.0003587 ± 7e-06 | 3.511e-05 ± 2.4e-06 | 0.0007231 ± 3.5e-05 | 0.01511 ± 0.00031 | COMPLETE |

Selection rule: {'select': True, 'metric': 'final.mmd_to_validation', 'direction': 'minimize', 'split': 'validation', 'relative_tie_tolerance': 0.05}
Selected: ['lr0.1_b0.9'] 
