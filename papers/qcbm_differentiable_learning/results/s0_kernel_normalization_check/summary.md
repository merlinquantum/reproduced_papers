# s0_kernel_normalization_check

COMPLETE SWEEP: 6 of 6 runs completed (seeds [0, 1, 2]).

| Candidate | Successful / expected | final.mmd_to_training (mean ± std) | final.mmd_to_target (mean ± std) | final.kl_target_to_model (mean ± std) | final.total_variation (mean ± std) | final.valid_rate (mean ± std) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| adam_exact_sum | 3 / 3 | 0.01768 ± 0.00052 | 0.01768 ± 0.00052 | 0.5214 ± 0.0078 | 0.4029 ± 0.0033 | 0.5971 ± 0.0033 | COMPLETE |
| adam_exact_mean | 3 / 3 | 0.004391 ± 4.5e-05 | 0.004391 ± 4.5e-05 | 0.5277 ± 0.0068 | 0.4057 ± 0.0023 | 0.5943 ± 0.0023 | COMPLETE |
