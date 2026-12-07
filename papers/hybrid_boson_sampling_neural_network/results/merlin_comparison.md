# Phase 4: MerLin kernel vs Phase 3 permanent kernel (paired)

Rule (LOG.md, Phase 4 Adaptation Plan): preserved when |mean Δ| ≤ 1.0 pp and |mean Δ| ≤ 2 SE. Accuracies in %; Δ = MerLin − Phase 3, same split, seed and initialisation.

## merlin_ionosphere (scope paper-accurate; COMPLETE SWEEP 20/20)

| n | reps | MerLin | Phase 3 | mean Δ | SE | max abs Δ | identical | preserved | tuned-C mean Δ | s/run MerLin | s/run Phase 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 5 | 88.73 ± 3.59 | 88.73 ± 3.59 | +0.000 | 0.000 | 0.000 | 5/5 | yes | 0.000 | 7 | 2 |
| 3 | 5 | 91.83 ± 2.71 | 91.83 ± 2.71 | +0.000 | 0.000 | 0.000 | 5/5 | yes | 0.000 | 8 | 2 |
| 4 | 5 | 92.39 ± 2.56 | 92.39 ± 2.56 | +0.000 | 0.000 | 0.000 | 5/5 | yes | 0.000 | 12 | 4 |
| 5 | 5 | 93.52 ± 2.36 | 93.52 ± 2.36 | +0.000 | 0.000 | 0.000 | 5/5 | yes | 0.000 | 19 | 7 |

## merlin_mnist (scope paper-accurate; COMPLETE SWEEP 3/3)

| n | reps | MerLin | Phase 3 | mean Δ | SE | max abs Δ | identical | preserved | tuned-C mean Δ | s/run MerLin | s/run Phase 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 3 | 92.95 ± 0.16 | 92.95 ± 0.16 | +0.000 | 0.000 | 0.000 | 3/3 | yes | 0.000 | 10635 | 82 |

### Evaluation-only MerLin noise (frozen networks, new SVM, C = 1)

| setting | noise | test accuracy | K_ii mean | K_ij mean (i≠j) | s |
|---|---|---|---|---|---|
| ideal | none | 92.95 ± 0.16 | 1.0000 | 0.1022 | 27 |
| indistinguishability_0p80 | {'indistinguishability': 0.8} | 92.95 ± 0.21 | 1.0000 | 0.1115 | 44 |
| indistinguishability_0p90 | {'indistinguishability': 0.9} | 93.04 ± 0.16 | 1.0000 | 0.1068 | 44 |
| indistinguishability_0p95 | {'indistinguishability': 0.95} | 92.95 ± 0.16 | 1.0000 | 0.1045 | 44 |
| phase_error_0p02 | {'phase_error': 0.02} | 92.76 ± 0.21 | 0.9966 | 0.1019 | 28 |
| phase_error_0p04 | {'phase_error': 0.04} | 92.48 ± 0.53 | 0.9863 | 0.1012 | 28 |
| phase_error_0p06 | {'phase_error': 0.06} | 92.30 ± 0.64 | 0.9696 | 0.1000 | 28 |
| transmittance_0p50 | {'transmittance': 0.5} | 89.68 ± 0.90 | 0.1250 | 0.0687 | 28 |
| transmittance_0p70 | {'transmittance': 0.7} | 91.78 ± 0.77 | 0.1951 | 0.0494 | 28 |
| transmittance_0p90 | {'transmittance': 0.9} | 92.39 ± 0.16 | 0.5514 | 0.0684 | 28 |
