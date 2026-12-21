Comparison: Pegasos QKA against nested dual alignment and an RBF SVM, by number of training rows M (added comparison, simulated, exact kernel values; the photonic kernel is the MerLin adaptation, not the paper's method).

Cells: mean ± sample standard deviation over seeds 0 to 9. Cost = training kernel evaluations when the test accuracy (25 rows) first reaches 95%, over the seeds that reach it. The dual method and the RBF SVM are deterministic given the rows, so their spread is not a seed spread. Wall-clock: laptop CPU, all 10 seeds, per-step test evaluation included.

Runs: stationary_10q_scaling = run_20261214-121422; stationary_10q_scaling_dual = run_20261214-121217; stationary_10q_scaling_merlin = run_20261214-121532; stationary_10q_scaling_dual_merlin = run_20261214-121512; stationary_10q_scaling_classical = run_20261214-121211.

## qubit kernel

| M | System | Seeds run | Final test accuracy (%) | Seeds reaching 95% | Cost to 95% | Total training cost | Dual cost / Pegasos cost | Dual accuracy at the Pegasos budget (%) | Wall-clock (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | Pegasos QKA, `cold_start` | 10 | 97.2 ± 4.6 | 7 | 876 ± 613 | 2130 | 4.1 | 52.0 | 5 |
| 25 | Pegasos QKA, `reported` | 10 | 92.8 ± 16.0 | 8 | 2233 ± 1845 | 3865 | 1.6 (within one std) | 100.0 | 6 |
| 25 | Nested dual alignment, `c1_lr0.05` | 10 | 100.0 ± 0.0 | 10 | 3600 ± 0 | 90000 | | | 11 |
| 25 | RBF SVM (no quantum kernel) | 10 | 79.2 ± 2.5 | n/a | n/a | n/a | | | 1 |
| 50 | Pegasos QKA, `cold_start` | 10 | 97.2 ± 5.0 | 10 | 574 ± 513 | 2266 | 19.2 | no model | 4 |
| 50 | Pegasos QKA, `reported` | 10 | 87.2 ± 20.9 | 9 | 1760 ± 1247 | 4965 | 6.3 | 44.0 | 7 |
| 50 | Nested dual alignment, `c1_lr0.05` | 10 | 100.0 ± 0.0 | 10 | 11025 ± 0 | 367500 | | | 20 |
| 50 | RBF SVM (no quantum kernel) | 10 | 68.0 ± 0.0 | n/a | n/a | n/a | | | 1 |
| 100 | Pegasos QKA, `cold_start` | 10 | 100.0 ± 0.0 | 10 | 1086 ± 928 | 2906 | 27.4 | no model | 6 |
| 100 | Pegasos QKA, `reported` | 10 | 97.6 ± 5.4 | 9 | 1878 ± 1176 | 4754 | 15.8 | no model | 7 |
| 100 | Nested dual alignment, `c1_lr0.05` | 10 | 100.0 ± 0.0 | 10 | 29700 ± 0 | 1485000 | | | 34 |
| 100 | RBF SVM (no quantum kernel) | 10 | 99.6 ± 1.3 | n/a | n/a | n/a | | | 0 |
| 175 | Pegasos QKA, `cold_start` | 10 | 100.0 ± 0.0 | 10 | 775 ± 414 | 3074 | 176.8 | no model | 6 |
| 175 | Pegasos QKA, `reported` | 10 | 88.8 ± 23.7 | 9 | 2423 ± 2288 | 5841 | 56.5 | no model | 7 |
| 175 | Nested dual alignment, `c1_lr0.05` | 10 | 100.0 ± 0.0 | 10 | 137025 ± 0 | 4567500 | | | 57 |
| 175 | RBF SVM (no quantum kernel) | 10 | 98.0 ± 2.1 | n/a | n/a | n/a | | | 2 |

Slope of log cost against log M: nested dual alignment 1.81; Pegasos `cold_start` 0.05; Pegasos `reported` 0.04.

Decision rule, Pegasos `cold_start`: PARTIALLY_SUPPORTED (cheaper by more than one standard deviation at 4 of 4 sizes; at least 8 seeds reach 95% at 3 of 4; final accuracy not below the dual one by more than its standard deviation at 4 of 4; ratio grows with M).
Decision rule, Pegasos `reported`: PARTIALLY_SUPPORTED (cheaper by more than one standard deviation at 3 of 4 sizes; at least 8 seeds reach 95% at 4 of 4; final accuracy not below the dual one by more than its standard deviation at 4 of 4; ratio grows with M).

## photonic kernel

| M | System | Seeds run | Final test accuracy (%) | Seeds reaching 95% | Cost to 95% | Total training cost | Dual cost / Pegasos cost | Dual accuracy at the Pegasos budget (%) | Wall-clock (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | Pegasos QKA, `c500_lr0.2` | 10 | 96.4 ± 5.1 | 8 | 1407 ± 1001 | 4132 | 9.0 | 52.0 | 1 |
| 25 | Pegasos QKA, `reported` | 10 | 77.6 ± 24.5 | 5 | 1990 ± 1511 | 4251 | 6.3 | 52.0 | 2 |
| 25 | Nested dual alignment, `c1_lr0.05` | 10 | 100.0 ± 0.0 | 10 | 12600 ± 0 | 90000 | | | 3 |
| 25 | RBF SVM (no quantum kernel) | 10 | 79.2 ± 2.5 | n/a | n/a | n/a | | | 1 |
| 50 | Pegasos QKA, `c500_lr0.2` | 10 | 96.4 ± 3.0 | 10 | 1952 ± 993 | 5083 | 16.9 | 48.0 | 2 |
| 50 | Pegasos QKA, `reported` | 10 | 82.8 ± 18.8 | 7 | 1412 ± 749 | 5838 | 23.4 | 48.0 | 1 |
| 50 | Nested dual alignment, `c1_lr0.05` | 10 | 100.0 ± 0.0 | 10 | 33075 ± 0 | 367500 | | | 3 |
| 50 | RBF SVM (no quantum kernel) | 10 | 68.0 ± 0.0 | n/a | n/a | n/a | | | 1 |
| 100 | Pegasos QKA, `c500_lr0.2` | 10 | 91.2 ± 12.2 | 10 | 1733 ± 1195 | 5735 | 77.1 | no model | 1 |
| 100 | Pegasos QKA, `reported` | 10 | 85.6 ± 23.2 | 8 | 2793 ± 3003 | 6608 | 47.9 | no model | 2 |
| 100 | Nested dual alignment, `c1_lr0.05` | 10 | 100.0 ± 0.0 | 10 | 133650 ± 0 | 1485000 | | | 5 |
| 100 | RBF SVM (no quantum kernel) | 10 | 99.6 ± 1.3 | n/a | n/a | n/a | | | 0 |
| 175 | Pegasos QKA, `c500_lr0.2` | 10 | 94.0 ± 16.2 | 10 | 1749 ± 1143 | 5243 | 130.6 | no model | 1 |
| 175 | Pegasos QKA, `reported` | 10 | 96.4 ± 4.4 | 8 | 3051 ± 1473 | 7519 | 74.9 | no model | 1 |
| 175 | Nested dual alignment, `c1_lr0.05` | 10 | 96.0 ± 0.0 | 10 | 228375 ± 0 | 4567500 | | | 7 |
| 175 | RBF SVM (no quantum kernel) | 10 | 98.0 ± 2.1 | n/a | n/a | n/a | | | 2 |

Slope of log cost against log M: nested dual alignment 1.55; Pegasos `c500_lr0.2` 0.08; Pegasos `reported` 0.30.

Decision rule, Pegasos `c500_lr0.2`: PARTIALLY_SUPPORTED (cheaper by more than one standard deviation at 4 of 4 sizes; at least 8 seeds reach 95% at 4 of 4; final accuracy not below the dual one by more than its standard deviation at 3 of 4; ratio grows with M).
Decision rule, Pegasos `reported`: PARTIALLY_SUPPORTED (cheaper by more than one standard deviation at 4 of 4 sizes; at least 8 seeds reach 95% at 2 of 4; final accuracy not below the dual one by more than its standard deviation at 4 of 4; ratio grows with M).

