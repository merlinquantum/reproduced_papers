# Phase 5 comparison on the Table III task (full test pair unless noted)

| System | Role | Provenance | Pair | Stride | Runs | Test acc. (%) | 128-subset acc. (%) | Params | Wall-clock / run (s) | Status |
|---|---|---|---|---|---:|---:|---:|---|---:|---|
| QCNNFS exact | paper method, noise-free limit | local Phase 3 | 6-9 | 1-1 | 5/5 | 93.05 ± 0.62 | 93.44 ± 5.16 | [12] | 14 | COMPLETE |
| QCNNFS exact | paper method, noise-free limit | local Phase 3 | 6-9 | 1-2 | 5/5 | 80.01 ± 0.12 | 81.25 ± 4.34 | [6] | 13 | COMPLETE |
| QCNNFS exact | paper method, noise-free limit | local Phase 3 | 6-9 | 2-1 | 5/5 | 97.87 ± 0.11 | 97.50 ± 1.59 | [6] | 13 | COMPLETE |
| QCNNFS exact | paper method, noise-free limit | local Phase 3 | 3-6 | 1-1 | 5/5 | 98.23 ± 0.19 | 97.81 ± 1.26 | [12] | 15 | COMPLETE |
| QCNNFS exact | paper method, noise-free limit | local Phase 3 | 3-6 | 1-2 | 5/5 | 97.13 ± 0.03 | 96.09 ± 2.38 | [6] | 15 | COMPLETE |
| QCNNFS exact | paper method, noise-free limit | local Phase 3 | 3-6 | 2-1 | 5/5 | 96.78 ± 0.16 | 97.34 ± 1.62 | [6] | 14 | COMPLETE |
| QCNNFS t=2 (paper precision) | paper method, stated precision | local Phase 3 | 6-9 | 1-1 | 5/5 | 50.11 ± 2.14 | 48.59 ± 4.25 | [12] | 14 | COMPLETE |
| QCNNFS t=2 (paper precision) | paper method, stated precision | local Phase 3 | 6-9 | 1-2 | 5/5 | 49.95 ± 1.02 | 51.09 ± 7.21 | [6] | 13 | COMPLETE |
| QCNNFS t=2 (paper precision) | paper method, stated precision | local Phase 3 | 6-9 | 2-1 | 5/5 | 50.29 ± 1.39 | 49.53 ± 7.47 | [6] | 13 | COMPLETE |
| QCNNFS t=2 (paper precision) | paper method, stated precision | local Phase 3 | 3-6 | 1-1 | 5/5 | 49.66 ± 1.11 | 47.50 ± 5.24 | [12] | 15 | COMPLETE |
| QCNNFS t=2 (paper precision) | paper method, stated precision | local Phase 3 | 3-6 | 1-2 | 5/5 | 49.95 ± 1.06 | 49.22 ± 5.27 | [6] | 15 | COMPLETE |
| QCNNFS t=2 (paper precision) | paper method, stated precision | local Phase 3 | 3-6 | 2-1 | 5/5 | 49.52 ± 2.38 | 48.28 ± 5.88 | [6] | 14 | COMPLETE |
| Linear CPNN | B1 (= exact QCNNFS decision) | local Phase 3 | 6-9 | 1-1 | 5/5 | 93.05 ± 0.62 | 93.44 ± 5.16 | [12] | 14 | COMPLETE |
| Linear CPNN | B1 (= exact QCNNFS decision) | local Phase 3 | 6-9 | 1-2 | 5/5 | 80.01 ± 0.12 | 81.25 ± 4.34 | [6] | 13 | COMPLETE |
| Linear CPNN | B1 (= exact QCNNFS decision) | local Phase 3 | 6-9 | 2-1 | 5/5 | 97.87 ± 0.11 | 97.50 ± 1.59 | [6] | 13 | COMPLETE |
| Linear CPNN | B1 (= exact QCNNFS decision) | local Phase 3 | 3-6 | 1-1 | 5/5 | 98.23 ± 0.19 | 97.81 ± 1.26 | [12] | 15 | COMPLETE |
| Linear CPNN | B1 (= exact QCNNFS decision) | local Phase 3 | 3-6 | 1-2 | 5/5 | 97.13 ± 0.03 | 96.09 ± 2.38 | [6] | 15 | COMPLETE |
| Linear CPNN | B1 (= exact QCNNFS decision) | local Phase 3 | 3-6 | 2-1 | 5/5 | 96.78 ± 0.16 | 97.34 ± 1.62 | [6] | 14 | COMPLETE |
| LeakyReLU CPNN | B3 nonlinear, matched size | local Phase 3 | 6-9 | 1-1 | 5/5 | 96.19 ± 2.44 | 96.41 ± 2.43 | [15] | 14 | COMPLETE |
| LeakyReLU CPNN | B3 nonlinear, matched size | local Phase 3 | 6-9 | 1-2 | 5/5 | 91.15 ± 6.07 | 92.03 ± 7.92 | [9] | 15 | COMPLETE |
| LeakyReLU CPNN | B3 nonlinear, matched size | local Phase 3 | 6-9 | 2-1 | 5/5 | 97.91 ± 0.36 | 97.19 ± 1.47 | [9] | 14 | COMPLETE |
| LeakyReLU CPNN | B3 nonlinear, matched size | local Phase 3 | 3-6 | 1-1 | 5/5 | 98.56 ± 0.44 | 97.81 ± 1.06 | [15] | 15 | COMPLETE |
| LeakyReLU CPNN | B3 nonlinear, matched size | local Phase 3 | 3-6 | 1-2 | 5/5 | 97.41 ± 0.85 | 96.41 ± 1.89 | [9] | 14 | COMPLETE |
| LeakyReLU CPNN | B3 nonlinear, matched size | local Phase 3 | 3-6 | 2-1 | 5/5 | 97.32 ± 0.83 | 97.03 ± 1.87 | [9] | 14 | COMPLETE |
| Logistic regression | B2 linear on 16 pixels | local Phase 3 | 6-9 | n/a | 5/5 | 98.91 ± 0.03 | 98.75 ± 1.30 | [34] | 8 | COMPLETE |
| Logistic regression | B2 linear on 16 pixels | local Phase 3 | 3-6 | n/a | 5/5 | 99.15 ± 0.03 | 98.75 ± 0.87 | [34] | 7 | COMPLETE |
| Majority class | B4 floor | local Phase 3 | 6-9 | n/a | 5/5 | 51.30 ± 0.00 | 49.69 ± 3.11 | [0] |  | COMPLETE |
| Majority class | B4 floor | local Phase 3 | 3-6 | n/a | 5/5 | 51.32 ± 0.00 | 48.75 ± 3.73 | [0] |  | COMPLETE |
| Photonic QCNN s=1, pool 2 | MerLin adaptation | local Phase 4 (simulated) | 6-9 | 1-2 | 5/5 | 92.09 ± 3.94 | 90.78 ± 3.96 | [16] | 520 | COMPLETE |
| Photonic QCNN s=1, pool 2 | MerLin adaptation | local Phase 4 (simulated) | 3-6 | 1-2 | 5/5 | 93.10 ± 3.85 | 92.66 ± 6.08 | [16] | 425 | COMPLETE |
| Photonic QCNN s=2, pool 2 | MerLin adaptation | local Phase 4 (simulated) | 6-9 | 2-2 | 5/5 | 95.89 ± 1.57 | 95.62 ± 5.07 | [16] | 423 | COMPLETE |
| Photonic QCNN s=2, pool 2 | MerLin adaptation | local Phase 4 (simulated) | 3-6 | 2-2 | 5/5 | 97.01 ± 0.60 | 96.88 ± 2.74 | [16] | 372 | COMPLETE |

Paper-reported (single run, 128 images): 6-9 1-1: 89.06; 6-9 1-2: 88.28; 6-9 2-1: 96.88; 3-6 1-1: 92.97; 3-6 1-2: 89.84; 3-6 2-1: 89.84

Pairwise rule: paired by seed; a win needs the 95 % t-interval of the difference to exclude 0 and |mean| ≥ 1 pp, else tie.

| A | B | Pair | Stride A / B | Split | Mean diff A−B (pp) | Seeds A>B | Outcome |
|---|---|---|---|---|---:|---:|---|
| QCNNFS exact | LeakyReLU CPNN | 6-9 | 1-1 / 1-1 | test | -3.14 ± 2.70 | 1/5 | LeakyReLU CPNN better |
| QCNNFS exact | LeakyReLU CPNN | 6-9 | 1-1 / 1-1 | test_subset | -2.97 ± 4.36 | 1/5 | tie |
| QCNNFS exact | LeakyReLU CPNN | 3-6 | 1-1 / 1-1 | test | -0.33 ± 0.55 | 1/5 | tie |
| QCNNFS exact | LeakyReLU CPNN | 3-6 | 1-1 / 1-1 | test_subset | +0.00 ± 1.68 | 1/5 | tie |
| QCNNFS exact | LeakyReLU CPNN | 6-9 | 1-2 / 1-2 | test | -11.14 ± 5.98 | 0/5 | LeakyReLU CPNN better |
| QCNNFS exact | LeakyReLU CPNN | 6-9 | 1-2 / 1-2 | test_subset | -10.78 ± 4.47 | 0/5 | LeakyReLU CPNN better |
| QCNNFS exact | LeakyReLU CPNN | 3-6 | 1-2 / 1-2 | test | -0.27 ± 0.87 | 1/5 | tie |
| QCNNFS exact | LeakyReLU CPNN | 3-6 | 1-2 / 1-2 | test_subset | -0.31 ± 1.11 | 1/5 | tie |
| QCNNFS exact | LeakyReLU CPNN | 6-9 | 2-1 / 2-1 | test | -0.03 ± 0.26 | 1/5 | tie |
| QCNNFS exact | LeakyReLU CPNN | 6-9 | 2-1 / 2-1 | test_subset | +0.31 ± 0.53 | 2/5 | tie |
| QCNNFS exact | LeakyReLU CPNN | 3-6 | 2-1 / 2-1 | test | -0.54 ± 0.74 | 2/5 | tie |
| QCNNFS exact | LeakyReLU CPNN | 3-6 | 2-1 / 2-1 | test_subset | +0.31 ± 1.62 | 2/5 | tie |
| QCNNFS exact | Logistic regression | 6-9 | 1-1 / n/a | test | -5.87 ± 0.63 | 0/5 | Logistic regression better |
| QCNNFS exact | Logistic regression | 6-9 | 1-1 / n/a | test_subset | -5.31 ± 4.72 | 0/5 | Logistic regression better |
| QCNNFS exact | Logistic regression | 3-6 | 1-1 / n/a | test | -0.91 ± 0.18 | 0/5 | tie |
| QCNNFS exact | Logistic regression | 3-6 | 1-1 / n/a | test_subset | -0.94 ± 0.81 | 0/5 | tie |
| QCNNFS exact | Logistic regression | 6-9 | 1-2 / n/a | test | -18.90 ± 0.14 | 0/5 | Logistic regression better |
| QCNNFS exact | Logistic regression | 6-9 | 1-2 / n/a | test_subset | -17.50 ± 4.48 | 0/5 | Logistic regression better |
| QCNNFS exact | Logistic regression | 3-6 | 1-2 / n/a | test | -2.01 ± 0.03 | 0/5 | Logistic regression better |
| QCNNFS exact | Logistic regression | 3-6 | 1-2 / n/a | test_subset | -2.66 ± 2.01 | 0/5 | Logistic regression better |
| QCNNFS exact | Logistic regression | 6-9 | 2-1 / n/a | test | -1.04 ± 0.13 | 0/5 | Logistic regression better |
| QCNNFS exact | Logistic regression | 6-9 | 2-1 / n/a | test_subset | -1.25 ± 0.87 | 0/5 | Logistic regression better |
| QCNNFS exact | Logistic regression | 3-6 | 2-1 / n/a | test | -2.37 ± 0.14 | 0/5 | Logistic regression better |
| QCNNFS exact | Logistic regression | 3-6 | 2-1 / n/a | test_subset | -1.41 ± 1.87 | 1/5 | tie |
| QCNNFS t=2 (paper precision) | Majority class | 6-9 | 1-1 / n/a | test | -1.19 ± 2.14 | 1/5 | tie |
| QCNNFS t=2 (paper precision) | Majority class | 6-9 | 1-1 / n/a | test_subset | -1.09 ± 5.21 | 2/5 | tie |
| QCNNFS t=2 (paper precision) | Majority class | 3-6 | 1-1 / n/a | test | -1.66 ± 1.11 | 0/5 | Majority class better |
| QCNNFS t=2 (paper precision) | Majority class | 3-6 | 1-1 / n/a | test_subset | -1.25 ± 6.98 | 2/5 | tie |
| QCNNFS t=2 (paper precision) | Majority class | 6-9 | 1-2 / n/a | test | -1.34 ± 1.02 | 1/5 | Majority class better |
| QCNNFS t=2 (paper precision) | Majority class | 6-9 | 1-2 / n/a | test_subset | +1.41 ± 5.84 | 2/5 | tie |
| QCNNFS t=2 (paper precision) | Majority class | 3-6 | 1-2 / n/a | test | -1.37 ± 1.06 | 0/5 | Majority class better |
| QCNNFS t=2 (paper precision) | Majority class | 3-6 | 1-2 / n/a | test_subset | +0.47 ± 3.47 | 2/5 | tie |
| QCNNFS t=2 (paper precision) | Majority class | 6-9 | 2-1 / n/a | test | -1.01 ± 1.39 | 1/5 | tie |
| QCNNFS t=2 (paper precision) | Majority class | 6-9 | 2-1 / n/a | test_subset | -0.16 ± 6.80 | 2/5 | tie |
| QCNNFS t=2 (paper precision) | Majority class | 3-6 | 2-1 / n/a | test | -1.80 ± 2.38 | 1/5 | tie |
| QCNNFS t=2 (paper precision) | Majority class | 3-6 | 2-1 / n/a | test_subset | -0.47 ± 6.56 | 2/5 | tie |
| Photonic QCNN s=1, pool 2 | QCNNFS exact | 6-9 | 1-2 / 1-2 | test | +12.08 ± 4.01 | 5/5 | Photonic QCNN s=1, pool 2 better |
| Photonic QCNN s=1, pool 2 | QCNNFS exact | 6-9 | 1-2 / 1-2 | test_subset | +9.53 ± 5.71 | 5/5 | Photonic QCNN s=1, pool 2 better |
| Photonic QCNN s=1, pool 2 | QCNNFS exact | 3-6 | 1-2 / 1-2 | test | -4.03 ± 3.85 | 0/5 | QCNNFS exact better |
| Photonic QCNN s=1, pool 2 | QCNNFS exact | 3-6 | 1-2 / 1-2 | test_subset | -3.44 ± 6.60 | 1/5 | tie |
| Photonic QCNN s=1, pool 2 | LeakyReLU CPNN | 6-9 | 1-2 / 1-2 | test | +0.94 ± 8.55 | 2/5 | tie |
| Photonic QCNN s=1, pool 2 | LeakyReLU CPNN | 6-9 | 1-2 / 1-2 | test_subset | -1.25 ± 9.86 | 2/5 | tie |
| Photonic QCNN s=1, pool 2 | LeakyReLU CPNN | 3-6 | 1-2 / 1-2 | test | -4.31 ± 4.17 | 0/5 | LeakyReLU CPNN better |
| Photonic QCNN s=1, pool 2 | LeakyReLU CPNN | 3-6 | 1-2 / 1-2 | test_subset | -3.75 ± 7.14 | 2/5 | tie |
| Photonic QCNN s=1, pool 2 | Logistic regression | 6-9 | 1-2 / n/a | test | -6.82 ± 3.94 | 0/5 | Logistic regression better |
| Photonic QCNN s=1, pool 2 | Logistic regression | 6-9 | 1-2 / n/a | test_subset | -7.97 ± 4.57 | 0/5 | Logistic regression better |
| Photonic QCNN s=1, pool 2 | Logistic regression | 3-6 | 1-2 / n/a | test | -6.05 ± 3.84 | 0/5 | Logistic regression better |
| Photonic QCNN s=1, pool 2 | Logistic regression | 3-6 | 1-2 / n/a | test_subset | -6.09 ± 5.59 | 0/5 | Logistic regression better |
| Photonic QCNN s=2, pool 2 | Logistic regression | 6-9 | 2-2 / n/a | test | -3.02 ± 1.58 | 0/5 | Logistic regression better |
| Photonic QCNN s=2, pool 2 | Logistic regression | 6-9 | 2-2 / n/a | test_subset | -3.12 ± 5.04 | 0/5 | tie |
| Photonic QCNN s=2, pool 2 | Logistic regression | 3-6 | 2-2 / n/a | test | -2.13 ± 0.59 | 0/5 | Logistic regression better |
| Photonic QCNN s=2, pool 2 | Logistic regression | 3-6 | 2-2 / n/a | test_subset | -1.88 ± 2.01 | 0/5 | tie |
