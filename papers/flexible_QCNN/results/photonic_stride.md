# Photonic QCNN on the Table III task (MerLin adaptation (simulated photonic QCNN); not the paper's QCNNFS)

| Pair | Conv stride, pool | Split | Mean (%) | 95 % CI half-width | n |
|---|---|---|---|---|---|
| 3-6 | 1-2 | test | 93.10 | 3.85 | 5 |
| 3-6 | 2-2 | test | 97.01 | 0.60 | 5 |
| 3-6 | 1-2 | test_subset | 92.66 | 6.08 | 5 |
| 3-6 | 2-2 | test_subset | 96.88 | 2.74 | 5 |
| 6-9 | 1-2 | test | 92.09 | 3.94 | 5 |
| 6-9 | 2-2 | test | 95.89 | 1.57 | 5 |
| 6-9 | 1-2 | test_subset | 90.78 | 3.96 | 5 |
| 6-9 | 2-2 | test_subset | 95.62 | 5.07 | 5 |

Tolerance: photonic conv stride 1 within -5 pp of Phase 3 exact QCNNFS (1,2), or above.

| Pair | Photonic s=1 | Phase 3 exact QCNNFS (1,2) | Paper (1,2) | Difference (pp) | Preserved | Photonic s=2 | Best photonic stride |
|---|---|---|---|---|---|---|---|
| 3-6 | 92.66 | 96.09 | 89.84 | -3.44 | True | 96.88 | 2 |
| 6-9 | 90.78 | 81.25 | 88.28 | +9.53 | True | 95.62 | 2 |
