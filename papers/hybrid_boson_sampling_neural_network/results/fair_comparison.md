# Phase 5: fair paired comparison

Protocol: Phase 5 Comparison Plan (2026-12-04T21:40:00Z). Test accuracy in %, mean ± sample std over the paired repetitions; Δ = first system − second, same split and seed. Verdict for the first system: **higher** or **lower** when |mean Δ| > 2 SE(Δ), otherwise **tie**. No overall leader is selected.

## Ionosphere

| system | role | provenance | scope | runs | params | s/run | matching | status |
|---|---|---|---|---|---|---|---|---|
| Photonic kernel n = 5 | method (reproduced) | local run (machine B) | paper-accurate | COMPLETE 25/25 | 1050 | 6.6 | reference | reference |
| paper_linear | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 0.0 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| paper_sigmoid | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 0.0 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| paper_nn | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 1112 | 0.3 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| tuned_linear | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 1.1 | same data; 5 CV configurations | COMMENSURABLE |
| tuned_rbf | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 0.2 | same data; 25 CV configurations | COMMENSURABLE |
| tuned_sigmoid | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 0.3 | same data; 50 CV configurations | COMMENSURABLE |
| tuned_nn | B2 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 1112 | 0.5 | same NN architecture as the paper; lr grid, early stopping | COMMENSURABLE |
| Gaussian kernel on trained embedding | B3 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 1050 | 0.7 | same network, loss, 50 steps, SVM protocol | COMMENSURABLE |
| Distinguishable-photon kernel n = 1..5 | B4 | local run (machine B) | paper-accurate | COMPLETE 25/25 | 1050 | 2.5 | same circuit, network, loss, 50 steps, n | COMMENSURABLE |
| MerLin FidelityKernel n = [2, 3, 4, 5] | MerLin adaptation (Phase 4) | local run (machine B) | paper-accurate | COMPLETE 20/20 | 1050 | 11.2 | same network, loss, SVM protocol; repetitions [0, 1, 2, 3, 4] | COMMENSURABLE |
| Paper Table I | paper-reported | paper (arXiv:2510.13332v2) | paper-reported | single values, no seeds | - | - | not paired | INCOMPARABLE (no per-seed values; context only) |

Paper-reported Table I (context only): quantum 93.24, linear 86.20, sigmoid 64.79, nn 64.79
B4 sanity check, n = 1 equals the photonic kernel: max |Δ| = 0.00e+00 pp

| claim | metric | first | second | first acc | second acc | mean Δ | SE | 2 SE | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C1 | C=1 | photonic n=5 | tuned_linear | 93.52 ± 2.36 | 85.92 ± 4.11 | +7.61 | 1.14 | 2.29 | higher |
| C1 | C=1 | photonic n=5 | tuned_rbf | 93.52 ± 2.36 | 93.52 ± 2.56 | +0.00 | 0.77 | 1.54 | tie |
| C1 | C=1 | photonic n=5 | tuned_sigmoid | 93.52 ± 2.36 | 85.35 ± 3.81 | +8.17 | 0.82 | 1.64 | higher |
| paper | C=1 | photonic n=5 | paper_linear | 93.52 ± 2.36 | 86.20 ± 4.61 | +7.32 | 1.29 | 2.58 | higher |
| paper | C=1 | photonic n=5 | paper_sigmoid | 93.52 ± 2.36 | 64.79 ± 7.18 | +28.73 | 2.42 | 4.85 | higher |
| paper | C=1 | photonic n=5 | paper_nn | 93.52 ± 2.36 | 64.79 ± 7.18 | +28.73 | 2.42 | 4.85 | higher |
| C2 | C=1 | photonic n=5 | B2 tuned_nn | 93.52 ± 2.36 | 85.92 ± 3.98 | +7.61 | 0.96 | 1.91 | higher |
| C2 | C=1 | photonic n=5 | B3 gaussian | 93.52 ± 2.36 | 93.52 ± 3.24 | -0.00 | 0.63 | 1.26 | tie |
| C3 | C=1 | photonic n=1 | B4 n=1 | 87.61 ± 3.51 | 87.61 ± 3.51 | +0.00 | 0.00 | 0.00 | tie |
| C3 | C=1 | photonic n=2 | B4 n=2 | 88.73 ± 3.59 | 89.01 ± 3.05 | -0.28 | 0.53 | 1.05 | tie |
| C3 | C=1 | photonic n=3 | B4 n=3 | 91.83 ± 2.71 | 90.99 ± 2.14 | +0.85 | 0.34 | 0.69 | higher |
| C3 | C=1 | photonic n=4 | B4 n=4 | 92.39 ± 2.56 | 91.55 ± 2.23 | +0.85 | 0.34 | 0.69 | higher |
| C3 | C=1 | photonic n=5 | B4 n=5 | 93.52 ± 2.36 | 92.96 ± 1.99 | +0.56 | 0.72 | 1.44 | tie |
| C3 gain | C=1 | photonic n=5 | photonic n=1 | 93.52 ± 2.36 | 87.61 ± 3.51 | +5.92 | 1.13 | 2.25 | higher |
| C3 gain | C=1 | B4 n=5 | B4 n=1 | 92.96 ± 1.99 | 87.61 ± 3.51 | +5.35 | 1.37 | 2.73 | higher |
| C3 gain diff | C=1 | photonic gain (n5-n1) | B4 gain (n5-n1) | 5.92 ± 2.52 | 5.35 ± 3.05 | +0.56 | 0.72 | 1.44 | tie |
| MerLin | C=1 | MerLin n=5 | tuned_linear | 93.52 ± 2.36 | 85.92 ± 4.11 | +7.61 | 1.14 | 2.29 | higher |
| MerLin | C=1 | MerLin n=5 | tuned_rbf | 93.52 ± 2.36 | 93.52 ± 2.56 | +0.00 | 0.77 | 1.54 | tie |
| MerLin | C=1 | MerLin n=5 | tuned_sigmoid | 93.52 ± 2.36 | 85.35 ± 3.81 | +8.17 | 0.82 | 1.64 | higher |
| MerLin | C=1 | MerLin n=5 | B2 tuned_nn | 93.52 ± 2.36 | 85.92 ± 3.98 | +7.61 | 0.96 | 1.91 | higher |
| C1 | tuned C | photonic n=5 | tuned_linear | 93.80 ± 2.14 | 85.92 ± 4.11 | +7.89 | 1.31 | 2.61 | higher |
| C1 | tuned C | photonic n=5 | tuned_rbf | 93.80 ± 2.14 | 93.52 ± 2.56 | +0.28 | 0.53 | 1.05 | tie |
| C1 | tuned C | photonic n=5 | tuned_sigmoid | 93.80 ± 2.14 | 85.35 ± 3.81 | +8.45 | 1.00 | 1.99 | higher |
| C2 | tuned C | photonic n=5 | B2 tuned_nn | 93.80 ± 2.14 | 85.92 ± 3.98 | +7.89 | 1.05 | 2.11 | higher |
| C2 | tuned C | photonic n=5 | B3 gaussian | 93.80 ± 2.14 | 93.80 ± 2.75 | +0.00 | 0.45 | 0.89 | tie |
| C3 | tuned C | photonic n=1 | B4 n=1 | 90.14 ± 3.59 | 90.14 ± 3.59 | +0.00 | 0.00 | 0.00 | tie |
| C3 | tuned C | photonic n=2 | B4 n=2 | 90.14 ± 1.41 | 91.27 ± 4.03 | -1.13 | 1.50 | 3.01 | tie |
| C3 | tuned C | photonic n=3 | B4 n=3 | 91.27 ± 3.05 | 91.83 ± 2.71 | -0.56 | 0.34 | 0.69 | tie |
| C3 | tuned C | photonic n=4 | B4 n=4 | 92.96 ± 1.72 | 91.27 ± 3.05 | +1.69 | 0.82 | 1.64 | higher |
| C3 | tuned C | photonic n=5 | B4 n=5 | 93.80 ± 2.14 | 92.96 ± 2.82 | +0.85 | 0.56 | 1.13 | tie |
| C3 gain | tuned C | photonic n=5 | photonic n=1 | 93.80 ± 2.14 | 90.14 ± 3.59 | +3.66 | 1.38 | 2.76 | higher |
| C3 gain | tuned C | B4 n=5 | B4 n=1 | 92.96 ± 2.82 | 90.14 ± 3.59 | +2.82 | 1.00 | 1.99 | higher |
| C3 gain diff | tuned C | photonic gain (n5-n1) | B4 gain (n5-n1) | 3.66 ± 3.09 | 2.82 ± 2.23 | +0.85 | 0.56 | 1.13 | tie |
| MerLin | tuned C | MerLin n=5 | tuned_linear | 93.80 ± 2.14 | 85.92 ± 4.11 | +7.89 | 1.31 | 2.61 | higher |
| MerLin | tuned C | MerLin n=5 | tuned_rbf | 93.80 ± 2.14 | 93.52 ± 2.56 | +0.28 | 0.53 | 1.05 | tie |
| MerLin | tuned C | MerLin n=5 | tuned_sigmoid | 93.80 ± 2.14 | 85.35 ± 3.81 | +8.45 | 1.00 | 1.99 | higher |
| MerLin | tuned C | MerLin n=5 | B2 tuned_nn | 93.80 ± 2.14 | 85.92 ± 3.98 | +7.89 | 1.05 | 2.11 | higher |

## Spambase

| system | role | provenance | scope | runs | params | s/run | matching | status |
|---|---|---|---|---|---|---|---|---|
| Photonic kernel n = 5 | method (reproduced) | local run (machine B) | paper-accurate | COMPLETE 25/25 | 6380 | 64.2 | reference | reference |
| paper_linear | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 0.2 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| paper_sigmoid | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 0.3 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| paper_nn | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 6602 | 0.2 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| tuned_linear | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 2.1 | same data; 5 CV configurations | COMMENSURABLE |
| tuned_rbf | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 8.0 | same data; 25 CV configurations | COMMENSURABLE |
| tuned_sigmoid | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 18.5 | same data; 50 CV configurations | COMMENSURABLE |
| tuned_nn | B2 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 6602 | 7.6 | same NN architecture as the paper; lr grid, early stopping | COMMENSURABLE |
| Gaussian kernel on trained embedding | B3 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 6380 | 7.9 | same network, loss, 50 steps, SVM protocol | COMMENSURABLE |
| Distinguishable-photon kernel n = 1..5 | B4 | local run (machine B) | paper-accurate | COMPLETE 25/25 | 6380 | 30.5 | same circuit, network, loss, 50 steps, n | COMMENSURABLE |
| Paper Table I | paper-reported | paper (arXiv:2510.13332v2) | paper-reported | single values, no seeds | - | - | not paired | INCOMPARABLE (no per-seed values; context only) |

Paper-reported Table I (context only): quantum 90.84, linear 89.49, sigmoid 79.28, nn 60.50
B4 sanity check, n = 1 equals the photonic kernel: max |Δ| = 1.09e-01 pp

| claim | metric | first | second | first acc | second acc | mean Δ | SE | 2 SE | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C1 | C=1 | photonic n=5 | tuned_linear | 90.88 ± 0.96 | 92.55 ± 0.44 | -1.67 | 0.31 | 0.61 | lower |
| C1 | C=1 | photonic n=5 | tuned_rbf | 90.88 ± 0.96 | 93.33 ± 0.57 | -2.45 | 0.41 | 0.83 | lower |
| C1 | C=1 | photonic n=5 | tuned_sigmoid | 90.88 ± 0.96 | 91.86 ± 0.64 | -0.98 | 0.24 | 0.48 | lower |
| paper | C=1 | photonic n=5 | paper_linear | 90.88 ± 0.96 | 89.49 ± 0.62 | +1.39 | 0.27 | 0.53 | higher |
| paper | C=1 | photonic n=5 | paper_sigmoid | 90.88 ± 0.96 | 79.28 ± 1.06 | +11.60 | 0.78 | 1.55 | higher |
| paper | C=1 | photonic n=5 | paper_nn | 90.88 ± 0.96 | 60.50 ± 1.94 | +30.38 | 0.89 | 1.78 | higher |
| C2 | C=1 | photonic n=5 | B2 tuned_nn | 90.88 ± 0.96 | 92.57 ± 0.21 | -1.69 | 0.38 | 0.75 | lower |
| C2 | C=1 | photonic n=5 | B3 gaussian | 90.88 ± 0.96 | 92.49 ± 1.00 | -1.61 | 0.33 | 0.67 | lower |
| C3 | C=1 | photonic n=1 | B4 n=1 | 87.34 ± 2.09 | 87.34 ± 2.09 | +0.00 | 0.00 | 0.00 | tie |
| C3 | C=1 | photonic n=2 | B4 n=2 | 88.79 ± 1.49 | 88.84 ± 1.38 | -0.04 | 0.41 | 0.81 | tie |
| C3 | C=1 | photonic n=3 | B4 n=3 | 89.75 ± 1.13 | 89.79 ± 0.96 | -0.04 | 0.09 | 0.19 | tie |
| C3 | C=1 | photonic n=4 | B4 n=4 | 90.49 ± 0.98 | 90.36 ± 0.78 | +0.13 | 0.38 | 0.77 | tie |
| C3 | C=1 | photonic n=5 | B4 n=5 | 90.88 ± 0.96 | 90.42 ± 0.78 | +0.46 | 0.16 | 0.33 | higher |
| C3 gain | C=1 | photonic n=5 | photonic n=1 | 90.88 ± 0.96 | 87.34 ± 2.09 | +3.54 | 0.94 | 1.88 | higher |
| C3 gain | C=1 | B4 n=5 | B4 n=1 | 90.42 ± 0.78 | 87.34 ± 2.09 | +3.08 | 0.82 | 1.64 | higher |
| C3 gain diff | C=1 | photonic gain (n5-n1) | B4 gain (n5-n1) | 3.54 ± 2.11 | 3.08 ± 1.84 | +0.46 | 0.16 | 0.33 | higher |
| C1 | tuned C | photonic n=5 | tuned_linear | 92.88 ± 0.98 | 92.55 ± 0.44 | +0.33 | 0.33 | 0.66 | tie |
| C1 | tuned C | photonic n=5 | tuned_rbf | 92.88 ± 0.98 | 93.33 ± 0.57 | -0.46 | 0.41 | 0.83 | tie |
| C1 | tuned C | photonic n=5 | tuned_sigmoid | 92.88 ± 0.98 | 91.86 ± 0.64 | +1.02 | 0.30 | 0.60 | higher |
| C2 | tuned C | photonic n=5 | B2 tuned_nn | 92.88 ± 0.98 | 92.57 ± 0.21 | +0.30 | 0.36 | 0.72 | tie |
| C2 | tuned C | photonic n=5 | B3 gaussian | 92.88 ± 0.98 | 93.36 ± 0.86 | -0.48 | 0.27 | 0.53 | tie |
| C3 | tuned C | photonic n=1 | B4 n=1 | 90.49 ± 1.27 | 90.47 ± 1.29 | +0.02 | 0.02 | 0.04 | tie |
| C3 | tuned C | photonic n=2 | B4 n=2 | 92.03 ± 1.15 | 91.88 ± 1.12 | +0.15 | 0.10 | 0.20 | tie |
| C3 | tuned C | photonic n=3 | B4 n=3 | 92.51 ± 1.07 | 92.64 ± 0.75 | -0.13 | 0.21 | 0.42 | tie |
| C3 | tuned C | photonic n=4 | B4 n=4 | 92.86 ± 0.97 | 92.94 ± 0.57 | -0.09 | 0.26 | 0.53 | tie |
| C3 | tuned C | photonic n=5 | B4 n=5 | 92.88 ± 0.98 | 93.09 ± 0.85 | -0.22 | 0.20 | 0.41 | tie |
| C3 gain | tuned C | photonic n=5 | photonic n=1 | 92.88 ± 0.98 | 90.49 ± 1.27 | +2.39 | 0.23 | 0.46 | higher |
| C3 gain | tuned C | B4 n=5 | B4 n=1 | 93.09 ± 0.85 | 90.47 ± 1.29 | +2.63 | 0.36 | 0.73 | higher |
| C3 gain diff | tuned C | photonic gain (n5-n1) | B4 gain (n5-n1) | 2.39 ± 0.52 | 2.63 ± 0.81 | -0.24 | 0.21 | 0.42 | tie |

## MNIST

| system | role | provenance | scope | runs | params | s/run | matching | status |
|---|---|---|---|---|---|---|---|---|
| Photonic kernel n = 5 | method (reproduced) | local run (machine B) | paper-accurate | COMPLETE 25/25 | 103620 | 126.1 | reference | reference |
| paper_linear | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 0.7 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| paper_sigmoid | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 2.0 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| paper_nn | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 104950 | 0.3 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| tuned_linear | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 48.9 | same data; 5 CV configurations | COMMENSURABLE |
| tuned_rbf | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 1044.8 | same data; 25 CV configurations | COMMENSURABLE |
| tuned_sigmoid | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 693.7 | same data; 50 CV configurations | COMMENSURABLE |
| tuned_nn | B2 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 104950 | 6.8 | same NN architecture as the paper; lr grid, early stopping | COMMENSURABLE |
| Gaussian kernel on trained embedding | B3 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 103620 | 38.6 | same network, loss, 50 steps, SVM protocol | COMMENSURABLE |
| Distinguishable-photon kernel n = 1..5 | B4 | local run (machine B) | paper-accurate | COMPLETE 25/25 | 103620 | 71.3 | same circuit, network, loss, 50 steps, n | COMMENSURABLE |
| MerLin FidelityKernel n = [3] | MerLin adaptation (Phase 4) | local run (machine B) | paper-accurate | COMPLETE 3/3 | 103620 | 10634.6 | same network, loss, SVM protocol; repetitions [0, 1, 2] | PARTIALLY_COMMENSURABLE |
| Paper Table I | paper-reported | paper (arXiv:2510.13332v2) | paper-reported | single values, no seeds | - | - | not paired | INCOMPARABLE (no per-seed values; context only) |

Paper-reported Table I (context only): quantum 92.94, linear 91.82, sigmoid 83.17, nn 80.31
B4 sanity check, n = 1 equals the photonic kernel: max |Δ| = 1.40e-01 pp

| claim | metric | first | second | first acc | second acc | mean Δ | SE | 2 SE | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C1 | C=1 | photonic n=5 | tuned_linear | 92.86 ± 0.59 | 90.03 ± 1.44 | +2.83 | 0.49 | 0.98 | higher |
| C1 | C=1 | photonic n=5 | tuned_rbf | 92.86 ± 0.59 | 95.91 ± 0.52 | -3.05 | 0.26 | 0.51 | lower |
| C1 | C=1 | photonic n=5 | tuned_sigmoid | 92.86 ± 0.59 | 89.89 ± 1.45 | +2.97 | 0.46 | 0.93 | higher |
| paper | C=1 | photonic n=5 | paper_linear | 92.86 ± 0.59 | 91.82 ± 0.47 | +1.04 | 0.20 | 0.40 | higher |
| paper | C=1 | photonic n=5 | paper_sigmoid | 92.86 ± 0.59 | 83.17 ± 0.94 | +9.69 | 0.25 | 0.50 | higher |
| paper | C=1 | photonic n=5 | paper_nn | 92.86 ± 0.59 | 80.31 ± 1.99 | +12.55 | 0.84 | 1.68 | higher |
| C2 | C=1 | photonic n=5 | B2 tuned_nn | 92.86 ± 0.59 | 93.64 ± 0.74 | -0.78 | 0.18 | 0.36 | lower |
| C2 | C=1 | photonic n=5 | B3 gaussian | 92.86 ± 0.59 | 93.08 ± 0.69 | -0.22 | 0.19 | 0.37 | tie |
| C3 | C=1 | photonic n=1 | B4 n=1 | 88.18 ± 1.82 | 88.18 ± 1.82 | +0.00 | 0.00 | 0.00 | tie |
| C3 | C=1 | photonic n=2 | B4 n=2 | 91.12 ± 1.19 | 91.15 ± 1.28 | -0.03 | 0.47 | 0.93 | tie |
| C3 | C=1 | photonic n=3 | B4 n=3 | 92.69 ± 0.55 | 92.38 ± 1.11 | +0.31 | 0.39 | 0.77 | tie |
| C3 | C=1 | photonic n=4 | B4 n=4 | 92.80 ± 1.10 | 92.89 ± 0.68 | -0.08 | 0.31 | 0.62 | tie |
| C3 | C=1 | photonic n=5 | B4 n=5 | 92.86 ± 0.59 | 92.94 ± 0.73 | -0.08 | 0.24 | 0.48 | tie |
| C3 gain | C=1 | photonic n=5 | photonic n=1 | 92.86 ± 0.59 | 88.18 ± 1.82 | +4.68 | 0.81 | 1.62 | higher |
| C3 gain | C=1 | B4 n=5 | B4 n=1 | 92.94 ± 0.73 | 88.18 ± 1.82 | +4.76 | 0.79 | 1.58 | higher |
| C3 gain diff | C=1 | photonic gain (n5-n1) | B4 gain (n5-n1) | 4.68 ± 1.81 | 4.76 ± 1.77 | -0.08 | 0.24 | 0.48 | tie |
| MerLin | C=1 | MerLin n=3 | tuned_linear | 92.95 ± 0.16 | 90.24 ± 1.89 | +2.71 | 1.10 | 2.20 | higher |
| MerLin | C=1 | MerLin n=3 | tuned_rbf | 92.95 ± 0.16 | 96.03 ± 0.66 | -3.08 | 0.45 | 0.90 | lower |
| MerLin | C=1 | MerLin n=3 | tuned_sigmoid | 92.95 ± 0.16 | 90.20 ± 1.89 | +2.75 | 1.09 | 2.18 | higher |
| MerLin | C=1 | MerLin n=3 | B2 tuned_nn | 92.95 ± 0.16 | 94.16 ± 0.21 | -1.21 | 0.17 | 0.34 | lower |
| C1 | tuned C | photonic n=5 | tuned_linear | 93.08 ± 0.72 | 90.03 ± 1.44 | +3.05 | 0.60 | 1.19 | higher |
| C1 | tuned C | photonic n=5 | tuned_rbf | 93.08 ± 0.72 | 95.91 ± 0.52 | -2.83 | 0.36 | 0.72 | lower |
| C1 | tuned C | photonic n=5 | tuned_sigmoid | 93.08 ± 0.72 | 89.89 ± 1.45 | +3.19 | 0.56 | 1.13 | higher |
| C2 | tuned C | photonic n=5 | B2 tuned_nn | 93.08 ± 0.72 | 93.64 ± 0.74 | -0.56 | 0.15 | 0.29 | lower |
| C2 | tuned C | photonic n=5 | B3 gaussian | 93.08 ± 0.72 | 93.92 ± 0.70 | -0.84 | 0.18 | 0.35 | lower |
| C3 | tuned C | photonic n=1 | B4 n=1 | 88.63 ± 1.61 | 88.66 ± 1.62 | -0.03 | 0.03 | 0.06 | tie |
| C3 | tuned C | photonic n=2 | B4 n=2 | 91.26 ± 1.56 | 91.46 ± 1.62 | -0.20 | 0.61 | 1.22 | tie |
| C3 | tuned C | photonic n=3 | B4 n=3 | 92.61 ± 0.58 | 92.58 ± 1.18 | +0.03 | 0.41 | 0.83 | tie |
| C3 | tuned C | photonic n=4 | B4 n=4 | 93.08 ± 0.90 | 92.75 ± 0.90 | +0.34 | 0.07 | 0.14 | higher |
| C3 | tuned C | photonic n=5 | B4 n=5 | 93.08 ± 0.72 | 92.91 ± 0.95 | +0.17 | 0.21 | 0.43 | tie |
| C3 gain | tuned C | photonic n=5 | photonic n=1 | 93.08 ± 0.72 | 88.63 ± 1.61 | +4.45 | 0.80 | 1.61 | higher |
| C3 gain | tuned C | B4 n=5 | B4 n=1 | 92.91 ± 0.95 | 88.66 ± 1.62 | +4.26 | 0.97 | 1.93 | higher |
| C3 gain diff | tuned C | photonic gain (n5-n1) | B4 gain (n5-n1) | 4.45 ± 1.80 | 4.26 ± 2.16 | +0.20 | 0.21 | 0.42 | tie |
| MerLin | tuned C | MerLin n=3 | tuned_linear | 93.00 ± 0.14 | 90.24 ± 1.89 | +2.75 | 1.06 | 2.11 | higher |
| MerLin | tuned C | MerLin n=3 | tuned_rbf | 93.00 ± 0.14 | 96.03 ± 0.66 | -3.03 | 0.41 | 0.81 | lower |
| MerLin | tuned C | MerLin n=3 | tuned_sigmoid | 93.00 ± 0.14 | 90.20 ± 1.89 | +2.80 | 1.05 | 2.10 | higher |
| MerLin | tuned C | MerLin n=3 | B2 tuned_nn | 93.00 ± 0.14 | 94.16 ± 0.21 | -1.17 | 0.12 | 0.25 | lower |

## Fashion-MNIST

| system | role | provenance | scope | runs | params | s/run | matching | status |
|---|---|---|---|---|---|---|---|---|
| Photonic kernel n = 5 | method (reproduced) | local run (machine B) | paper-accurate | COMPLETE 25/25 | 103620 | 128.9 | reference | reference |
| paper_linear | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 0.9 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| paper_sigmoid | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 2.6 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| paper_nn | paper baseline (reproduced) | local run (machine B) | paper-accurate | COMPLETE 5/5 | 104950 | 0.3 | paper protocol (C = 1, untuned) | COMMENSURABLE |
| tuned_linear | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 59.8 | same data; 5 CV configurations | COMMENSURABLE |
| tuned_rbf | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 997.3 | same data; 25 CV configurations | COMMENSURABLE |
| tuned_sigmoid | B1 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 0 | 708.2 | same data; 50 CV configurations | COMMENSURABLE |
| tuned_nn | B2 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 104950 | 6.6 | same NN architecture as the paper; lr grid, early stopping | COMMENSURABLE |
| Gaussian kernel on trained embedding | B3 | local run (machine B) | paper-accurate | COMPLETE 5/5 | 103620 | 42.0 | same network, loss, 50 steps, SVM protocol | COMMENSURABLE |
| Distinguishable-photon kernel n = 1..5 | B4 | local run (machine B) | paper-accurate | COMPLETE 25/25 | 103620 | 73.5 | same circuit, network, loss, 50 steps, n | COMMENSURABLE |
| Paper Table I | paper-reported | paper (arXiv:2510.13332v2) | paper-reported | single values, no seeds | - | - | not paired | INCOMPARABLE (no per-seed values; context only) |

Paper-reported Table I (context only): quantum 82.89, linear 80.36, sigmoid 35.77, nn 60.76
B4 sanity check, n = 1 equals the photonic kernel: max |Δ| = 0.00e+00 pp

| claim | metric | first | second | first acc | second acc | mean Δ | SE | 2 SE | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C1 | C=1 | photonic n=5 | tuned_linear | 82.91 ± 1.07 | 81.71 ± 0.91 | +1.20 | 0.63 | 1.25 | tie |
| C1 | C=1 | photonic n=5 | tuned_rbf | 82.91 ± 1.07 | 84.40 ± 0.52 | -1.48 | 0.65 | 1.30 | lower |
| C1 | C=1 | photonic n=5 | tuned_sigmoid | 82.91 ± 1.07 | 79.78 ± 1.12 | +3.14 | 0.87 | 1.73 | higher |
| paper | C=1 | photonic n=5 | paper_linear | 82.91 ± 1.07 | 80.36 ± 0.85 | +2.55 | 0.55 | 1.11 | higher |
| paper | C=1 | photonic n=5 | paper_sigmoid | 82.91 ± 1.07 | 35.77 ± 3.95 | +47.14 | 1.94 | 3.89 | higher |
| paper | C=1 | photonic n=5 | paper_nn | 82.91 ± 1.07 | 60.76 ± 1.58 | +22.16 | 0.94 | 1.89 | higher |
| C2 | C=1 | photonic n=5 | B2 tuned_nn | 82.91 ± 1.07 | 82.75 ± 1.13 | +0.17 | 0.58 | 1.17 | tie |
| C2 | C=1 | photonic n=5 | B3 gaussian | 82.91 ± 1.07 | 82.10 ± 0.61 | +0.81 | 0.64 | 1.28 | tie |
| C3 | C=1 | photonic n=1 | B4 n=1 | 77.56 ± 0.70 | 77.56 ± 0.70 | +0.00 | 0.00 | 0.00 | tie |
| C3 | C=1 | photonic n=2 | B4 n=2 | 80.59 ± 0.95 | 79.78 ± 0.78 | +0.81 | 0.50 | 0.99 | tie |
| C3 | C=1 | photonic n=3 | B4 n=3 | 82.24 ± 1.17 | 81.85 ± 1.23 | +0.39 | 0.43 | 0.87 | tie |
| C3 | C=1 | photonic n=4 | B4 n=4 | 82.63 ± 1.23 | 82.72 ± 1.14 | -0.08 | 0.51 | 1.02 | tie |
| C3 | C=1 | photonic n=5 | B4 n=5 | 82.91 ± 1.07 | 83.03 ± 0.92 | -0.11 | 0.37 | 0.74 | tie |
| C3 gain | C=1 | photonic n=5 | photonic n=1 | 82.91 ± 1.07 | 77.56 ± 0.70 | +5.35 | 0.34 | 0.67 | higher |
| C3 gain | C=1 | B4 n=5 | B4 n=1 | 83.03 ± 0.92 | 77.56 ± 0.70 | +5.46 | 0.29 | 0.57 | higher |
| C3 gain diff | C=1 | photonic gain (n5-n1) | B4 gain (n5-n1) | 5.35 ± 0.75 | 5.46 ± 0.64 | -0.11 | 0.37 | 0.74 | tie |
| C1 | tuned C | photonic n=5 | tuned_linear | 82.83 ± 1.08 | 81.71 ± 0.91 | +1.12 | 0.59 | 1.17 | tie |
| C1 | tuned C | photonic n=5 | tuned_rbf | 82.83 ± 1.08 | 84.40 ± 0.52 | -1.57 | 0.63 | 1.27 | lower |
| C1 | tuned C | photonic n=5 | tuned_sigmoid | 82.83 ± 1.08 | 79.78 ± 1.12 | +3.05 | 0.88 | 1.77 | higher |
| C2 | tuned C | photonic n=5 | B2 tuned_nn | 82.83 ± 1.08 | 82.75 ± 1.13 | +0.08 | 0.56 | 1.13 | tie |
| C2 | tuned C | photonic n=5 | B3 gaussian | 82.83 ± 1.08 | 83.22 ± 1.50 | -0.39 | 0.70 | 1.40 | tie |
| C3 | tuned C | photonic n=1 | B4 n=1 | 77.93 ± 1.34 | 77.93 ± 1.34 | +0.00 | 0.00 | 0.00 | tie |
| C3 | tuned C | photonic n=2 | B4 n=2 | 80.14 ± 0.93 | 79.78 ± 0.78 | +0.36 | 0.62 | 1.24 | tie |
| C3 | tuned C | photonic n=3 | B4 n=3 | 82.24 ± 1.17 | 81.93 ± 1.22 | +0.31 | 0.47 | 0.94 | tie |
| C3 | tuned C | photonic n=4 | B4 n=4 | 82.35 ± 1.31 | 82.72 ± 1.14 | -0.36 | 0.39 | 0.78 | tie |
| C3 | tuned C | photonic n=5 | B4 n=5 | 82.83 ± 1.08 | 83.03 ± 0.92 | -0.20 | 0.36 | 0.72 | tie |
| C3 gain | tuned C | photonic n=5 | photonic n=1 | 82.83 ± 1.08 | 77.93 ± 1.34 | +4.90 | 0.42 | 0.85 | higher |
| C3 gain | tuned C | B4 n=5 | B4 n=1 | 83.03 ± 0.92 | 77.93 ± 1.34 | +5.10 | 0.45 | 0.89 | higher |
| C3 gain diff | tuned C | photonic gain (n5-n1) | B4 gain (n5-n1) | 4.90 ± 0.95 | 5.10 ± 1.00 | -0.20 | 0.36 | 0.72 | tie |

## Verdict counts per claim

| claim | metric | higher | tie | lower |
|---|---|---|---|---|
| C1 | C=1 | 5 | 2 | 5 |
| paper | C=1 | 12 | 0 | 0 |
| C2 | C=1 | 1 | 4 | 3 |
| C3 | C=1 | 3 | 17 | 0 |
| C3 gain | C=1 | 8 | 0 | 0 |
| C3 gain diff | C=1 | 1 | 3 | 0 |
| MerLin | C=1 | 5 | 1 | 2 |
| C1 | tuned C | 6 | 4 | 2 |
| C2 | tuned C | 1 | 5 | 2 |
| C3 | tuned C | 2 | 18 | 0 |
| C3 gain | tuned C | 8 | 0 | 0 |
| C3 gain diff | tuned C | 0 | 4 | 0 |
| MerLin | tuned C | 5 | 1 | 2 |
