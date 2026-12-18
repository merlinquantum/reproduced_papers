## Pairwise comparisons (frozen tie rule)

| Claim | Method | Baseline | Method mean ± CI95 | Baseline mean ± CI95 | n | Direction | Decision | Status |
|---|---|---|---|---|---|---|---|---|
| C1/C2 | KRR Gaussian mitigated | mean predictor (floor) | 0.0223 ± 0.0003 | 0.0626 ± 0.0001 | 5/5 | minimize | method better | COMMENSURABLE |
| C1/C2 | KRR Gaussian mitigated | KRR Gaussian raw labels | 0.0223 ± 0.0003 | 0.0334 ± 0.0002 | 5/5 | minimize | method better | COMMENSURABLE |
| C1/C2 | KRR Gaussian mitigated | KRR Gaussian exact labels (ceiling) | 0.0223 ± 0.0003 | 0.0216 ± 0.0003 | 5/5 | minimize | baseline better | COMMENSURABLE |
| C9 | KRR Gaussian | KRR Dirichlet | 0.0223 ± 0.0003 | 0.0594 ± 0.0007 | 5/5 | minimize | method better | COMMENSURABLE |
| C9 | KRR NTK(2) | KRR Dirichlet | 0.0207 ± 0.0001 | 0.0594 ± 0.0007 | 5/5 | minimize | method better | COMMENSURABLE |
| MerLin | MerLin-data KRR Gaussian | qubit-model KRR Gaussian | 0.0257 ± 0.0003 | 0.0223 ± 0.0003 | 5/5 | minimize | baseline better | COMMENSURABLE |
| MerLin | MerLin-data KRR NTK(2) | qubit-model KRR NTK(2) | 0.0222 ± 0.0001 | 0.0207 ± 0.0001 | 5/5 | minimize | baseline better | COMMENSURABLE |
| C3 | SSH gaussian mitigated | SSH Dirichlet | 0.0146 ± 0.0022 | 0.0498 ± 0.0071 | 5/5 | minimize | method better | COMMENSURABLE |
| MerLin | MerLin-data SSH gaussian | qubit-model SSH gaussian | 0.0211 ± 0.0020 | 0.0146 ± 0.0022 | 5/5 | minimize | baseline better | COMMENSURABLE |
| C3 | SSH ntk_depth2 mitigated | SSH Dirichlet | 0.0094 ± 0.0011 | 0.0498 ± 0.0071 | 5/5 | minimize | method better | COMMENSURABLE |
| MerLin | MerLin-data SSH ntk_depth2 | qubit-model SSH ntk_depth2 | 0.0110 ± 0.0013 | 0.0094 ± 0.0011 | 5/5 | minimize | baseline better | COMMENSURABLE |
| C4 (primary) | shadow kernel [z2z2] | sop_threshold [z2z2] | 0.0000 ± 0.0000 | 0.1400 ± 0.0502 | 10/10 | minimize | method better | COMMENSURABLE |
| C4 (primary) | shadow kernel [z2z2] | pauli_linear [z2z2] | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 10/10 | minimize | tie within variability | COMMENSURABLE |
| C4 (primary) | shadow kernel [z2z2] | pauli_rbf [z2z2] | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 10/10 | minimize | tie within variability | COMMENSURABLE |
| C4 (primary) | shadow kernel [trs] | sop_threshold [trs] | 0.0150 ± 0.0150 | 0.0150 ± 0.0150 | 10/10 | minimize | tie within variability | COMMENSURABLE |
| C4 (primary) | shadow kernel [trs] | pauli_linear [trs] | 0.0150 ± 0.0150 | 0.4100 ± 0.0320 | 10/10 | minimize | method better | COMMENSURABLE |
| C4 (primary) | shadow kernel [trs] | pauli_rbf [trs] | 0.0150 ± 0.0150 | 0.0050 ± 0.0098 | 10/10 | minimize | tie within variability | COMMENSURABLE |
| C4 (primary) | shadow kernel [none] | sop_threshold [none] | 0.4650 ± 0.0294 | 0.4300 ± 0.0829 | 10/10 | minimize | tie within variability | COMMENSURABLE |
| C4 (primary) | shadow kernel [none] | pauli_linear [none] | 0.4650 ± 0.0294 | 0.4800 ± 0.0418 | 10/10 | minimize | tie within variability | COMMENSURABLE |
| C4 (primary) | shadow kernel [none] | pauli_rbf [none] | 0.4650 ± 0.0294 | 0.0050 ± 0.0098 | 10/10 | minimize | baseline better | COMMENSURABLE |
| C4 (equal-noise ablation) | shadow kernel [z2z2] | sop_threshold [z2z2] | 0.0000 ± 0.0000 | 0.1500 ± 0.0537 | 5/5 | minimize | method better | COMMENSURABLE |
| C4 (equal-noise ablation) | shadow kernel [z2z2] | pauli_linear [z2z2] | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 5/5 | minimize | tie within variability | COMMENSURABLE |
| C4 (equal-noise ablation) | shadow kernel [z2z2] | pauli_rbf [z2z2] | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 5/5 | minimize | tie within variability | COMMENSURABLE |
| C4 (equal-noise ablation) | shadow kernel [trs] | sop_threshold [trs] | 0.0300 ± 0.0392 | 0.0100 ± 0.0196 | 5/5 | minimize | tie within variability | COMMENSURABLE |
| C4 (equal-noise ablation) | shadow kernel [trs] | pauli_linear [trs] | 0.0300 ± 0.0392 | 0.4400 ± 0.0367 | 5/5 | minimize | method better | COMMENSURABLE |
| C4 (equal-noise ablation) | shadow kernel [trs] | pauli_rbf [trs] | 0.0300 ± 0.0392 | 0.0000 ± 0.0000 | 5/5 | minimize | tie within variability | COMMENSURABLE |
| C4 (equal-noise ablation) | shadow kernel [none] | sop_threshold [none] | 0.4700 ± 0.0240 | 0.3600 ± 0.1134 | 5/5 | minimize | tie within variability | COMMENSURABLE |
| C4 (equal-noise ablation) | shadow kernel [none] | pauli_linear [none] | 0.4700 ± 0.0240 | 0.4400 ± 0.0650 | 5/5 | minimize | tie within variability | COMMENSURABLE |
| C4 (equal-noise ablation) | shadow kernel [none] | pauli_rbf [none] | 0.4700 ± 0.0240 | 0.0200 ± 0.0240 | 5/5 | minimize | baseline better | COMMENSURABLE |
| C5 | shadow classifier | Pauli linear SVM | 0.9600 ± 0.0080 | 0.9700 ± 0.0065 | 10/10 | maximize | tie within variability | COMMENSURABLE |
| C6 | surface code AUC d_LU=0 | control AUC d_LU=0 | 1.0000 ± 0.0000 | 0.9965 ± 0.0048 | 5/5 | maximize | tie within variability | PARTIALLY_COMMENSURABLE (control construction [U]) |
| C6 | surface code AUC d_LU=1 | control AUC d_LU=1 | 1.0000 ± 0.0000 | 0.5645 ± 0.0245 | 5/5 | maximize | method better | PARTIALLY_COMMENSURABLE (control construction [U]) |
| C6 | surface code AUC d_LU=2 | control AUC d_LU=2 | 0.6250 ± 0.0403 | 0.5980 ± 0.0538 | 5/5 | maximize | tie within variability | PARTIALLY_COMMENSURABLE (control construction [U]) |
| C6 | surface code AUC d_LU=3 | control AUC d_LU=3 | 0.5895 ± 0.0596 | 0.6120 ± 0.0747 | 5/5 | maximize | tie within variability | PARTIALLY_COMMENSURABLE (control construction [U]) |
| C6 | surface code AUC d_LU=4 | control AUC d_LU=4 | 0.5455 ± 0.0264 | 0.6475 ± 0.1361 | 5/5 | maximize | tie within variability | PARTIALLY_COMMENSURABLE (control construction [U]) |
| C6 | surface code AUC d_LU=5 | control AUC d_LU=5 | 0.6125 ± 0.0700 | 0.7065 ± 0.0834 | 5/5 | maximize | baseline better | PARTIALLY_COMMENSURABLE (control construction [U]) |
| C12 | ML linear SVM (MEM) | Rényi-2 TEE (paper weights) | 0.0183 ± 0.0117 | 0.2405 ± 0.0006 | 5/5 | minimize | method better | COMMENSURABLE |
| C12 | paper's printed ML weights | Rényi-2 TEE (paper weights) | 0.0420 ± 0.0002 | 0.2405 ± 0.0006 | 5/5 | minimize | method better | COMMENSURABLE |
| C13 | ML on MEM data | ML on raw data | 0.0183 ± 0.0117 | 0.0438 ± 0.0241 | 5/5 | minimize | tie within variability | COMMENSURABLE |

## Systems (locally executed; paper values in the last section)

| System | Task | Provenance | Scope | Successful/expected | Mean | CI95 | Matching basis | Median wall-clock per fit (s) |
|---|---|---|---|---|---|---|---|---|
| KRR Gaussian, mitigated labels (paper method) | E1 test RMSE vs ED, N=200 (minimize) | local | substitute-data V4 | 5/5 | 0.0223 | 0.0003 | same x, N, λ protocol, splits; label source differs | 0.052 |
| KRR NTK(2), mitigated labels (paper method) | E1 test RMSE vs ED, N=200 (minimize) | local | substitute-data V4 | 5/5 | 0.0207 | 0.0001 | same x, N, λ protocol, splits; label source differs | 0.406 |
| KRR Dirichlet, mitigated labels (paper) | E1 test RMSE vs ED, N=200 (minimize) | local | substitute-data V4 | 5/5 | 0.0594 | 0.0007 | same x, N, λ protocol, splits; label source differs | 1.162 |
| KRR Gaussian, raw labels (control) | E1 test RMSE vs ED, N=200 (minimize) | local | substitute-data V4 | 5/5 | 0.0334 | 0.0002 | same x, N, λ protocol, splits; label source differs | 0.052 |
| KRR Gaussian, exact labels (ceiling) | E1 test RMSE vs ED, N=200 (minimize) | local | substitute-data V4 | 5/5 | 0.0216 | 0.0003 | same x, N, λ protocol, splits; label source differs | 0.052 |
| Mean predictor (floor) | E1 test RMSE vs ED, N=200 (minimize) | local | substitute-data V4 | 5/5 | 0.0626 | 0.0001 | same x, N, λ protocol, splits; label source differs | — |
| Training data itself, mitigated (paper red line) | E1 test RMSE vs ED, N=200 (minimize) | local | substitute-data V4 | 5/5 | 0.0058 | 0.0000 | same x, N, λ protocol, splits; label source differs | — |
| MerLin data: KRR Gaussian, mitigated (adaptation) | E1 test RMSE vs ED, N=200 (minimize) | local (MerLin adaptation) | substitute-data V4 | 5/5 | 0.0257 | 0.0003 | same x, N, λ protocol, splits; label source differs | 0.052 |
| MerLin data: KRR NTK(2), mitigated (adaptation) | E1 test RMSE vs ED, N=200 (minimize) | local (MerLin adaptation) | substitute-data V4 | 5/5 | 0.0222 | 0.0001 | same x, N, λ protocol, splits; label source differs | 0.406 |
| shadow_normalized_inductive [z2z2, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.0000 | 0.0000 | same shadows (T=100), splits, C grid by LOO | 3.474 |
| pauli_linear [z2z2, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.0000 | 0.0000 | same shadows (T=100), splits, C grid by LOO | 0.102 |
| pauli_rbf [z2z2, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.0000 | 0.0000 | same shadows (T=100), splits, C grid by LOO | 0.102 |
| sop_threshold [z2z2, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.1400 | 0.0502 | same shadows (T=100), splits, C grid by LOO | 0.004 |
| shadow_normalized_inductive [trs, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.0150 | 0.0150 | same shadows (T=100), splits, C grid by LOO | 3.425 |
| pauli_linear [trs, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.4100 | 0.0320 | same shadows (T=100), splits, C grid by LOO | 0.103 |
| pauli_rbf [trs, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.0050 | 0.0098 | same shadows (T=100), splits, C grid by LOO | 0.102 |
| sop_threshold [trs, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.0150 | 0.0150 | same shadows (T=100), splits, C grid by LOO | 0.004 |
| shadow_normalized_inductive [none, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.4650 | 0.0294 | same shadows (T=100), splits, C grid by LOO | 3.519 |
| pauli_linear [none, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.4800 | 0.0418 | same shadows (T=100), splits, C grid by LOO | 0.107 |
| pauli_rbf [none, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.0050 | 0.0098 | same shadows (T=100), splits, C grid by LOO | 0.103 |
| sop_threshold [none, primary] | E6 SPT test error (minimize) | local | substitute-data V4 | 10/10 | 0.4300 | 0.0829 | same shadows (T=100), splits, C grid by LOO | 0.005 |
| shadow_normalized_inductive [z2z2, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.0000 | 0.0000 | same shadows (T=100), splits, C grid by LOO | — |
| pauli_linear [z2z2, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.0000 | 0.0000 | same shadows (T=100), splits, C grid by LOO | — |
| pauli_rbf [z2z2, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.0000 | 0.0000 | same shadows (T=100), splits, C grid by LOO | — |
| sop_threshold [z2z2, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.1500 | 0.0537 | same shadows (T=100), splits, C grid by LOO | — |
| shadow_normalized_inductive [trs, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.0300 | 0.0392 | same shadows (T=100), splits, C grid by LOO | — |
| pauli_linear [trs, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.4400 | 0.0367 | same shadows (T=100), splits, C grid by LOO | — |
| pauli_rbf [trs, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.0000 | 0.0000 | same shadows (T=100), splits, C grid by LOO | — |
| sop_threshold [trs, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.0100 | 0.0196 | same shadows (T=100), splits, C grid by LOO | — |
| shadow_normalized_inductive [none, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.4700 | 0.0240 | same shadows (T=100), splits, C grid by LOO | — |
| pauli_linear [none, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.4400 | 0.0650 | same shadows (T=100), splits, C grid by LOO | — |
| pauli_rbf [none, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.0200 | 0.0240 | same shadows (T=100), splits, C grid by LOO | — |
| sop_threshold [none, equal-noise ablation] | E6 SPT test error (minimize) | local | substitute-data V4 | 5/5 | 0.3600 | 0.1134 | same shadows (T=100), splits, C grid by LOO | — |

## Data generation cost per data point (s)

- photonic_merlin: 0.222
- qubit_noise_model: 0.415
- hardware: {'machine': 'arm64', 'note': 'single process; no other jobs launched during the run', 'processor': 'arm', 'python': '3.13.7'}

## Paper-reported values (not locally executed)

- E1 Gaussian, largest N (paper N=200): 0.022 (rmse, figure)
- E1 NTK (depth 2), largest N (paper N=200): 0.022 (rmse, figure)
- E1 Dirichlet, largest N (paper N=200): 0.04 (rmse, figure)
- E3 Gaussian, best λ: 0.0183 (rmse, figure)
- E2 Gaussian, SSH mean: 0.0105 (rmse, figure)
- E6 ℤ2×ℤ2: 0.0 (error, figure)
- E6 TRS: 0.01 (error, figure)
- E6 No symmetry: 0.37 (error, figure)
- E10 Rényi-2 ML (raw): 0.058 (error, text)
- E10 Rényi-2 ML (MEM): 0.041 (error, text)
- E10 Rényi-2 TEE: 0.32 (error, figure)
- E7 Cluster-Ising success: 0.945 (score, text)
- E8 Surface code AUC, d_LU=0: 1.0 (score, qualitative)
- E9 Control AUC, d_LU=0: 0.5 (score, qualitative)
