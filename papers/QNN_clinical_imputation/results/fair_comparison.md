Provenance of every row: locally executed (cluster CPU). AUC: mean +/- sample std over seeds. Paired differences: mean +/- standard error; "separated" means |mean| >= 2 SE.

### imputers

| System | Role | Scope | Runs | AUC | Median | Target RMSE | Central / total parameters | Seconds per fold (mean / max) | Paired AUC diff vs dense (paper baseline) | Std ratio to dense | Paired AUC diff vs MissForest |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `actual` | no-missingness reference | inferred protocol | 10 / 10 | 0.7748 +/- 0.0042 | 0.7742 | 0.000 | n/a / n/a | 0.0 / 0.0 | n/a | n/a | +0.0519 +/- 0.0023 (separated) |
| `mean` | paper baseline B4 (classical imputer) | inferred protocol | 10 / 10 | 0.7233 +/- 0.0068 | 0.7219 | 1.928 | n/a / n/a | 0.0 / 0.0 | n/a | n/a | +0.0005 +/- 0.0027 (not separated) |
| `missforest` | paper baseline B4 (classical imputer) | inferred protocol | 10 / 10 | 0.7229 +/- 0.0068 | 0.7239 | 1.704 | n/a / n/a | 338.4 / 382.1 | n/a | n/a | reference |
| `mice` | paper baseline B4 (classical imputer) | inferred protocol | 10 / 10 | 0.7171 +/- 0.0089 | 0.7178 | 1.947 | n/a / n/a | 0.4 / 0.5 | n/a | n/a | -0.0058 +/- 0.0029 (separated) |
| `zero` | paper baseline B4 (classical imputer) | inferred protocol | 10 / 10 | 0.7139 +/- 0.0071 | 0.7142 | 3.156 | n/a / n/a | 0.0 / 0.0 | n/a | n/a | -0.0090 +/- 0.0030 (separated) |
| `knn` | paper baseline B4 (classical imputer) | inferred protocol | 10 / 10 | 0.7128 +/- 0.0071 | 0.7136 | 1.966 | n/a / n/a | 3.1 / 4.6 | n/a | n/a | -0.0101 +/- 0.0035 (separated) |
| `deep_mice` | paper baseline B4 (classical imputer) | inferred protocol | 10 / 10 | 0.7112 +/- 0.0091 | 0.7103 | 2.097 | n/a / n/a | 357.0 / 448.1 | n/a | n/a | -0.0117 +/- 0.0030 (separated) |

### width 16

| System | Role | Scope | Runs | AUC | Median | Target RMSE | Central / total parameters | Seconds per fold (mean / max) | Paired AUC diff vs dense (paper baseline) | Std ratio to dense | Paired AUC diff vs MissForest |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `hybrid_16q_layerwise` | reproduced method (qubit Butterfly) | exact simulation, inferred protocol | 10 / 10 | 0.7248 +/- 0.0052 | 0.7240 | 1.923 | 32 / 6193 | 120.9 / 149.3 | +0.0001 +/- 0.0013 (not separated) | 1.14 | +0.0019 +/- 0.0018 (not separated) |
| `dense_16` | paper baseline B1 (equal-width dense) | inferred protocol | 10 / 10 | 0.7247 +/- 0.0046 | 0.7248 | 1.866 | 272 / 6433 | 9.1 / 14.2 | reference | n/a | +0.0019 +/- 0.0017 (not separated) |
| `hybrid_16q_joint` | reproduced method (qubit Butterfly) | exact simulation, inferred protocol | 10 / 10 | 0.7232 +/- 0.0055 | 0.7245 | 1.947 | 32 / 6193 | 118.9 / 151.3 | -0.0016 +/- 0.0012 (not separated) | 1.21 | +0.0003 +/- 0.0020 (not separated) |
| `missforest` | paper baseline B4 (classical imputer) | inferred protocol | 10 / 10 | 0.7229 +/- 0.0068 | 0.7239 | 1.704 | n/a / n/a | 338.4 / 382.1 | n/a | n/a | reference |
| `givens_16` | added control B2 (parameter-matched Givens Butterfly) | inferred protocol | 10 / 10 | 0.7228 +/- 0.0070 | 0.7220 | 1.868 | 32 / 6193 | 19.5 / 33.7 | -0.0019 +/- 0.0014 (not separated) | 1.54 | -0.0001 +/- 0.0022 (not separated) |
| `no_central_16` | added control B3 (central layer removed) | inferred protocol | 10 / 10 | 0.7222 +/- 0.0053 | 0.7235 | 1.896 | 0 / 6161 | 7.7 / 12.3 | -0.0026 +/- 0.0013 (separated) | 1.16 | -0.0007 +/- 0.0016 (not separated) |

### width 32

| System | Role | Scope | Runs | AUC | Median | Target RMSE | Central / total parameters | Seconds per fold (mean / max) | Paired AUC diff vs dense (paper baseline) | Std ratio to dense | Paired AUC diff vs MissForest |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `no_central_32` | added control B3 (central layer removed) | inferred protocol | 10 / 10 | 0.7232 +/- 0.0055 | 0.7222 | 1.868 | 0 / 10273 | 9.6 / 16.4 | +0.0006 +/- 0.0017 (not separated) | 0.89 | +0.0003 +/- 0.0019 (not separated) |
| `missforest` | paper baseline B4 (classical imputer) | inferred protocol | 10 / 10 | 0.7229 +/- 0.0068 | 0.7239 | 1.704 | n/a / n/a | 338.4 / 382.1 | n/a | n/a | reference |
| `dense_32` | paper baseline B1 (equal-width dense) | inferred protocol | 10 / 10 | 0.7225 +/- 0.0062 | 0.7235 | 1.858 | 1056 / 11329 | 13.1 / 22.6 | reference | n/a | -0.0003 +/- 0.0017 (not separated) |
| `hybrid_32q_joint` | reproduced method (qubit Butterfly) | exact simulation, inferred protocol | 10 / 10 | 0.7225 +/- 0.0048 | 0.7231 | 1.944 | 80 / 10353 | 220.4 / 301.0 | -0.0001 +/- 0.0016 (not separated) | 0.77 | -0.0004 +/- 0.0015 (not separated) |
| `givens_32` | added control B2 (parameter-matched Givens Butterfly) | inferred protocol | 10 / 10 | 0.7224 +/- 0.0041 | 0.7228 | 1.881 | 80 / 10353 | 29.6 / 55.6 | -0.0001 +/- 0.0016 (not separated) | 0.66 | -0.0005 +/- 0.0015 (not separated) |
| `hybrid_32q_layerwise` | reproduced method (qubit Butterfly) | exact simulation, inferred protocol | 10 / 10 | 0.7212 +/- 0.0062 | 0.7206 | 1.962 | 80 / 10353 | 242.7 / 340.5 | -0.0014 +/- 0.0014 (not separated) | 1.00 | -0.0017 +/- 0.0013 (not separated) |

### width 8

| System | Role | Scope | Runs | AUC | Median | Target RMSE | Central / total parameters | Seconds per fold (mean / max) | Paired AUC diff vs dense (paper baseline) | Std ratio to dense | Paired AUC diff vs MissForest |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `merlin_8m_magic` | MerLin adaptation (photonic, not the paper's model) | exact photonic simulation, 8 modes only, inferred protocol | 10 / 10 | 0.7238 +/- 0.0065 | 0.7229 | 1.872 | 12 / 4117 | 215.7 / 232.0 | +0.0004 +/- 0.0017 (not separated) | 0.93 | +0.0010 +/- 0.0019 (not separated) |
| `hybrid_8q_joint` | reproduced method (qubit Butterfly) | exact simulation, inferred protocol | 10 / 10 | 0.7235 +/- 0.0042 | 0.7242 | 1.932 | 12 / 4117 | 65.7 / 110.3 | +0.0001 +/- 0.0015 (not separated) | 0.60 | +0.0006 +/- 0.0021 (not separated) |
| `dense_8` | paper baseline B1 (equal-width dense) | inferred protocol | 10 / 10 | 0.7235 +/- 0.0070 | 0.7236 | 1.906 | 72 / 4177 | 8.1 / 12.1 | reference | n/a | +0.0006 +/- 0.0024 (not separated) |
| `merlin_8m_product` | MerLin adaptation (photonic, not the paper's model) | exact photonic simulation, 8 modes only, inferred protocol | 10 / 10 | 0.7233 +/- 0.0053 | 0.7247 | 1.918 | 12 / 4117 | 149.4 / 169.0 | -0.0002 +/- 0.0015 (not separated) | 0.76 | +0.0004 +/- 0.0017 (not separated) |
| `no_central_8` | added control B3 (central layer removed) | inferred protocol | 10 / 10 | 0.7230 +/- 0.0039 | 0.7240 | 1.873 | 0 / 4105 | 7.4 / 16.4 | -0.0004 +/- 0.0014 (not separated) | 0.55 | +0.0001 +/- 0.0016 (not separated) |
| `hybrid_8q_layerwise` | reproduced method (qubit Butterfly) | exact simulation, inferred protocol | 10 / 10 | 0.7230 +/- 0.0050 | 0.7230 | 1.946 | 12 / 4117 | 67.9 / 115.4 | -0.0005 +/- 0.0019 (not separated) | 0.72 | +0.0001 +/- 0.0018 (not separated) |
| `missforest` | paper baseline B4 (classical imputer) | inferred protocol | 10 / 10 | 0.7229 +/- 0.0068 | 0.7239 | 1.704 | n/a / n/a | 338.4 / 382.1 | n/a | n/a | reference |
| `givens_8` | added control B2 (parameter-matched Givens Butterfly) | inferred protocol | 10 / 10 | 0.7224 +/- 0.0057 | 0.7238 | 1.897 | 12 / 4117 | 15.3 / 25.9 | -0.0011 +/- 0.0013 (not separated) | 0.81 | -0.0005 +/- 0.0018 (not separated) |
