| Method | Seeds | AUC mean | AUC std | AUC median | Target RMSE mean | Target RMSE std | Paired AUC diff vs `hybrid_16q_ideal` (mean +/- SE) | Separated |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `hybrid_16q_shots1000` | 10 | 0.7256 | 0.0071 | 0.7252 | 1.9208 | 0.0664 | +0.0008 +/- 0.0020 | no |
| `hybrid_16q_ideal` | 10 | 0.7248 | 0.0052 | 0.7240 | 1.9232 | 0.0696 | +0.0000 +/- 0.0000 | reference |
| `hybrid_16q_shots1000_depol0.05` | 10 | 0.7239 | 0.0057 | 0.7242 | 1.9325 | 0.0722 | -0.0010 +/- 0.0009 | no |
| `missforest` | 10 | 0.7229 | 0.0068 | 0.7239 | 1.7044 | 0.0627 | -0.0019 +/- 0.0018 | no |
| `hybrid_16q_shots1000_depol0.005` | 10 | 0.7217 | 0.0053 | 0.7212 | 1.9198 | 0.0652 | -0.0031 +/- 0.0014 | yes |
