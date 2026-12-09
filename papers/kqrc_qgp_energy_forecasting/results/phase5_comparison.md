### C1 (45 customer x window units)
Paper-reported (not local): paper (triplet B, E.ON data): KQRC-RM 0.10 (sim), 0.34 (hw); ESN-KRR 0.16; naive 0.36; claimed +36.92%

| System | Role | Records (ok/expected; units x seeds) | MAE kWh (SE) | Seed SD | Paper method vs system: improvement [95% CI], 2-SE verdict | Median s/fit | Status |
|---|---|---:|---|---:|---|---:|---|
| kqrc_rm | paper method | 135/135 | 0.0630 (0.0109) | 0.0007 | (reference) | 19 | COMMENSURABLE |
| esn_krr | paper baseline | 135/135 | 0.1026 (0.0129) | 0.0019 | +38.6% [+27.9%, +49.3%], a better | 4 | COMMENSURABLE |
| esn_krr_joint | Phase 1 baseline B2 | 135/135 | 0.1138 (0.0204) | 0.0110 | +44.7% [+24.2%, +60.1%], a better | 3 | COMMENSURABLE |
| rbf_krr_lag | Phase 1 baseline B3 | 45/45 | 0.0894 (0.0098) | - | +29.6% [+11.6%, +45.7%], a better | 0 | COMMENSURABLE |
| ridge_lag | Phase 1 baseline B4 | 45/45 | 0.0976 (0.0096) | - | +35.5% [+17.1%, +52.4%], a better | 0 | COMMENSURABLE |
| persistence | paper baseline (naive) | 45/45 | 0.0881 (0.0170) | - | +28.6% [+7.6%, +42.5%], a better | 0 | COMMENSURABLE |
| sbr_krr | Phase 5 control (b) | 135/135 | 0.0808 (0.0107) | 0.0054 | +22.1% [+12.0%, +33.5%], a better | 0 | COMMENSURABLE |
| moving_average | Phase 5 post-hoc mechanism control (c) | 45/45 | 0.0789 (0.0154) | - | +20.2% [-4.3%, +37.3%], tie | 0 | COMMENSURABLE |
| pkqrc_merlin | Phase 4 MerLin adaptation | 135/135 | 0.0732 (0.0094) | 0.0022 | +14.0% [+1.7%, +26.4%], a better | 0 | COMMENSURABLE |

### C3 (75 customer x window units)
Paper-reported (not local): paper (group A, E.ON data): QGP 0.16 (sim), 0.24 (hw); MO-GP 0.41; naive 0.28; claimed +62.01%

| System | Role | Records (ok/expected; units x seeds) | MAE kWh (SE) | Seed SD | Paper method vs system: improvement [95% CI], 2-SE verdict | Median s/fit | Status |
|---|---|---:|---|---:|---|---:|---|
| qgp | paper method | 225/225 | 0.1620 (0.0266) | 0.0000 | (reference) | 0 | COMMENSURABLE |
| gp_lmc | paper baseline | 75/75 | 0.1363 (0.0150) | - | -18.8% [-55.1%, +5.6%], tie | 1 | COMMENSURABLE |
| gp_rbf | Phase 1 baseline B2 | 75/75 | 0.1222 (0.0143) | - | -32.5% [-73.0%, -6.6%], tie | 1 | COMMENSURABLE |
| gp_matern52 | Phase 1 baseline B2 | 75/75 | 0.1269 (0.0157) | - | -27.6% [-65.4%, -5.1%], tie | 1 | COMMENSURABLE |
| gp_rq | Phase 1 baseline B2 | 75/75 | 0.1281 (0.0157) | - | -26.5% [-58.1%, -5.8%], tie | 1 | COMMENSURABLE |
| persistence | paper baseline (naive) | 75/75 | 0.1631 (0.0262) | - | +0.7% [-14.1%, +14.8%], tie | 0 | COMMENSURABLE |
| pqgp_merlin | Phase 4 MerLin adaptation | 225/225 | 0.1588 (0.0144) | 0.0000 | -2.0% [-26.8%, +19.0%], tie | 1 | COMMENSURABLE |
