# E1 fair comparison (reduced scope, test split, seeds 0-2)

Paper-reported (not locally executed): QCBM prior vs no prior, field MSE gain 17.25 ± 5.25 %, spectrum gain 29.36 ± 9.01 % (full budget, single unseeded run).

## Systems

| System | Role | Provenance | Scope | Runs | Field MSE, first 100 steps (mean ± sd) | Log-spectrum MSE | Prior JS to test histogram | Prior params | Stored numbers | Train seconds (mean) | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 no prior | paper's baseline | reproduced, Phase 3 (S1) | partial, reduced-scope | 3 / 3 | 9.036 ± 1.365 | 81.6 ± 11.5 | n/a | 0 | 0 | 413 | COMPLETE |
| A1 QCBM prior | paper's method | reproduced, Phase 3 (S1) | partial, reduced-scope | 3 / 3 | 10.299 ± 2.264 | 87.8 ± 17.6 | 0.06253 ± 0.00063 | 240 | 240 | 2558 | COMPLETE |
| A1P photonic prior | MerLin adaptation | Phase 4 | partial, reduced-scope | 3 / 3 | 9.572 ± 1.584 | 108.8 ± 35.3 | 0.07766 ± 0.013 | 156 | 156 | 2996 | COMPLETE |
| A2 exact histogram | fair control, 0 trainable params | Phase 3 (S1) | partial, reduced-scope | 3 / 3 | 8.250 ± 0.915 | 84.7 ± 12.4 | 8.647e-06 ± 0 | 0 | 1024 | 2663 | COMPLETE |
| A3 Gaussian mixture | fair control, iso-parameter | Phase 5 | partial, reduced-scope | 3 / 3 | 8.807 ± 1.406 | 91.5 ± 16.7 | 0.001847 ± 0.00012 | 240 | 240 | 2586 | COMPLETE |
| A5 uniform | negative control | Phase 3 (S1) | partial, reduced-scope | 3 / 3 | 9.597 ± 2.123 | 84.7 ± 18.2 | 0.1509 ± 0 | 0 | 0 | 3396 | COMPLETE |

## Paired differences by seed (first − second; negative means the first arm is better)

| Pair | Claim | Comparison status | Field MSE: mean ± sd | Same sign | Verdict | Log-spectrum MSE: mean ± sd | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| A1 QCBM prior − A0 no prior | C1 | COMMENSURABLE | +1.264 ± 2.301 | no | no clear separation | +6.3 ± 17.7 | no clear separation |  |
| A1 QCBM prior − A2 exact histogram | C4 | COMMENSURABLE | +2.050 ± 1.349 | yes | no clear separation | +3.1 ± 12.0 | no clear separation |  |
| A1 QCBM prior − A3 Gaussian mixture | C4 | COMMENSURABLE | +1.493 ± 1.028 | yes | no clear separation | -3.7 ± 14.1 | no clear separation | 240 vs 240 trainable prior parameters |
| A1 QCBM prior − A5 uniform | C4 | COMMENSURABLE | +0.702 ± 0.230 | yes | separation: first arm higher (worse) | +3.2 ± 11.9 | no clear separation |  |
| A3 Gaussian mixture − A0 no prior | control | COMMENSURABLE | -0.229 ± 1.999 | no | no clear separation | +10.0 ± 24.5 | no clear separation |  |
| A2 exact histogram − A0 no prior | control | COMMENSURABLE | -0.786 ± 1.412 | no | no clear separation | +3.2 ± 20.1 | no clear separation |  |
| A1P photonic prior − A0 no prior | MerLin | COMMENSURABLE | +0.536 ± 0.949 | no | no clear separation | +27.3 ± 32.9 | no clear separation |  |
| A1P photonic prior − A1 QCBM prior | MerLin | COMMENSURABLE | -0.727 ± 1.395 | no | no clear separation | +21.0 ± 17.7 | no clear separation | 156 vs 240 parameters |
| A1P photonic prior − A2 exact histogram | MerLin | COMMENSURABLE | +1.322 ± 1.016 | yes | no clear separation | +24.1 ± 28.0 | no clear separation |  |
| A1P photonic prior − A3 Gaussian mixture | MerLin | PARTIALLY_COMMENSURABLE | +0.765 ± 1.408 | no | no clear separation | +17.3 ± 28.0 | no clear separation | 156 vs 240 parameters: the classical generator has 54 % more |

## Paper-text loss, prior weight 1e4, seed 0 (preliminary, single seed)

| Run | Prior params | Field MSE, first 100 steps | Log-spectrum MSE | Prior JS to test histogram | Train seconds | Status |
|---|---|---|---|---|---|---|
| D3: QCBM prior | 240 | 4.731e+06 | 1214 | 0.06273 | 3352 | COMPLETED |
| DP3: photonic prior (MerLin) | 156 | 1.403e+10 | 4277 | 0.0735 | 3515 | COMPLETED |
| DG3: Gaussian mixture | 240 | 2.994 | 43.58 | 0.001705 | 3234 | COMPLETED |
| D4: exact histogram | 0 | 3.608 | 49.29 | 8.647e-06 | 7822 | COMPLETED |

## Storage (C5 arithmetic, float32)

Raw training values the prior is fitted on: 196,730,880 numbers, 786.9 MB.

| Prior | Stored numbers | Bytes | Raw data : prior | Histogram : prior |
|---|---|---|---|---|
| A1 QCBM prior | 240 | 960 | 8.2e+05 : 1 | 4.27 : 1 |
| A1P photonic prior | 156 | 624 | 1.26e+06 : 1 | 6.56 : 1 |
| A3 Gaussian mixture | 240 | 960 | 8.2e+05 : 1 | 4.27 : 1 |
| A2 exact histogram | 1024 | 4096 | 1.92e+05 : 1 | 1.00 : 1 |

## Excluded attempts

- A1P_photonic seed 2: RUNNING (`outdir/sweeps/e1_merlin_20261110-155442/A1P_photonic/seed2/run_20261111-224017`)
