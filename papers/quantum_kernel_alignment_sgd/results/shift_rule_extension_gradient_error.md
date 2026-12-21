Experiment: shift_rule_gradient_error_merlin (Extension (not in the paper), MerLin adaptation, simulated)

Seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Root-mean-square error of dK/dtheta of single kernel entries at equal total shots; cells are mean ± sample standard deviation over seeds.

Variant pairs_10: root-mean-square exact derivative 0.3192 ± 0.0172; largest difference between the exact derivatives of the two rules 2.9e-15.

| Total shots | Shift rule, 4 shifts per pair | Shift rule, 2 shifts per pair | Finite difference, half-width 0.1 (SPSA) | Finite difference, half-width 0.01 | Error ratio, SPSA step / 4-shift rule |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.2681 ± 0.0073 | 0.2511 ± 0.0066 | 0.3042 ± 0.0083 | 3.0684 ± 0.0818 | 1.13 ± 0.01 |
| 512 | 0.1338 ± 0.0038 | 0.1230 ± 0.0035 | 0.1522 ± 0.0043 | 1.5311 ± 0.0422 | 1.14 ± 0.01 |
| 2048 | 0.0649 ± 0.0017 | 0.0610 ± 0.0020 | 0.0764 ± 0.0021 | 0.7678 ± 0.0215 | 1.18 ± 0.01 |
| 8192 | 0.0326 ± 0.0009 | 0.0304 ± 0.0010 | 0.0385 ± 0.0010 | 0.3828 ± 0.0103 | 1.18 ± 0.01 |
| 32768 | 0.0162 ± 0.0005 | 0.0152 ± 0.0005 | 0.0199 ± 0.0006 | 0.1916 ± 0.0046 | 1.23 ± 0.01 |

Root-mean-square bias of the finite difference of half-width 0.1: 0.0059 ± 0.0003.

Root-mean-square bias of the finite difference of half-width 0.01: 0.0001 ± 0.0000.

Variant pairs_7: root-mean-square exact derivative 0.3239 ± 0.0208; largest difference between the exact derivatives of the two rules 3.3e-15.

| Total shots | Shift rule, 4 shifts per pair | Shift rule, 2 shifts per pair | Finite difference, half-width 0.1 (SPSA) | Finite difference, half-width 0.01 | Error ratio, SPSA step / 4-shift rule |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.2154 ± 0.0049 | 0.1890 ± 0.0051 | 0.3203 ± 0.0074 | 3.2217 ± 0.0761 | 1.49 ± 0.01 |
| 512 | 0.1016 ± 0.0021 | 0.0944 ± 0.0026 | 0.1603 ± 0.0036 | 1.6073 ± 0.0393 | 1.58 ± 0.01 |
| 2048 | 0.0506 ± 0.0012 | 0.0469 ± 0.0013 | 0.0802 ± 0.0019 | 0.8041 ± 0.0200 | 1.59 ± 0.01 |
| 8192 | 0.0252 ± 0.0006 | 0.0234 ± 0.0006 | 0.0404 ± 0.0009 | 0.4026 ± 0.0099 | 1.60 ± 0.02 |
| 32768 | 0.0126 ± 0.0003 | 0.0117 ± 0.0003 | 0.0205 ± 0.0006 | 0.2009 ± 0.0050 | 1.63 ± 0.01 |

Root-mean-square bias of the finite difference of half-width 0.1: 0.0044 ± 0.0003.

Root-mean-square bias of the finite difference of half-width 0.01: 0.0000 ± 0.0000.
