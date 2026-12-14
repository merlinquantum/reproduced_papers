# Paired seed-level comparisons

Result label: `inferred-protocol, 5 seeds (0-4), final-round test accuracy`. Difference = A - B on the same seeds;
std is the sample std of the per-seed differences. `t p` is the two-sided
paired t-test, `Holm` its Holm adjustment within the experiment family,
`Wilcoxon p` the exact signed-rank test (n = 5: smallest possible
two-sided p is 0.0625, so it can never fall below 0.05).

## E1 (Fig. 4): SNR and threshold, alpha 100

| Comparison (A - B) | Setting | Mean A | Mean B | Diff | Std diff | t p | Holm | Wilcoxon p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Proposed - Quantum FL | literal, 10 dB | 0.8240 | 0.8244 | -0.0005 | 0.0006 | 0.129 | 1 | 0.125 |
| Classical SC/SD - Classical single | literal, 10 dB | 0.8476 | 0.8479 | -0.0003 | 0.0005 | 0.284 | 1 | 0.312 |
| Proposed - Classical SC/SD | literal, 10 dB | 0.8240 | 0.8476 | -0.0236 | 0.0412 | 0.269 | 1 | 0.312 |
| Proposed - Quantum FL | literal, 12.5 dB | 0.8245 | 0.8242 | +0.0003 | 0.0010 | 0.541 | 1 | 0.812 |
| Classical SC/SD - Classical single | literal, 12.5 dB | 0.8477 | 0.8476 | +0.0001 | 0.0004 | 0.501 | 1 | 0.625 |
| Proposed - Classical SC/SD | literal, 12.5 dB | 0.8245 | 0.8477 | -0.0232 | 0.0410 | 0.274 | 1 | 0.312 |
| Proposed - Quantum FL | literal, 15 dB | 0.8240 | 0.8243 | -0.0003 | 0.0004 | 0.178 | 1 | 0.5 |
| Classical SC/SD - Classical single | literal, 15 dB | 0.8475 | 0.8476 | -0.0000 | 0.0003 | 0.704 | 1 | 1 |
| Proposed - Classical SC/SD | literal, 15 dB | 0.8240 | 0.8475 | -0.0235 | 0.0417 | 0.275 | 1 | 0.312 |
| Proposed - Quantum FL | literal, 17.5 dB | 0.8243 | 0.8244 | -0.0001 | 0.0004 | 0.621 | 1 | 1 |
| Classical SC/SD - Classical single | literal, 17.5 dB | 0.8475 | 0.8476 | -0.0001 | 0.0001 | 0.178 | 1 | 0.5 |
| Proposed - Classical SC/SD | literal, 17.5 dB | 0.8243 | 0.8475 | -0.0232 | 0.0417 | 0.281 | 1 | 0.312 |
| Proposed - Quantum FL | literal, 20 dB | 0.8243 | 0.8243 | +0.0000 | 0.0002 | 1 | 1 | 1 |
| Classical SC/SD - Classical single | literal, 20 dB | 0.8476 | 0.8474 | +0.0002 | 0.0003 | 0.242 | 1 | 0.5 |
| Proposed - Classical SC/SD | literal, 20 dB | 0.8243 | 0.8476 | -0.0233 | 0.0415 | 0.277 | 1 | 0.312 |
| Proposed - Quantum FL | u'=1, 10 dB | 0.8217 | 0.8233 | -0.0017 | 0.0065 | 0.592 | 1 | 0.625 |
| Classical SC/SD - Classical single | u'=1, 10 dB | 0.8469 | 0.8474 | -0.0005 | 0.0010 | 0.282 | 1 | 0.375 |
| Proposed - Classical SC/SD | u'=1, 10 dB | 0.8217 | 0.8469 | -0.0253 | 0.0368 | 0.199 | 1 | 0.312 |
| Proposed - Quantum FL | u'=1, 12.5 dB | 0.8231 | 0.8248 | -0.0016 | 0.0018 | 0.111 | 1 | 0.125 |
| Classical SC/SD - Classical single | u'=1, 12.5 dB | 0.8471 | 0.8486 | -0.0015 | 0.0024 | 0.231 | 1 | 0.312 |
| Proposed - Classical SC/SD | u'=1, 12.5 dB | 0.8231 | 0.8471 | -0.0240 | 0.0412 | 0.264 | 1 | 0.312 |
| Proposed - Quantum FL | u'=1, 15 dB | 0.8236 | 0.8243 | -0.0007 | 0.0023 | 0.513 | 1 | 0.625 |
| Classical SC/SD - Classical single | u'=1, 15 dB | 0.8476 | 0.8482 | -0.0005 | 0.0015 | 0.479 | 1 | 0.625 |
| Proposed - Classical SC/SD | u'=1, 15 dB | 0.8236 | 0.8476 | -0.0241 | 0.0418 | 0.267 | 1 | 0.312 |
| Proposed - Quantum FL | u'=1, 17.5 dB | 0.8240 | 0.8242 | -0.0002 | 0.0012 | 0.742 | 1 | 0.812 |
| Classical SC/SD - Classical single | u'=1, 17.5 dB | 0.8486 | 0.8485 | +0.0001 | 0.0008 | 0.803 | 1 | 0.875 |
| Proposed - Classical SC/SD | u'=1, 17.5 dB | 0.8240 | 0.8486 | -0.0246 | 0.0408 | 0.248 | 1 | 0.312 |
| Proposed - Quantum FL | u'=1, 20 dB | 0.8241 | 0.8243 | -0.0003 | 0.0006 | 0.324 | 1 | 0.5 |
| Classical SC/SD - Classical single | u'=1, 20 dB | 0.8485 | 0.8479 | +0.0006 | 0.0020 | 0.544 | 1 | 1 |
| Proposed - Classical SC/SD | u'=1, 20 dB | 0.8241 | 0.8485 | -0.0244 | 0.0396 | 0.239 | 1 | 0.312 |
| Proposed - Quantum FL | u'=2, 10 dB | 0.3142 | 0.8232 | -0.5090 | 0.1157 | 0.000598 | 0.0353 | 0.0625 |
| Classical SC/SD - Classical single | u'=2, 10 dB | 0.6813 | 0.8473 | -0.1660 | 0.0993 | 0.0201 | 1 | 0.0625 |
| Proposed - Classical SC/SD | u'=2, 10 dB | 0.3142 | 0.6813 | -0.3671 | 0.1320 | 0.00341 | 0.191 | 0.0625 |
| Proposed - Quantum FL | u'=2, 12.5 dB | 0.8235 | 0.8238 | -0.0002 | 0.0118 | 0.966 | 1 | 1 |
| Classical SC/SD - Classical single | u'=2, 12.5 dB | 0.7892 | 0.8469 | -0.0577 | 0.1309 | 0.38 | 1 | 1 |
| Proposed - Classical SC/SD | u'=2, 12.5 dB | 0.8235 | 0.7892 | +0.0343 | 0.1606 | 0.658 | 1 | 0.625 |
| Proposed - Quantum FL | u'=2, 15 dB | 0.8186 | 0.8239 | -0.0052 | 0.0103 | 0.32 | 1 | 0.312 |
| Classical SC/SD - Classical single | u'=2, 15 dB | 0.8472 | 0.8477 | -0.0004 | 0.0017 | 0.605 | 1 | 1 |
| Proposed - Classical SC/SD | u'=2, 15 dB | 0.8186 | 0.8472 | -0.0286 | 0.0343 | 0.136 | 1 | 0.188 |
| Proposed - Quantum FL | u'=2, 17.5 dB | 0.8226 | 0.8242 | -0.0016 | 0.0027 | 0.246 | 1 | 0.375 |
| Classical SC/SD - Classical single | u'=2, 17.5 dB | 0.8475 | 0.8487 | -0.0012 | 0.0022 | 0.293 | 1 | 0.312 |
| Proposed - Classical SC/SD | u'=2, 17.5 dB | 0.8226 | 0.8475 | -0.0249 | 0.0394 | 0.23 | 1 | 0.312 |
| Proposed - Quantum FL | u'=2, 20 dB | 0.8232 | 0.8241 | -0.0009 | 0.0013 | 0.221 | 1 | 0.312 |
| Classical SC/SD - Classical single | u'=2, 20 dB | 0.8472 | 0.8481 | -0.0009 | 0.0017 | 0.316 | 1 | 0.375 |
| Proposed - Classical SC/SD | u'=2, 20 dB | 0.8232 | 0.8472 | -0.0241 | 0.0404 | 0.254 | 1 | 0.312 |
| Proposed - Quantum FL | u'=3, 10 dB | 0.3089 | 0.8189 | -0.5100 | 0.1216 | 0.000719 | 0.041 | 0.0625 |
| Classical SC/SD - Classical single | u'=3, 10 dB | 0.5948 | 0.7903 | -0.1956 | 0.1134 | 0.0182 | 0.965 | 0.0625 |
| Proposed - Classical SC/SD | u'=3, 10 dB | 0.3089 | 0.5948 | -0.2858 | 0.2650 | 0.0734 | 1 | 0.125 |
| Proposed - Quantum FL | u'=3, 12.5 dB | 0.3150 | 0.8216 | -0.5065 | 0.1179 | 0.000657 | 0.0381 | 0.0625 |
| Classical SC/SD - Classical single | u'=3, 12.5 dB | 0.6077 | 0.7909 | -0.1831 | 0.1010 | 0.0154 | 0.832 | 0.0625 |
| Proposed - Classical SC/SD | u'=3, 12.5 dB | 0.3150 | 0.6077 | -0.2927 | 0.2294 | 0.0462 | 1 | 0.125 |
| Proposed - Quantum FL | u'=3, 15 dB | 0.3159 | 0.8234 | -0.5074 | 0.1133 | 0.000558 | 0.0335 | 0.0625 |
| Classical SC/SD - Classical single | u'=3, 15 dB | 0.6636 | 0.8469 | -0.1833 | 0.1348 | 0.0384 | 1 | 0.0625 |
| Proposed - Classical SC/SD | u'=3, 15 dB | 0.3159 | 0.6636 | -0.3476 | 0.1469 | 0.00613 | 0.337 | 0.0625 |
| Proposed - Quantum FL | u'=3, 17.5 dB | 0.8092 | 0.8242 | -0.0150 | 0.0149 | 0.0874 | 1 | 0.188 |
| Classical SC/SD - Classical single | u'=3, 17.5 dB | 0.8284 | 0.8474 | -0.0191 | 0.0372 | 0.316 | 1 | 0.0625 |
| Proposed - Classical SC/SD | u'=3, 17.5 dB | 0.8092 | 0.8284 | -0.0191 | 0.0526 | 0.461 | 1 | 0.438 |
| Proposed - Quantum FL | u'=3, 20 dB | 0.8180 | 0.8238 | -0.0058 | 0.0138 | 0.403 | 1 | 0.625 |
| Classical SC/SD - Classical single | u'=3, 20 dB | 0.8477 | 0.8488 | -0.0011 | 0.0023 | 0.342 | 1 | 0.312 |
| Proposed - Classical SC/SD | u'=3, 20 dB | 0.8180 | 0.8477 | -0.0297 | 0.0305 | 0.0946 | 1 | 0.125 |

## E2/E4 (Fig. 5 and ablations)

| Comparison (A - B) | Setting | Mean A | Mean B | Diff | Std diff | t p | Holm | Wilcoxon p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E2 Proposed - Quantum FL | alpha 100, 20 dB, literal | 0.8243 | 0.8243 | +0.0000 | 0.0002 | 1 | 1 | 1 |
| E2 Proposed - Classical SlimFL w4 | alpha 100, 20 dB, literal | 0.8243 | 0.8476 | -0.0233 | 0.0415 | 0.277 | 1 | 0.312 |
| E2 Quantum FL - Classical SlimFL w4 | alpha 100, 20 dB, literal | 0.8243 | 0.8476 | -0.0233 | 0.0415 | 0.277 | 1 | 0.312 |
| E2 Proposed - Linear (lr 0.03) | alpha 100, 20 dB, literal | 0.8243 | 0.8922 | -0.0679 | 0.0050 | 6.84e-06 | 6.16e-05 | 0.0625 |
| E2 Proposed - Linear (lr 0.01) | alpha 100, 20 dB, literal | 0.8243 | 0.8808 | -0.0565 | 0.0067 | 4.55e-05 | 0.000364 | 0.0625 |
| E4 Pole-to-angle - Joint | alpha 100, 20 dB, literal | 0.8243 | 0.8250 | -0.0007 | 0.0025 | 0.575 | 1 | 0.625 |
| E4 Pole-to-angle - Angle-only | alpha 100, 20 dB, literal | 0.8243 | 0.8222 | +0.0021 | 0.0021 | 0.0851 | 0.596 | 0.125 |
| Encoder: Proposed 8-feature - 16-feature | alpha 100, 20 dB, literal | 0.8271 | 0.8243 | +0.0028 | 0.0034 | 0.137 | 0.824 | 0.188 |
| Encoder: Quantum FL 8-feature - 16-feature | alpha 100, 20 dB, literal | 0.8269 | 0.8243 | +0.0026 | 0.0035 | 0.163 | 0.824 | 0.188 |

## E3 (Fig. 7): non-IID alpha, 20 dB

| Comparison (A - B) | Setting | Mean A | Mean B | Diff | Std diff | t p | Holm | Wilcoxon p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Proposed - Quantum FL | literal, 20 dB, alpha 0.1 | 0.6857 | 0.6923 | -0.0066 | 0.0147 | 0.37 | 1 | 0.5 |
| Proposed - Classical SlimFL w4 | literal, 20 dB, alpha 0.1 | 0.6857 | 0.5033 | +0.1823 | 0.1421 | 0.0455 | 0.728 | 0.125 |
| Proposed - Standalone | literal, 20 dB, alpha 0.1 | 0.6857 | 0.3992 | +0.2865 | 0.0661 | 0.000635 | 0.0126 | 0.0625 |
| Proposed - Quantum FL | literal, 20 dB, alpha 0.5 | 0.7994 | 0.7991 | +0.0003 | 0.0004 | 0.178 | 1 | 0.5 |
| Proposed - Classical SlimFL w4 | literal, 20 dB, alpha 0.5 | 0.7994 | 0.7413 | +0.0581 | 0.0927 | 0.234 | 1 | 0.312 |
| Proposed - Standalone | literal, 20 dB, alpha 0.5 | 0.7994 | 0.5835 | +0.2159 | 0.0503 | 0.000661 | 0.0126 | 0.0625 |
| Proposed - Quantum FL | literal, 20 dB, alpha 1 | 0.8083 | 0.8085 | -0.0002 | 0.0007 | 0.473 | 1 | 1 |
| Proposed - Classical SlimFL w4 | literal, 20 dB, alpha 1 | 0.8083 | 0.7312 | +0.0770 | 0.1509 | 0.317 | 1 | 0.625 |
| Proposed - Standalone | literal, 20 dB, alpha 1 | 0.8083 | 0.6505 | +0.1578 | 0.0439 | 0.00129 | 0.022 | 0.0625 |
| Proposed - Quantum FL | literal, 20 dB, alpha 10 | 0.8270 | 0.8269 | +0.0001 | 0.0002 | 0.374 | 1 | 1 |
| Proposed - Classical SlimFL w4 | literal, 20 dB, alpha 10 | 0.8270 | 0.8498 | -0.0228 | 0.0399 | 0.27 | 1 | 0.625 |
| Proposed - Standalone | literal, 20 dB, alpha 10 | 0.8270 | 0.7669 | +0.0600 | 0.0081 | 7.84e-05 | 0.00188 | 0.0625 |
| Proposed - Quantum FL | u'=2, 20 dB, alpha 0.1 | 0.6961 | 0.6833 | +0.0127 | 0.0693 | 0.702 | 1 | 0.625 |
| Proposed - Classical SlimFL w4 | u'=2, 20 dB, alpha 0.1 | 0.6961 | 0.5396 | +0.1565 | 0.1662 | 0.103 | 1 | 0.125 |
| Proposed - Standalone | u'=2, 20 dB, alpha 0.1 | 0.6961 | 0.3992 | +0.2968 | 0.0563 | 0.000295 | 0.0062 | 0.0625 |
| Proposed - Quantum FL | u'=2, 20 dB, alpha 0.5 | 0.7847 | 0.7992 | -0.0145 | 0.0332 | 0.383 | 1 | 0.812 |
| Proposed - Classical SlimFL w4 | u'=2, 20 dB, alpha 0.5 | 0.7847 | 0.7379 | +0.0468 | 0.0815 | 0.269 | 1 | 0.438 |
| Proposed - Standalone | u'=2, 20 dB, alpha 0.5 | 0.7847 | 0.5835 | +0.2012 | 0.0317 | 0.000144 | 0.00331 | 0.0625 |
| Proposed - Quantum FL | u'=2, 20 dB, alpha 1 | 0.8013 | 0.8087 | -0.0074 | 0.0094 | 0.151 | 1 | 0.125 |
| Proposed - Classical SlimFL w4 | u'=2, 20 dB, alpha 1 | 0.8013 | 0.7187 | +0.0825 | 0.1571 | 0.305 | 1 | 0.625 |
| Proposed - Standalone | u'=2, 20 dB, alpha 1 | 0.8013 | 0.6505 | +0.1508 | 0.0347 | 0.000628 | 0.0126 | 0.0625 |
| Proposed - Quantum FL | u'=2, 20 dB, alpha 10 | 0.8259 | 0.8271 | -0.0012 | 0.0048 | 0.62 | 1 | 0.812 |
| Proposed - Classical SlimFL w4 | u'=2, 20 dB, alpha 10 | 0.8259 | 0.8491 | -0.0232 | 0.0419 | 0.284 | 1 | 0.625 |
| Proposed - Standalone | u'=2, 20 dB, alpha 10 | 0.8259 | 0.7669 | +0.0590 | 0.0106 | 0.000236 | 0.00518 | 0.0625 |
