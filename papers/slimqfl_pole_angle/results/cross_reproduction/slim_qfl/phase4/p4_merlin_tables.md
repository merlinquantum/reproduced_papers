# Phase 4 MerLin adaptation - `p4_merlin` (COMPLETE SWEEP)

Endpoint = mean test accuracy over rounds 191-200; mean +- sample std over seeds 0-2. Differences are SlimQFL - Vanilla QFL paired by seed, 95 % t CI. Gate-model values: same seeds from `a1_main`, `e1_main`, `s1_main`.

| Setting | Model | SlimQFL | Vanilla QFL | SlimQFL - Vanilla | Preserved |
|---|---|---|---|---|---|
| ideal channel | photonic | 0.5997 +- 0.0142 (n 3) | 0.5938 +- 0.0145 (n 3) | +0.0059 [+0.0052, +0.0067], p 0.001 | yes |
| ideal channel | gate | 0.6857 +- 0.0364 (n 3) | 0.6819 +- 0.0278 (n 3) | +0.0038 [-0.0296, +0.0371], p 0.675 |  |
| -20 dB, u_whole 8 | photonic | 0.5493 +- 0.0377 (n 3) | 0.5030 +- 0.0608 (n 3) | +0.0464 [-0.0139, +0.1067], p 0.081 | yes |
| -20 dB, u_whole 8 | gate | 0.6300 +- 0.0428 (n 3) | 0.6377 +- 0.0319 (n 3) | -0.0076 [-0.0348, +0.0195], p 0.349 |  |
| -20 dB, u_whole 10 | photonic | 0.3730 +- 0.0947 (n 3) | 0.2697 +- 0.0787 (n 3) | +0.1033 [+0.0562, +0.1503], p 0.011 | yes |
| -20 dB, u_whole 10 | gate | 0.4169 +- 0.0777 (n 3) | 0.2950 +- 0.1531 (n 3) | +0.1219 [-0.1249, +0.3686], p 0.167 |  |

Preservation rule: preserved iff the photonic paired difference has the same significance class (95 % CI excludes 0 or not) as the gate model, or lies within 0.05 of it (LOG.md Phase 4 Adaptation Plan).
Per-run wall-clock: 3.2-6.4 min (one CPU thread).
