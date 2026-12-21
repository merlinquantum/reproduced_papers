# MerLin adaptation vs gate model (last-10 mean test accuracy, seeds 0-4, paired)

| Comparison | Gate model | Class | MerLin | Class | Same |
|---|---|---|---|---|---|
| slimqfl - vanilla_qfl @ -40 dB | +0.6 [-1.9, +3.1] (t p=0.533, W p=0.812, 2/5 > 0) | tie | +0.1 [-3.5, +3.6] (t p=0.95, W p=1, 3/5 > 0) | tie | yes |
| slimqfl - slimqfl_pole @ -40 dB | +26.7 [+18.7, +34.8] (t p=0.000764, W p=0.0625, 5/5 > 0) | positive | +15.2 [+7.4, +23.0] (t p=0.00566, W p=0.0625, 5/5 > 0) | positive | yes |
| slimqfl - vanilla_qfl @ -30 dB | +0.6 [-1.9, +3.0] (t p=0.562, W p=0.812, 2/5 > 0) | tie | +0.0 [-3.5, +3.5] (t p=0.994, W p=1, 3/5 > 0) | tie | yes |
| slimqfl - slimqfl_pole @ -30 dB | +26.7 [+18.7, +34.6] (t p=0.000748, W p=0.0625, 5/5 > 0) | positive | +15.1 [+7.3, +22.9] (t p=0.00571, W p=0.0625, 5/5 > 0) | positive | yes |
| slimqfl - vanilla_qfl @ -20 dB | +0.3 [-2.3, +2.9] (t p=0.756, W p=1, 3/5 > 0) | tie | +2.4 [-2.1, +7.0] (t p=0.213, W p=0.312, 3/5 > 0) | tie | yes |
| slimqfl - slimqfl_pole @ -20 dB | +24.6 [+14.7, +34.5] (t p=0.00232, W p=0.0625, 5/5 > 0) | positive | +12.9 [+5.2, +20.6] (t p=0.00955, W p=0.0625, 5/5 > 0) | positive | yes |
| slimqfl per_group - vanilla_qfl @ u9, -20 dB | +6.8 [+0.8, +12.7] (t p=0.0338, W p=0.125, 4/5 > 0) | positive | +18.3 [+8.4, +28.3] (t p=0.00697, W p=0.0625, 5/5 > 0) | positive | yes |

| Method | Noise | Gate mean | MerLin mean | MerLin - gate | within 0.05 |
|---|---|---:|---:|---:|---|
| slimqfl | -40 dB | 0.6031 | 0.5949 | -0.0082 | yes |
| slimqfl | -30 dB | 0.6024 | 0.5943 | -0.0081 | yes |
| slimqfl | -20 dB | 0.5817 | 0.5726 | -0.0091 | yes |
| vanilla_qfl | -40 dB | 0.5969 | 0.5941 | -0.0029 | yes |
| vanilla_qfl | -30 dB | 0.5968 | 0.5942 | -0.0026 | yes |
| vanilla_qfl | -20 dB | 0.5786 | 0.5482 | -0.0304 | yes |

Verdict: the adaptation PRESERVES the gate-model behaviour under the planned criteria (same verdict classes: True; levels within 0.05: True).
