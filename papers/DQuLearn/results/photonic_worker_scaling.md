# MerLin workload: worker scaling by circuit size (Fig. 5 analogue)

Scope: extension, simulation only: MerLin workers on one laptop, 3 seeds. DQuLearn manager, one client, one epoch of 60 training samples; the photonic model with 2, 3 and 4 photons in 4, 6 and 8 modes (counterparts of QuClassi's 5, 7 and 9 qubits), two-point rule, exact probabilities. Runs: 27/27.

Epoch time (s), mean ± std over 3 seeds; saving = 1 − (4-worker / 1-worker time), paired by seed, with 95% interval; qubit saving from `worker_scaling.md` at the counterpart width, 1 layer:

| Photons, modes | Circuits per epoch | 1 worker | 2 workers | 4 workers | Saving, 4 workers | Qubit saving | Within 10 points |
|---|---|---|---|---|---|---|---|
| 2, 4 | 1,440 | 0.81 ± 0.01 | 0.49 ± 0.06 | 0.28 ± 0.00 | 65.4% [63.3, 67.4] | 67.9% | yes |
| 3, 6 | 3,600 | 2.96 ± 0.33 | 1.57 ± 0.03 | 0.87 ± 0.03 | 70.4% [61.2, 79.6] | 71.3% | yes |
| 4, 8 | 6,720 | 7.70 ± 0.63 | 4.04 ± 0.07 | 2.23 ± 0.09 | 70.9% [64.7, 77.1] | — (no 9-qubit run) | — |

Circuits per second, mean over 3 seeds (1, 2, 4 workers): 2 photons: 1769, 2939, 5106; 3 photons: 1224, 2287, 4144; 4 photons: 876, 1665, 3015.
