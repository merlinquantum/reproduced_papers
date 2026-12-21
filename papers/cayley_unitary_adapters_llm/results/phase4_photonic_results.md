# Phase 4 MerLin photonic adapter results (adaptation, not the paper's method)

Scope: Phase 4 MerLin adaptation · simulated (no QPU) · ideal amplitude-encoded state preparation · reduced budget (10M tokens) · 1 training seed · lr 2.5e-3 (diagnostic).

## WikiText-2 test word PPL (full test set, float32 sums, window 4,096)

| adapter | run | trainable params | untrained | after training | noisy / sampled rows |
|---|---|---:|---:|---:|---|
| l1_g2_lr_diagnostic | `../outdir/run_20261203-131612` | 6,144 | 8.87665 | 8.78548 (-1.03%) | heron_r2_noise_8192: 8.79532 (-0.92%) |
| l1_llama_v7_photonic_n2m8_merlin | `../outdir/run_20261204-103510` | 6,370 | 8.87682 | 8.81438 (-0.70%) | phase_noise_0p01_shots_8192: 8.81348 (-0.71%); shots_8192: 8.81479 (-0.70%) |
| l1_llama_v7_photonic_n3m8_merlin | `../outdir/run_20261204-195012` | 1,922 | 8.87682 | 8.82149 (-0.62%) | phase_noise_0p01_shots_8192: 8.82190 (-0.62%); shots_8192: 8.82030 (-0.64%) |

## Hardware-aware fields

| field | l1_llama_v7_photonic_n2m8_merlin | l1_llama_v7_photonic_n3m8_merlin |
|---|---|---|
| computation_space | FOCK (ComputationSpace.FOCK) | FOCK (ComputationSpace.FOCK) |
| detector_model | photon-number-resolving (PNR), ideal efficiency | photon-number-resolving (PNR), ideal efficiency |
| photon_number | [2] | [3, 2] |
| modes | [8, 7] | [8, 4, 3] |
| block_layout | 113 x (2 photons, 8 modes, 36-dim), 1 x (2 photons, 7 modes, 28-dim) | 34 x (3 photons, 8 modes, 120-dim), 1 x (2 photons, 3 modes, 6-dim), 1 x (2 photons, 4 modes, 10-dim) |
| input_state | ideal amplitude-encoded n-photon superposition x_n/||x_n|| over the Fock basis (per block) | ideal amplitude-encoded n-photon superposition x_n/||x_n|| over the Fock basis (per block) |
| encoding | amplitude encoding of each activation block (MerLin complex amplitude input, cookbook Pattern C form 2) | amplitude encoding of each activation block (MerLin complex amplitude input, cookbook Pattern C form 2) |
| measurement_strategy | MeasurementStrategy.probs(computation_space=FOCK): all Fock outcomes, then y = sqrt(p) sgn(x) ||x|| (eq. 5) | MeasurementStrategy.probs(computation_space=FOCK): all Fock outcomes, then y = sqrt(p) sgn(x) ||x|| (eq. 5) |
| postselection | none (lossless simulation; on hardware, n-photon coincidences) | none (lossless simulation; on hardware, n-photon coincidences) |
| simulator_or_qpu | MerLin 0.4.2 / Perceval 1.3.1 simulator on CUDA (NVIDIA L4); no QPU | MerLin 0.4.2 / Perceval 1.3.1 simulator on CUDA (NVIDIA L4); no QPU |
| gradients | exact (autograd through the analytic MerLin simulation) | exact (autograd through the analytic MerLin simulation) |
| shots | {'training and exact row': 0, 'shots_8192': 8192, 'phase_noise_0p01_shots_8192': 8192} | {'training and exact row': 0, 'shots_8192': 8192, 'phase_noise_0p01_shots_8192': 8192} |
| phase_imprecision_rad | {'shots_8192': 0.0, 'phase_noise_0p01_shots_8192': 0.01} | {'shots_8192': 0.0, 'phase_noise_0p01_shots_8192': 0.01} |
| seeds | {'training': 0, 'data': 0, 'shots_8192 (shots: seed + block index)': 0, 'phase_noise_0p01_shots_8192 (shots: seed + block index)': 0} | {'training': 0, 'data': 0, 'shots_8192 (shots: seed + block index)': 0, 'phase_noise_0p01_shots_8192 (shots: seed + block index)': 0} |
| trainable_phases | 6370 | 1922 |
| tokens_per_second | 308.23 | 464.76 |
| training_wall_clock_h | 8.92 | 5.91 |
| run_wall_clock_h | 9.25 | 6.16 |

## Pre-registered readings (LOG.md Phase 4 Adaptation Plan)

- Reference gain (Cayley 2Q, same protocol): 1.03%.
- l1_llama_v7_photonic_n2m8_merlin: gain 0.70% -> preserves the original behaviour; comparable to Cayley (within 0.3 points): False (-0.32 points); noise rows keep at least half the gain: {'phase_noise_0p01_shots_8192': True, 'shots_8192': True}.
- l1_llama_v7_photonic_n3m8_merlin: gain 0.62% -> preserves the original behaviour; comparable to Cayley (within 0.3 points): False (-0.40 points); noise rows keep at least half the gain: {'phase_noise_0p01_shots_8192': True, 'shots_8192': True}.
- Scaling (second photonic run minus first): -0.08 points -> tie (tie band 0.2 points; one seed each, no statistical claim).

Figure: `phase4_photonic_gains.png`.
