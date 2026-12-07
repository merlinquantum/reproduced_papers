## Phase 5 Comparison Plan — 2026-12-07T12:13:49Z
Stamp from `date -u`. Written before any Phase 5 code, run or comparison table. Author: Claude (ALPS Phase 5), user decision "Build + run classical (Recommended)" (asked because the user had said "no new runs" during the Phase 4 evidence amendment).

### Claim table
| Claim | Compared systems (paper) | Advantage axis | Paper evidence | Required control | Matching criterion | Possible confounders | Current evidence |
|---|---|---|---|---|---|---|---|
| C1 eSQFL accuracy is robust across channel conditions (rises with SNR) | eSQFL L1-L3 at 11-19 dB | Robustness to channel quality (accuracy vs SNR) | Fig. 4 | Same SNR sweep for a non-quantum slimmable model through the same SC channel, to see whether the SNR trend is specific to the quantum model | Same SC pipeline, channel draws per seed, data, rounds, 36 parameters | Channel constants and u' chosen by us; ideal-channel control equals 17 dB within 0.015 | S2/S2b/S2c (gate), no classical |
| C2 eSQFL outperforms Vanilla QFL and is robust to non-IID data | eSQFL vs Vanilla QFL, alpha {0.1, 1, 10} | Accuracy per depth under non-IID data | Fig. 5 | Vanilla QFL (paper baseline) and a classical sliced FL model with 36 parameters (Phase 1 plan b) | 36 parameters, same data partition per seed, same channel, rounds, local iterations, lr grid and selection rule | lr tuning asymmetry; ansatz/encoder unspecified | S2b, S2c, MerLin tuning; no classical |
| C3 CU gates beat entanglement-fixed Vanilla SQNN (accuracy, fidelity, entropy) | eSQNN vs Vanilla SQNN | Expressivity / trainability of the entangler | Fig. 6 | Vanilla SQNN (paper baseline) | Equal parameters, depth, optimiser, data | Entropy definition (Eq. 4) non-standard | S2b, S2c, MerLin tuning |
| C4/C6 IPFD more stable than IPKD; lambda matters | IPFD vs IPKD vs lambda grid | Regulariser stability | Fig. 7, 8 | IPKD and lambda=0 (paper baselines) | Same model, data, schedule | Fig. 7 caption/text swap | S3 |
| C5 optimal SC power allocation improves accuracy | nu* vs hand-picked nu | Communication efficiency | Table II | Paper nu, uniform nu, 20 random feasible nu | Same channel draws and constraints | Single paper run | S4 |

### Baseline state
- C2-C6: the paper's own baselines (Vanilla QFL, Vanilla SQNN, IPKD, lambda grid, hand-picked nu) are fair for these quantum-vs-quantum design claims (same 36 parameters, data, channel, rounds, optimiser) and were reproduced in Phase 3 (S2/S2b/S2c/S3/S4): FAIR_AND_REPRODUCED for those comparisons.
- Classical control: the paper has none, and the Phase 1 Fair Baseline Plan (row C1, C2, item b) committed to a classical sliced FL model with 36 trainable parameters, the same SC power allocation and channel draws. It was not built in Phases 2-3. Phase state: MISSING_OR_UNFAIR (classical baseline missing).
- Ideal-channel control (Phase 1 item c): already run in S2/S2b/S2c; reused.

### Validation of the Phase 1 baseline plan (step 4)
The plan still tests the claim (is the quantum model needed for the federated, superposition-coded, multi-depth scheme at this capacity?), uses the same task, data access, metric and checkpoint rule. Two specifics the Phase 1 plan left open are fixed here, before implementation and before any result:
1. Distillation: IPFD needs a quantum state; the classical model uses in-place KL distillation (IPKD, the paper's own alternative, Fig. 7) with the same lambda 0.01 (lambda_on distillation) and detached teacher. Not result-driven: fidelity is undefined for a classical hidden vector.
2. Tuning: the classical model gets the same lr grid and validation rule the gate models got in D2 (lr {0.01, 0.02, 0.05, 0.1, 0.2}, alpha 10, 17 dB, 5 seeds; maximise mean final_validation.accuracy[-1]; tie tolerance 0.01, ties -> smallest lr). This equals the gate tuning budget (5 lr values), so the primary gate comparator is S2b (lr 0.2, the D2 validation-selected lr for eSQFL and Vanilla QFL).

### Baseline architecture (fixed before implementation)
`lib/model_classical.py`, backend "classical", architecture "ring_residual", 36 trainable parameters of shape (3, 4, 3), same interface as SlimmableQNN:
- Fixed, non-trainable encoder with the same data access as the quantum model: for each image row q (pixel_mapping rows) the Bloch vector b_q in R^3 of the single-qubit state Rx(pi p3) Rz(pi p2) Ry(pi p1) Rx(pi p0)|0>, i.e. exactly the information of the gate model's encoded product state (12 real numbers).
- Block l (12 parameters w_l in R^{4x3}), ring order q = 0..3 like the CU ring (control q, target q+1 mod 4): g = tanh(w_{l,q} . b_q); b_{q+1} <- b_{q+1} + g * b_q. Zero parameters give the identity (as CU gates at zero), so depth l is a prefix sub-model.
- Readout after block l: logits_c = a * tanh(b_{c,z}), c = 0..3, a = observable_scale 2.0 (the classical counterpart of a <Z_c>).
- Init N(0, 0.1^2) (near-identity, as S2c and the MerLin runs). Fixed hyperparameters otherwise identical to the gate configs: 10 devices x 128 samples, batch 32, E = 10, 100 rounds, lr decay 0.001, SC with optimal nu, u' = 2, aggregation all_depths_nonempty.
- Entanglement entropy and state fidelity are not defined for this model: evaluate_depths reports them as null and the loss refuses distillation "fidelity" for it.
- Tuning parameters and ranges: lr only, grid above; tuning budget 5 values x 5 seeds = 25 runs.

### Frozen protocol
- Dataset and splits: MNIST classes 0-3, 4x4 area downsampling, pixels in [0, 1]; 10 devices x 128 samples, Dirichlet alpha partition per seed; validation 1000 samples from the train pool; test = MNIST test split classes 0-3 (4,157). Identical to Phase 3.
- Optimiser and stopping: local SGD E = 10, server step eta_t = lr / (1 + 0.001 t), 100 rounds, no early stopping.
- Checkpoint: final round parameters. Selection only on validation (sweep P5-T); all comparisons on test.
- Metric: top-1 test accuracy per depth (maximise). Secondary: L1 accuracy (multi-depth service), SNR slope L3(19 dB) - L3(11 dB) at alpha 0.1.
- Seeds 0-4; same seed => same data partition and channel fading for every model (paired design).
- Aggregation: mean over seeds; variability: sample std (ddof 1); test: paired t-test over seeds; tie tolerance 0.01 (|mean difference| <= 0.01 is a tie); a difference counts as supported only if |diff| > 0.01, p < 0.05 and it exceeds the larger seed std of the two systems; otherwise "no clear separation".
- Matching: 36 trainable parameters for every model (gate 3x4x3 angles; MerLin 3x12 phases; classical 3x4x3 weights); same data, channel draws, rounds, local iterations, batch size, lr grid and selection rule as D2.
- Runs: sweep P5-T `classical_lr_calibration` 5 lr x 5 seeds = 25 runs (alpha 10, 17 dB). Sweep P5-M `classical_main_comparison` at the P5-T selected lr: alpha {0.1, 1, 10} at 17 dB, alpha 0.1 at 11 and 19 dB, alpha 0.1 ideal channel = 6 x 5 = 30 runs. Expected total 55 runs, max 2 attempts each. Compute limit: local CPU (this Mac), 5 workers, same machine as all gate and MerLin sweeps.
- Comparisons (programmatic, `utils/compare_classical.py`, full precision, paired by seed):
  - primary, equal tuning protocol: eSQFL S2b vs classical P5-M (L1 and L3 test accuracy, alpha 0.1/1/10); Vanilla QFL S2b vs classical (L3); Vanilla SQNN S2b vs classical (L3); SNR slope at alpha 0.1: eSQFL S2b vs classical (difference of paired slopes).
  - secondary, labelled unequal tuning: eSQFL/Vanilla QFL S2c (near-identity, lr 0.01, paper lr) vs classical.
  - MerLin adaptation (alpha 10 only, where it was tuned): merlin_tuning selected eSQFL / Vanilla QFL / Vanilla SQNN vs classical alpha 10. Expected status PARTIALLY_COMMENSURABLE (MerLin tuning grid a x lr x encoding differs from the lr-only grid).
  - wall-clock per run from run_status started_at/completed_at, per system, with hardware and concurrency stated.
- Planned extensions: none (the paper claims nothing outside the conditions above).
- Code state: commit 1c1f919 + untracked working tree of papers/qfl_entangled_superposition (Phase 4 state); Phase 5 adds lib/model_classical.py, runner/evaluate guards, configs/esqfl_classical.json, plan generator entries, utils/compare_classical.py.
