# INSIGHTS — Quantum Computational Sensing (arXiv:2507.15845)

Durable lessons from reproducing the static-signal qubit experiments (Figs. 2, 3, 12–14) and their MerLin adaptation. Evidence and numbers are in `README.md`, `LOG.md` and `results/`.

## Scientific results worth remembering

- **The QCS advantage is robust in direction and fragile in magnitude.**
  - QCS < QS error at an equal sensing budget N = L × S holds at every point we tested against the paper's single-period QS.
  - At a reduced training budget, the seed-averaged QCS errors are 1–7 pp above the paper's (for example Fig. 2: 20.1 % against 15.0 %).
  - Feasible circuits beat the paper's values (13.2 % on Fig. 2 by direct Bayes optimization), so the gap is in training, not in the circuit family. The paper selects from 60 candidates; whether that explains the gap is untested.
- **Check the conventional baseline's resource definition, not just its parameters.** Within the paper's single-period family a bias scan gains only 0.1–0.7 pp (and a trained L = 1 QS did not even find that). But a Ramsey sensor that accumulates phase over L periods per shot, at the same N, closes 45–62 % of the 1D gap, and at equal R = 4 beats our trained QCS. The gap cannot be attributed to interleaved processing alone.
- **An under-trained learned read-out can handicap the baseline.**
  - On the 2-qubit tasks, an MLP trained on S-shot frequencies is 5–6 pp worse than the plug-in Bayes classifier on the same counts for the QS.
  - It is ≤ 0.15 pp worse for the QCS: a QCS with S = 1 outputs nearly deterministic bits, so the read-out has little to learn.
  - Always evaluate the baseline with the optimal post-processor that is tractable. Here that is the multinomial plug-in Bayes classifier on count patterns. A width-64, 300-epoch MLP also reaches it within 0.2 pp, so the handicap is our recipe.
- **The advantage grows with task complexity, but not monotonically.** The gap to the QS rises from 2.8 pp at R = 1 to 21–28 pp at R = 6, with a dip at R = 2 for unequal regions. The paper's linear fits (Eq. B37) are valid for the QS only when √S ≳ R.
- **Multi-qubit QCS needs entanglement between sensing steps.** A product-state 2-qubit sensor (no entanglers) gives two independent bits at S = 1 and cannot represent a spiral boundary: 33.8 % / 55.5 % error, worse than the QS. Even *fixed random* entanglers are enough to recover most of the advantage.
- **A photonic sensor gives a stronger QS for free.** In the 2-photon, 4-mode adaptation, both photons can probe the same sensing mode, and PNR detection resolves 10 outcomes. The photonic QS (34.3 % / 25.3 %) beats the qubit QS (≈ 38.7 % / 29 %), so the photonic QCS advantage is smaller on 4-class (8.5 pp).

## Implementation pitfalls and debugging heuristics

- **QuTiP → PyTorch detaches gradients.** `torch.tensor(qutip_obj.full())` builds a new leaf tensor. Any unitary built in QuTiP from `nn.Parameter`s silently stops training. In the authors' code both the QNN entanglers and the entangled-QS unitaries stay at their random initialization. Search for this pattern in any hybrid code before porting "trainable" components.
- **Check notebooks against frozen scripts.** The released training script and the notebook disagree on whether entanglers are on (`ent_gates`, `ent_prep`). The script setting reproduces a model the paper does not describe. When a reproduction fails by a huge margin while the baselines agree, diff the reference configuration first.
- **Check the sensing angle convention.** The released entangled QS senses u/2, not u. It looks like a weak baseline (45.8 % / 47.3 %), but the paper's QS numbers come from the full-angle sensor.
- **Warm-started rounds with a re-initialized MLP are non-monotone.** With single-shot straight-through gradients, the error of one seed can go 23.6 → 44.8 → 44.9 → 15.0 % across rounds. Keep every round as a candidate. Report the selection breadth (candidates per seed) next to any best-of number.
- **Use known-answer tests with exact answers.**
  - the exact Bayes error against the paper's 41.0 %;
  - a trained L = 1 sensor against the analytic optimum;
  - PyTorch circuits against dense `scipy.linalg.expm`;
  - a single-photon MZI against the MerLin encoding.

  These separated implementation bugs from optimizer variance within minutes.
- **Separate train and test error before blaming the budget.** Equal train and test error (20.1 / 19.9 %) ruled out overfitting. A probe with 5× longer training per restart did not separate from the reduced runs, so a plain under-training floor is not the explanation.
- **Probability floors leave residual mass.** Clipping probabilities at 1e-300 inside log-likelihoods leaves about 1e-300 of mass on "impossible" outcomes. Compare with an absolute tolerance, not exact zeros.

## Baseline fairness and metrics

- **The comparison axis is the sensing budget, not parameter count.** The QS has few or no quantum parameters. Matching parameters would be meaningless; matching N (total sensing time per mode) is the physical resource.
- **The Bayes read-out on counts is cheap and exact for small outcome spaces.** The number of count patterns C(S + K − 1, K − 1) is fine for K = 4 outcomes at S = 64 (47 905 patterns). It is intractable for the photonic QS (K = 10, S = 64: about 1e11). In that case report the MLP read-out and state the handicap risk.
- **Use validation-split selection.** The authors select on the test split. Adding a validation split changed the selected errors by at most 0.31 pp here, but it removes the doubt at no cost.
- **A classical noise-free model is not a baseline here.** The task is defined by quantum shot noise at fixed N. A classical model of the noise-free signal is only an upper bound.

## Photonic translation (MerLin)

- **Mapping that preserves the role:** signal phases on two modes of a 2-photon, 4-mode circuit, re-uploaded L times between trainable universal meshes, with no postselection. A gate-level port (dual-rail qubits with postselected CZ gates, success ≤ 1/9) breaks the equal-N accounting, because discarded shots are hidden resources.
- **Detector choice is part of the resource accounting.** UNBUNCHED renormalizes away 13–44 % bunched probability, which is effectively postselection. Use `ComputationSpace.FOCK` (ideal PNR) whenever shots are the compared resource.
- **MerLin API traps (0.4.2):**
  - `add_angle_encoding(scale=…)` is ignored for single-mode encodings; pre-scale the inputs.
  - `add_entangling_layer(seed=…)` does not seed the phases; re-initialize all `QuantumLayer` parameters from your own generator.
  - Repeated encodings are numbered in call order (`sense{l}_{2l+k+1}`), and the input columns follow that order.
  - `merlin.__version__` reports 0.4.1; read the version from package metadata.

  Every trap has a known-answer test in `tests/test_merlin_sensor.py`.
- **Cost:** deep re-uploading (65 meshes) costs about 270 ms per forward + backward step on CPU at batch 50. A 4-class run takes about 93 min, against about 44 min for the hand-written qubit QCS. Budget accordingly.
- **Not covered:** the 1-qubit QSP experiments are single-photon circuits only, which is not a meaningful adaptation. Bosonic and hybrid sensors need squeezing, Kerr, QND or conditional-displacement primitives that MerLin lacks.

## Scaling limits and future directions

- **Compute:** the paper's training budget is about 17–21 CPU-h per configuration on a laptop CPU. Complex128 rules out Apple MPS. Plan a full-budget confirmation for at least Fig. 2 (L = 64) and Fig. 3 4-class before quoting magnitudes.
- **Open questions:**
  - Does the full budget close the QCS gap (G2–G4)?
  - Does the paper's n_ReLU = 2 saturation (C10) hold? Our width-10 recipe does not saturate; width 64 does.
  - Why does the photonic 4-class QCS trail the qubit QCS by 7 pp?
- **Noise is the main untested risk.** All results are noiseless. The QCS needs coherence over L sensing periods while the QS needs it over one, so loss and dephasing will shrink the advantage. A loss and dephasing sweep is the most valuable next experiment, including photon loss and distinguishability in MerLin.
- **Increment 2 not implemented:** MEG sensors (needs the 4.5 GB data archive; range extraction from the remote zip works), the bosonic QND amplifier, the hybrid sensor, multivariable QSP, and the training-shot study.
