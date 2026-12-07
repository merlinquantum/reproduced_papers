# Action Required: Send to MerLin Team

## Summary

Four items came out of a MerLin adaptation of a slimmable (multi-depth) quantum neural network:

1. **UNBUNCHED amplitudes are silently post-selected.** They are renormalised to the collision-free subspace. With 3 photons in 6 modes this discards about 60 % of the probability, and nothing in the output says so.
2. **`torch.func.functional_call` cannot reach `QuantumLayer`'s internal parameters.** Sharing one parameter tensor across several layers required declaring the trainable phases as input parameters.
3. **Identity-at-zero MZI blocks are not obvious to build.** In Perceval's beam-splitter convention a zero-phase MZI is not the identity; extra fixed π phases are needed.
4. **Possible cost for nested-depth models.** Evaluating every prefix depth means one `QuantumLayer` per depth and repeated prefix simulation. The cost is plausible but was not profiled.

No MerLin defect is claimed. Items 1–3 are documentation and API-usability issues; item 4 is an improvement request.

## Context

The paper is arXiv:2212.01732 (eSQFL), a federated slimmable 4-qubit PQC whose sub-model l is the first l layers. Its loss and metrics compare *states* across depths: in-place fidelity distillation |⟨ψ_L|ψ_l⟩|² and entanglement entropy.

The photonic adaptation (`lib/model_merlin.py`) works as follows:
- 3 photons in 6 modes, input |1,0,1,0,1,0⟩;
- a fixed encoder of beam-splitter columns with pixel phases;
- L = 3 trainable blocks of 12 phases each;
- one `merlin.QuantumLayer` per depth, with exact amplitudes from `MeasurementStrategy.amplitudes(...)`.

Environment: MerLin (`merlinquantum`) 0.4.1, Perceval 1.3.1, torch 2.12.1, Python 3.11.16, CPU, float32/float64. The adaptation passed 10 focused tests (`tests/test_model_merlin.py`) and 240 evidence runs.

## Items to Send

### Medium — Computation spaces: UNBUNCHED amplitudes are renormalised (implicit post-selection) without a visible discard probability

- Type: missing documentation
- What happened: with `MeasurementStrategy.amplitudes(computation_space=ComputationSpace.UNBUNCHED)`, the returned amplitudes have norm exactly 1 over the collision-free basis, so they are renormalised.
  - From FOCK amplitudes of the same circuit (encoder only), the collision-free probability is 0.402 on average (min 0.236, max 0.518 over 500 random 4×4 images). UNBUNCHED therefore silently conditions on an event that occurs about 40 % of the time.
  - For any method that compares states (fidelity losses, entanglement entropy, kernels), the conditioned states differ from what a physical threshold-detector experiment sees before post-selection. The discarded probability is not reported by the layer.
- Evidence:
  - `LOG.md`, "Amendment — 2026-12-07T10:20Z (computation space)": norm 1.000 over 200 random images in UNBUNCHED; P(collision-free) from FOCK amplitudes 0.402 mean (500 images).
  - Circuit: `lib/model_merlin.py::build_depth_circuit` with `NUM_MODES = 6`, `NUM_PHOTONS = 3`, input `(1, 0, 1, 0, 1, 0)`.
  - Observed deterministically (analytic simulation) on MerLin 0.4.1.
- Why it matters: usage examples pair UNBUNCHED with the comment "threshold detection". One example is the MerLin cookbook used by our reproduction workflow; it is a workflow reference, and we did not audit MerLin's official docs for the same wording. A user who follows that default for a state-comparison method gets renormalised states and no warning that about 60 % of events were discarded. Hardware cost estimates (shots per useful sample) are understated by the same factor. In this reproduction the default would have changed both the training loss (IPFD) and the reported metrics, so FOCK with photon-number-resolving detection was used instead.
- Suggested action:
  - State in the `ComputationSpace` and `MeasurementStrategy.amplitudes` docs that UNBUNCHED amplitudes are renormalised to the collision-free subspace.
  - Optionally expose the kept probability, for example as an attribute or an optional second output, so users can report post-selection rates.
  - Add a note to the examples: for fidelity or entropy-based methods, check the collision-free probability with FOCK first.

### Medium — QuantumLayer: parameters cannot be supplied through `torch.func.functional_call`; sharing one tensor across layers needs `input_parameters`

- Type: API confusion
- What happened: the model needs one parameter tensor of shape (L, 12) shared by L `QuantumLayer`s (depth 1 uses row 0, depth 2 rows 0–1, ...), as in the gate-model reference.
  - Calling a layer through `torch.func.functional_call(layer, {name: tensor}, inputs)` with replacement tensors did not route gradients to the supplied tensors: autograd raised "One of the differentiated Tensors appears to not have been used in the graph".
  - Workaround: declare every trainable phase as an *input* parameter (`trainable_parameters=[]`, `input_parameters=["px", "th0", "th1", ...]`) and pass `params[l].expand(B, -1)` per call. Gradients then match finite differences (relative error < 1e-4, `tests/test_model_merlin.py::test_gradient_matches_finite_difference`).
  - Uncertainty: we did not establish whether `functional_call` is unsupported by design or whether parameter naming differs from what we tried. We only know the attempted call did not work.
- Evidence:
  - `LOG.md`, "Phase 4 Photonic Assessment": the inspected API finding.
  - Workaround in `lib/model_merlin.py`, `PhotonicSlimmableQNN.__init__` and `states_per_depth`.
- Why it matters: weight sharing across circuits is common in this field. Examples are slimmable or early-exit models, federated averaging of explicit parameter tensors, hypernetworks and meta-learning (all of which use `functional_call`). The workaround also forces batch-expanding the parameters, so trainable phases are treated as data.
- Suggested action:
  - Document how to drive a `QuantumLayer` with external parameter tensors: supported `functional_call` usage, or the recommended input-parameter pattern.
  - Consider first-class support for external or shared parameters that avoids the batch expansion.

### Low — Perceval/MerLin circuits: a zero-phase MZI is not the identity; document an identity-at-zero block

- Type: missing documentation
- What happened: the eSQNN's controlled gates can be the identity, and the photonic counterpart needs blocks that are exactly the identity when all phases are 0.
  - With Perceval's `BS()` convention, `BS · PS(φ) · BS · PS(φ')` at zero phases is not the identity.
  - Adding fixed π shifts, as `BS · PS(π + φ_int) · BS · PS(π + φ_ext)`, gives the exact identity at φ = 0. This was checked numerically and is tested in `tests/test_model_merlin.py::test_zero_phase_mzi_blocks_are_identity_but_fixed_mixing_is_not`.
- Evidence:
  - `lib/model_merlin.py::_add_mzi_block`.
  - `LOG.md`, Phase 4 assessment: "BS * PS(pi) * BS * PS(pi) is the exact identity in Perceval's BS convention".
- Why it matters: near-identity initialisation is a standard trainability tool for variational circuits. In this reproduction it was what reproduced the paper's inter-depth fidelity. Users porting qubit ansätze that rely on identity-at-zero gates will hit the convention silently: the circuit still trains, but starts far from the identity.
- Suggested action: add a cookbook recipe or helper for an identity-at-zero MZI or mesh, for example a `GenericInterferometer` option, with the convention spelled out.

### Low — Performance: multi-depth (prefix) models re-simulate shared prefixes in one layer per depth

- Type: improvement
- What happened: to read every depth l = 1..L, the adaptation builds L `QuantumLayer`s, one circuit per prefix, and calls each.
  - The encoder and the first blocks are therefore simulated L times per forward pass.
  - A MerLin run (100 rounds, 56-dimensional Fock space) took 56–85 s, against 22–35 s for a custom 16-amplitude 4-qubit statevector run of the same federated loop, with 5 concurrent workers on a laptop CPU.
  - Uncertainty: not profiled. The gap may also come from per-layer overhead or from the different state dimension (56 vs 16), not only from prefix recomputation.
- Evidence:
  - `results/phase5_comparison.md`, wall-clock column.
  - `README.md`, Hardware-Aware Settings (73 s per run on average in the evidence sweep).
  - Construction in `lib/model_merlin.py::PhotonicSlimmableQNN.__init__`.
- Why it matters: early-exit, slimmable and layer-wise readout models (and diagnostics that read intermediate states) all need states after each block. A way to return intermediate amplitudes from one circuit would make them cheaper and simpler.
- Suggested action:
  - Consider an option to return amplitudes at named intermediate points of a single circuit.
  - Alternatively, document the recommended pattern for per-block readout, for example composing per-block unitaries on an amplitude input.
