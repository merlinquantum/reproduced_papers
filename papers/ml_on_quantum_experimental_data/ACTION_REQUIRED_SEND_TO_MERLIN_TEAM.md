# Action Required: Send to MerLin Team

## Summary

The reproduction used MerLin as a simulated photonic data source and it worked: noiseless output matched exact diagonalization to 1e-15. Along the way we hit one silent-failure API trap and several documentation gaps:

- `QuantumLayer` maps input columns to circuit parameters by their order of appearance in the circuit, not by parameter name. Passing them in a different order gave wrong results with no error.
- The cookbook does not cover the Perceval `BS.Ry` half-angle convention for Givens rotations.
- There is no documented pattern for using a circuit as a data source rather than as a trainable model.
- The installed package metadata version (0.4.2) and `merlin.__version__` (0.4.1) disagree.

None of these blocked the work. The ordering issue is the one most likely to corrupt other users' results without anyone noticing.

## Context

The paper is Cho & Kim, "Machine learning on quantum experimental data toward solving quantum many-body problems" (Nat. Commun. 2024). In it, classical kernel ridge regression learns from noisy, mitigated hardware measurements.

The MerLin adaptation (status `PARTIAL_MERLIN_TRANSLATION`) replaces the paper's free-fermion experiment (E1–E3) with a simulated linear-optical chip:

- 6 single photons in 12 modes;
- 36 Givens rotations implemented as `pcvl.BS.Ry`;
- 12 measurement settings, each a frozen `QuantumLayer` with `MeasurementStrategy.probs(ComputationSpace.FOCK)`;
- 20,000 shots per setting, sampled with a numpy multinomial.

The learner stays classical, so MerLin serves here as a data generator. "Quantum data" papers commonly use it this way, but the current examples do not cover it.

Environment: Python 3.13.7 on an Apple M2 (CPU only, simulator, no QPU), with Perceval 1.3.2. pip reports merlinquantum 0.4.2, but `merlin.__version__` returns 0.4.1. Code: `lib/photonic_merlin.py` and `tests/test_photonic_merlin.py`.

## Items to Send

### High — QuantumLayer: input columns bind to parameters in circuit order, silently

- Type: API confusion
- What happened: the layer was built with `QuantumLayer(circuit=..., input_parameters=["g"])` and parameters `g000, g001, ...`. Input tensor columns were assigned to the matching parameters in the order those parameters *appear in the circuit*, not in name order. The first probe passed the angles in the order the decomposition produced them, which is the reverse of circuit order. MerLin raised no error or warning, and the output was wrong by up to 0.64 in the correlation entries. With the inputs reversed, the error dropped to 5e-15.
- Evidence:
  - `LOG.md` → Photonic Assessment (Phase 04), "Inspection log": "feeds input columns in **circuit order**, not by parameter name … max error 0.64 … reversed order the error is 5e-15".
  - `lib/photonic_merlin.py`, `build_circuit` and `circuit_inputs`, works around this by naming parameters in circuit order and reversing the angle array.
  - `FEEDBACK.md` → MerLin integration feedback, "Input order".
  - MerLin 0.4.1 / Perceval 1.3.2. Seen in the first probe; the fix was checked by the noiseless-vs-ED test.
  - Uncertainty: no MerLin source was read, and the MerLin docs were not searched exhaustively. The behavior may be documented somewhere, but users of the prefix API do not see it.
- Why it matters: any user whose parameter names do not sort into circuit order, or who builds circuits out of order, gets results that are plausible but wrong, with no signal. In data-generation and chemistry settings, nothing downstream catches it.
- Suggested action: state the binding order in the `input_parameters` docstring and docs. Consider exposing the resolved parameter order on the layer (e.g. `layer.input_parameter_names`) or accepting an explicit ordered list of full parameter names. A warning when a prefix matches parameters whose name order differs from their circuit order would also catch this.

### Medium — Documentation: Givens rotation ↔ `BS.Ry` half-angle convention

- Type: missing documentation
- What happened: `pcvl.BS.Ry(φ)` implements a rotation by φ/2. Mapping a Givens rotation G(θ) to a beam splitter therefore needs `BS.Ry(2θ)`. This was found by probing, not from the docs.
- Evidence: `LOG.md` → Photonic Assessment, "Inspection log": "`pcvl.BS.Ry(φ)` rotates by φ/2". `lib/photonic_merlin.py::circuit_inputs` applies the factor 2. `FEEDBACK.md` → "Rotation convention". This convention comes from Perceval, so it is not a MerLin defect.
- Why it matters: Givens networks are the standard way to prepare Slater determinants and orbital rotations. Chemistry and free-fermion reproductions on MerLin will all need this mapping, and a factor-2 error gives a valid but wrong state.
- Suggested action: add a cookbook entry along the lines of "Givens rotation / Slater determinant → `BS.Ry(2θ)` network". Include a short check against an analytic one-body correlation matrix.

### Medium — Documentation: pattern for a photonic circuit as a data source

- Type: missing documentation
- What happened: the cookbook patterns (Patterns A/C, §7/§11 were consulted) all treat the circuit as a trainable model. This reproduction needed MerLin to *generate measurement data* for a classical learner. The pattern that worked:
  - one frozen `QuantumLayer` (`layer.eval()`, `torch.no_grad()`) per measurement setting;
  - a fixed passive `pcvl.Unitary` appended for the measurement basis;
  - batched input parameters carrying the state-preparation angles;
  - exact `probs()`, followed by multinomial sampling for a finite shot count.
- Evidence: `lib/photonic_merlin.py` (`measurement_layers`, `outcome_probabilities`, `outcome_occupations`). The full E1–E3 runs (`outdir/run_20261211-111052`, `-111054`, `-110955`, `-111056`) all COMPLETED. Generation took 0.222 s per data point (12 settings × 20,000 shots), from `LOG.md` → Results (Phase 05), Wall-clock. Source: `FEEDBACK.md` → "Circuit as data source".
- Why it matters: in "ML on quantum experimental data" and quantum-data-learning papers, the device plays this role. Without a reference pattern, each reproduction reinvents it, including shot sampling and the per-setting basis change.
- Suggested action: add a cookbook pattern "Circuit as data source". It should cover frozen layers, measurement-basis layers, batched inputs, and the recommended way to get finite-shot samples. If MerLin has a native shot-sampling path for `probs()` outputs, point to it. We used numpy and did not check whether one exists.

### Low — Noise model: indistinguishability needs FOCK + `probs()`; suggest a physics sanity check

- Type: missing documentation
- What happened: source noise via `pcvl.NoiseModel(indistinguishability=...)` worked only with `ComputationSpace.FOCK` and `probs()`. We checked that one-body observables ⟨a_i†a_j⟩ are the same at indistinguishability 1.0 and 0.5, as theory predicts. This was a useful test of the noise model.
- Evidence: `LOG.md` → Photonic Assessment, "Inspection log": "MerLin source noise (`indistinguishability`) needs FOCK and works with `probs()`". The test is `tests/test_photonic_merlin.py` (lines ~52–61, `indistinguishability in (1.0, 0.5)`). Source: `FEEDBACK.md` → "Noise in FOCK space". Uncertainty: the exact error or behavior with other computation spaces was not recorded.
- Why it matters: users who enable source noise in a non-FOCK space or with another measurement strategy need to know in advance that it is unsupported.
- Suggested action: document the supported combinations of noise and computation space. Consider adding distinguishability invariance of one-body observables as an example test in the noise-model docs.

### Low — Packaging: installed version metadata disagrees with `merlin.__version__`

- Type: bug (probable)
- What happened: `pip install merlinquantum` installed a distribution recorded as 0.4.2 (`merlinquantum-0.4.2.dist-info`), but `import merlin; merlin.__version__` returns `0.4.1`. Runs record the runtime string, so the provenance in `run_status.json` and the README says 0.4.1. The same install also downgraded torch from 2.15.0 to 2.12.1.
- Evidence:
  - `LOG.md` → Dependency Additions, 2026-12-10: "merlinquantum 0.4.2, perceval-quandela 1.3.2; downgraded torch 2.15.0 → 2.12.1".
  - Re-checked during feedback preparation: `.venv/bin/python -c "import merlin; print(merlin.__version__)"` → `0.4.1`, while site-packages holds `merlinquantum-0.4.2.dist-info`.
  - Uncertainty: the LOG attributes the torch downgrade to "the shared runtime import". Whether MerLin's own torch pin caused it was not confirmed.
- Why it matters: reproductions record `merlin.__version__` for provenance. A stale string makes it impossible to tell which release produced a result.
- Suggested action: derive `__version__` from package metadata (`importlib.metadata.version("merlinquantum")`) or update it at release time. Document the supported torch range.

### Low — Measurement: FOCK-space enumeration for one-body observables

- Type: improvement
- What happened: to get mode occupations and pairwise correlations, the full FOCK distribution was computed. That is C(17, 6) = 12,376 outcomes for 6 photons in 12 modes, which were then reduced to one-body quantities in numpy. This is fine at the paper's size but grows combinatorially.
- Evidence: `LOG.md` → Hardware-aware report, "Scaling limitation". `lib/photonic_merlin.py::outcome_occupations` builds the 12,376 × 12 occupation table from `output_keys`.
- Why it matters: many physics workflows only need ⟨n_i⟩ or ⟨a_i†a_j⟩. Enumerating the full Fock space caps the system sizes users can simulate.
- Suggested action: consider a measurement strategy or helper that returns mode-occupation expectations (and, where possible, one-body correlations) directly, or document the recommended sampling route (e.g. `MerlinProcessor`) for larger systems. Uncertainty: we did not check whether such a helper already exists.
