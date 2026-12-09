# Action Required: Send to MerLin Team

## Summary

Building a 2-photon, 4-mode trainable sensor with `CircuitBuilder` and `QuantumLayer` on merlinquantum 0.4.2 surfaced six items:

1. `add_angle_encoding(scale=...)` has no effect on single-mode encodings. The applied phase is the raw input, which silently changes the physics.
2. `add_entangling_layer(seed=...)` does not determine the mesh phases; only the global torch RNG does.
3. `ComputationSpace.UNBUNCHED` renormalizes away the bunched probability mass without reporting it. Users can unknowingly postselect.
4. The installed distribution reports the wrong `__version__`.
5. The naming and ordering of repeated encodings is undocumented.
6. Deep circuits (65 meshes) are slow on CPU.

Items 1–3 are confirmed by tests in this repository. They affect the correctness or reproducibility of any MerLin model that re-uploads data or relies on seeding.

## Context

This is a reproduction of arXiv:2507.15845, *Quantum computational sensing using quantum signal processing, quantum neural networks, and Hamiltonian engineering*. The paper interleaves L uses of a signal (a phase) with trainable processing, at a fixed sensing budget.

The MerLin adaptation (`papers/QCS_quantum_sensing/lib/merlin_sensors.py`) works as follows:
- the circuit has 2 photons in 4 modes, input |1,0,1,0⟩;
- the signal phase 2u is applied L times (L up to 64) on modes 0 and 2 via `add_angle_encoding`, between L + 1 trainable `add_entangling_layer` meshes;
- read-out is `MeasurementStrategy.probs(ComputationSpace.FOCK)` followed by finite-shot sampling and an MLP.

This is a natural MerLin use case: data re-uploading, multi-photon interference, and exact shot accounting. Environment: macOS arm64, Python 3.12.4, torch 2.12.1, merlinquantum 0.4.2 (`merlin.__version__` reports `0.4.1`), perceval-quandela 1.3.1, CPU, float64.

## Items to Send

### High — CircuitBuilder: `add_angle_encoding(scale=...)` is ignored for single-mode encodings

- Type: bug (probable). If `scale` is not meant to apply here, this is missing documentation instead.
- What happened: a single-photon BS.Rx → PS(encoded input) → BS.Rx circuit built with `add_angle_encoding(modes=[0], scale=s)` gives exactly P(photon leaves mode 0) = sin²(x/2) for s = 1.0 and s = 2.0, and also for s = π in an earlier check. The applied phase is the raw input x, whatever `scale` is. No warning is raised.
- Evidence:
  - `papers/QCS_quantum_sensing/tests/test_merlin_sensor.py::test_angle_encoding_phase_is_raw_input` asserts the raw-input response for s ∈ {1, 2} and passes on 0.4.2.
  - `LOG.md`, "Phase 4 Photonic Assessment", "Prototype evidence".
  - Run with `cd papers/QCS_quantum_sensing && pytest -q tests/test_merlin_sensor.py -k angle_encoding`.
- Why it matters: a user who sets `scale` to match a paper's encoding convention, for example a rotation angle 2u, silently gets a different circuit. The model still trains, so the error shows up only as worse or different results. We pre-scale the inputs as a workaround.
- Suggested action: apply `scale` to single-mode encodings, or raise or warn when it cannot be applied. Document the exact phase applied per mode, including the multi-mode case.

### Medium — CircuitBuilder: `add_entangling_layer(seed=...)` does not set the trainable phases

- Type: bug.
- What happened: two layers built with the same `seed` but different global `torch.manual_seed` values get different initial phases. Two layers built with different `seed` values but the same global torch seed get identical phases. The `seed` argument has no observable effect on the parameters.
- Evidence:
  - `tests/test_merlin_sensor.py::test_entangling_layer_seed_does_not_set_phases` (passes on 0.4.2).
  - `LOG.md`, "Phase 4 implementation and pre-run checks". Workaround in `lib/merlin_sensors.py` (re-initialization of all `QuantumLayer` parameters from a numpy generator).
- Why it matters: users who rely on `seed` for reproducible initialization, as for restarts, seeds in sweeps or paper reproductions, get runs that depend on unrelated global RNG state. They believe the runs are seeded.
- Suggested action: make `seed` seed the phase initialization of that layer, or remove or deprecate the argument and document that initialization follows the global torch RNG.

### Medium — Measurement: UNBUNCHED silently renormalizes away bunched probability

- Type: improvement / missing documentation.
- What happened: for the 2-photon, 4-mode circuit, `ComputationSpace.FOCK` puts 13–16 % of the probability on bunched outcomes in a random instance; another instance in our prototype reached 44 %. `ComputationSpace.UNBUNCHED` returns 6 outcomes whose probabilities still sum to 1. The bunched mass is renormalized away, which is postselection. No discarded fraction or warning is exposed.
- Evidence: `tests/test_merlin_sensor.py::test_unbunched_space_renormalizes_away_bunched_mass` (passes on 0.4.2); `LOG.md`, "Phase 4 Photonic Assessment" (44 % bunched mass).
- Why it matters:
  - Threshold-detector and UNBUNCHED setups are the default recommendation. Here they act as heralded postselection with an input-dependent success probability.
  - For any comparison at a fixed shot or resource budget, as in sensing, sampling or fair quantum-vs-classical baselines, the discarded shots must be counted. Otherwise the photonic model gets free resources.
  - We had to switch to FOCK with PNR detectors.
- Suggested action: expose the kept probability mass (or the discarded fraction) per input, for example as an optional second output or attribute. Document clearly that UNBUNCHED is a postselected, renormalized distribution, and when that changes resource accounting.

### Low — Packaging: `merlin.__version__` reports 0.4.1 in the 0.4.2 distribution

- Type: bug.
- What happened: `importlib.metadata.version("merlinquantum")` returns `0.4.2`, while `merlin.__version__` returns `0.4.1`.
- Evidence: in the repository `.venv`, `python -c "import merlin, importlib.metadata as m; print(m.version('merlinquantum'), merlin.__version__)"` prints `0.4.2 0.4.1`. Our logs recorded the wrong version until we cross-checked.
- Why it matters: bug reports and reproduction logs that use `merlin.__version__` cite the wrong release.
- Suggested action: derive `__version__` from the package metadata at build time.

### Low — CircuitBuilder: naming and ordering of repeated encodings is undocumented

- Type: missing documentation.
- What happened: calling `add_angle_encoding(modes=[0, 2], name=f"sense{l}_")` L times creates parameters named `sense{l}_{2l+k+1}`, numbered globally in call order. The `QuantumLayer` input columns follow that order. We had to inspect `circuit.get_parameters(all_params=True)` to learn which input column feeds which phase shifter.
- Evidence: `tests/test_merlin_sensor.py::test_encoded_phases_repeat_2u_per_layer_in_call_order`; `lib/merlin_sensors.py::MerlinSensor.encoded_phases`.
- Why it matters: data re-uploading circuits must feed the same feature to several encodings. A wrong column order silently scrambles the data mapping.
- Suggested action: document the mapping from encoding calls to input columns, and add a re-uploading example (one feature encoded L times).

### Low — Performance: deep re-uploading circuits are slow on CPU

- Type: improvement (uncertain; not profiled).
- What happened: a 4-mode, 2-photon circuit with L = 64 encodings and 65 entangling meshes takes about 270 ms per forward + backward step at batch 50 (float64, CPU, FOCK). One training run of 2 × 40 epochs over 12 000 samples took about 93 min. The comparable hand-written 2-qubit state-vector QCS (fixed entanglers, same task, N = 64) took 2652 s ≈ 44 min per run (`results/phase5_comparison.md`, wall-clock column), so the photonic run is about 2× slower end to end; LOG.md estimates about 10× per step in the prototype comparison.
- The two models are not identical in size (10 vs 4 outcomes; different parameterization), so this is an observation, not a controlled benchmark.
- Evidence: `LOG.md`, "Phase 4 execution, evidence and results" (hardware-aware table, wall-clock per run); prototype timings in "Phase 4 Photonic Assessment".
- Why it matters: data re-uploading with many layers is common in QML. A few-mode, few-photon circuit should be cheap to simulate, since the unitary is only 10 × 10 on the 2-photon space.
- Suggested action: profile the many-component case, for example by caching or fusing consecutive fixed-structure components into one unitary per forward pass.
