# Action Required: Send to MerLin Team

## Summary

Three items from a dual-rail MerLin adaptation of a quantum-classifier
robustness paper:

1. `merlin.__version__` reports `0.4.1` for the installed `merlinquantum==0.4.2`
   (confirmed on macOS and on a Linux GPU machine).
2. A worked example for dual-rail angle encoding would help, including the
   `BS.Ry` half-angle convention and the "all angles as layer inputs" pattern
   that made batched adversaries easy.
3. Reading a threshold-click observable on two modes needed the full FOCK
   distribution, which dominated the cost at 6 photons in 12 modes. A direct
   marginal or threshold-click readout on selected modes may help (unverified
   whether one already exists).

No MerLin defect affected the scientific results.

## Context

Paper: Dowling et al., "Adversarial robustness guarantees for quantum
classifiers", npj Quantum Information 12, 16 (2026). The reproduction lives in
`papers/adversarial_robustness_guarantees/`. Its photonic part maps each
logical qubit to one photon in a pair of modes (dual rail). It keeps the paper's
input states and product adversaries and replaces the qubit classifier with a
trained passive interferometer. Label: `P(click on mode 0) - P(click on mode 1)`
with threshold detectors.

- Phase 04 (E11-E13): 2-6 photons in 4-12 modes.
- Phase 05 (E14): a 6-photon, 12-mode mesh attacked like qubit and classical
  classifiers.
- Environment: `merlinquantum==0.4.2`, `perceval-quandela==1.3.1`,
  `torch==2.12.1`, float64. Runs used the MerLin analytic simulator on an
  NVIDIA L4 and on CPU (macOS).

## Items to Send

### Medium — Packaging: `merlin.__version__` disagrees with the installed distribution version

- Type: bug
- What happened: with `merlinquantum==0.4.2` installed, `merlin.__version__`
  returns `0.4.1`. The distribution metadata
  (`importlib.metadata.version("merlinquantum")`) returns `0.4.2`.
- Evidence:
  - Local venv (macOS, Python 3.12):
    `python -c "import merlin, importlib.metadata as m; print(merlin.__version__, m.version('merlinquantum'))"`
    prints `0.4.1 0.4.2`.
  - Remote venv (Linux, NVIDIA L4, built with `uv pip install -r requirements.txt`):
    the freeze lists `merlinquantum==0.4.2`, the module reports `0.4.1`
    (`LOG.md`, Dependency Additions).
  - Reproduced 2/2 environments.
- Why it matters: reproductions record the MerLin version in run metadata and
  hardware reports. A wrong `__version__` makes runs look as if they used a
  different release and complicates bug reports.
- Suggested action: derive `__version__` from package metadata, or bump the
  hard-coded string at release time.

### Low — Documentation: dual-rail angle-encoding example and the `BS.Ry` convention

- Type: missing documentation
- What happened: the paper encodes each feature as
  `cos x |0> + e^{i phi} sin x |1>`. In dual rail, this needs Perceval
  `BS.Ry(2x)` on `|1,0>`, because `BS.Ry(theta)` uses half angles,
  `[[cos theta/2, -sin theta/2], [sin theta/2, cos theta/2]]`. Using `BS.Ry(x)`
  silently halves every encoding angle. A test caught it (an identity mesh
  must reproduce the qubit `<Z_0>` of the same product states).
- Evidence: `lib/photonic_merlin.py` (dual-rail preparation); test
  `tests/test_photonic_merlin.py` (identity mesh vs qubit `<Z_0>`, and MerLin
  probabilities vs an independent permanent computation for n = 2, 3).
- Why it matters: dual-rail encodings are the usual bridge for porting qubit
  QML papers to MerLin. The factor of 2 is easy to miss, and it changes
  results without raising an error.
- Suggested action: add a short dual-rail example to the docs that shows
  `BS.Ry(2x)` plus `PS(phi)` per pair, checked against a qubit expectation.
  The pattern that worked well here could go in the same example:
  `QuantumLayer(circuit=..., input_parameters=["int", "inp", "adv", "mesh"],
  trainable_parameters=[], measurement_strategy=MeasurementStrategy.probs(
  computation_space=ComputationSpace.FOCK), dtype=torch.float64)`. With every
  angle as a layer input, the random meshes and the adversaries were batched,
  and gradients reached adversary, input and mesh angles by autograd.

### Low — Measurement: threshold-click readout on a few modes needs the full FOCK distribution

- Type: improvement
- What happened: the label is the difference of threshold-click
  probabilities on modes 0 and 1. `UNBUNCHED` drops or renormalises bunched
  outcomes, but a threshold detector also clicks on bunched light. So the
  exact observable needed `ComputationSpace.FOCK` probabilities, marginalised
  by hand. At 6 photons in 12 modes, that is C(17, 6) = 12 376 outcomes per
  input.
- Evidence:
  - Phase 05 E14 photonic arm (21 classifiers, 3 seeds): 7 889 s training and
    5 066 s attacks on an L4. The 10-qubit statevector arm (1 024 amplitudes,
    21 classifiers) took 2 991 s and 5 668 s (`results/fair_comparison/comparison.md`,
    "Wall-clock per run").
  - Phase 04 photonic sweep (E11-E13): 9 301 s, up to 21 358 MiB GPU memory
    (`LOG.md`, Remote Launches).
- Uncertainty: we did not profile how much of the time is FOCK enumeration
  versus mesh simulation. We also did not check whether a MerLin detector or
  measurement option already gives threshold marginals on selected modes.
  The comparison with the qubit arm is indicative only (different model,
  parameter count and attack cost).
- Why it matters: robustness and classification studies often read a few
  modes with threshold detectors. If only the full FOCK space gives the exact
  answer, photon numbers beyond about 6 become impractical.
- Suggested action: document the recommended way to get exact
  threshold-click marginals on a subset of modes, or provide one (for example a
  measurement strategy that returns click probabilities for selected modes).
