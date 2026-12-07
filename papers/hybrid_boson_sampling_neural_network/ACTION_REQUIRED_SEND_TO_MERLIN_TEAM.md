# Action Required: Send to MerLin Team

## Summary

`merlin.FidelityKernel` reproduced a trained boson-sampling kernel exactly: identical
accuracies to an independent permanent-based simulator, kernel agreement to 1e-10 in
float64. Three issues made it hard to use at paper scale, plus two smaller items:

1. It builds the feature-map unitaries one sample at a time. This made one MNIST run an
   estimated 185 h, against 3 h once batched.
2. With transmittance or brightness noise, the kernel silently changes definition, to an
   overlap of lossy click distributions with K(x, x) < 1. This is not documented and is
   not what a QPU would estimate.
3. Even batched, it is 57x slower per kernel block than computing the single required
   amplitude. A likely cause is full Fock-space evaluation.

The smaller items are a documentation gap for raw Perceval circuits and the
`U(x1)U†(x2)` ordering, and version and packaging quirks.

## Context

Paper: Sharifian & Bayat, *Hybrid boson sampling-neural network architecture for
enhanced classification* (arXiv:2510.13332).
- A neural network maps data to the phases of an m-mode rectangular beam-splitter mesh.
- The kernel is K(x_i, x_j) = |<1ⁿ0^(m−n)| U†(x_i) U(x_j) |1ⁿ0^(m−n)>|².
- The kernel is trained through 50 Adam steps on full Gram matrices of up to 4286², then
  used in an SVM.

The MerLin adaptation uses `FidelityKernel` on a raw Perceval circuit of the inverse mesh.
- Settings: `ComputationSpace.FOCK`, `Detector.threshold()` on every mode, exact
  probabilities, autograd gradients.
- Runs: Ionosphere (m = 6, n = 2..5) and MNIST (m = 12, n = 3), on MerLin 0.4.2,
  Perceval 1.3.2 and torch 2.12.1+cu130, on an NVIDIA L4.

A trainable fidelity kernel over thousands of points is a natural MerLin use case, so the
items below affect any kernel-learning user.

## Items to Send

### High — FidelityKernel: feature-map unitaries are built in a serial per-sample loop

- Type: improvement (performance)
- What happened:
  - `FidelityKernel._compute_unitary_batch` calls `CircuitConverter.to_tensor` once per
    data point, in a Python loop, at about 11 ms per call.
  - SLOS time is negligible by comparison. The converter already accepts a batch of
    phases.
- Evidence:
  - `cProfile` on a 280 × 280 Ionosphere block (forward, m = 6): 5.9 s of 5.9 s in
    `_compute_unitary_batch`, which made 560 serial `to_tensor` calls.
  - Forward + backward per block, unmodified: 21 s (Ionosphere 280²) and 87 s (MNIST
    256²). That is about 185 h per 50-epoch MNIST run.
  - A local override builds each block's unitaries with one
    `to_tensor(phases, batch_size=...)` call; everything else stays in MerLin.
    - It drops the time to 0.26 s (Ionosphere, n = 5) and 1.37 s (MNIST 256², n = 3),
      about 3 h per run.
    - It equals MerLin's serial method to 1e-12 (test
      `test_batched_unitaries_match_merlin_serial_loop`).
  - Files: `papers/hybrid_boson_sampling_neural_network/lib/kernels_merlin.py`
    (`_use_batched_unitaries`) and `utils/probe_merlin_timing.py`; probe records
    `outdir/remote/20261204-113118-reproduced-papers-2/` and
    `outdir/merlin_timing_probe_batched.json`.
- Why it matters: kernel training evaluates O(N²) pairs per step. The loop makes
  FidelityKernel unusable for datasets beyond a few hundred points, and the fix is local.
- Suggested action:
  - Build all unitaries of a call with one batched `to_tensor`.
  - Per-sample noise draws, such as `phase_error`, can be generated as a batch of phases.

### High — FidelityKernel + NoiseModel: undocumented lossy-kernel definition (K(x, x) < 1, not ηⁿK)

- Type: missing documentation (possible semantic surprise)
- What happened:
  - With transmittance (and, from the code path, brightness) noise, FidelityKernel no
    longer projects onto the input click pattern. `_input_detection_index` becomes `None`.
  - Instead it computes K = Σ_k p(k | x1, x2) w(k), where w(k) is the lossy click
    distribution of the input state itself.
  - So K(x, x) = Σ_j C(n, j) [η^j (1−η)^(n−j)]² < 1, and the kernel is not proportional
    to the coincidence probability ηⁿK that a QPU estimates by counting the input
    pattern under uniform loss.
- Evidence:
  - Setup: m = 6, n = 2, x1 = x2 = 0, η = 0.7.
  - Predicted 0.2401 + 0.0882 + 0.0081 = 0.3364; observed 0.3364. The smoke run gives the
    same diagonal.
  - Tests asserting K_η = ηⁿK failed (remote pytest `20261204-112838`: 2 failed).
  - On MNIST n = 3 (frozen networks, SVM refit), the accuracy changes from 92.95 % to
    92.39 / 91.78 / 89.68 % at η = 0.9 / 0.7 / 0.5. The mean diagonal is
    0.55 / 0.20 / 0.13.
  - With `indistinguishability` noise, the input pattern stays a single detection index
    and K(x, x) = 1 (tested).
- Why it matters:
  - Users modelling photon loss will read these results as a hardware loss budget.
  - The quantity differs from the estimator they would measure, and the switch happens
    silently when a noise field is set.
- Suggested action:
  - Document the lossy definition in the FidelityKernel and NoiseModel docs.
  - Consider a flag that chooses between it and the "input-pattern coincidence"
    estimator.
- Uncertainty: the behaviour is confirmed. Whether it is intended design is unknown, so
  it is classed as documentation, not a bug.

### Medium — FidelityKernel: full output-space evaluation where one amplitude suffices

- Type: improvement (performance)
- What happened:
  - With the unitaries batched, FidelityKernel was still 57x slower per kernel block than
    a direct Ryser permanent of the n × n submatrix: 1.37 s vs 0.024 s, MNIST 256², n = 3.
  - Per run it was about 130x slower: 2.95 h vs 82 s.
  - Without loss, and with threshold detectors on an input of n singly occupied modes,
    the kernel is a single amplitude, |Per(W[S, S])|² with W = U(x1)U†(x2). Bunched
    states cannot produce the input click pattern.
- Evidence:
  - Timing probe 2 (`outdir/merlin_timing_probe_batched.json`).
  - Kernel agreement between the two paths: 6.7e-8 to 3.9e-7 in float32 and 1e-10 in
    float64.
  - Backward is about 10x forward and dominates. Memory reaches 13.2 GiB at block 512,
    and block 768 runs out of memory on a 23 GiB L4.
- Why it matters: this is the gap between minutes and hours for kernel training at
  m = 12. It is why the MNIST adaptation was limited to n = 3 and 3 repetitions.
- Suggested action: add a fast path for noise-free kernels whose input is a single
  collision-free Fock or click pattern: one permanent per pair, not a full SLOS
  distribution.
- Uncertainty: the remaining cost was not profiled after batching. Attributing it to the
  full Fock-space SLOS and its backward is probable, not confirmed.

### Low — Documentation: raw Perceval circuits as feature maps, and kernel ordering

- Type: missing documentation
- What happened:
  - The cookbook's kernel examples use builder encodings (`KernelCircuitBuilder`,
    angle encoding), which cannot express an arbitrary trained phase mesh.
  - Two behaviours had to be read from `merlin/algorithms/kernels.py`:
    - a raw Perceval circuit whose `x.numel() == px_len` uses x directly as phase values;
    - the kernel composes V(x1)V†(x2), the opposite order to the U†(x1)U(x2) in many
      papers.
  - Reproducing the paper's kernel required feeding the *inverse* mesh: layers
    reversed, `BS.Ry(−2θ)` then `PS(−φ)`.
- Evidence: Phase 4 assessment in `papers/hybrid_boson_sampling_neural_network/LOG.md`
  ("Inspected APIs"). The adjoint-circuit tests pass for m ∈ {2, 5, 6, 11, 12}.
- Why it matters: a wrong ordering gives a valid-looking but different kernel, and
  nothing fails.
- Suggested action: document the raw-circuit input convention and the
  V(x1)V†(x2) ordering, with an example that maps a paper's U†(x1)U(x2) kernel to a
  FidelityKernel feature map.

### Low — Packaging: `__version__` mismatch; old version resolved on Python 3.14

- Type: bug (minor) / packaging
- What happened:
  - `merlin.__version__` reports "0.4.1" on an installed `merlinquantum` 0.4.2 (per
    `pip freeze`).
  - Separately, a fresh venv on Python 3.14 resolved `merlinquantum==0.3.1`, which did
    not import. Python 3.12 resolved the current release.
- Evidence:
  - `outdir/merlin_timing_probe_batched.json` (version field);
    `outdir/remote/env/reproduced-papers-2-freeze.txt`.
  - LOG.md "Dependency Additions".
- Why it matters:
  - Version strings are recorded in experiment provenance, and a wrong string misattributes
    results.
  - Silent resolution to an old, broken release costs a debugging round.
- Suggested action:
  - Derive `__version__` from package metadata.
  - Publish wheels for, or state the supported range of, Python versions, so that
    unsupported versions fail clearly.
- Uncertainty: the reason 0.4.x was not selected on Python 3.14 (python_requires,
  missing wheels or a dependency) was not investigated.
