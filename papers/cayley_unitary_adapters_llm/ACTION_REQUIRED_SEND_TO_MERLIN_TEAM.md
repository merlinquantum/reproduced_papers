# Action Required: Send to MerLin Team

## Summary

MerLin 0.4.2 supported a non-trivial adaptation well: an LLM adapter made of many small amplitude-encoded multi-photon
blocks with exact gradients. Six points are worth the team's attention:
1. Finite-shot sampling (`QuantumLayer(x, shots=N)`) is about 6,000x slower than drawing the same multinomial from the
   exact probabilities.
2. Many independent small circuits need one `QuantumLayer` each, and per-call overhead halves training throughput.
3. `merlin.__version__` reports 0.4.1 for the installed 0.4.2 package.
4. Identity initialisation and the input/output basis order for amplitude input are undocumented.
5. Evaluating a trained layer under a noise model needs a twin layer, and its `state_dict` does not round-trip for
   loss models.
6. How source noise acts on amplitude-encoded (superposition) inputs is not documented.

## Context

The paper (arXiv:2605.05914) inserts block-diagonal orthogonal "Cayley unitary adapters" into a frozen Llama-3.1-8B
and runs the 2-qubit blocks on an IBM QPU. Our Phase 4 MerLin adaptation replaces each block by a photonic block:
- an activation block amplitude-encoded into 2 or 3 photons in 8 modes (36- or 120-dim Fock space);
- a trainable `CircuitBuilder.add_entangling_layer()` mesh;
- `MeasurementStrategy.probs(ComputationSpace.FOCK)`;
- the paper's sign readout.

One Llama projection needs 36-114 blocks, so 36-114 `QuantumLayer`s are called for every token batch. Training ran on
an NVIDIA L4 (complex128). The adapter worked: it recovers 60-70% of the Cayley adapter's perplexity gain and is
robust to shots and phase noise. The items below are the friction points found on the way.

Environment: `merlinquantum` 0.4.2 (pip), `perceval-quandela` 1.3.1, torch 2.4.1 (CPU on macOS; CUDA 12.1 on the L4),
Python 3.12. Code: `papers/cayley_unitary_adapters_llm/lib/photonic_adapter_merlin.py`; probes in
`papers/cayley_unitary_adapters_llm/outdir/phase4_probes/`.

## Items to Send

### High — Sampling: `QuantumLayer(x, shots=N)` is about 6,000x slower than sampling the exact probabilities

- Type: improvement (performance)
- What happened: in eval mode under `torch.no_grad()`, `layer(x, shots=8192)` took 8.93 s for 512 input states. Its
  exact output plus a multinomial draw over the same Fock outcomes (a binomial-chain sampler) took 0.0093 s +
  0.0014 s. The two have the same statistical error.
- Evidence:
  - Probe `outdir/phase4_probes/probe_sampling_speed.py`. Setup: 8 modes, 2 photons, `ComputationSpace.FOCK`,
    complex128 amplitude input, 512 states, 8,192 shots, CPU.
  - Output:
    ```
    exact 0.0093 s | MerLin shots 8.932 s | binomial-chain sampler 0.0014 s
    mean |freq - p|: MerLin 1.29e-03, ours 1.28e-03, expected 1.27e-03
    ```
  - End-to-end: a CPU smoke run with 16 blocks and 2 WikiText documents took about 4 min per sampled evaluation row
    with MerLin's sampler (`outdir/run_20261204-104557`), against about 7 s with the binomial chain
    (`outdir/run_20261204-105752`).
  - GPU timing of MerLin's sampler was not measured. The slowdown is confirmed on CPU only.
- Why it matters: any study of shot-noise robustness over many inputs (LLM evaluation, large test sets) becomes
  infeasible. A full Llama WikiText row would have taken more than a day. Users will write their own sampler, as we
  did, and lose consistency with MerLin's detector models.
- Suggested action: when no detector-level effects need per-shot simulation, implement `shots=N` as a vectorised
  multinomial (e.g. `torch.multinomial` or a binomial chain) over the computed probabilities. Document when the
  per-shot path is required.

### Medium — QuantumLayer: no batched execution of many independent small circuits

- Type: improvement (performance / API)
- What happened: each 36-dim block needs its own `QuantumLayer` with its own 56 phases, so one Llama projection needs
  114 layers called in sequence, in the forward pass, the gradient-checkpoint recompute and the backward pass.
- Evidence:
  - Training throughput was 308 tokens/s, against 656 for the equivalent classical block adapter on the same GPU and
    protocol (`outdir/run_20261204-103510` vs `outdir/run_20261203-131612`). The 3-photon variant with 36 layers
    reached 465 tokens/s.
  - Probe `outdir/phase4_probes/probe_speed.py`: computing a block's 36x36 Fock transfer matrix with
    `MeasurementStrategy.amplitudes()` on basis states and applying it to all tokens gives identical probabilities
    (max difference 2.2e-16), but is only about 30% faster per call (0.0072 s vs 0.0102 s forward + backward). The
    overhead is per call, not per token.
- Why it matters: block-diagonal and multi-chip architectures (adapters, mixtures of small chips, convolution-like
  patterns) are natural photonic designs. Today their cost scales with the number of `QuantumLayer` objects rather
  than the work done.
- Suggested action: support a batch of independent parameter sets for the same circuit layout, e.g. a parameter
  tensor `(n_circuits, n_params)` and inputs `(batch, n_circuits, dim)`. Alternatively, expose a differentiable
  "Fock transfer matrix" for batched parameters.

### Medium — Packaging: `merlin.__version__` reports 0.4.1 for the installed 0.4.2 package

- Type: bug (confirmed)
- What happened: `pip show merlinquantum` reports `Version: 0.4.2`, but `import merlin; merlin.__version__` returns
  `0.4.1`. The remote runner's environment fingerprint therefore logged `merlin=0.4.1` while its freeze file listed
  `merlinquantum==0.4.2`.
- Evidence: `.venv/bin/pip show merlinquantum` -> `Version: 0.4.2`; `python -c "import merlin; print(merlin.__version__)"`
  -> `0.4.1`; `outdir/remote/env/gpu-reproduced-papers-1-freeze.txt` -> `merlinquantum==0.4.2`.
- Why it matters: reproductions record the framework version from `__version__`. A stale string makes provenance
  ambiguous and can send users to the wrong documentation.
- Suggested action: derive `__version__` from package metadata (`importlib.metadata.version("merlinquantum")`) or
  bump it at release.

### Low — Documentation: identity phases and basis order for amplitude input

- Type: missing documentation
- What happened: an adapter has to start at the identity. We found by probing that setting every phase of an
  `add_entangling_layer()` mesh to pi gives the identity on the full Fock space. At that point only 28 of the 56
  phases have a non-zero gradient for real inputs; the other 28 are second order there and gain gradient once the mesh
  moves. We also had to confirm empirically that the basis order of a complex amplitude input equals the order of
  `layer.output_keys`. The identity test shows probabilities equal |x_k|^2 index by index.
- Evidence:
  - `outdir/phase4_probes/probe_identity.py`: all phases pi -> max |P - I| = 3.7e-27; all zeros or all pi/2 -> not
    the identity.
  - `outdir/phase4_probes/probe_grad.py`: gradient non-zero for 28/56 phases at the identity; the adapter reproduces
    its input to 2e-15.
  - Regression test: `tests/test_photonic_adapter_merlin.py::test_identity_phase_is_pi_for_merlin_meshes`.
- Why it matters: identity initialisation (residual-style or adapter-style training) is a common need. Relying on an
  undocumented parameterisation detail is fragile across releases.
- Suggested action: document the MZI parameter convention, the identity setting (or provide an `init="identity"`
  option), and the basis order of amplitude inputs relative to `output_keys`.

### Low — Noise models: evaluating a trained layer under noise needs a twin layer; `state_dict` does not round-trip for loss models

- Type: API confusion
- What happened: the noise model is fixed at construction. To evaluate trained phases under noise we built a second
  `QuantumLayer` with `noise=...` and copied the parameters. With `phase_imprecision` the copy worked. With
  `transmittance` or `brightness`, `load_state_dict(strict=True)` failed because the noisy layer adds a buffer, so
  `strict=False` plus a manual key check was needed.
- Evidence:
  - `outdir/phase4_probes/probe_noise.py` output:
    ```
    RuntimeError('Error(s) in loading state_dict for QuantumLayer: Missing key(s) in state_dict: "_photon_loss_transform._matrix".')
    ```
  - Workaround: `lib/photonic_adapter_merlin.py::PhotonicBlockDiagonal.set_evaluation`.
- Why it matters: "train noiseless, evaluate under hardware noise" is a standard workflow; the paper does exactly
  that for its QPU. Users have to discover the twin-layer pattern and the buffer mismatch themselves.
- Suggested action: allow setting or swapping the noise model on an existing layer (e.g. `layer.set_noise(model)`),
  or document the recommended pattern and make derived buffers non-persistent.

### Low — Documentation: source-noise semantics for amplitude-encoded (superposition) inputs

- Type: missing documentation
- What happened: `NoiseModel(indistinguishability=0.95)` applied to a layer fed with a complex amplitude vector (a
  superposition over 2-photon Fock states) runs and changes the output probabilities by up to 0.076. It is unclear
  what physical state preparation this models: partial distinguishability is defined for photon sources, not for an
  arbitrary prepared superposition. With `g2 > 0`, the outcome space grows from 36 to 486 states.
- Evidence: `outdir/phase4_probes/probe_noise.py` output: `{'indistinguishability': 0.95} shape (4, 36) ...
  max|pn-p0| 7.609e-02`; `{'g2': 0.01} shape (4, 486)`. Because of this uncertainty we excluded source noise from the
  adaptation's noise rows (recorded in our pre-registered Phase 4 adaptation plan).
- Why it matters: users combining amplitude encoding with source noise may report hardware-noise robustness for a
  model whose physical meaning is undefined.
- Suggested action: document how source noise is applied when the input is an amplitude vector, or warn or raise when
  the combination has no defined physical meaning.
