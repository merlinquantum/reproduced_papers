# Action Required: Send to MerLin Team

## Summary

`merlin.FidelityKernel` computes `|<s| U(x1) U^dag(x2) |s>|^2`, while its
docstring states `|<s| U^dag(x2) U(x1) |s>|^2`. The two differ for a general
circuit and input state. Three smaller items follow: the kernel API cannot
express a kernel whose two arguments carry different trainable values, the
cookbook has no kernel pattern, and `merlin.__version__` lags the package
version.

## Context

These items come from the reproduction of "Quantum Kernel Alignment with
Stochastic Gradient Descent" (Gentinetta et al., arXiv:2304.09899), folder
`papers/quantum_kernel_alignment_sgd`. The paper trains an SVM and one kernel
parameter together. Its photonic adaptation needs fidelity kernels between
states prepared with different data and different values of the trainable
angle, on 2 modes and 2 photons per pair.

Environment: merlinquantum 0.4.2 (PyPI), perceval-quandela 1.3.2, torch
2.12.1, Python 3.14.3, macOS, CPU.

The reproduction itself is not affected: its kernel is computed from
`QuantumLayer` amplitudes and an explicit overlap, and checked against a
NumPy reference.

## Items to Send

### High — `merlin.FidelityKernel`: operator order differs from the documentation

- Type: bug (in the code or in the documentation; which one is intended is
  for the MerLin team to say)
- What happened: the docstring of `FidelityKernel`
  (`merlin/algorithms/kernels.py`) gives the kernel as
  `|\langle s | U^{\dagger}(x_2) U(x_1) | s \rangle|^{2}`, the overlap of the
  states `U(x1)|s>` and `U(x2)|s>`. The returned values equal
  `|<s| U(x1) U^dag(x2) |s>|^2`, the overlap of `U^dag(x1)|s>` and
  `U^dag(x2)|s>`. The two agree only when the order does not matter for the
  input state, for example for commuting encodings.
- Evidence:
  - Minimal check: a 2-mode circuit `BS.Rx(in_1)`, `PS(in_2)` on mode 0,
    `BS.Ry(in_3)`; input state `[1, 1]`; 5 random inputs in `[0, 2 pi)`;
    `FidelityKernel(FeatureMap(circuit, input_size=3, input_parameters=["in"]),
    input_state=[1, 1], force_psd=False)`. Reference: the squared permanent of
    the 2x2 unitary built from `circuit.compute_unitary()`.
    Maximum difference with the documented form: 0.69. Maximum difference
    with `U(x1) U^dag(x2)`: 6.7e-16. Transposing the kernel matrix does not
    remove the difference. Reproduced on every attempt (deterministic).
  - `tests/test_photonic_kernel_merlin.py`,
    `test_pair_kernel_matches_merlin_fidelity_kernel_on_the_inverse_circuit`:
    `FidelityKernel` on the inverse circuit matches the overlaps of
    `U(x)|s>` states to 1e-10.
- Why it matters: a user who builds a feature map `U(x)` and reads the
  documentation gets the kernel of a different feature map, `U^dag(x)`, with
  no error. It is still a valid kernel, so training runs and the mistake
  shows only as a change in accuracy.
- Suggested action: decide which form is intended. Then either reverse the
  composition in the code or correct the docstring, and add a test with a
  non-commuting circuit and a non-vacuum input state.

### Medium — `merlin.FidelityKernel`: no way to give the two arguments different trainable values

- Type: improvement
- What happened: `FidelityKernel` uses one set of trainable parameters for
  both sides of the overlap. Kernel alignment by stochastic gradient descent
  keeps each support vector with the parameter value of the iteration that
  created it, so it needs `k(x, theta; y, theta')` with `theta != theta'`.
  This is only possible by declaring the trainable angle as an input feature,
  which removes it from the module's parameters.
- Evidence: `lib/photonic_kernel_merlin.py` passes the angle
  `(theta - structure) / 2` as the fourth input of each pair circuit and
  computes the overlap from `QuantumLayer` amplitudes
  (`MeasurementStrategy.amplitudes(ComputationSpace.FOCK)`).
- Why it matters: methods that compare states prepared at different
  parameter values (Pegasos kernel alignment, SPSA or parameter-shift
  estimates of a kernel gradient, kernels between model checkpoints) cannot
  use the high-level kernel class.
- Suggested action: accept an optional second parameter set in
  `FidelityKernel.forward`, or document the input-feature workaround.

### Medium — MerLin cookbook: no kernel pattern

- Type: missing documentation
- What happened: `MERLIN_COOKBOOK.md` lists `FeatureMap`, `FidelityKernel`
  and `NKernelAlignment` among the entry points, but gives no worked kernel
  example. It does not say how to compute a Gram matrix for many pairs, nor
  that amplitudes followed by one matrix product avoid one circuit per pair.
- Evidence: Phase 4 notes of the reproduction (`LOG.md`, "MerLin API
  Notes"); the kernel of this reproduction evaluates each sample once and
  forms all overlaps with one matrix product.
- Why it matters: kernel papers are a recurring reproduction target (three
  other kernel reproductions exist in `reproduced_papers`).
- Suggested action: add a cookbook section with (a) `FidelityKernel` on a
  small feature map, stating the convention of the first item, (b) the
  amplitudes-and-overlap pattern for large Gram matrices, (c) shot sampling
  of a kernel entry.

### Low — `merlin.__version__`: reports 0.4.1 for package 0.4.2

- Type: bug
- What happened: `pip list` shows `merlinquantum 0.4.2`, while
  `merlin.__version__` returns `0.4.1`.
- Evidence: `python -c "import merlin; print(merlin.__version__)"` prints
  `0.4.1` in the environment above.
- Why it matters: run records that store `merlin.__version__` name the wrong
  release.
- Suggested action: derive `__version__` from the package metadata.
