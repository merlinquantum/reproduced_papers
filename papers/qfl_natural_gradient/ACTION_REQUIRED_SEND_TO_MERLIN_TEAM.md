# Action Required: Send to MerLin Team

## Summary

One silent-failure issue and three smaller items came out of a MerLin adaptation of a quantum-natural-gradient optimizer paper:

1. `torch.func.functional_call` on a `QuantumLayer` silently ignores the substituted phases. It gives an unchanged output and an exactly zero Jacobian, with no error. Any functional-transform code (Jacobians, per-sample gradients, metric tensors) is silently wrong.
2. `merlinquantum` 0.4.2 reports `merlin.__version__ == "0.4.1"`.
3. There is no built-in quantum geometric tensor or natural-gradient helper, so optimizer studies must hand-roll an expensive Jacobian-based metric.
4. There is no documented way to map an UNBUNCHED output of fixed size C(m, n) onto a class count that does not divide it.

## Context

The paper reproduced is arXiv:2209.00564, *Federated Quantum Natural Gradient Descent* (FQNGD). Clients precondition their gradient with the Fubini-Study metric of a variational circuit. The MerLin adaptation (`papers/qfl_natural_gradient/lib/vqc_merlin.py`) replaces the gate VQC with:
- an 8-mode, 4-photon `QuantumLayer`, built with `CircuitBuilder`: entangling layer, then angle encoding, then entangling layer;
- `MeasurementStrategy.amplitudes(ComputationSpace.UNBUNCHED)`;
- 112 trainable phases.

FQNGD needs the exact quantum geometric tensor, g_ij = Re[⟨∂_iψ|∂_jψ⟩ − ⟨∂_iψ|ψ⟩⟨ψ|∂_jψ⟩]. That in turn needs the Jacobian of the output amplitudes with respect to an explicit parameter vector, which is where the issues below appeared. 104 simulated runs completed (CPU, float64). The environment was `merlinquantum` 0.4.2 (distribution metadata), Perceval 1.3.1, torch 2.12.1, Python 3.11, macOS on an Apple M5.

## Items to Send

### High — QuantumLayer / torch.func: `functional_call` silently ignores substituted phases

- **Type:** bug (probable MerLin defect: the layer reads parameters outside the module's parameter mechanism).
- **What happened:** `QuantumLayer` keeps its trainable phases in a plain Python list (`layer.thetas`, type `list`), read during the forward pass, while `named_parameters()` exposes them under another name (`el`). `torch.func.functional_call(layer, {"el": theta}, (x,))` therefore runs with the layer's stored phases, not `theta`. The output does not change when `theta` changes, and `jacfwd` of the output with respect to `theta` is exactly zero. No warning or error is raised.
- **Evidence:** `python papers/qfl_natural_gradient/utils/merlin_api_check.py` (4 modes, 2 photons, same builder pattern, float64), run on `merlinquantum` 0.4.2:
  - prints `named_parameters: ['el'] | type(layer.thetas): list`;
  - prints `functional_call Jacobian max |J|: 0.0`;
  - prints `output changes when substituted param shifted by 0.5: False`.

  The same zero Jacobian was first observed on the 8-mode, 4-photon layer while implementing the metric tensor. The workaround in `lib/vqc_merlin.py` (method `_amplitudes`) assigns `layer.thetas[0] = theta` before each forward pass. With it, `jacfwd` gives the exact Jacobian, and the resulting QGT matches a finite-difference fidelity Hessian to about 1e-8 (`tests/test_vqc_merlin.py`).
- **Why it matters:** `functional_call` plus `jacfwd`, `jacrev` or `vmap` is the standard PyTorch route to per-sample gradients, Fisher and metric tensors, ensembles and meta-learning. A silent zero Jacobian yields a numerically valid but wrong result. For example, a natural-gradient step that reduces to the damping term would go unnoticed.
- **Suggested action:** read the phases through registered `nn.Parameter`s in the forward pass, so `functional_call` and `torch.func` transforms work. Until then, raise an error or document that `functional_call` is unsupported and that `layer.thetas` must be assigned instead.

### Medium — Packaging: `merlin.__version__` disagrees with the installed distribution

- **Type:** bug.
- **What happened:** `importlib.metadata.version("merlinquantum")` returns `0.4.2`, but `merlin.__version__` returns `0.4.1`.
- **Evidence:** `utils/merlin_api_check.py` prints `merlin.__version__ 0.4.1 | dist 0.4.2`, from a pip install in the repository `.venv`. Every run artifact of this reproduction that records the module version (the `photonic` block of `metrics.json`) says 0.4.1 although 0.4.2 was installed. The record had to be corrected in `LOG.md`.
- **Why it matters:** reproducibility records, bug reports and hardware-aware reports rely on `__version__`, so a stale string attributes results to the wrong release.
- **Suggested action:** derive `__version__` from package metadata, or bump it during the release process, and add a release check that the two agree.

### Medium — API: built-in quantum geometric tensor / natural-gradient helper

- **Type:** improvement.
- **What happened:** MerLin has no API for the quantum geometric tensor (Fubini-Study metric) of a `QuantumLayer` or for a natural-gradient step. The adaptation computes it from a forward-mode Jacobian of `view_as_real(amplitudes)` (`MerlinVQC.metric_blocks`). This takes about 4–6 s per 1900-sample client batch on CPU, so the metric had to be estimated on a seeded 128-row subsample.
- **Evidence:** in `results/merlin_e1_wallclock.json`, an FQNGD run takes 592 s on average (range 501–629 s) against 148 s for SGD, Adagrad and Adam, with the same circuit and 200 updates. Correctness is tested in `tests/test_vqc_merlin.py`: the QGT is symmetric, positive semidefinite, and matches the finite-difference fidelity Hessian.
- **Why it matters:** quantum natural gradient, imaginary-time evolution, expressivity and effective-dimension analyses, and trainability studies all need the QGT. A built-in implementation could use the interferometer's structure (for example per-phase generators or block structure), batch over inputs, and avoid each user re-deriving and re-validating it.
- **Suggested action:** add something like `QuantumLayer.metric_tensor(x, reduction="mean")` returning the real QGT over the trainable phases, optionally with a block-diagonal approximation and a `natural_gradient(grad, damping)` helper. Also document the hardware measurement cost of estimating it.

### Low — Measurement / documentation: mapping UNBUNCHED outputs to an arbitrary number of classes

- **Type:** missing documentation (borderline improvement).
- **What happened:** an UNBUNCHED amplitude or probability output has fixed size C(m, n). For 8 modes the sizes are 28, 56, 70, 56 and 28 (n = 2…6), and none is divisible by 3. A fixed equal-group readout therefore cannot serve the paper's three-class task, and the ternary experiment was left out of the adaptation. A trainable readout head would work, but it changes the model and needs re-tuning.
- **Evidence:** `lib/vqc_merlin.py` raises `output_size 70 is not divisible by 3 classes`. In `LOG.md` (Phase 4 plan), E2 is excluded for this reason. `utils/merlin_api_check.py` prints `UNBUNCHED sizes for 8 modes: [28, 56, 70, 56, 28]`.
- **Why it matters:** classification examples often fold outcomes into classes. Users porting gate-model papers with a fixed readout run into this and must choose between unequal groups, trainable heads, or a different photon number, without guidance on which keeps the comparison fair.
- **Suggested action:** document how the existing `LexGrouping` and `ModGrouping` behave when k does not divide C(m, n) (unequal groups? an error?), state the recommended readout for that case (grouping or a linear head) and its trade-offs, and add a classification example with k = 3. This adaptation did not use those classes, so their behavior here is unverified.
