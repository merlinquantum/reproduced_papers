# Action Required: Send to MerLin Team

## Summary

Three MerLin items surfaced while building a dual-rail photonic Born machine: `torch.func.functional_call`
silently does not change a `QuantumLayer` output, the `DUAL_RAIL` measurement hides the post-selection
success probability, and the package version string does not match the installed release. The first two
cost debugging time and needed workarounds.

## Context

The reproduction of "Differentiable Learning of Quantum Circuit Born Machine" (arXiv:1804.04168) adapted a
qubit Born machine to MerLin: each qubit is a pair of modes, a trainable `add_entangling_layer`
interferometer acts on 18 modes (9 photons) or 20 modes (10 photons), and outcomes are read in
`ComputationSpace.DUAL_RAIL`. The circuit is trained with an MMD loss and external optimizers (Adam,
L-BFGS-B), which need the layer evaluated at an externally supplied parameter vector and need to know
how much probability survives post-selection. Environment: `merlinquantum==0.4.2`,
`perceval-quandela==1.3.1`, torch 2.12.1, Python 3.12.

## Items to Send

### Medium — QuantumLayer: `torch.func.functional_call` has no effect on the layer's parameters

- Type: API confusion (probable usability defect; cause not confirmed)
- What happened: `torch.func.functional_call(layer, {"el": new_values}, ())` returned the same output for
  any `new_values`, with no error or warning, so a gradient with respect to the supplied tensor came back
  disconnected ("One of the differentiated Tensors appears to not have been used in the graph"). The layer
  appears to read cached parameters (`_current_params`, `prepare_parameters`) instead of the module
  parameters. Direct writes into `layer.parameters()` and a custom `torch.autograd.Function` work.
- Evidence: `papers/qcbm_differentiable_learning/lib/photonic_qcbm.py` (`_LayerWithParameters`, with the
  reason in its docstring); `tests/test_photonic.py::test_circuit_depends_on_parameters_and_gradient_matches_finite_difference`
  (fails without the workaround); probe: two different parameter vectors gave the identical probability
  vector `[0.0835, 0.1334, 0.5168, 0.2663]` for a 2-pair layer. Observed on every attempt (3/3), MerLin
  0.4.2 (reports 0.4.1).
- Why it matters: functional-style training, `vmap`, and evaluation at externally managed parameter
  vectors are common in optimizer-driven reproductions; the silent no-op is worse than an error.
- Suggested action: document the supported way to evaluate a layer at given parameters, make
  `functional_call` work, or raise when parameters are supplied that the layer ignores.

### Medium — DUAL_RAIL measurement: the post-selection success probability is not available

- Type: improvement / missing documentation
- What happened: `MeasurementStrategy.probs(ComputationSpace.DUAL_RAIL)` returns a distribution over the
  `2**n` code words that sums to 1, i.e. already renormalised, and neither the layer nor the returned
  object exposes the probability that a sampled photon pattern was a valid code word. Getting it required
  building a second layer with `ComputationSpace.UNBUNCHED`, copying the parameters, and summing the
  probabilities of outcomes with one photon per mode pair using `output_keys`. For 9 pairs this is 48620
  outcomes and the value is about 1.3% at random initialization and 0.1% to 1% after training.
- Evidence: `lib/photonic_qcbm.py::postselection_probability`; reported per run in
  `outdir/.../metrics.json` under `photonic.postselection_probability_final`; summary in
  `results/photonic/photonic_comparison.md`.
- Why it matters: the success probability is the main hardware cost of a dual-rail encoding and any
  hardware-aware report needs it; a silent renormalisation can make a dual-rail result look
  better than what a detector would deliver.
- Suggested action: expose the success probability (for example as an attribute of the returned
  distribution or a documented helper) and mention the renormalisation in the computation-space page.

### Low — Package: `merlin.__version__` does not match the installed distribution

- Type: other (packaging)
- What happened: `pip list` shows `merlinquantum 0.4.2` while `import merlin; merlin.__version__` prints
  `0.4.1`. The cookbook also states "tested against 0.4.1", which makes it hard to tell whether examples
  were checked against the installed release.
- Evidence: commands run in the paper virtual environment on 2026-11-23 (`pip list | grep -i merlin`,
  `python -c "import merlin; print(merlin.__version__)"`).
- Why it matters: reproductions record the framework version in their logs; a wrong string makes the
  recorded version unreliable.
- Suggested action: derive `__version__` from the package metadata.
