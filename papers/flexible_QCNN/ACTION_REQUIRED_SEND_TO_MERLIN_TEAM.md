# Action Required: Send to MerLin Team

## Summary

Four MerLin items came up while building a photonic QCNN (2 photons, 8 modes,
`UNBUNCHED` space, threshold detection) on MerLin 0.5.0.dev0:
- an older `CircuitConverter` calling style now fails with an unhelpful
  error;
- `QCNNClassifier` cannot scale its convolution capacity with kernel size;
- measure-and-reinject pooling has no native support;
- an in-repo photonic QCNN example no longer runs on the current API.

## Context

The paper reproduced is arXiv 2412.00645 (a fault-tolerant QCNN with flexible
stride). Its photonic adaptation is a two-photon amplitude-encoded QCNN:
- shared k-mode MZI convolution filters at a chosen stride;
- measure-and-reinject pooling;
- a universal interferometer as the dense layer, with two-click
  postselection.

The model was built from `CircuitConverter` and
`build_slos_distribution_computegraph`, because the high-level classifier did
not fit. 20 runs trained successfully (5 seeds, 150 epochs). The items below
are API and usability issues that cost time, not result-breaking defects.

## Items to Send

### Medium — CircuitConverter: positional `dtype` fails with an unrelated error

- Type: API confusion
- What happened: code written for an earlier signature,
  `CircuitConverter(circuit, ["phi"], torch.float32)`, now binds
  `torch.float32` to the third parameter, `memristive_metadata`. It fails
  with `TypeError: object of type 'torch.dtype' has no len()`, which does not
  point to the dtype argument.
- Evidence: reproduced on MerLin 0.5.0.dev0. The signature is
  `(self, circuit, input_specs=None, memristive_metadata=None,
  dtype=torch.complex64, device=..., phase_imprecision=0.0, phase_error=0.0)`.
  The positional call above raises the TypeError with a 2-mode PS + BS
  circuit. The fix in this reproduction was `dtype=torch.complex64` as a
  keyword (`papers/flexible_QCNN/lib/photonic_qcnn.py`).
- Why it matters: existing user code and examples that pass dtype by
  position break with a confusing message.
- Suggested action: either make arguments after `input_specs` keyword-only,
  or detect a `torch.dtype` passed as `memristive_metadata` and raise an
  explicit error naming `dtype`. Mention the change in the changelog.

### Medium — merlin.models.QCNNClassifier: conv capacity does not grow with kernel size; classical readout

- Type: improvement
- What happened: in `merlin/models/qcnn.py`, the convolution stage has one
  trainable parameter per register whatever the kernel size. `QConv_1.px` has
  shape (2,) for both k = 2 and k = 8. The model also ends in a classical
  `nn.Linear` readout.
- Evidence: inspected the source and parameter shapes on 0.5.0.dev0.
  Recorded in `papers/flexible_QCNN/LOG.md`, Phase 4 implementation notes.
- Why it matters: a study that varies the convolution width or kernel size,
  or that counts only photonic parameters, cannot use the built-in
  classifier. This reproduction had to rebuild the layers from lower-level
  primitives.
- Suggested action: offer a conv option with a full `GenericInterferometer`
  mesh on k modes (k(k−1) phases), and an optional photon-only readout:
  probabilities of selected outcomes, no `Linear`. Alternatively, document
  the current parameterisation explicitly.

### Low — Measurement and feedforward: no native measure-and-reinject pooling

- Type: improvement
- What happened: QCNN pooling (measure some modes of a window and re-inject
  the photon into the window's first mode) needs a density-matrix map
  outside MerLin. Only the final dense stage uses SLOS.
- Evidence: `papers/flexible_QCNN/lib/photonic_qcnn.py` (`QPooling`). Photonic
  runs took 372-520 s each, against 7-15 s for classical models of similar
  size on the same CPU (`papers/flexible_QCNN/results/comparison.md`).
  Thread settings differed between those runs, so the ratio is indicative.
- Why it matters: QCNN-style photonic models with mid-circuit measurement and
  feedforward are common in the literature. A native primitive would avoid
  each user writing their own density-matrix code, and could be faster.
- Suggested action: consider a feedforward or "measure-and-reinject" layer,
  or a documented recipe in the cookbook.

### Low — Examples: the in-repo photonic QCNN no longer runs on the current API

- Type: missing documentation
- What happened: `papers/photonic_QCNN/lib/src/qcnn.py` in the
  reproduced-papers repository uses the old positional `CircuitConverter`
  signature and reads out the full FOCK space. It does not run on MerLin
  0.5.0.dev0.
- Evidence: inspected during Phase 4 of this reproduction (`LOG.md`,
  implementation notes). It was not imported, so the failure was not run
  end to end. The signature mismatch is the same as in the first item.
- Why it matters: it is the natural starting point for photonic QCNN users
  of MerLin.
- Suggested action: update the example to the keyword `dtype` and an
  explicit `ComputationSpace`, or pin its MerLin version in its
  requirements.
