# Action Required: Send to MerLin Team

## Summary

Four MerLin items came up while building a photonic QCNN (2 photons, 8 modes,
`UNBUNCHED` space, threshold detection) on MerLin 0.5.0.dev0:
- an older `CircuitConverter` calling style now fails with an unhelpful
  error;
- `QCNNClassifier` works, but its convolution capacity does not scale with
  kernel size and it always ends in a classical readout;
- measure-and-reinject pooling exists inside `QCNNClassifier` but not as a
  standalone layer;
- an in-repo photonic QCNN example no longer runs on the current API.

## Context

The paper reproduced is arXiv 2412.00645 (a fault-tolerant QCNN with flexible
stride). Its photonic adaptation is a two-photon amplitude-encoded QCNN:
- shared k-mode MZI convolution filters at a chosen stride;
- measure-and-reinject pooling;
- a universal interferometer as the dense layer, with two-click
  postselection.

The model was built from `CircuitConverter` and
`build_slos_distribution_computegraph`, because the study's design (scalable
convolution filters, threshold detection, a photon-only readout) did not fit
`QCNNClassifier`. `QCNNClassifier` itself runs; it was not rejected for being
missing or broken. 20 runs trained successfully (5 seeds, 150 epochs). The items below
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
  classifier as it stands. This reproduction rebuilt the layers from
  lower-level primitives for that reason. The classifier otherwise works,
  including its native pooling.
- Suggested action: offer a conv option with a full `GenericInterferometer`
  mesh on k modes (k(k−1) phases), and an optional photon-only readout:
  probabilities of selected outcomes, no `Linear`. Alternatively, document
  the current parameterisation explicitly.

### Low — Measurement and feedforward: re-injection is tied to QCNNClassifier

- Type: improvement / missing documentation
- What happened: MerLin already supports measure-and-reinject pooling
  natively. `QCNNClassifier.QPool` partially measures one mode per window
  (`MeasurementStrategy.partial`), and `QCNNClassifier.reinsert_photon` puts
  a detected photon back into the reduced register.
  `MeasurementStrategy.partial` and `FeedForwardBlock` are also exported for
  standalone use. This reproduction did not look at these during its
  Phase 4 and wrote its own density-matrix pooling (`QPooling`). That was an
  oversight on our side, not a MerLin gap.
- Evidence:
  - `tests/test_photonic_qcnn.py::test_pooling_matches_merlin_native_qcnn_pooling`
    shows that `QPooling` and MerLin's native `QCNNClassifier` pooling give the
    same pooled state, to 1.8e-8, for window 2 (the only window used). The
    two conventions differ only by which mode of each window is measured.
  - The re-injection step is a method of `QCNNClassifier`
    (`reinsert_photon`), not a reusable layer. A model with its own
    convolution, a threshold-detected dense stage or a photon-only readout
    cannot reuse it without copying that method.
  - Native `QPool` measures one mode per window, so a window of k modes
    shrinks a register of d modes to d − d/k modes, not d/k. For k = 2 the two
    coincide.
  - Not tested: whether `MeasurementStrategy.partial` plus `FeedForwardBlock`
    alone would reproduce this pooling in the `UNBUNCHED` space.
- Why it matters: users building their own photonic QCNN may not find the
  existing support (we did not), and cannot reuse re-injection outside the
  classifier.
- Suggested action: expose re-injection as a standalone layer or utility, and
  add a cookbook recipe that combines `MeasurementStrategy.partial`,
  re-injection and a downstream circuit.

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
