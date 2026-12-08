# Action Required: Send to MerLin Team

## Summary

Two small items came out of a 60-run MerLin adaptation. Neither blocked the work, and both cost time or created risk.

1. **The installed `merlinquantum` 0.4.2 reports `merlin.__version__ == "0.4.1"`.** Any reproduction that records the version from the module gets it wrong.
2. **The order of input features inside one input-parameter prefix is not documented.** That order decides which feature drives which phase, and a wrong guess silently misassigns features.

## Context

The paper is SlimQFL (Park et al., *Neural Networks* 187, 2025): federated learning with a 4-qubit QNN whose measurement basis is trainable. The reproduction mapped that QNN to a MerLin `QuantumLayer`:
- 8 modes and 4 photons, in FOCK space with photon-number-resolving detection;
- a 16-feature encoder;
- 36 trainable phases;
- 4 trainable `BS.Ry` readout angles.

Every phase is passed as a per-sample input parameter (prefixes `px`, `an`, `po`), so each federated device can carry its own parameters in one batched call.

The adaptation worked and preserved every gate-model verdict. Code: `papers/slimqfl_pole_angle/lib/models_merlin.py`; tests: `tests/test_merlin.py`.

## Items to Send

### Medium — Packaging: `merlin.__version__` disagrees with the installed distribution version

- **Type:** bug.
- **What happened:** the distribution metadata says 0.4.2, but the package module reports 0.4.1. The string is hard-coded in `merlin/__init__.py`:

  ```text
  $ python -c "import importlib.metadata as m, merlin; print(m.version('merlinquantum'), merlin.__version__)"
  0.4.2 0.4.1
  ```

  - `site-packages/merlin/__init__.py`, line 81: `__version__ = "0.4.1"`.
- **Evidence:**
  - The repository virtual environment: Python 3.11.16, `merlinquantum` 0.4.2, `perceval-quandela` 1.3.1.
  - Observed on 2026-12-07 (UTC) with the command above; it reproduces deterministically.
  - The reproduction's Phase 4 log and README first recorded "MerLin 0.4.1" from the module string, and had to be corrected once `pip show` disagreed (`papers/slimqfl_pole_angle/LOG.md`, "Dependency Additions").
- **Why it matters:**
  - Reproductions and bug reports record the module string as the version, so results get attributed to the wrong release.
  - Pinning `merlinquantum==0.4.1` from such a record would install a different version from the one actually used.
- **Suggested action:**
  - Derive `__version__` from package metadata (`importlib.metadata.version("merlinquantum")`) or from a single source shared with the build.
  - Add a release check that the two agree.

### Low — `QuantumLayer`: the order of input features within a parameter prefix is not documented

- **Type:** missing documentation.
- **What happened:**
  - The `QuantumLayer.__init__` docstring says only that `input_parameters` are "Perceval parameter prefixes used for classical (angle) encoding".
  - It does not say how the parameters sharing one prefix (for example `px00` … `px15`) are ordered against the columns of the matching `forward()` input tensor. They could be ordered by name or by position in the circuit.
  - It also does not say that the positional arguments of `forward()` follow the order of the `input_parameters` list.
- **Evidence:**
  - `merlin/algorithms/layer.py`, lines 177-179 (MerLin 0.4.2).
  - The reproduction avoided the question rather than testing it:
    - phases are named `px00…px15` in circuit order, so name order and circuit order agree;
    - pixels are permuted to match before the call (`ENCODER_PIXEL_ORDER` in `lib/models_merlin.py`).

  The same uncertainty applied to the 36 `an*` and 4 `po*` parameters, which carry trainable weights.
- **Why it matters:**
  - Our encoder puts pixel pairs on alternating modes. A layer that ordered parameters differently from what the user assumes would still train and produce plausible accuracy, so the error would be silent.
  - Per-sample "input" parameters are also the natural way to give federated devices, or any batch of models, their own weights. In that case the ordering applies to trained weights, not just data.
- **Suggested action:**
  - State the ordering rule in the docstring and in the input-encoding docs.
  - Expose the resolved order, for example a `layer.input_parameter_names` list per prefix, so users can assert it in tests.
