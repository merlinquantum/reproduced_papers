# Action Required: Send to MerLin Team

## Summary

Reproducing a quantum-input re-uploading model with MerLin dual-rail circuits surfaced five MerLin-specific points. The most consequential: `ComputationSpace.DUAL_RAIL` returns renormalized (postselected, conditional) probabilities, which changes the function class a circuit computes and is not stated where users look; and installing `merlinquantum` into an environment that already had an older `perceval` distribution left `import merlin` broken. The other three are small usability and packaging items.

## Context

Paper: Cha, Park, Lee, "Re-uploading quantum data: a universal function approximator for quantum inputs" (arXiv:2509.18530). The reproduction includes a reduced-scope MerLin adaptation: each qubit is one photon in two modes, a signal photon meets one copy photon per layer through a trainable 4-mode MZI mesh, and the output must be a polynomial of degree at most L in the input state. Whether postselected dual-rail probabilities are raw or renormalized decides whether that structure survives, so it mattered here and will matter to anyone mapping qubit models onto dual-rail photons. All observations are on `merlinquantum` 0.4.2 (reports `merlin.__version__` 0.4.1), `perceval-quandela` 1.3.1, `torch` 2.12.1, CPU.

## Items to Send

### Medium — ComputationSpace.DUAL_RAIL: outputs are renormalized after postselection

- Type: API confusion / missing documentation (probably intended behavior; consequence not documented)
- What happened: with `MeasurementStrategy.probs(computation_space=ComputationSpace.DUAL_RAIL)` the output probabilities always sum to 1, even when most of the probability mass of the underlying circuit lies outside the dual-rail subspace. The output is therefore a conditional distribution, a ratio of polynomials in the input amplitudes, not the raw success-weighted probability. A `FOCK`-space layer on the same kind of input, with the dual-rail outcomes picked from `layer.output_keys`, returns sub-unit mass (the postselection success probability).
- Evidence: minimal script below, run on 0.4.1 (8 random three-qubit dual-rail states, 3 photons, 6 modes, two `add_entangling_layer` blocks). Output observed:
  - `DUAL_RAIL layer, total output mass per sample: tensor([1.0000, ... 1.0000])`
  - `FOCK layer, mass on dual-rail outcomes per sample: tensor([0.1077, 0.0938, 0.1236, 0.1771, 0.3051, 0.1372, 0.0822, 0.0528])`
  - In the reproduction, for 600 random pure inputs the raw dual-rail probability of the signal photon was a degree-2 polynomial of the input Bloch vector (maximum fitting residual 8.4e-8), while the renormalized one was not (2.3e-2 at degree 2, 6e-3 at degree 3). The polynomial property is kept as a test: `papers/quantum_data_reuploading/tests/test_photonic_merlin.py::test_output_is_a_polynomial_of_degree_at_most_L_in_the_bloch_vector`.
  - Uncertainty: seen with random circuit parameters on one circuit family; the renormalization may be by design.
- Why it matters: papers that rely on polynomial or linear dependence of the output on the input state (re-uploading, kernels, multi-copy estimators) silently change class if they use `DUAL_RAIL`; postselection success probability, which is the cost of a dual-rail circuit, is also hidden.
- Suggested action: state in the `DUAL_RAIL` and `probs()` documentation that the output is renormalized over the postselected subspace; consider an option to return the unnormalized probabilities (or the success probability as a second output) so the cost of postselection is visible.

```python
import itertools, torch, merlin as ml
from merlin.core import EncodingSpace, StateVector

torch.manual_seed(0)
n_modes, n_photons = 6, 3
builder = ml.CircuitBuilder(n_modes=n_modes)
builder.add_entangling_layer(modes=[0, 3])
builder.add_entangling_layer(modes=[2, 5])


def make_layer(space):
    return ml.QuantumLayer(
        builder=builder,
        n_photons=n_photons,
        measurement_strategy=ml.MeasurementStrategy.probs(computation_space=space),
    )


joint = torch.nn.functional.normalize(torch.randn(8, 8, dtype=torch.complex64), dim=-1)
dual_rail_layer = make_layer(ml.ComputationSpace.DUAL_RAIL)
print(dual_rail_layer(joint).sum(-1).detach())  # all 1.0

fock_layer = make_layer(ml.ComputationSpace.FOCK)
state = StateVector.from_tensor(
    joint, encoding=EncodingSpace.DUAL_RAIL, n_modes=n_modes, n_photons=n_photons
)
probabilities = fock_layer(state).detach()
index = {tuple(k): i for i, k in enumerate(fock_layer.output_keys)}
columns = []
for bits in itertools.product([0, 1], repeat=n_photons):
    key = [0] * n_modes
    for qubit, bit in enumerate(bits):
        key[2 * qubit + bit] = 1  # rail 2k + bit
    columns.append(index[tuple(key)])
print(probabilities[:, columns].sum(-1))  # well below 1
```

### Medium — Installation: `import merlin` failed after `pip install merlinquantum` into an environment with an older `perceval`

- Type: integration blocker / missing documentation (cause not fully isolated)
- What happened: in a conda environment that already contained `perceval` 0.11.2 and `perceval-quandela` 0.11.2, `python -m pip install merlinquantum` installed `perceval-quandela` 1.3.1 next to the old `perceval` 0.11.2 distribution. Afterwards `import merlin` failed inside Perceval with `ImportError: cannot import name 'AStrongSimulationBackend' from 'perceval.backends'`. The same command also upgraded `numpy` from 1.26.4 to 2.4.6, which broke `tensorflow`, `numba`, `pennylane` and `moderngl-window` pins in that environment. A fresh virtual environment built from `merlinquantum>=0.4.1`, `torch`, `numpy`, `matplotlib`, `pytest` installed cleanly (`pip check` reported no broken requirements) and `import merlin` worked.
- Evidence: `papers/quantum_data_reuploading/LOG.md`, section Dependency Additions (pip output and `pip list`); installed set after the failure included both `perceval 0.11.2` and `perceval-quandela 1.3.1`; the fresh environment is recreated with `pip install -r papers/quantum_data_reuploading/requirements.txt`.
  - Uncertainty: the overlap of two distributions providing the `perceval` module is the probable cause; removing the old `perceval` distribution was not tried. Whether `merlinquantum` itself requires `numpy` 2.x was not checked; pip may have chosen it for another dependency.
- Why it matters: users and reproduction workflows often install into an existing scientific environment; the failure is confusing (an import error inside Perceval) and the side effects on other packages are large.
- Suggested action: add to the installation guide a warning to use a fresh virtual environment, to uninstall any legacy `perceval` distribution first, and to expect `numpy` 2.x; consider a check at import time that detects two Perceval distributions and prints an actionable message.

### Low — StateVector / QuantumLayer: unclear error when a dual-rail `StateVector` meets a DUAL_RAIL layer

- Type: pain point (error message)
- What happened: `StateVector.from_tensor(..., encoding=EncodingSpace.DUAL_RAIL, ...)` expands the logical state to the full Fock basis (56 components for 3 photons in 6 modes). Passing it to a layer whose measurement strategy uses `ComputationSpace.DUAL_RAIL` raises `ValueError: Amplitude input expects 8 components, received 56.` A space-matched complex tensor of 8 components works; a FOCK-space layer accepts the `StateVector`.
- Evidence: the last lines of the script above print `StateVector into the DUAL_RAIL layer: Amplitude input expects 8 components, received 56.` (add `try: dual_rail_layer(state) except ValueError as error: print(error)`); reproduced on 0.4.1.
- Why it matters: the message does not say that the input was a Fock-expanded `StateVector` or what to do; finding the working pairing took a probe.
- Suggested action: mention in the error text that a `StateVector` is expanded to the Fock basis and pairs with a `FOCK` layer, or accept a dual-rail-encoded `StateVector` in a `DUAL_RAIL` layer by projecting it.

### Low — Packaging: version string differs from the installed distribution

- Type: bug (metadata)
- What happened: after installing `merlinquantum` 0.4.2, `merlin.__version__` still reports `0.4.1`.
- Evidence: `python -c "import merlin; from importlib.metadata import version; print(merlin.__version__, version('merlinquantum'))"` prints `0.4.1 0.4.2`; the runtime banner in `papers/quantum_data_reuploading/outdir/*/run.log` also shows `MerLin version 0.4.1`. Observed once, deterministic.
- Why it matters: logs and result tables record the wrong MerLin version, which hurts reproducibility.
- Suggested action: derive `__version__` from the package metadata or update it in the release process.

### Low — Documentation: no pattern for sequential local blocks and postselected raw readout

- Type: missing documentation / improvement
- What happened: building a model where one register interacts with fresh registers one after another needed two things that the user guide and the cookbook do not show: `CircuitBuilder.add_entangling_layer(modes=[a, b])` on successive contiguous mode ranges (with the register relabeled onto the next rail pair so each block stays contiguous), and reading postselected outcomes from a `FOCK`-space layer through `layer.output_keys` while keeping the success probability in the signal.
- Evidence: `papers/quantum_data_reuploading/lib/photonic_merlin.py` (about 100 lines, tested in `tests/test_photonic_merlin.py`); the `add_entangling_layer` docstring explains the `modes` argument but gives no multi-block example.
- Why it matters: sequential and ancilla-style qubit-to-photon translations are a recurring need in reproductions.
- Suggested action: add a short documented example (sequential local blocks, postselection by `output_keys`, success probability as a readout) to the user guide or the cookbook.
