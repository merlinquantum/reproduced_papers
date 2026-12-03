# Action Required: Send to MerLin Team

## Summary

A descriptor study used MerLin `QuantumLayer` to produce exact Fock-space amplitudes for
thousands of random interferometers. Everything worked and matched permanents to 1e-10.
Four points are worth sending to the MerLin team:

1. `amplitudes` with `UNBUNCHED` or `DUAL_RAIL` renormalises the state. This is effectively
   postselection, and the cookbook does not say so.
2. The amplitude, basis-order and `PERM` conventions had to be found by probing.
3. Using `input_parameters` for random-circuit ensembles works well but is undocumented.
4. The 0.4.2 wheel reports `__version__ == "0.4.1"`.

The FOCK memory footprint for large batches is noted as a lower-priority improvement.

## Context

The paper is Sim, Johnson & Aspuru-Guzik (arXiv:1905.10876), which introduces
expressibility and entangling-capability descriptors for parameterised circuits. The
reproduction (`papers/expressibility_entangling_capability/`) adds a photonic-native
adaptation:

- n = 2-4 photons in m = 4-8 modes;
- MZI and beam-splitter/phase meshes;
- every phase sampled uniformly at random;
- descriptors computed from exact amplitudes in `ComputationSpace.FOCK`;
- no training, no postselection, ideal simulator.

The descriptors are properties of the state itself. Any silent change to the state
(renormalisation) or any convention error changes the scientific result without raising an
error. The items below concern MerLin users doing state-level analysis rather than training.

Versions:

| Environment | MerLin | Perceval | Hardware |
|---|---|---|---|
| Local | 0.5.0.dev0 | 1.2.4 | CPU |
| Remote | merlinquantum 0.4.2 wheel | 1.3.2 | NVIDIA L4, torch 2.12.1+cu130 |

## Items to Send

### Medium — MeasurementStrategy.amplitudes: UNBUNCHED / DUAL_RAIL silently renormalise the state

- Type: missing documentation
- What happened:
  - `MeasurementStrategy.amplitudes(computation_space=...)` returns normalised amplitude
    vectors in all three spaces.
  - For `UNBUNCHED` and `DUAL_RAIL` the vector is renormalised onto the subspace. The
    probability of leaving the subspace is discarded.
  - The result is equivalent to postselection, with no warning and no returned norm.
  - We did not find this stated in the MerLin cookbook. Whether the API reference states it
    was not checked exhaustively.
- Evidence:
  - API probes during Phase 04 (recorded in `papers/expressibility_entangling_capability/LOG.md`,
    Phase 04 Adaptation Record, "Implementation"): with the same circuit, the FOCK amplitudes
    restricted to collision-free keys have norm < 1. The UNBUNCHED output has norm 1 and is
    the restricted vector divided by its norm.
  - In this study, an UNBUNCHED projection would discard a large share of the probability
    mass (the bunching probability). For 16-column MZI meshes it is 0.40 at (4, 2), 0.20 at
    (8, 2), 0.52 at (8, 3) and 0.77 at (8, 4) (`outdir/run_20261203-130502/metrics.json`,
    field `bunching_probability`).
- Why it matters:
  - For training a classifier, renormalisation is harmless.
  - For any state-level quantity (fidelities, expressibility, entanglement, distribution
    comparison with hardware) it changes the ensemble being studied.
  - A user who picks the UNBUNCHED default because "threshold detectors" would silently
    compute descriptors of a postselected state.
- Suggested action:
  - Document the renormalisation explicitly in the `amplitudes` docstring and the cookbook.
  - Optionally expose the pre-projection norm (the success probability), e.g. as an attribute
    or an option.

### Medium — Documentation: amplitude, basis-order and PERM conventions

- Type: missing documentation
- What happened: three conventions had to be established empirically, by comparing MerLin
  amplitudes with Ryser permanents of the Perceval unitary.
  - Output amplitudes correspond to columns of the circuit unitary: `U[i, j]` maps input
    mode j to output mode i.
  - `layer.output_keys` lists Fock states in descending lexicographic order.
  - `pcvl.PERM(P)` sends input mode k to output mode P[k]. This is a Perceval convention, but
    MerLin users build circuits with it.
- Evidence:
  - `papers/expressibility_entangling_capability/tests/test_photonic_merlin.py`: MerLin
    amplitudes equal permanents to 1e-10 for three mesh types at (m, n) = (4, 2) and (8, 3),
    and the key order equals `fock_keys` in `lib/photonic_merlin.py`.
  - The runner asserts the key order at layer construction (`lib/photonic_merlin.py`,
    `_interferometer_layer`).
- Why it matters:
  - Anyone comparing MerLin output with an analytic model, another simulator or hardware data
    needs these conventions.
  - A wrong guess (rows vs columns, or the inverse permutation) gives plausible but wrong
    numbers.
- Suggested action: add a short "conventions" section with one worked example (a 2-photon
  HOM-style circuit, its unitary, the expected amplitudes and the `output_keys` order).

### Low — Example request: `input_parameters` for random-circuit ensembles

- Type: improvement (documentation / example)
- What happened:
  - Routing every phase of a Perceval circuit through `input_parameters`, with
    `trainable_parameters=[]`, lets one batched forward pass return exact amplitudes for
    thousands of independently sampled circuits.
  - Example: 2 × 5000 states per configuration, 540 configurations in 49 s on an L4.
  - This pattern is not in the cookbook, which focuses on trainable layers.
- Evidence:
  - `lib/photonic_merlin.py` (`_interferometer_layer`, `interferometer_states`).
  - Run `outdir/run_20261203-130502` (P1, remote launch
    `20261203-130445-reproduced-papers-2`, wall-clock 49 s).
- Why it matters: expressibility, barren-plateau, frame-potential and other ensemble studies
  are common in the QML literature. The pattern makes MerLin a fast exact ensemble simulator.
- Suggested action: add a cookbook recipe, "sampling a random-circuit ensemble with
  `input_parameters`".

### Low — Packaging: merlinquantum 0.4.2 reports `__version__` 0.4.1

- Type: bug
- What happened: in a fresh venv built from `merlinquantum>=0.4.2`, pip installs version
  0.4.2, but `merlin.__version__` returns `"0.4.1"`.
- Evidence:
  - `outdir/remote/env/reproduced-papers-2-freeze.txt` lists `merlinquantum==0.4.2`.
  - `outdir/remote/20261203-130445-reproduced-papers-2/summary.json` records
    `"merlin": "0.4.1"` from the same venv.
  - Observed once, on one machine. Not re-checked on a second clean install.
- Why it matters: provenance records and bug reports cite the wrong version.
- Suggested action: check the version string in the 0.4.2 release, or derive `__version__`
  from package metadata.

### Low — ComputationSpace.FOCK: memory for large input batches

- Type: improvement
- What happened:
  - FOCK amplitudes for 2 × 5000 states at N_F = 330 (8 modes, 4 photons) used 8798 MiB of
    GPU memory in the descriptor run.
  - The sample-size run, with up to 2 × 10^4 states, peaked at 18338 MiB.
  - The batch had to be sized by hand.
  - Uncertainty: we did not check whether MerLin offers internal chunking for large input
    batches.
- Evidence:
  - Remote launches `20261203-130445-reproduced-papers-2` (8798 MiB) and
    `20261203-130517-reproduced-papers-2` (18338 MiB), `summary.json`.
- Why it matters: ensemble studies quickly exceed GPU memory at modest (m, n).
- Suggested action: document memory scaling for FOCK amplitudes, or offer an optional
  `batch_chunk_size` in the forward pass.
