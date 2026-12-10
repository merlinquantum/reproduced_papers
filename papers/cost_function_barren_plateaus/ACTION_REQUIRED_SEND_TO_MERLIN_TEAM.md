# Action Required: Send to MerLin Team

## Summary

Four MerLin observations from a photonic adaptation of a barren-plateau
paper. One is a correctness issue: when the postselection event of
`ComputationSpace.UNBUNCHED` has probability 0, the layer returns a
dtype-dependent value (1.0 in float64, 0.0 in float32) with no warning.

The other three:
- `merlin.__version__` reports the wrong version.
- The cookbook lacks two patterns we had to build ourselves: a depth-limited
  mesh and threshold (click) marginals from a FOCK distribution.
- Memory use of the FOCK space with gradients limits gradient studies to
  about 8 photons on a 16 GB machine.

All observations are on merlinquantum 0.4.2 (Perceval 1.3.1, torch 2.4.1,
Python 3.12, macOS CPU).

## Context

The reproduced paper is Cerezo et al., "Cost Function Dependent Barren
Plateaus in Shallow Parametrized Quantum Circuits" (Nat. Commun. 2021). The
MerLin adaptation maps its global/local cost contrast onto linear optics:
- **Setup:** n photons in 2n modes, sent through a depth-d rectangular
  Mach–Zehnder mesh inside a MerLin `QuantumLayer`.
- **Global cost:** 1 − P(target Fock pattern).
- **Local cost:** 1 − mean click probability on the target modes.
- **Scope:** exact gradient variances (n = 2–8) and finite-shot training,
  in simulation only.

These issues matter to anyone using MerLin for:
- postselected (threshold-detection) cost functions;
- trainability or gradient-variance studies, which sample many random
  circuits and can hit degenerate interferometers;
- version-pinned reproductions.

## Items to Send

### Medium — ComputationSpace.UNBUNCHED: zero-probability postselection returns an arbitrary value silently

- Type: bug
- What happened:
  - The case: input `|1,1⟩` on a balanced beam splitter (Hong–Ou–Mandel).
    The only collision-free outcome, `(1,1)`, has probability 0.
  - `MeasurementStrategy.probs(ComputationSpace.UNBUNCHED)` returns
    `[[1.0]]` with `dtype=torch.float64` and `[[0.0]]` with
    `dtype=torch.float32`. It gives no NaN, warning or error.
  - Neither output is a valid conditional distribution: the conditioning
    event is empty.
  - Away from the exact degeneracy, UNBUNCHED matches FOCK conditioned on
    collision-free outcomes exactly (max difference 0.0 at n = 3, m = 6,
    d = 3).
- Evidence:
  - Probe (repo root, merlinquantum 0.4.2):
    ```python
    import merlin as ML, perceval as pcvl, torch

    c = pcvl.Circuit(2) // pcvl.BS()
    for dt in (torch.float32, torch.float64):
        layer = ML.QuantumLayer(
            input_size=0,
            circuit=c,
            input_state=[1, 1],
            dtype=dt,
            measurement_strategy=ML.MeasurementStrategy.probs(
                ML.ComputationSpace.UNBUNCHED
            ),
        )
        print(dt, layer().tolist())
    # torch.float32 [[0.0]]
    # torch.float64 [[1.0]]
    # FOCK on the same layer: [[0.5, 0.0, 0.5]] for keys (2,0), (1,1), (0,2)
    ```
  - Reproduced 2026-12-10, and the same result with `BS()`, `BS.H()` and
    `BS(theta=π/2)`. First seen 2026-12-09 in float64 (`LOG.md`, "Phase 4
    photonic assessment").
  - UNBUNCHED = conditional FOCK test:
    `tests/test_photonic_merlin.py` (paper folder `cost_function_barren_plateaus`).
- Why it matters:
  - When the postselection success probability nears zero, users of
    postselected costs get a confident but meaningless probability. In our
    deep meshes it was as low as 0.04 at n = 8.
  - Gradient-variance studies sample thousands of random circuits and can
    land near such points.
  - The dtype dependence means float32 and float64 runs can disagree
    silently.
- Suggested action:
  - Return NaN, or raise or warn, when the postselected mass is below a
    tolerance.
  - Expose the postselection success probability (the normalisation) as
    an output or attribute, so users can monitor it.
  - Document the behaviour.

### Medium — Documentation / cookbook: no pattern for depth-limited meshes or threshold (click) marginals

- Type: missing documentation
- What happened:
  - The cookbook covers full interferometers and standard measurement
    strategies, but not two things this study needed:
    - **A depth-limited rectangular mesh.** We built it from Perceval
      `GenericInterferometer(m, fun_gen, shape=RECTANGLE, depth=d)`. The
      parameter naming and order had to be checked against Perceval unitary
      permanents.
    - **Per-mode threshold-detector click probabilities, computed exactly
      from a FOCK distribution.** We built them from masks over the layer's
      output keys.
- Evidence:
  - Implementation in `papers/cost_function_barren_plateaus/lib/photonic_merlin.py`.
  - Tests of the parameter order, the light cone and the closed forms are in
    `tests/test_photonic_merlin.py`.
  - Each output was checked against a Perceval permanent computation.
- Why it matters:
  - Locality (a light cone of ±d modes) and threshold detection are the
    natural photonic counterparts of shallow circuits and local
    observables. Any trainability study or local-cost model needs both.
  - Without a reference pattern, users must reverse-engineer Perceval's
    parameter ordering and MerLin's output-key ordering, which invites
    silent mistakes.
- Suggested action:
  - Add a cookbook recipe "depth-d mesh in a QuantumLayer" that shows the
    parameter order.
  - Add a helper or recipe for threshold-detector marginals and click
    statistics from a FOCK output. A
    `MeasurementStrategy`/detector option producing click marginals would
    be even better.

### Low — Packaging: `merlin.__version__` does not match the installed distribution

- Type: bug
- What happened: with `merlinquantum==0.4.2` installed,
  `merlin.__version__` is `"0.4.1"`.
- Evidence:
  ```bash
  python -c "import importlib.metadata as m, merlin; print(m.version('merlinquantum'), merlin.__version__)"
  # 0.4.2 0.4.1
  ```
  Reproduced 2026-12-09 and 2026-12-10.
- Why it matters: reproductions record the runtime version in their run
  metadata. A wrong `__version__` makes provenance ambiguous between
  releases.
- Suggested action: derive `__version__` from package metadata, or bump it
  in the release process.

### Low — FOCK computation space: memory limits gradient studies to about 8 photons

- Type: pain point
- What happened:
  - Exact FOCK forward and backward passes on a 2n-mode mesh are fast:
    about 3 ms at n = 5 and 100 ms at n = 8.
  - Memory is the limit. At n = 8 (Fock dimension 490 314) one circuit with
    gradients took 2–3.6 GB, and building the layer took about 7 s.
  - We had to cut the batch size from 200 to 10 and run 3 instead of
    4 parallel workers on a 16 GB machine.
  - n = 9 (dimension about 3–4 × 10^6) was out of reach.
- Evidence: `papers/cost_function_barren_plateaus/LOG.md`:
  - "Phase 4 photonic assessment" (timings);
  - amendments of 2026-12-09 (batch size, worker count);
  - "Phase 4 hardware-aware report" (scaling limit).
- Why it matters:
  - Barren-plateau and trainability studies need the largest reachable n
    to separate exponential from polynomial decay; with only n ≤ 8 the
    fits were less decisive than on qubits.
  - Threshold-detector costs only need marginals, not the full Fock vector.
- Suggested action: this is a possible improvement, and its feasibility is
  uncertain. Options:
  - a memory-lean path for costs that depend only on a few marginals;
  - documented guidance on memory scaling and batch sizing for FOCK with
    gradients.
