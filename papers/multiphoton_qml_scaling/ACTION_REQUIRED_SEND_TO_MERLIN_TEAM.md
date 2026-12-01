# Action Required: Send to MerLin Team

## Summary

MerLin reproduced a published linear-optics model: embeddings agreed to 1e-12 at
initialization, and 100-seed trained loss distributions showed no significant
difference (individual seeds drift by up to 0.003 through round-off). The integration has three
behaviours that are easy to get wrong and that the documentation does not make clear:

- **(High)** `QuantumLayer` binds input parameters in the order they first appear in
  the circuit, not by name. Feeding features in name order gives a silently wrong
  model.
- **(Medium)** Parameters sharing a name prefix are merged into one tensor ordered by
  name, so unpadded indices scramble the circuit order.
- **(Medium)** With a noise model, `output_keys` include lost-photon patterns, so
  n-photon post-selection must be done by the user.

**(Low)** There is also a request for a cookbook recipe: wrapping an existing Perceval
circuit, as needed to reproduce photonic papers.

## Context

**Paper.** Wang et al., "A scalable advantage in multi-photon quantum machine learning"
(arXiv 2511.21951). It trains a 6-mode MZI mesh with n = 1..5 photons for vowel metric
learning.

**What we built in MerLin.** The authors' circuit was rewritten as a
`perceval.Circuit` and wrapped in `merlin.QuantumLayer(circuit=..., trainable_parameters,
input_parameters, ...)`:
- The port used `ComputationSpace.UNBUNCHED` with threshold detection.
- A distinguishability study used `ComputationSpace.FOCK` with
  `perceval.NoiseModel(indistinguishability=...)`.

**Environment.** `merlinquantum 0.5.0.dev0`, editable install of a development fork at
commit `0b5ec1c`; Perceval 1.2.4; torch 2.12.1; macOS arm64, CPU. The items have not
been re-checked on the current PyPI release.

**Why it matters.** Photonic-paper reproductions bring their own circuits and pass
features to named phases. The first item silently gives a different model, with no
error.

## Items to Send

### High — QuantumLayer: input parameters are bound by circuit-appearance order, not by name

- **Type:** API confusion (possible bug, depending on intended semantics).
- **What happened:**
  - The circuit has 12 data phases named `x00..x11`, split across 6 MZIs. Each MZI
    takes an external and an internal phase, so name order and circuit order differ.
  - Passing a `(B, 12)` tensor whose column j corresponds to `x{j}` produced embeddings
    that differed from the reference model by 0.51 (unit-norm embeddings). There was
    no warning.
  - Reordering the columns into the order the parameters first appear in the circuit
    gave 3e-16.
- **Evidence:**
  - `papers/multiphoton_qml_scaling/lib/metric_learning_merlin.py`: the `INPUT_ORDER`
    constant and the module docstring.
  - `LOG.md`, "Phase 04 MerLin Record", finding (ii).
  - `tests/test_merlin.py`: MerLin vs the original simulator, embeddings equal to 1e-12
    for n = 1..5 with `INPUT_ORDER` applied.
  - Prototype check, 2026-11-24: name order gave a 0.51 error; appearance order gave
    3e-16.
- **Why it matters:** anyone porting a circuit with named input phases will assume
  name binding. The resulting model trains and gives plausible but wrong numbers, so
  the mistake is hard to notice.
- **Suggested action:** one of the following.
  - Bind input tensors by parameter name, for example by accepting a dict or exposing
    `layer.input_parameter_names` in binding order.
  - Raise a warning when the appearance order and the sorted name order differ.
  - At least, document the binding rule in the `QuantumLayer` docstring and the
    cookbook.

### Medium — QuantumLayer: trainable parameters with a shared prefix are merged and ordered by name

- **Type:** missing documentation.
- **What happened:**
  - Trainable phases named with a common prefix (`mt0`, `mt1`, ..., `mt14`) become one
    tensor attribute (`layer.mt`), ordered by name.
  - We zero-padded the indices (`mt00`..`mt14`) so the two orders agree, and did not
    test unpadded names. If the sort is lexicographic, unpadded names would give
    `mt1, mt10, ..., mt2`, and copying reference weights into the tensor would assign
    them to the wrong phases. The behaviour of unpadded names is unverified.
- **Evidence:**
  - `lib/metric_learning_merlin.py`: the `build_circuit` docstring ("Indices are
    zero-padded so circuit order and name order agree") and the weight copies into
    `self.layer.tt` etc.
  - `LOG.md`, "Phase 04 MerLin Record", finding (i).
- **Why it matters:** loading a known initialization or pretrained phases is common
  when validating a port. A wrong mapping makes the validation fail for a reason
  unrelated to the physics.
- **Suggested action:**
  - Document the prefix-grouping rule and its ordering.
  - Expose a mapping from tensor index to Perceval parameter name, for example
    `layer.parameter_names(prefix)`.

### Medium — Noise models: output_keys include lost-photon outcomes; n-photon post-selection is left to the user

- **Type:** missing documentation.
- **What happened:**
  - With `noise=perceval.NoiseModel(indistinguishability=...)` in the FOCK space, the
    output distribution includes outcomes with fewer than n detected photons.
  - To reproduce coincidence post-selection (all n photons in distinct modes), we
    filtered `layer.output_keys` by hand: total photon number n and at most one photon
    per mode.
  - We also checked that a uniform transmittance leaves this post-selected
    distribution unchanged.
- **Evidence:**
  - `lib/metric_learning_merlin.py`: the filter over `self.layer.output_keys`, with a
    count check against `C(6, n)`.
  - `tests/test_merlin.py`: FOCK + indistinguishability 1.0 equals UNBUNCHED;
    indistinguishability 0 follows the classical `|U|^2` permanent formula; uniform
    loss leaves the post-selected distribution unchanged.
  - `LOG.md`, "Phase 04 MerLin Record", finding (iii).
- **Why it matters:** hardware-aware studies nearly always post-select on coincidences.
  Without documentation, users may normalise over the wrong outcome set and
  misreport noisy performance.
- **Suggested action:**
  - Document which outcomes appear under each noise setting.
  - Consider a built-in option, such as a measurement strategy that post-selects
    n-photon (and optionally collision-free) coincidences and renormalises.

### Low — Cookbook: no recipe for wrapping an existing Perceval circuit

- **Type:** improvement (documentation).
- **What happened:** the cookbook steers users to `CircuitBuilder`
  (`add_entangling_layer`, `add_angle_encoding`). That cannot express a paper's own MZI
  layout or parameter count, which a faithful reproduction must keep. The
  `QuantumLayer(circuit=pcvl.Circuit, ...)` path worked well but had to be discovered
  from `inspect.signature`.
- **Evidence:** `LOG.md`, "Phase 04 MerLin Record", mapping 2 (the `CircuitBuilder`
  route was rejected for this reason).
- **Why it matters:** reproductions of photonic papers usually start from a given
  circuit. A short recipe would save the probing that led to the three items above.
- **Suggested action:** add a cookbook section covering:
  - a custom `pcvl.Circuit` with named trainable and input parameters;
  - how inputs and trainables are bound;
  - how to read `output_keys`;
  - a validation pattern against a reference simulator.
