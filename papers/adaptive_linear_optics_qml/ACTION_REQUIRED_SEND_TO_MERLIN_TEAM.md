# Action Required: Send to MerLin Team

## Summary

`merlin.FeedForwardBlock` (MerLin 0.4.1, Perceval 1.3.1) has two confirmed
defects in multi-stage feed-forward:

1. **High, silent wrong results.** A conditional circuit keyed on outcomes
   from *earlier* stages is never selected. MerLin silently applies the
   provider's all-zero default configuration instead, so probabilities are
   wrong by up to about 0.1. Perceval's own simulator handles the same
   experiment correctly.
2. **Medium, spurious error.** `ValueError: Cannot place N photons into M modes`
   is raised whenever a branch can carry more photons than it has remaining
   modes, which is a valid Fock-space situation.

When each stage is keyed only on its own detector and n <= m - k,
`FeedForwardBlock` is exact (1e-15 vs an independent simulator on 175
instances). Three low-priority items follow: a missing cookbook pattern, a
version-string mismatch, and `output_keys` being unavailable before
`forward()`.

## Context

The reproduction concerns *Quantum machine learning with adaptive linear
optics* (Chabaud, Markham, Sohbi, Quantum 5, 496, 2021; arXiv:2102.04579).
The paper's device is a Boson Sampling interferometer:

- the first k modes are measured with photon-number-resolving detectors, one
  after another;
- the interferometer applied after measuring mode j may depend on **all**
  outcomes so far, `U_j(p_1, ..., p_j)` (Eq. 13).

This is exactly what `FeedForwardBlock` + `pcvl.FFCircuitProvider` is meant to
express. MerLin was used in Phase 4 to simulate the device, and the results
were compared with an independent permanent-free Fock-space simulator and with
Perceval. Any MerLin user building multi-stage adaptive or feed-forward
photonic circuits (adaptive linear optics, measurement-based schemes,
KLM-style gadgets, QCNN pooling with feed-forward) can hit item 1 without
noticing, because no error or warning is raised.

Reproduction folder: `papers/adaptive_linear_optics_qml/` in the
`reproduced_papers` repository. Both defects are pinned by tests in
`tests/test_adaptive_merlin.py`. Those tests will fail, as a signal, once
MerLin changes behaviour.

## Items to Send

### High — FeedForwardBlock: conditional circuits keyed on earlier stages' outcomes are silently replaced by the default

- Type: bug (confirmed).
- What happened:
  - **Setup.** A two-stage experiment: U_0; a PNR detector on mode 0; a
    provider; a PNR detector on mode 1; then
    `pcvl.FFCircuitProvider(2, 0, default)` whose configurations are keyed by
    the full prefix `[p_1, p_2]`, added at mode 0.
  - **What MerLin does.** It simulates this as if every prefix used the
    configuration for `(0, 0)`.
  - **What Perceval does.** `pcvl.Processor("SLOS", experiment)` on the
    identical experiment gives the correct distribution.
  - **Scope.** Same behaviour at k = 3: every stage >= 2 uses the all-zero
    prefix configuration.
- Evidence:
  - Max abs difference in joint output probabilities, (m, n, k) = (5, 3, 2),
    Haar unitaries:
    - MerLin vs independent oracle: **0.103**.
    - Perceval SLOS vs oracle: **2.6e-16**.
    - MerLin vs oracle with U_2 replaced by U_2(0, 0) for every prefix:
      **1.8e-16**.
  - k = 3, (6, 3, 3), seeds 3 / 7 / 19:
    - MerLin vs correct oracle: 0.099 / 0.095 / 0.048.
    - MerLin vs "all stages >= 2 use the zero prefix" oracle: 1.6e-16 /
      8.3e-17 / 4.9e-17.
  - Likely cause (source reading, `merlin/algorithms/feed_forward.py`, 0.4.1):
    - `_build_stage_runtime` keeps only the detectors of the *current* stage
      in `runtime.measured_modes`, and `_reduce_measurement_values` builds the
      lookup key from those modes only.
    - So a provider configured on m > 1 measured modes never gets an exact key
      match.
    - `_select_conditional_layer` then silently falls back to
      `conditional_default_key` (all zeros), or to the first configuration.
  - Pinned test:
    `tests/test_adaptive_merlin.py::test_pin_merlin_bug_full_prefix_provider_falls_back_to_default`.
    It asserts Perceval matches the oracle (< 1e-10), MerLin deviates
    (> 1e-3), and MerLin equals the all-zero-fallback oracle (< 1e-10).
  - Environment: merlinquantum 0.4.2 wheel (`merlin.__version__` reports
    0.4.1), perceval-quandela 1.3.1, torch 2.12.1, Python 3.12.16, macOS
    (Apple M3), float64.
- Why it matters:
  - Results are wrong with no error or warning.
  - Any adaptive scheme whose later operations depend on more than the
    immediately preceding measurement is mis-simulated. Users comparing
    against the paper's general model would get wrong probabilities and
    kernels.
  - In this reproduction it restricted the MerLin adaptation to "U_j depends
    on p_j only".
- Suggested action:
  - Build the conditional key from the provider's own measured modes. Those
    are `provider.m` modes ending at the provider's position, including
    detectors from earlier stages. Use the branch's accumulated
    `measurement_key`, not the current stage's detectors.
  - Until fixed, raise an error (or at least warn) when a provider's key
    length differs from the number of detectors in its stage, or when no
    configuration matches a reachable outcome. Never fall back silently.
  - Add a regression test against `pcvl.Processor("SLOS", experiment)` on a
    two-stage prefix-keyed experiment.

### Medium — FeedForwardBlock: "Cannot place N photons into M modes" when a branch has more photons than remaining modes

- Type: bug (probable; the trigger is confirmed, the root-cause reading is
  partial).
- What happened:
  - **Setup.** Stages keyed on their own detector only: per stage,
    `FFCircuitProvider(1, 0, ...)` with configurations `[0]..[n]`.
  - **Failure.** `FeedForwardBlock(...)()` raises whenever n > m - k, for
    example (m, n, k) = (6, 4, 3) or (7, 4, 4).
  - **Trigger.** A branch with no photons detected adaptively carries 4
    photons into the last 3 modes, which is valid in FOCK space.
  - **Same experiments with n <= m - k:** exact.
- Evidence:
  - Traceback (0.4.1):
    - `FeedForwardBlock.forward` → `_propagate_future_stage` →
      `_apply_conditional_layer` → `_select_conditional_layer` →
      `QuantumLayer.__init__` (`layer.py:281`).
    - → `layer_utils.prepare_input_state` (`:590`) → `core/state.py:102
      generate_state` → `core/state.py:115 _generate_occupation`.
    - → `ValueError: Cannot place 4 photons into 3 modes.`
  - The conditional layer seems to request a placeholder input state with
    `n_photons > n_modes` from `generate_state`, which only accepts
    `n_photons <= n_modes`, although the layer is subsequently driven by
    branch amplitudes.
  - Pinned test:
    `tests/test_adaptive_merlin.py::test_pin_merlin_bug_more_photons_than_remaining_modes`.
- Why it matters:
  - It forbids physically valid bunched configurations in FOCK space, the
    only space `FeedForwardBlock` supports.
  - Adaptive schemes with many photons and few remaining modes are exactly
    the regime the paper flags as interesting ("many photons concentrated on
    the adaptive measurements").
- Suggested action: when building amplitude-driven conditional layers, do not
  generate a default occupation (or allow bunched default states in FOCK
  space), and add a test with n > m - k.

### Low — Documentation: no feed-forward / adaptive-measurement pattern in the cookbook or examples

- Type: missing documentation.
- What happened: the MerLin quick cookbook (targeting 0.4.1) and the
  canonical patterns cover encodings, partial measurement and kernels, but not
  `FeedForwardBlock`. Building the adaptive device took reading
  `feed_forward.py` and another reproduction's code
  (`papers/power_of_QNN/lib/feedforward_merlin.py`, single stage only).
- Evidence:
  - `FeedForwardBlock` docstring (via `inspect.getdoc`): it documents
    FOCK-only support, noise-free experiments and the `amplitudes()` tuple
    format.
  - It does not say how provider keys relate to detectors across stages,
    which is the subject of the High item.
- Why it matters: multi-stage feed-forward is the natural MerLin entry point
  for adaptive linear optics and measurement-based schemes.
- Suggested action: add a short pattern showing:
  - one PNR detector and one `FFCircuitProvider` per stage;
  - the `probs()` and `amplitudes()` outputs, and how to map `amplitudes()`
    onto branch states;
  - the current keying limitation, until the High item is fixed.

### Low — Packaging: `merlin.__version__` disagrees with the installed distribution version

- Type: bug (minor).
- What happened: after `pip install merlinquantum==0.4.2`,
  `pip show merlinquantum` reports `Version: 0.4.2`, while
  `merlin.__version__` (hard-coded at `merlin/__init__.py:81`) reports
  `0.4.1`. The same mismatch appears in a second conda environment on the
  same machine (pip list: 0.4.2; module: 0.4.1).
- Evidence: `pip show merlinquantum`, and
  `python -c "import merlin; print(merlin.__version__)"`.
- Why it matters: provenance records log `merlin.__version__`, and the shared
  runtime prints "MerLin version 0.4.1". Runs are attributed to the wrong
  release.
- Suggested action: derive `__version__` from
  `importlib.metadata.version("merlinquantum")`, or bump it with each release.

### Low — FeedForwardBlock: `output_keys` raises before the first `forward()`

- Type: API confusion.
- What happened: accessing `block.output_keys` before calling the block
  raises `RuntimeError: FeedForwardBlock output keys are undefined until
  forward() is executed.` A natural idiom such as
  `zip(block.output_keys, block()[0])` fails because of evaluation order.
- Evidence: observed during Phase 4 prototyping (`feed_forward.py:968`).
- Why it matters: minor friction. The key set is fully determined by the
  experiment and the input photon number.
- Suggested action: compute `output_keys` at construction, or document the
  ordering requirement in the docstring.
