# Action Required: Send to MerLin Team

## Summary

MerLin's Fock-space simulation was exact in this reproduction. `QuantumLayer` matched an independent
permanent-based reference to about 2e-15, with identical float64 results on two machines. There are three
usability items:

1. The documentation should warn that `mode_expectations` on a Fock input carries only single-photon
   information. Any readout linear in <n_j> loses all multiphoton interference. This cost us two full
   experiment runs.
2. Diagonal Fock observables (parity, number projectors) must currently be assembled by hand from
   `probs(FOCK)` and `layer.output_keys`. A helper would remove an easy-to-get-wrong step.
3. CPU training is slow at moderate size: about 0.73 s per Adam step for 2 photons in 30 modes. This is an
   observation; the cause is not profiled.

## Context

The paper is arXiv:2411.04940, "When Quantum and Classical Models Disagree: Learning Beyond Minimum Norm Least
Square". It treats quantum models as linear models over an integer Fourier spectrum.

The MerLin adaptation is the photonic Fourier model f(x) = <psi| U1^dag S(x)^dag U2^dag O U2 S(x) U1 |psi>:
- n = 2-4 photons in m = 3-6 modes, one photon per input mode;
- phase-shifter encoding;
- Haar or trainable MZI interferometers;
- PNR readout in `ComputationSpace.FOCK`;
- MerLin 0.4.1 (merlinquantum 0.4.2), float64, CPU.

The analysis needs the model's output to reach the full Fock spectrum {lambda(s) - lambda(t)} of the
encoding. The choice of measurement strategy and observable therefore decides whether the photonic model
is genuinely multiphoton.

## Items to Send

### Medium — Documentation / MeasurementStrategy.mode_expectations: warn that linear occupation readouts are single-photon interference

- Type: missing documentation
- What happened:
  - Our first readout was O = (2 n_0 - n)/n, built from `MeasurementStrategy.mode_expectations(computation_space=FOCK)`.
  - For any Fock input |s> and linear-optical unitary V, <n_j> = sum_i |V_ji|^2 s_i. No permanent of more
    than one row enters.
  - So the model was a single-photon interferometer with an offset:
    - its spectrum held only the single-photon phase differences (6 of 45 frequencies for 3 photons in
      4 modes; 435 of 3186 for 2 photons in 30 modes);
    - its output was bounded by f <= 2/n - 1.
  - None of this is a MerLin defect: the simulation was exact. But nothing in the API or cookbook signals
    that a Fock-space simulation with PNR readout can still discard all multiphoton information.
- Evidence:
  - `papers/learning_beyond_mnls/utils/check_single_particle_readout.py` writes
    `results/single_particle_readout_check.json`. The permanent-based Fock value equals the single-particle
    formula to <= 8e-15 in 6/6 cases, and every frequency present is a single-photon difference.
  - The regression test `tests/test_photonic.py::test_mean_n0_readout_is_single_photon_and_parity_is_not`
    passes on MerLin 0.4.1.
  - Effect on training: 0/50 trained models interpolated with the <n_0> readout. With parity read from
    `probs(FOCK)` it was 12/50, with a lower train MSE in 49/50 pairs on identical data
    (`results/p11_paired_parity_vs_mean_n0.json`).
- Why it matters:
  - Photonic adaptations often reach for `mode_expectations` as the natural PNR readout.
  - Any observable linear in the occupations (mean photon number, weighted sums of <n_j>) gives a model
    that classical single-particle simulation reproduces exactly. That undermines claims of photonic or
    multiphoton expressivity.
- Suggested action:
  - Add a note next to `mode_expectations` in the docs and cookbook. For Fock inputs, expectations of
    occupation numbers are single-photon quantities. Multiphoton interference needs nonlinear functions of
    the outcome distribution, such as `probs`, parity, coincidences or correlators like <n_i n_j>.
  - Optionally add a short example contrasting the two readouts.

### Low — MeasurementStrategy.probs / QuantumLayer.output_keys: helper for diagonal Fock observables

- Type: improvement
- What happened:
  - To read O = (-1)^{n_0}, we take `probs(computation_space=FOCK)` and weight each outcome. The outcome
    order is available only through `layer.output_keys`, so the model maps every key to its occupation
    tuple and checks that the outcome count equals C(m+n-1, n).
  - See `papers/learning_beyond_mnls/lib/photonic_merlin.py`, `PhotonicFourierModel.__init__`, the
    `parity_n0` branch.
- Evidence:
  - The MerLin parity readout matches the permanent-based reference to <= 2.1e-15 over 12 random
    configurations (`results/phase4_summary_parity_p5.md`) when mapped through `output_keys`.
  - Mapping by position was never tried. The risk is a silent mis-weighting, not an observed failure.
- Why it matters:
  - Parity, number projectors, coincidence windows and other diagonal Fock observables are common PNR
    readouts.
  - Hand-assembling them couples user code to outcome ordering, and an ordering mistake gives a plausible
    but wrong model without any error.
- Suggested action: provide a measurement strategy or helper that takes a function of the occupation tuple,
  or a weight vector keyed by occupation, and returns its expectation. An example: a "diagonal observable"
  strategy built on `probs(FOCK)`.

### Low — QuantumLayer training performance: about 0.73 s per Adam step on CPU at n = 2, m = 30 (observation)

- Type: other (performance observation; cause not profiled)
- What happened:
  - Setup: trainable model with two rectangular MZI meshes (`pcvl.GenericInterferometer`, 1740 phases),
    Golomb phase encoding, 2 photons, 30 modes, `probs`/`mode_expectations` in FOCK, float64, batch of 20
    training points.
  - Adam took about 0.73 s per step on the CPU of an L4 machine: 200 steps in 147 s.
  - At 20000 steps that is about 4 h per fit, which made a planned many-modes study infeasible.
- Evidence:
  - Timing probe `configs/p11_photonic_vs_mnls_many_modes_timing.json`, run
    `outdir/run_20261208-174349/`, `--device cpu`.
  - The Fock dimension is C(31, 2) = 465. GPU execution was not measured. The probe used the mean_n0
    readout (`mode_expectations`).
- Why it matters: a Fock space of 465 states is small. If most of the 0.73 s is circuit-unitary
  construction or autograd overhead rather than the Fock evaluation, users scaling MZI meshes to tens of
  modes will hit it early.
- Suggested action:
  - Uncertain; profiling is needed before any conclusion.
  - If useful, benchmark a 30-mode `GenericInterferometer` training step on CPU and GPU in float64 and
    float32, and document the expected cost per step versus m and n.
