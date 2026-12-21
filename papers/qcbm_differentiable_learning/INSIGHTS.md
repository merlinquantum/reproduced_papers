# Insights: Differentiable Learning of Quantum Circuit Born Machine

Durable notes for future reproductions of generative quantum models, MMD training and dual-rail
photonic adaptations. Numbers are from this reproduction (3x3 Bars-and-Stripes, 9 qubits, 279
parameters; 10-qubit Gaussian mixture, 310 parameters).

## Implementation pitfalls

- **Kernel normalization decides the loss scale, not the dynamics.** Eq. 1's `1/c` and the reference
  code's plain sum differ by a constant factor (4 for four bandwidths). Adam, CMA-ES and L-BFGS-B are
  invariant to it (final-loss ratio exactly 4.03, same valid rate), so pick the variant consistent
  with the paper's stated magnitudes and record it; loss values quoted in the paper then match only
  under that choice.
- **Bit ordering.** Qubit 0 is the most significant bit; get this wrong and every Hamming-distance
  kernel and every valid-pattern mask is silently permuted. Check it against a dense reference.
- **Sampled loss is a V-statistic.** Replacing the output distribution by an N-sample histogram gives a
  plug-in loss biased by the diagonal terms; gradients from shifted circuits need independent samples
  per shifted circuit to stay unbiased.
- **KL with empty support.** KL(model || target) is enormous (1e2) whenever the model puts mass on
  invalid patterns; KL(target || model) is the usable direction and tracks MMD (Spearman 0.994).
- **Parameter shift costs `(2P + 1) N` measurements per step** (559000 N for 279 parameters); budget
  comparisons with gradient-free methods must count it.

## Optimizer and trainability behavior

- The 3x3 BAS landscape at depth 10 has many local minima. With random uniform initialization the typical
  valid rate is 0.64 to 0.80 for Adam and L-BFGS-B; only 17% to 27% of 30 L-BFGS-B starts reach loss
  below 1e-5 (best 6e-9). A paper's single good run can be a lucky basin; always report seed
  distributions and the fraction of starts reaching the published regime.
- Small problems (2x2, depth 4) converge to 1e-8; failing there would indicate a bug, so this is a
  cheap correctness check before blaming the landscape.
- Learning rate is not the cause of the gap (valid rate above 0.95 in 2 to 3 of 10 seeds for lr 0.01,
  0.03, 0.1). The Chow-Liu layout helps in the median (BAS MMD 6.5e-3 against 9.9e-3 for a random tree and
  1.4e-2 for nearest neighbor) but not beyond seed variance at 10 seeds.
- Depth helps until about 6 (valid rate 0.23 at d=1 to 0.94 at d=6), then plateaus with large spread.
- Gradient statistics are flat across 100 layers (max/min group std 1.149) and the variance of the sampled
  estimator falls as 1/N (log-log slope -1.08): no vanishing gradient at this size.
- Under sampling noise (N = 2000, 20000) tuned Adam and tuned CMA-ES are not separable at matched
  measurements; with exact gradients CMA-ES was better in an untuned comparison. Both tuned winners sat at the
  edge of their grids (lr 0.1, sigma0 1.0), so wider grids are the first thing to try.

## Baseline fairness concerns

- A tuned RBM with the same parameter count (trained by exact likelihood in about 2 s) reaches BAS valid
  rate 0.999 and MMD 2e-5 against 0.75 to 0.81 and 5e-3 to 9e-3 for the circuits; on the Gaussian
  mixture its test MMD is about half the circuit's (3.5e-4 against 6.9e-4). The comparison is a capability
  comparison: the RBM sees the full distribution through the likelihood, the circuits only the MMD signal.
- Independent marginals equal the uniform sampler on BAS (the pattern distribution is symmetric), so
  they are a floor, not an informative baseline there.
- Tune baselines on seeds disjoint from the evaluation seeds, and tune every parameter-matched size
  separately.

## Photonic translation considerations

- A qubit generative model maps to a dual-rail circuit: one photon per mode pair, a trainable
  interferometer on all modes, `ComputationSpace.DUAL_RAIL` readout. Parameter count 306 for 9 qubits and
  380 for 10 are close to the qubit circuits' 279 and 310, so parameter-matched baselines are possible.
- CNOT layouts and parameter-shift rules do not carry over; the finite-N gradient was a sampled histogram
  times the exact simulator Jacobian (simulator only).
- Post-selection is the hidden cost: success probability about 1.3% at random initialization and 0.1% to
  1% after training, because the loss does not constrain it. A loss term or an encoding that keeps
  probability inside the code space is the natural next experiment.
- More stacked interferometers raised the valid rate (0.78, 0.86, 0.91 for 1, 2, 3 layers) but also the
  parameter count; compare against matched baselines before reading it as expressivity.

## Useful MerLin patterns

- `CircuitBuilder(2n)` plus `add_entangling_layer()` and `MeasurementStrategy.probs(ComputationSpace.DUAL_RAIL)`
  gives the bit-string distribution directly; `layer.output_keys` confirms the mapping (qubit 0 first,
  bit 1 means the photon in the second mode of the pair).
- Evaluate a layer at an externally supplied parameter vector by writing into `layer.parameters()` inside
  a custom `torch.autograd.Function`; `torch.func.functional_call` does not reach the layer's parameters.
- Pass `dtype=torch.float64` to `QuantumLayer` for double-precision training.
- The post-selection probability is obtained from a second `UNBUNCHED` layer with copied parameters,
  summing the outcomes with one photon per pair.

## Scaling limitations

- Simulation cost: a 9-pair dual-rail forward and backward pass takes about 0.05 s (48620 Fock outcomes);
  a qubit statevector step takes 0.01 s with autograd and 0.24 s with parameter shift.
- Matched-budget sampled runs cost about 8 to 10 minutes each; SPSA at the matched budget would need
  279500 steps (about 33 minutes and 60 MB of logs per run), so it was run at 10% only.

## Negative results

- Adam over CMA-ES under sampling noise: not supported once both are tuned.
- Circuit expressivity per parameter against a classical RBM: not supported; the RBM is better.
- Chow-Liu layout against random layouts: not supported at 10 seeds (numerical lead only).
- The paper's Bars-and-Stripes valid rates (88.6% to 99.9%) are not typical; the mixture's starting loss
  (9.6e-2) is not reproduced, probably because the initialization is unstated.

## Debugging heuristics

- Verify a gradient estimator against both autograd and a central finite difference before any training.
- Test the loss-scale invariance of optimizers directly (a short sweep with two normalizations).
- When a result is far below the paper, first separate "bug" from "landscape": check small instances,
  compare to a reference circuit, then measure the fraction of initializations reaching the published value.
- Check that a supposedly parameter-dependent output actually changes when the parameters change.
- Validate analytic baselines (no training loop) without a training-events requirement in the log checker.

## Metric ambiguities

- Valid rate is computed exactly from the output distribution, not from samples.
- Squared MMD is reported to the whole target for BAS (no held-out split) and to a validation and a test
  histogram for the mixture; the two are not comparable across datasets.
- Loss values depend on the kernel normalization (see above); compare ratios or valid rates across papers.

## Future investigation directions

- A pre-registered initialization sweep (small-angle versus uniform) on both datasets.
- A post-selection-aware loss for the dual-rail circuit, and a noisy-photon (indistinguishability, loss)
  study with the baseline run under the same noise.
- Wider tuning grids for Adam and CMA-ES under noise, with more tuning seeds.
- A parameter-matched stacked-interferometer comparison to separate expressivity from parameter count.
