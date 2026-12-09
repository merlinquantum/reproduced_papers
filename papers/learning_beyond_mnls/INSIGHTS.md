# Insights — Learning Beyond Minimum Norm Least Square (arXiv:2411.04940)

Durable observations for future reproductions of Fourier-model, dequantisation and photonic-Fourier papers.

## Scientific results worth reusing

- **p counting.** E||beta_Q||^2 = p/(N+1) is exact when p is the full spectrum size, counting the complex
  basis and including zero. The paper's proofs use other counts (N(N-1)/2, 3^n - 1). Compute coefficients
  exactly and report under several conventions before trusting any prefactor.
- **The MNLS norm is O(sqrt M), not O(M).** With labels of size O(1) and lambda_min(K) > 1/2,
  ||beta_MNLS|| <= sqrt(2M) held in every draw. The stated O(M) bound is loose, so the "quantum norm must
  exceed MNLS" separation is easier to meet than the paper implies.
- **Re-uploading prefactor.** Eq. H5 overshoots by N^2/(N^2-1) at small N; p/(N+1) is the exact mean.
- **Prop. 1 under shots.** The norm estimator sqrt(p (2 E f^2 - E[f]^2)) is unbiased only for exact f. With S
  shots it is biased upward by about sqrt(1 + 2p(1 - E f^2)/(S ||beta||^2)) - 1, up to 14% at n = 5, S = 100.
- **Thm. 8 / E34 needs ||phi(x)|| <= 1.** With a constant feature 1/sqrt(p) (needed whenever Tr O != 0, as
  in photonic models), ||phi(x)||^2 = (p+1)/p. The Cauchy-Schwarz bound then carries sqrt((p+1)/p): 1.155
  at p = 3. Small-p checks fail by up to that factor.
- **Discrete-log Var = 1/4** corresponds to the projector (1+Z)/2. With +-1 labels it is 1.

## "Beyond MNLS" is not a quantum effect by itself

- Any non-linear parameterisation or adaptive optimiser leaves MNLS. Classical Adam on the same linear
  features ended a median 0.74 (rel. distance) from MNLS. Only GD/momentum from zero and KRR converge to it.
- Interpolating VQCs (E11) and photonic models (P11) ended 0.5-3.8 rel. distance from MNLS (VQC 0.61-3.48, photonic 0.54-3.83) with a larger norm.
  They were almost never closer to the true beta* (1/39 and 0/12 fits) and generalised worse than MNLS on
  dense random targets: regime (c) of the paper's Fig. 2.
- A fair control for this claim is MNLS, ridge-CV and RF on the **same feature map and data**. Matching
  parameter counts is not the relevant axis, because the claim concerns location in weight space.

## Trainability

- Interpolation is the bottleneck. At lr 0.01 with Adam and 20000 steps, only shallow cases interpolate:
  - VQC: depth 4, ternary n <= 3, Pauli n = 4;
  - photonic: <= 3 photons in <= 5 modes, and not in all repetitions.

  A "leaves MNLS" rule that needs every seed to interpolate is therefore often not evaluable. Budget for lr
  tuning on training loss, or for longer runs, from the start.
- Small and uniform inits often converge to the same solution in small circuits. That points to a limited
  reachable set; check the readout before calling it a capacity limit (below).

## Photonic translation

- **A readout linear in occupations is single-photon interference.** For a Fock input,
  <n_j> = sum_i s_i |V_ji|^2. Any observable built from <n_j> therefore has:
  - only the single-photon phase differences in its spectrum (6 of 45 frequencies for 3 photons in 4 modes;
    435 of 3186 for 2 photons in 30 modes);
  - a bounded range: (2 n_0 - n)/n <= 2/n - 1.

  Simulating in Fock space with PNR does not by itself make a model multiphoton.
- **Use a nonlinear PNR observable.** The parity (-1)^{n_0}, read from `probs(FOCK)`, reaches every Fock
  frequency and takes both signs. Switching to it took trained models from 0/50 to 12/50 interpolating, with
  a lower train MSE in 49/50 paired fits.
- **Pre-flight check for any photonic Fourier adaptation:**
  1. compare the model's frequency support with the feature map the analysis assumes;
  2. compare against a single-particle formula.

  Both are second-scale NumPy checks (`utils/check_single_particle_readout.py`).
- **Haar U(m) vs 2-design.** With parity, random linear-optical models match the 2-design mean square to
  within 10% for N <= 126, and concentrate at about the 2-design rate. Variance exceeds the 2-design value
  only once modes clearly outnumber photons (1.6-2.0x at n = 4, m = 6).
- **Exponential encoding** w_k = (n+1)^k is the photonic analogue of the ternary encoding. Its spectrum has
  gaps from m = 4, so use the exact Fock spectrum as the feature map, not a contiguous range.

## Useful MerLin patterns

- `QuantumLayer(circuit=pcvl.Circuit, input_parameters=["px"], trainable_parameters=["theta"], input_state,
  measurement_strategy=MeasurementStrategy.probs(computation_space=ComputationSpace.FOCK), dtype=float64)`
  matched a permanent-based reference to about 2e-15.
- Map `probs` outcomes to occupations through `layer.output_keys`, never by position. Check that the count
  equals C(m+n-1, n).
- `pcvl.GenericInterferometer` (rectangular MZI) gives 2 m(m-1) phases for two meshes. CPU cost was about
  0.73 s per Adam step at n = 2, m = 30 (float64); estimate 20000-step budgets before planning many-mode
  sweeps.

## Methodology that paid off

- Predeclared numeric pass rules for theorems, with validity checks on the control arm. A Haar U(N)
  control that misses its own exact prediction (9/12) flags an under-covering CI, not a failed law.
- Keyed random streams per (case, repetition). These make runs identical across machines and let a model
  change (readout) be evaluated as a paired comparison on identical data.
- A train-MSE / Var(y) ratio distinguishes "slow" from "no better than predicting the mean". It is a
  cheap diagnostic for non-interpolating fits.

## Open directions

- Tune the lr or extend the step budget so that whole P11 groups interpolate, which would make C11 testable
  for photonic models.
- Structured (non-random) photonic models with a large useful norm: the Thm. 6 regime, which the paper
  describes but gives no circuit for.
- Save trained beta_Q, so that Thm. 8 margins can be verified exactly.
