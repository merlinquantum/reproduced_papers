# Insights: Cost Function Dependent Barren Plateaus (Cerezo et al. 2021)

These are reusable lessons for future reproductions of trainability,
barren-plateau or variational-circuit papers. Evidence and numbers are in
[README.md](README.md) and the notebook.

## Scientific findings worth reusing

- **Numerical tests of the theorems.** The paper proves Theorems 1–2 but never
  simulates them. Sampling the gradient variance on Haar U(4) blocks
  (m = 2, n ≤ 40, L ≤ 4) gives the bounds a direct numerical test:
  - all 176 points respect F_n and G_n;
  - the global variance decays about 10^(−0.55 n), steeper than the bound's
    −0.39;
  - the local variance decays as n^−2.0 to n^−2.3.

  For theory papers, plan this kind of extension in Phase 1. Here it carried
  the primary claims.
- **Beyond 2-designs.** The global/local contrast also holds on the paper's
  non-2-design RY–CZ autoencoder ansatz: global about 10^(−0.63 n_B), local
  about n_B^−2. The variance mechanism behind Fig. 5 can be checked directly
  instead of inferred from training curves.
- **Deep control.** At L = n both costs decay exponentially (local slope
  −0.27 per qubit), as the paper predicts. Include a deep control whenever a
  "shallow-only" claim is tested.
- **Structural local minimum in the autoencoder.** Some runs stall at
  C_G' ≈ 0.34, C_L' ≈ 1/(3 n_B), where the weight-1/3 input state is left
  uncompressed. It affects both costs at small n_B and 5/9 seeds at L = 2 in
  Fig. 6. It is not a barren plateau; count such runs separately.

## Photonic translation

- **A natural mapping.** n photons in 2n modes through a depth-d rectangular
  Mach–Zehnder mesh:
  - global cost = 1 − P(target Fock pattern);
  - local cost = 1 − mean click probability on the target modes, with
    threshold detection.

  Faithfulness C_L ≤ C_G ≤ n·C_L holds exactly. At d = 1 the costs equal the
  paper's warm-up product ansatz, which gives closed forms
  ((1/8)(3/8)^(n−1) and 1/(8n²)) to validate the photonic pipeline. Use
  such exact-correspondence limits as known-answer tests.
- **Shallow contrast carries over.** At d = 1, 2, 4 the global variance
  decays exponentially per photon and the local variance polynomially,
  in both FOCK and UNBUNCHED.
- **Negative result, deep meshes.** On the universal mesh (d = 2n) the local
  click cost stays polynomial (n^−3.85) up to n = 8, unlike qubits. A
  plausible reason is that a linear-optical mesh acts on the modes only
  through U(m), so a one-mode marginal need not concentrate exponentially.
  This is untested, and n ≤ 8 makes the fit less decisive.
- **Trap of the photonic local cost.**
  - **Where it sits:** at C_L = 1/n, with one target mode empty, there is a
    degenerate critical point. Hessian eigenvalues run from about −1e-4 to
    +0.3, and the escape direction is flatter than shot noise at 1e5 shots.
  - **Shallow meshes:** at d = 2 it masks the trained-fraction contrast.
    Training fractions are then not a clean trainability measure; the shots
    needed to reach a moderate cost (C ≤ 0.1) separated global and local
    cleanly.
  - **Deeper meshes:** the trap mostly disappears from d ≥ 6.
- **Depth hurts training more than variance predicts.** From d = 2 to
  d = 12, shots to train grew about ×100 while the local variance fell only
  about ×6.
- **Computation space choice.** FOCK with exact threshold marginals is the
  honest primary choice for postselection-sensitive costs. UNBUNCHED
  renormalises away the collision-free probability (0.04 at d = 2n, n = 8),
  which softens the apparent global decay.

## Optimizer and trainability behaviour

- **Unstated optimizer details matter.** The inner solver, plateau rule and
  termination rule set absolute iteration and shot counts. Fix them by a
  small predeclared, cost-neutral tuning sweep on the smallest size, and
  compare only contrasts and trends with the paper.
- **Fixed step in a growing parameter space.** A fixed inner step in a
  parameter space of growing dimension P needs about √P more iterations.
  This explains most of the Fig. 5 local-cost gap at n_B ≥ 70. A plateau
  rule based on the minimum of noisy estimates can stop runs early, because
  one lucky low estimate blocks later "improvements". Untested remedies:
  - a step scaled with √P;
  - re-estimating the incumbent before declaring a plateau.
- **Finite-shot global costs.** These estimates never see the narrow gorge.
  At n_B ≥ 25 every global run stayed at C_G' ≥ 1 − 1.7e-8. Report such runs
  as "never left 1", not as slow convergence.

## Implementation pitfalls and debugging heuristics

- **Heavy-tailed variance estimators.** Monte-Carlo estimates of
  exponentially small gradient variances are extremely heavy-tailed. For the
  warm-up global cost the kurtosis grows as (35/18)^n, so 2e5 samples give a
  relative SE of 0.4 at n = 16 and 1.2e3 at n = 40.
  - Compute the estimator's exact relative SE before calling a shortfall a
    discrepancy.
  - Bootstrap percentile CIs are invalid in that regime.
- **Global gradients in float64.** Take global-cost gradients from the
  fidelity, not from 1 − fidelity, so they remain non-zero when C_G is
  within 1e-16 of 1.
- **Exact MPS for 100 qubits.** Nearest-neighbour shallow circuits have tiny
  bond dimension: the L = 2 RY–CZ circuit needs ≤ 4. Validate against the
  statevector at ≤ 12 qubits.
- **Pin MerLin parameter order.** Compare MerLin outputs with Perceval
  unitary permanents. Perceval `GenericInterferometer` naming and MerLin
  output-key order are otherwise easy to get silently wrong.
- **UNBUNCHED edge case.** When the postselection event has probability 0,
  UNBUNCHED returns 1.0 in float64 and 0.0 in float32, with no warning.
  Guard postselected costs with the collision-free mass.

## Metric ambiguities

- The paper shows one "representative" run per panel, so its endpoints are
  not success rates. Report success fractions over ≥ 5 seeds, with Wilson
  CIs, and pooled Fisher tests.
- Fig. 6 "shots to threshold" is ambiguous between the seed-averaged curve
  and per-seed medians. Medians over crossing seeds are survivor-biased
  where some seeds are trapped or censored; report the crossing counts
  alongside.
- Exponential vs polynomial decay should be decided by a predeclared rule.
  Here: R² of the log-linear vs log-log fit, plus a slope-ratio criterion.

## Scaling limits

- **Qubits:** exact simulation up to 101 qubits via MPS; Haar-block variance
  sampling up to n = 40.
- **Photons:** FOCK with gradients stops at n = 8 on 16 GB (dimension 4.9e5,
  2–3.6 GB per circuit). Marginal-only costs could in principle go further.

## Promising directions

- Test the deep-mesh local-cost behaviour at n ≥ 9 with marginal-only
  simulation. If it stays polynomial, that is a photonic-specific
  trainability advantage worth a dedicated study.
- Remove the C_L = 1/n trap (restarts, bunching-penalising costs, a
  different mesh layout) and re-run the photonic trained-fraction contrast.
- Run an optimizer-independence control (gradient-based at matched shot
  budget) for the Fig. 5 contrast.
- Add photon loss and partial distinguishability to the photonic costs.
