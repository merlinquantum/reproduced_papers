# Insights — Quantum Kernel Methods under Scrutiny

Durable lessons from reproducing Schnabel and Roth (arXiv:2409.04406) and
adapting it to MerLin photonic kernels. Evidence and numbers are in
`README.md`.

## Baseline fairness

- **Selection budget decides "quantum advantage" claims.** The paper
  compares the best of 72 quantum configurations (9 circuits x 8 layers)
  with one RBF model. At an equal budget (CV-best of 3 on each side) no
  quantum kernel family wins. With CV over all 72, gate PQK wins on Friedman
  by 6-47x in MSE. Report both, and fix the primary rule before running.
- **Matched-budget score in closed form.** With n candidates sorted by CV
  objective, rank i is the CV-best of a uniform random k-subset with
  probability C(n - i, k - 1) / C(n, k). The expected test score of the
  matched rule is the weighted sum; there is no sampling noise.
- **Test-set selection inflates the quantum side.** Fig. 4 picks the layer
  count by the test score. The CV rule lowers the share of datasets where
  the best quantum median beats RBF from 53 to 39 of 64.
- **Classical baselines should cover the same inductive bias.** The Friedman
  target contains `10 sin(pi x1 x2)`. Circuits that encode feature products
  may fit it, but isotropic classical kernels cannot. Before calling a win
  an advantage, try ARD or product-feature classical kernels.

## Hyperparameter analysis

- **fANOVA importances (Optuna) depend on the parameterization.** Splitting
  the feature range into (min, max) or (width, centre) moves the w_e
  importance from 0.49 to 0.09 on Friedman QKRR-FQK. Optuna's evaluator
  marginalizes uniformly over the raw bounds (no log transform), so for
  log-scale parameters most of the weight sits at the top decade.
  Importances are relative shares (normalized to sum 1); a study with a
  constant objective has none.
- **Flat features free the outer-kernel width.** When the PQK features are
  constant, any gamma gives the same flat Gram matrix, so a large or small
  gamma among poor models is a symptom, not a cause.
- **Spearman complexity measure (Fig. 3).** For balanced binary labels,
  abs(rho) ≈ sqrt(3) (AUC - 0.5). With 300 points the noise floor of
  abs(rho) for an unrelated feature is about 0.046. Differences of a few
  hundredths do not separate dataset variants.

## Implementation pitfalls

- **Simulator speed.** sQUlearn 0.12 needs 25-110 s per 240 x 240 PQK Gram
  matrix. A batched PyTorch statevector simulator, checked to 1e-8
  against sQUlearn, made the 64-dataset grid feasible.
- **glibc allocation at 13-15 qubits.** With the default allocator every
  large state batch is page-faulted and zeroed again per gate: 15-qubit
  simulations ran 2.3-3.8x slower, and the cost per qubit jumped 4-7x from
  14 to 15. `MALLOC_MMAP_MAX_=0` removes this without changing arithmetic.
  A GPU (RTX 4090) is 60-90x faster than one CPU worker at 15 qubits.
- **libsvm without an iteration cap.** With C up to 1e7, single SVR studies
  ran for 18 h. A 1e6 cap bounds the cost; count and report capped fits.
- **SVR / SVC results depend on the machine.** The same study picks a
  different best trial on a laptop and on the cluster in 20-37 % of studies.
  Run every sweep of one comparison on one machine type.
- **ChebyshevPQC needs inputs in [-1, 1].** Validation and test points leave
  the fitted scaling range; clip them, or `arccos` returns NaN.
- **Closed-form labels are a strong check.** The QFMNIST label of a 2-rep
  Havlicek encoding is `cos(pi x0) prod_j cos(pi x0 xj)`. It verified the
  circuit and showed that PCA sign conventions cannot matter.

## Photonic translation (MerLin)

- **Add a reference mode.** With a data phase on every mode, a uniform
  shift of all features is a global phase, and the kernel loses the
  `(1, ..., 1)` direction (Friedman d=5 fell to the mean predictor). Use
  `d + 1` modes and leave one mode without a phase.
- **Do not use `merlin.FidelityKernel` 0.4.2.** It computes the kernel of the
  adjoint circuit (constant 1 if the encoding is the last layer) and is
  non-PSD in the `UNBUNCHED` space. Compute fidelities from `QuantumLayer`
  FOCK amplitudes; they match Perceval and the permanent formula to 1e-15.
- **`<n_k>` is a no-interference control.** Mean photon numbers equal their
  distinguishable-photon values, so `N1` isolates what two-photon
  interference adds. Two-mode features (`C2`, `C12`, `N2`, `N12`) beat
  one-mode ones on all five PQK-design datasets.
- **PNR vs threshold detection matters little** (median error ratio 0.98 for
  `N12` vs `C12`); two-body content matters more than the detector.
- **Photonic kernels underfit smooth regression.** On Friedman their
  training error is 20-300x that of the gate circuits; the gap is
  expressivity, not overfitting.
- **Compare the same statistic on both sides.** The best photonic pick fell
  inside the range of the nine gate circuits in 368 of 450 cells, which read
  as competitive; median against median, photonic is ahead in only 99.
- **The photonic gap is in the PQK readout.** FQK stays close to the gate
  circuits (Friedman 1.5x the gate median); PQK loses about 14x with
  two-body and 38x with one-body features. One-body photon counts carry no
  interference, so a richer readout is the lever to test.
- **No flat photonic Gram matrices.** No photonic encoding has constant
  features, so the gate-circuit failure mode of C7 does not appear. Many
  Grams are near-identity on QFMNIST instead.
- **Memory, not time, limits FOCK simulation.** 16 modes and 5 photons give
  15,504 Fock states and need about 17 GB per concurrent study.

## Operational heuristics

- **Queue-mode sweeps with claim files** make recovery cheap: rerun only the
  missing studies, and merge several directories with a completeness check.
- **Check coverage per seed offset.** A check that defaults to offset 0
  reports nothing finished for a seed sweep.
- **Fit the cost model to finished studies, then re-fit.** Early rows are
  biased to cheap studies; the expensive tail (largest qubit count, SVR)
  decides the wall time.

## Open directions

- Test the Friedman PQK advantage against ARD and product-feature classical
  kernels, with more seeds.
- Reconstruct the authors' QFMNIST generator (component order, angle scale
  about 0.55-0.65 of `pi x`) and check it with the quantum models.
- Add loss, shot noise and partial distinguishability to the photonic
  kernels; check whether the two-mode benefit survives.
- Use three-body correlations or the full output distribution as photonic
  PQK features on Friedman, to test the readout explanation.
