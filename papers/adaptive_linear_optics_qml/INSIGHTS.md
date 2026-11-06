# Insights — Quantum Machine Learning with Adaptive Linear Optics

Durable observations from reproducing Chabaud, Markham & Sohbi (Quantum 5,
496, 2021). Evidence pointers refer to `LOG.md` sections and `results/`.

## I-01: For analytical papers, verify identities against an oracle that does not share the formula

- A brute-force Fock simulator that expands creation-operator polynomials
  (`lib/fock.py`) never touches a permanent. So agreement with the permanent
  formulas (Eqs. 26-28, 31, 34, Lemma 1) is a real test. Re-implementing the
  same equation twice would not be.
- Cross-check the oracle's conventions externally:
  - Perceval SLOS at k = 0 matches with U and fails with U^T (5.6e-17 vs
    0.16).
  - Perceval's feed-forward simulator matches the oracle at k = 2 (2.6e-16).
- Evidence: `results/phase03_summary.md`; LOG.md "Phase 4 Photonic
  Assessment".

## I-02: Simulate a measurement protocol step by step before trusting its stated target

- **Finding.** Algorithm 1 (overlap estimation with adaptive measurements)
  converges cleanly at T^-1/2. But it converges to `Pr_V[q] x O` (two
  interferometers) or `2 Pr_p Pr_q O / (Pr_p + Pr_q)` (one interferometer),
  not to the normalised overlap O (Eq. 39) the kernel needs. The closed forms
  hold to 1e-16.
- **Root cause.** The paper's "output state" (Eq. 15) is the unnormalised
  projected state, and Eq. 17 is derived from it.
- **Diagnostic.** Compare a state with itself: the overlap is 1, but the
  protocol returns Pr[p].
- **Fix.** Divide by an estimate of Pr_adap[q]. To reach additive ε on O this
  costs about `1/(ε^2 Pr[p] Pr[q]^2)` runs.
- **Consequence if uncorrected.** The kernel matrix is
  `K_{l,l'} = Pr[q_{l'}] O_{l,l'}`: not symmetric, with diagonal != 1.
- **General lesson.** Any post-selected swap-test or inversion-test estimator
  built on adaptive branches needs the same check.
- Evidence: LOG.md "Phase 03 Results", A1; `results/estimators.png`.

## I-03: Fewer terms is not the same as faster; check what a "term" costs

- Lemma 1's selling point is that its term count C(n, r)^2 is independent of
  k **and of m**.
- At m = 2n, the naive Eq. 34 sum often has *fewer* terms. Yet it is slower
  for every n >= 3: 45 s vs 2.2 s at n = 12. Each Eq. 34 term is two n x n
  permanents; each Lemma 1 term uses smaller r x r and (n-r) x (n-r)
  permanents.
- Lemma 1 dominates only once m grows at fixed (n, r). Eq. 34 overtakes it at
  m = 20 for (n, r, k) = (8, 4, 2).
- When reproducing a complexity claim, sweep the variable the claim is
  about. Here a grid with m tied to n hid the m-dependence.
- Evidence: `results/phase05_comparison.md` (CC3 and amendment).

## I-04: Haar-random adaptive devices do not concentrate photons where the advantage window needs them

- With k = 1, only 6-17% of the photons reach the adaptive mode on Haar
  instances (m = 6, 8; n = 1-4). Adaptive outcome probabilities are spread:
  the participation ratio grows with n and k, though it stays below the
  C(n+k, n) count.
- The paper's one-adaptive-measurement window (n = O(m), large r/n) therefore
  requires *designed* interferometers that funnel photons into the measured
  mode.
- Random circuits say nothing about whether that window is reachable. Probing
  it is the open experimental question.
- Evidence: `results/adaptive_outcomes.png`; LOG.md "Phase 5 Results".

## I-05: MerLin FeedForwardBlock, use per-stage providers and pin the keying bug

- **Working pattern (exact to 1e-15):** a `pcvl.Experiment` with
  - U_0 as `pcvl.Unitary`;
  - per stage j, `Detector.pnr()` on mode j-1 and then
    `FFCircuitProvider(1, 0, identity)` with configurations `[c]`, added at
    mode j-1.

  Read joint probabilities with `MeasurementStrategy.probs(FOCK)`.
  `MeasurementStrategy.amplitudes()` returns
  `(key, branch_probability, remaining_photons, normalised amplitudes)`. The
  amplitudes are ordered like `fock_basis(m-k, remaining)` and map directly
  onto the paper's |psi_p> after scaling by sqrt(branch probability).
- **Silent failure.** Providers keyed on earlier stages' outcomes (m > 1
  measured modes) are silently replaced by the all-zero default. Perceval's
  own simulator is correct. Always validate multi-stage feed-forward against
  `pcvl.Processor("SLOS", experiment)`.
- **Second bug.** n > m - k raises `Cannot place N photons into M modes`.
- **Constraints.** Only FOCK space; no noise model; `output_keys` is
  available only after `forward()`.
- Evidence: `tests/test_adaptive_merlin.py`;
  `ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md`.

## I-06: Fair comparison for complexity papers is in cost units, not accuracy

- When a paper's "advantage" is about simulation cost, the paper's own
  classical algorithms are the fair baseline (`FAIR_AND_REPRODUCED`).
- Compare at a matched additive precision ε. Quantum: Hoeffding shots,
  divided by the post-selection probabilities. Classical: permanent terms.
  Only scaling is compared, since the units differ.
- A predeclared polynomial/super-polynomial rule on log-log local exponents
  (m = 16-32 vs 64-128) reproduced the paper's regime tables in 36/36 cells.
  It is reusable for other counting claims.
- At every simulable size, classical is far cheaper. No advantage statement
  is possible without hardware or much larger m.
- Evidence: LOG.md "Phase 5 Comparison Plan" and "Phase 5 Results".

## I-07: Practical pitfalls

- **Additive estimators.** The Gurvits estimator reaches additive error
  ~1e-4 at N = 1e5 samples, while typical outcome probabilities are ~1e-6 at
  n = 8. Additive-precision probability estimation is uninformative for
  individual outcomes at these sizes, consistent with the paper's
  "polynomially precise additive" notion.
- **Algorithm 1 forms.** The single-interferometer form as printed cannot run
  at k = 1: |Phi_{1,r}| = 1, so no distinct same-r outcome pair exists.
- **Timing experiments.** Run them alone on an idle machine. Run
  correctness experiments in parallel.
- **Repository template.** `reproduction_template/lib/__init__.py` used
  `parents[2]` (should be `parents[3]`). Tests also need a `conftest.py` so
  ruff's import sorting does not break path setup.

## I-08: The SVM prescriptions inherit the missing normalisation (Algorithms 2-5)

- Structural checks that need no feature map can still falsify a pipeline's
  prescriptions. On 15 random adaptive devices:
  - Eq. 24, the label probability of the explicit classifier, differs from
    what Algorithms 2-3 estimate by post-selection (Eq. 25) by a median of
    0.14. The estimated quantity is `<psi_p|B^dagger Pi_y B|psi_p> / Pr[p]`.
  - The kernel that Algorithm 4 actually builds is `K = O·diag(Pr[p])`:
    asymmetric, with diagonal != 1, so it is not a kernel in the sense of
    Def. 2.
  - Algorithm 5 evaluates `K^T`, so training and prediction disagree.
- The normalised overlap O (Eq. 39) is a valid kernel. Normalising every
  estimate by the empirical adaptive-outcome probability fixes all four
  issues at once.
- Lesson: for any post-selected (adaptive or heralded) QML subroutine, check
  that the conditioning on the heralding outcome and its normalisation appear
  in *every* formula, not just in the simulation.
- Evidence: `configs/svm_theory.json`, run
  `outdir/extension/svm_theory/run_20261106-100129`; LOG.md "Post-handoff
  extension E8-theory".
