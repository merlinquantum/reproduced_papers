# Reconciliation addendum to ADVERSARIAL_REVIEW.md (revision 2, 2026-12-09)

**What this revision is.** It supersedes revision 1 of this file. The main documentation, results, configs and `lib/` are unchanged: the snapshot `review/snapshot_before_review.sha256` still verifies.

**Labels.**
- **[MATH]**: a mathematical guarantee.
- **[NUM]**: executed numerical evidence.
- **[HYP]**: a hypothesis.

**Evidence sources (all in `review/`).**
- `reconcile_containment.out` and `.json`;
- `reconcile_allocation.out`;
- `reconcile_photonic.out` and `.json`;
- `stress_long_ramsey.json`;
- `stress_qcs_oracle.out`;
- `stress_qcs_oracle_c2.out`.

**Terminology.**
- **BF** = the best circuit found by direct optimization of the exact Bayes error. It is one feasible configuration, never an optimum.
- r\*, q\* = the minimum errors of the conventional and QCS families under a stated constraint.
- r_found, q_found = the errors of specific feasible configurations.

## 0. Claim definitions, checked against the primary paper

**Source.** Text was extracted locally from `data/QCS_quantum_sensing/sources/khan2025_qcs_2507.15845v1.pdf`, using Python's `zlib` on the PDF content streams with no new package. The extraction loses spaces and some glyphs, so the quotes below are re-spaced; no wording was changed.

| Claim | Primary text (re-spaced) | Location | Agrees with `LOG.md:44-53`? |
|---|---|---|---|
| C1 | "the lowest QCS error of 15.1% is achieved for L = 2^6, which corresponds to the single-shot regime, and provides a substantial improvement over the QS error of 41.0%". Fig. 2f caption: "N = S for the QS scheme, while N = L × S for the QCS scheme … 41.1% − 15.0% = 26.1 percentage points" | Sec. III A, Fig. 2 | Yes. The paper itself defines the QS as one sensing period per shot (N = S) |
| C2 | "E_QS ≈ 0.063(2R − 1)" … "the error of QCS protocols for tasks with equal δ and for N = L = 2^6 scales as E_QCS ≈ 0.015(2R − 1). As a result, the extent of QCSA (the difference between E_QS and E_QCS) clearly increases with R" | Sec. III B | Yes. QCSA is defined as E_QS − E_QCS against that specific QS |
| C3 | "a classification error of 7.8%, substantially lower than the 35.5% achievable using conventional QS protocol for the same N". The QS is allowed "access to two-qubit gates to construct the U_probe and U_meas operations" | Sec. III C, Fig. 3a–e | Yes |
| C4 | "This QCS protocol is able to achieve a classification error of 6.6%, much lower than the QS error rate of 28.2%; … the precise value of the relative improvement will depend on both the specific task and the optimization of U_QCS" | Sec. III C, Fig. 3f–k | Yes |
| C10 | "We have verified that using a more complex classical postprocessing step does not improve the performance of either the QS or the QCS approaches". App. B7: two Ramsey interferometers give "a performance that is at most equal to, and can be worse than, the entangled QS protocols". Fig. 22 caption: errors versus post-processor expressivity, "to ensure that performance limitations are not due to the limitations of the postprocessing step" | Sec. III C, App. B7, App. G | Yes. The n_ReLU = 2 saturation value is not in the extracted captions; that part of the inventory stays provisional |

**Status of the mappings.**
- C1–C4 are verified against the primary text for the quoted values and definitions.
- C10 is verified for the qualitative statements. The specific "saturates at n_ReLU = 2" remains a provisional paraphrase.

## 1. Bounds: what each comparison establishes

**Three kinds of statement.**
- (a) **Observed difference between two feasible configurations.** It is exact, up to an integration error of about 0.04 pp at 4 001 vs 16 001 grid points.
- (b) **Lower bound on the improvement of a family optimum over a *fixed* comparator.**
  - [MATH] q\* ≤ q_found, so r_fixed − q\* ≥ r_fixed − q_found.
  - It is valid only with the comparator configuration named.
- (c) **Difference between family optima.**
  - [MATH] Under matched constraints, containment gives q\* ≤ r\*. Matched constraints means the same (L, S), or the same set of allowed allocations with uniform L per shot.
  - Containment never gives r\* − q\* > 0, and feasible points give no lower bound on r\* − q\*. The conventional optimum r\* may lie below every Ramsey value found, because the scan was restricted to uniform power-of-two L and one sensor type.

**Retracted from revision 1.**
- "≥ 14.8 pp gain over long Ramsey" as a family-optimum statement.
- "Every gain over long Ramsey is a lower bound on the gain between family optima".
- The C2 "gain lower bounds" as family statements.

**What survives.**
- These figures remain valid only as type (a) observations, or as type (b) bounds against the *fixed* Ramsey configuration named.
- Example: [MATH] the QCS optimum at (L, S) = (64, 1) improves on the fixed configuration Ramsey (16, 4, φ = 0.6492) by ≥ 14.78 pp, minus about 0.05 pp of integration error.

**Containment across allocations.**
- The exact-emulation construction (QSP parameters that reproduce the Ramsey record distribution) needs equal S. A single binary shot cannot reproduce the distribution of a four-shot count.
- That says nothing about whether a one-shot circuit can *match the classification error* of a multi-shot sensor; that is a different question.
- [NUM] On unequal R6, a one-shot feasible QCS (13.20 %) does have lower error than the four-shot Ramsey (27.98 %).
- [NUM] On equal R4, the best one-shot circuit found (15.79 %) has higher error than four-shot Ramsey (12.92 %). Whether some (64, 1) circuit reaches ≤ 12.92 % is open.

## A. Corrected numerical comparison: feasible configurations only

N = 64 sensing periods in total; priors 1/2; exact Bayes rule on the count.
- 1D errors: `lib.QSPSensor` → `lib.bayes`, 4 001-point grid (16 001 in brackets where computed).
- "Trained" is the repository's reduced-budget training.
- Every row is one feasible configuration unless marked.

**Unequal regions, R = 6 (Fig. 2 task)**

| Configuration | L | S | Error % | Kind |
|---|---|---|---|---|
| Ramsey, paper bias 3π/8 | 1 | 64 | 40.97 | the paper's QS (fixed) |
| Ramsey, scanned bias 2.3355 | 1 | 64 | 40.30 | feasible |
| Ramsey, scanned bias 2.0741 | 64 | 1 | 47.85 | feasible, same duration as the QCS |
| Ramsey, scanned bias 0.2614 | 32 | 2 | 43.02 | feasible |
| Ramsey, scanned bias 2.2222 (48 periods unused) | 16 | 1 | 31.53 | feasible |
| Ramsey, scanned bias 0.6492 | 16 | 4 | 27.98 | feasible; lowest Ramsey found |
| Ramsey, scanned bias 1.8693 | 8 | 8 | 30.00 | feasible |
| Trained QCS: mean over 3 seeds of the top-3 candidate means | 64 | 1 | 20.05 ± 1.09 | an aggregate of 9 feasible circuits, not one configuration |
| Trained QCS, best single candidate (Phase 3) | 64 | 1 | 16.99 | feasible |
| BF QCS (32 restarts × 1 500 steps) | 64 | 1 | 13.20 (13.196) | feasible |
| BF QCS | 32 | 2 | 16.15 (16.14) | feasible |
| BF QCS | 16 | 4 | 23.82 (23.81) | feasible; random starts only, a weak bound |
| BF QCS | 8 | 8 | 29.57 (29.56) | feasible |

**Equal regions, R = 4**

| Configuration | L | S | Error % | Kind |
|---|---|---|---|---|
| Ramsey, scanned bias | 1 | 64 | 38.63 | feasible |
| Ramsey, scanned bias 0.7843 | 16 | 4 | 12.917 (12.877) | feasible; lowest Ramsey found |
| The same Ramsey as explicit QSP parameters | 16 | 4 | 12.917 | identical |
| BF QCS started at that Ramsey point | 16 | 4 | 12.200 (12.156) | feasible |
| BF QCS, 16 random starts | 16 | 4 | 20.995 | feasible; shows random starts are weak |
| Ramsey, scanned bias (48 periods unused) | 16 | 1 | 18.217 | feasible |
| That Ramsey embedded in an L = 64 circuit by spin echo | 64 | 1 | 18.217 | identical, deviation 1e-14 |
| BF QCS, 16 random starts | 64 | 1 | 15.789 (15.751) | feasible |
| Trained QCS (top-3 mean, 3 seeds) | 64 | 1 | 17.09 | aggregate |

**C2 table rows (L = 64, S = 1 QCS; 16 × 800 BF).**
- The values in ADVERSARIAL_REVIEW §E remain valid as feasible-configuration errors.
- The "Gain" column is relabelled "observed difference: lowest Ramsey found − BF QCS (64, 1)". It is a type (a) observation, and a type (b) bound only against that task's fixed Ramsey configuration.
- The equal-R4 entry (−2.8 pp) compares different allocations. At matched (16, 4) the observed difference is +0.72 pp.

## 2. Photonic four-class gap

**Values.**
- QCS (plug-in Bayes, exact over shots): 17.23 / 17.13 / 15.88 %.
- QS (plug-in Bayes, Monte Carlo with 60 000 draws per run, s.e. 0.16 each): 20.97 / 19.16 / 18.08 %.
- Means: 16.74 ± 0.75 and 19.40 ± 1.46 (sample std, n = 3). Gap of the means: **2.66 pp**.

**Pairing is not justified.**
- [NUM] All six runs share one dataset: `cache_sha256` f117eaa80f5e in every `run_status.json`. That component is common to every QCS–QS pairing equally, not seed-specific.
- The seed initializes `np.random.default_rng(seed)` (`lib/runner.py:132`). The QCS (L = 64) and the QS (L = 1) have different parameter shapes and consume the stream differently, so equal seeds do not create corresponding randomness.
- Pairing by seed index was chosen after the outcomes were inspected, not predeclared.
- The paired s.e. (0.54 pp, from differences 3.74 / 2.04 / 2.20) is therefore withdrawn.

**Unpaired uncertainty (runs treated as independent).**
- Run-to-run s.e. of the gap: √(0.75²/3 + 1.46²/3) = **0.95 pp**. Including the Monte Carlo error: 0.95 pp.
- Descriptive Welch interval, about 3 degrees of freedom: 2.66 ± 3.0 pp, i.e. [−0.4, 5.7] pp; Welch p ≈ 0.07.
- These are descriptive figures, not a predeclared test.

**What the uncertainty includes and excludes.**
- Included: run-to-run training variation (n = 3 per system) and Monte Carlo sampling of the QS rule.
- Excluded:
  - the dataset draw (one shared draw);
  - test-set sampling (12 000 inputs, shared by both systems);
  - plug-in likelihood error (about 0.3 pp in the 1D check);
  - selection among 2 candidates per run (1 restart × 2 rounds);
  - the small-n behaviour of the std estimates.

**The threshold.** The 2.21 pp "separation threshold" is the repository's predeclared Phase 5 tie rule (`README.md:207`). It is not statistical evidence.

**Conclusion.** The four-class photonic gap is a **preliminary observed gap**: positive in all three runs of each system, but its interval includes 0.

## 3. Correctness language

Replace "the simulator and evaluator are correct" and "a simulator or evaluator bug is ruled out" with the checks actually passed, stated with their scope.

**Simulator checks passed** (`review/check_simulator.out`, 21/21):
- Agreement to ≤ 2.4e-15 with a dense numpy/`expm` implementation written for this review:
  - product QSP circuits, M = 1–3;
  - the entangled QSP, M = 2, L = 4;
  - the general QS, angle factors 1 and 2;
  - all at random parameters.
- Unitarity and normalization.
- Three analytic cases.
- Period π in each input.
- Random paper-frame circuits (Eq. B1–B3, L = 2 and 4) are reproduced to 6e-10.
- Autograd agrees with finite differences to 3e-9.

**Scope limits of the simulator checks.**
- Small sizes and random parameters only.
- The dense reference shares the reviewer's reading of the gate conventions; the paper-frame fit partly mitigates this.
- MerLin is checked only for normalization and outcome count.
- The float32 input path is not covered.

**Evaluator checks passed** (`review/check_bayes.out`):
- The 1D Bayes error agrees with full-record enumeration plus quadrature (0.011 pp), Monte Carlo (1.2 s.e.) and the null cases (50.00 %).
- Grid convergence was measured.
- `count_bayes` agrees with enumeration on a small instance (K = 4, S = 2) and gives 50.5 % on shuffled labels.
- Stored Fig. 2 and Fig. 3 values were recomputed independently.

**Scope limits of the evaluator checks.**
- Tested on small instances and on the stored models.
- The plug-in rule's approximation error was measured only in 1D.

**Statements to use.**
- "No discrepancy was found in these independent checks."
- Not: "a simulator or evaluator error is ruled out".

## B. Corrected overall conclusion

- **1D task (R = 6, unequal regions, N = 64).**
  - Trained QCS circuits have lower exact Bayes error than the paper's single-period Ramsey QS: an aggregate of 20.05 %, best candidate 16.99 %, against 40.97 %.
  - So does the best circuit found by direct Bayes optimization (13.20 %).
  - They also have lower error than the best long-interrogation Ramsey configuration found under the same total budget (27.98 %, L = 16, S = 4).
  - Measured against the single-period QS (paper bias 40.97 % or scanned bias 40.30 %), that Ramsey configuration closes 45–62 % of the gap, depending on which QCS and QS values are paired. This is an operational comparison, not a causal decomposition.
  - [MATH] The QCS family optimum improves on that fixed Ramsey configuration by at least 14.8 pp.
  - Whether the QCS family beats the *best possible* conventional sensor, and by how much, is not established. Containment gives only q\* ≤ r\* under matched allocations.
- **Equal R4.** At matched (16, 4), a QCS circuit started from the Ramsey solution improves on it by 0.72 pp.
- **Fig. 3 tasks.** The two-qubit QCS has lower error than every conventional sensor tested, by about 26 pp (binary) and 14 pp (4-class). No optimized entangled-probe QS was tested.
- **Photonic adaptation.** A 16.7 pp binary gap, and a preliminary 2.7 ± 0.95 pp four-class gap (n = 3, interval includes 0).
- **Implementation.** The simulator and the Bayes evaluators passed the independent checks listed in §3.
- **Training.** Our reduced-budget training produces circuits 3.8–6.9 pp worse than feasible circuits found by direct optimization. The cause is not isolated.

## C. Documentation statements to change now

| Location | Current statement | Change to |
|---|---|---|
| `INSIGHTS.md:11`; `README.md:252` ("optimized bias point"); `LOG.md:45` ("fair trained L = 1 QS equals Ramsey") | the Ramsey baseline is already optimal; the trained L = 1 QS gives an optimized bias | Within single-period Ramsey, a bias scan gives 40.30 % against 40.97 % (R6u). The trained L = 1 QS (41.00 %) did not reach it. Allowing L > 1 periods per shot gives 27.98 % at the same N. |
| `README.md:36-37`, `CONFLUENCE.md` C1/C2 rows, `LOG.md:1182-1183` | C1/C2 verdicts without a baseline caveat | Add: "against the paper's single-period QS (N = S, Fig. 2f caption); the best long-interrogation Ramsey tested at the same N (27.98 % on R6u) closes 45–62 % of the gap; an advantage over the best conventional family is not established." |
| `README.md:237`, `CONFLUENCE.md:130`, `LOG.md:771` (gap G2) | the gap is explained by optimizer variance plus best-of-60 selection | "Feasible circuits with ≤ 13.20 % exist (direct Bayes optimization). The cause of the training gap is not isolated; selection breadth is one untested hypothesis." Keep the factual note that the paper selects from 60 candidates. |
| `INSIGHTS.md:10` | the paper's numbers are best-of-60, so optimistic | Keep the fact; drop the implication that it explains our gap. |
| `README.md:40, 202`, `CONFLUENCE.md:140`, notebook (8 matches) | C10 UNRESOLVED; "contradicted at our budget" | Keep UNRESOLVED. Replace the qualifier with: "our width-10 MLP recipe is 4–5 pp above the Bayes rule; a width-64 MLP reaches it within 0.2 pp; the n_ReLU sweep was not run." |
| `README.md:263`, `CONFLUENCE.md:25, 111, 191`, `INSIGHTS.md:12` | the MLP read-out handicaps the QS by about 5 pp | "Our width-10, 2 × 40-epoch MLP read-out under-performs the Bayes rule by about 5 pp for the QS; this is a property of the recipe, not of classical post-processing." |
| `README.md:182, 190`, `INSIGHTS.md:39`, `CONFLUENCE.md` (Fig. 3 "Bayes-optimal read-out") | "exact Bayes" for the Fig. 3 count read-out | "plug-in Bayes (exact over shots; empirical class likelihood from training inputs; about 0.3 pp pessimistic in the 1D check)". The 1D "exact Bayes error" wording is correct. |
| README / CONFLUENCE photonic sections | 4-class photonic advantage retained | "preliminary: 2.66 pp, run-to-run s.e. 0.95 pp, n = 3; MLP read-out value 8.5 pp". Binary: 16.7 pp with the Bayes read-out. |
| README / CONFLUENCE result tables with "± 0.00" (Ramsey / Bayes QS) | ± 0.00 | "deterministic given the dataset draw; excludes data, test-sampling and selection uncertainty". |
| `README.md:38-39` (C3/C4) | "fairly compared: SUPPORTED / PARTIALLY_SUPPORTED" | Add "against the baselines tested; an optimized entangled-probe QS was not tested". |
| LOG claim inventory C1–C4, C10 | paraphrases | Mark them as checked against the primary text (§0), except the C10 n_ReLU = 2 value. |

## D. Optional experiments (not required for the corrections above)

1. Restart-count test under the original training procedure: 6 vs 60 candidates at (64, 1). Isolates the selection-breadth hypothesis.
2. QCS optimization at every (L, S) for all 12 tasks, started from both random points and the embedded Ramsey solution. Tightens the type (b) bounds for C2.
3. A broader conventional-family search: allocations with a different L per shot, other single-qubit protocols, and the entangled-probe QS optimized on a Bayes objective. This is the only route to statements about r\*, and so about family-level advantage.
4. ≥ 5 photonic runs per system with matched restarts and a predeclared paired or unpaired analysis.
5. The n_ReLU sweep (paper App. G, Fig. 22) for C10.
6. A dephasing (T2) model comparing the QCS with long Ramsey.
