# Quantum Machine Learning with Adaptive Linear Optics — Reproduction

> Status: reproduction, MerLin adaptation, fair comparison and scientific
> notebook complete (Phases 01-07). The paper's identities are verified
> exactly, its cost trends are reproduced, Algorithm 1 is partially
> supported, and the MerLin adaptation is `PARTIAL_MERLIN_TRANSLATION`.
> Start with [`notebook.ipynb`](notebook.ipynb), which runs in under a
> minute on CPU. The decision log is [`LOG.md`](LOG.md).

## Reference and Attribution

- Paper: *Quantum machine learning with adaptive linear optics*, *Quantum* 5,
  496 (2021).
- Authors: Ulysse Chabaud, Damian Markham, Adel Sohbi.
- DOI: [10.22331/q-2021-07-05-496](https://doi.org/10.22331/q-2021-07-05-496).
- arXiv: [2102.04579](https://arxiv.org/abs/2102.04579) (v2 used).
- Original repository: none. The paper releases no code, and searches of
  GitHub, Hugging Face, Semantic Scholar and the journal page found none (see
  `VISITED_URLS.md`).
- License and attribution: the paper is open access in *Quantum* (CC BY 4.0).
  All code here is written from scratch for this reproduction. Cite the
  original paper when using it.

## Original Paper

The paper asks whether linear-optical **Boson Sampling** devices can give a
quantum advantage for two machine-learning subroutines:

- **probability estimation**, used for prediction in a variational
  classifier;
- **state-overlap estimation**, used as a kernel in a support vector machine.

It adds **adaptive measurements**: some modes are measured with
photon-number detectors partway through, and the rest of the interferometer
depends on the outcomes (Fig. 1, Eqs. 13-15). This model interpolates between
Boson Sampling (k = 0 adaptive measurements) and universal KLM quantum
computing (k ~ m).

The paper is entirely analytical. It has no datasets, simulations or
trained models. Its main results:

1. **Probability formula.** An adaptive output probability is a sum of
   C(k+r-1, r) permanents (Eq. 28), where r is the number of photons
   detected adaptively. It is classically estimable when k and r are both
   O(log m) (Table 2), so a quantum advantage needs n and k both above
   log m.
2. **Lemma 1, the main technical result.** The inner product of two adaptive
   output states is a sum of C(n, r)^2 products of three permanents, with no
   explicit dependence on k (Eq. 35). Classical overlap estimation is
   therefore efficient when n = O(log m) or r = O(1) (Tables 3-4).
3. **Quantum cost.** Quantum overlap estimation (Algorithm 1) is efficient
   only if the C(n+k, n) adaptive outcomes are polynomially many (Eq. 16).
   This leaves a possible near-term advantage window with a **single**
   adaptive measurement, n = O(m), and many photons detected adaptively.

## Reproduction Scope, Claims, and Deviations

Because the paper reports no numbers, this reproduction **verifies its
results numerically**. It uses seeded Haar-random interferometers, since
the paper states its claims for arbitrary interferometers. Every closed form
is compared against an independent brute-force simulator.

| ID | Paper result | What we run | Status |
|---|---|---|---|
| E1 | Eqs. 27-28: probability of adaptive linear optics | Exact comparison with the brute-force simulator | DONE |
| E2 | Eqs. 26, 31: k = 0 probability and overlap | Same | DONE |
| E3 | Lemma 1 (Eq. 35) and Eq. 34: inner product of adaptive output states | Same, for every outcome pair (p, q) | DONE |
| E4a | Table 2: classical probability-estimation cost | Term counts and wall-clock over (k, r) | DONE |
| E4b | Tables 3-4: classical overlap-estimation cost | Term counts and wall-clock over (n, r) and k; Lemma 1 vs Eq. 34 | PARTIAL (n <= 12) |
| E5 | Eq. 16: number of adaptive outcomes | Counts and outcome-probability concentration | DONE |
| E6 | Eq. 17, Algorithm 1: quantum overlap estimation | Shot-based simulation vs exact targets | DONE |
| E7 | Lemma 2 (App. B): Gurvits permanent estimator | Error vs number of samples | PARTIAL (Lemma 3 not implemented) |
| E8 | Algorithms 2-5: SVM with an adaptive feature map | Not run | BLOCKED (paper gives no feature map, data or settings) |
| E8-theory | Eq. 24, Algorithms 2-5, Def. 2: structural consistency | Checks T1-T4 on random adaptive devices (no training, no feature map) | DONE (post-handoff extension) |

Updates and deviations:

- **Independent oracle.** `lib/fock.py` and `lib/adaptive.py` simulate Fig. 1
  stage by stage. They expand creation-operator polynomials and never
  evaluate a permanent, so they check the permanent formulas independently.
  Perceval's simulator confirms the oracle for k = 0 (SLOS) and k = 2
  (feed-forward).
- **Convention.** We follow Eq. 10, `<s|U|t> = Per(U_{s,t}) / sqrt(s! t!)`.
  Eq. 8 read literally (row action) would give the transpose, but all later
  equations use Eq. 10.
- **Algorithm 1 runs in two forms.** The printed single-interferometer form
  needs distinct outcomes p != q with equal photon number, which do not exist
  for k = 1. The two-interferometer form (Sec. 3.2, used by the kernel
  algorithms) is also simulated.
- **Lemma 3 not implemented.** E7 tests the plain Gurvits estimator
  (Lemma 2), including on row-repeated matrices.
- **SVM pipeline not run.** The paper specifies no feature map, data,
  adaptive-outcome rule or settings for Algorithms 2-5.
- **Precision and device.** CPU and complex128 only. The runner rejects
  other `--device` or `--dtype` values.

## Project Layout

```text
papers/adaptive_linear_optics_qml/
|-- cli.json                 paper CLI (--experiment, --instance-seeds)
|-- configs/                 defaults.json (smoke) + one config per experiment
|-- lib/
|   |-- fock.py              Fock basis; permanent-free creation-operator oracle
|   |-- adaptive.py          adaptive interferometer (Eq. 13), branch simulator, families
|   |-- permanents.py        Ryser permanents, row/column-repeated submatrices
|   |-- formulas.py          the paper's Eqs. 26-28, 31, 33-35, 39 and term counts
|   |-- estimators.py        Gurvits estimator, shot-based estimation, Algorithm 1
|   |-- data.py              seeded Haar instance pairs (build_dataloader)
|   |-- experiments.py       E1-E7 and the MerLin cross-check
|   |-- adaptive_merlin.py   MerLin FeedForwardBlock adaptation (Phase 04)
|   |-- svm_checks.py        Algorithms 2-5 consistency checks (post-handoff extension)
|   |-- runner.py            train_and_evaluate + logging contract
|   `-- experiment_logging.py
|-- tests/                   59 tests (formulas, estimators, MerLin, Algorithms 2-5 checks, CLI, runtime)
|-- utils/                   summaries, plots, cost comparison (read run artifacts)
|-- results/                 curated tables and figures (README figures)
|-- outdir/                  raw runs (gitignored)
|-- LOG.md, VISITED_URLS.md, FEEDBACK.md, INSIGHTS.md, CONFLUENCE.md
`-- ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md
```

## Install and How to Run

The entry point is [`notebook.ipynb`](notebook.ipynb). It walks through the
claims, sanity checks, live experiments, the fair comparison, controls and
the MerLin assessment, and loads the stored full runs. Use the kernel
`adaptive_linear_optics` and run it from the paper folder.

```bash
conda create -n adaptive_linear_optics python=3.12
conda activate adaptive_linear_optics
pip install -r papers/adaptive_linear_optics_qml/requirements.txt
```

Quick smoke run (E1-E3 on three tiny instances, under a second):

```bash
# From the repository root
python implementation.py --paper adaptive_linear_optics_qml --config configs/defaults.json

# From inside papers/adaptive_linear_optics_qml
python ../../implementation.py --config configs/defaults.json
```

Full experiments, with run times on an Apple M3 CPU:

```bash
python implementation.py --paper adaptive_linear_optics_qml --config configs/identities.json          # E1-E3, 12 s
python implementation.py --paper adaptive_linear_optics_qml --config configs/scaling_probability.json # E4a, 24 s
python implementation.py --paper adaptive_linear_optics_qml --config configs/scaling_overlap.json     # E4b, 39 min (run alone: it times code)
python implementation.py --paper adaptive_linear_optics_qml --config configs/adaptive_outcomes.json   # E5, 5 s
python implementation.py --paper adaptive_linear_optics_qml --config configs/algorithm1_shots.json    # E6, 1 s
python implementation.py --paper adaptive_linear_optics_qml --config configs/gurvits.json             # E7, 3 s
python implementation.py --paper adaptive_linear_optics_qml --config configs/merlin_crosscheck_merlin.json  # MerLin, 18 min
python implementation.py --paper adaptive_linear_optics_qml --config configs/svm_theory.json           # Algorithms 2-5 checks, 1 min
```

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `run.log`,
`run_status.json`, `config_snapshot.json` and `metrics.json` (per-instance
`records` and a `summary`). To regenerate the curated tables and figures from
run directories, run these from the paper folder (each docstring gives the
exact arguments):

- `utils/summarize_results.py`
- `utils/plot_classical_cost.py`
- `utils/plot_estimators.py`
- `utils/plot_adaptive_outcomes.py`
- `utils/summarize_merlin.py`
- `utils/compare_costs.py`

## Configuration

`cli.json` is the authoritative paper-specific CLI schema:

- `--experiment {identities, scaling_probability, scaling_overlap, adaptive_outcomes, algorithm1_shots, gurvits, merlin_crosscheck, svm_theory}`.
- `--instance-seeds 0,1,2` overrides `instances.seeds`. The global `--seed`
  does not change the Haar instances.

The shared runtime injects the global flags (`--config`, `--outdir`,
`--seed`, `--dtype`, `--device`, `--log-level`). Only `--device cpu` and
`--dtype float64` are accepted.

Key config blocks:

- `instances.grid`: a list of `[m, n, k]` (modes, input photons, adaptive
  measurements).
- `instances.family`: required, with no default.
  - `full_prefix`: U_j depends on p_1..p_j. This is the general model, used
    by E1-E7.
  - `last_outcome`: U_j depends on p_j only. Used by the MerLin adaptation.
- `instances.seeds`: Haar seeds. U_0 and each outcome-dependent U_j are drawn
  from `SeedSequence([seed, j, *prefix])`. The second interferometer V of each
  pair uses `seed + 1000003`.
- One block per experiment, named after it: `identities.tolerance`,
  `scaling_probability.*`, `scaling_overlap.*`, `adaptive_outcomes.*`,
  `algorithm1_shots.*`, `gurvits.*`, `merlin_crosscheck.*`.

## Data

No dataset, pretrained model or external asset is used, and nothing is
downloaded. Every experiment draws seeded Haar-random unitaries at run time
with `scipy.stats.unitary_group`, as described under Configuration. These are
the paper's own objects (its claims hold for arbitrary interferometers), not
substitute data. The only cached file is the paper PDF, at
`data/adaptive_linear_optics_qml/sources/` (gitignored). The SVM extension
(E8) would need a dataset of our own choosing, and is BLOCKED.

## Results Obtained and Comparison with the Paper

The paper reports **no numerical values**, so "paper value" means the
analytical statement being tested. "Reproduced value" is our measurement on
synthetic seeded Haar instances (validity level V4). Full-precision tables:
[`results/phase03_summary.md`](results/phase03_summary.md).

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Eqs. 27-28 | Adaptive output probability as a sum of C(k+r-1, r) permanents | exact identity | max abs error 8.3e-16 over 400 instances (m 4-8, n 1-4, k 0-3) | 8.3e-16 | Yes (tolerance 1e-10) | N/A | Supported | 5 | Brute-force oracle never uses permanents |
| Eqs. 26, 31 | k = 0 probability and overlap | exact identity | max abs error 4.1e-16 | 4.1e-16 | Yes | N/A | Supported | 5 | Also matches Perceval SLOS |
| Lemma 1 (Eq. 35), Eq. 34 | Inner product of adaptive output states | exact identity | max abs error 4.1e-16 on 17,275 (p, q) pairs; Eq. 39 8.4e-14 | 4.1e-16 | Yes | N/A | Supported | 5 | Index reading of Eqs. 36-38 from App. C confirmed |
| Table 2 | Probability-estimation cost C(k+r-1, r) | grows as C(k+r-1, r); polynomial iff k, r = O(log m) | time linear in term count (log-log slope 1.07, about 32 us/term); max 244 ms at k = r = 8, m = 16 | N/A | N/A (no paper numbers) | Yes | Supported (trend) | 3 | Finite sizes only (m = 16, n = 8) |
| Tables 3-4 | Overlap-estimation cost C(n, r)^2, peaking at r = n/2, no k dependence | C(n, r)^2, peak at r = n/2, k-independent | slope 0.91 vs C(n, r)^2; peak r = n/2 (or the adjacent integer) for n = 2-12; 1.2% spread over k = 1-6 | N/A | N/A | Yes | Supported (trend) | 3 | E4b PARTIAL: n <= 12 |
| Eq. 16 | C(n+k, n) adaptive outcomes | C(n+k, n) | equal for every instance (m 6, 8; n 1-4; k 1-4) | 0 | Yes | Yes | Supported | 5 | Mean r/n rises with k (0.15 to 0.50 at m = 8, n = 4) |
| Eq. 17, Algorithm 1 | Shot-based estimate of the normalised overlap (kernel) | normalised overlap O (Eq. 39) | converges at T^-0.48 to Pr_V[q]·O (two-device) and 2 Pr_p Pr_q O / (Pr_p + Pr_q) (single-device); ratio to O 0.38 +- 0.15 and 0.15 +- 0.02 | error vs O plateaus at 0.04-0.05 | No | Convergence rate yes | Partially supported | 5 | See "Main finding" below |
| Lemma 2, App. B | Gurvits estimator: additive error ~ \\|\\|A\\|\\|^n / sqrt(N) | error ~ N^-1/2 | slopes -0.48 to -0.51; sqrt(N)·err / \\|\\|A\\|\\|^n <= 0.14 | N/A | Yes (within bound) | Yes | Supported | 3 | Lemma 3 untested (E7 PARTIAL) |
| Algorithms 2-5 | SVM with an adaptive feature map | no values | not run | N/A | N/A | N/A | Not tested | N/A | BLOCKED: unspecified in the paper. Structural checks in "Consistency checks of Algorithms 2-5" |

![Cost of the classical algorithms](results/classical_cost.png)

*Fig. 1: (a) Eq. 28 cost over (k, r), with term counts as cell text
(Table 2). (b) Lemma 1 cost versus r, peaking at r = n/2 (Tables 3-4).
(c) Lemma 1's time is flat in k, while the Eq. 34 sum varies with k. Numerical
verification on seeded Haar instances, 3 seeds.*

![Estimator convergence](results/estimators.png)

*Fig. 2: (a, b) Algorithm 1 converges to its own expectation at T^(-1/2), but
its error against the normalised overlap plateaus. (c) The Gurvits estimator
on row-repeated U_{s,t} follows N^(-1/2). 5 seeds in (a, b), 3 in (c).*

![Adaptive outcomes](results/adaptive_outcomes.png)

*Fig. 3: (a) effective number of adaptive outcomes (participation ratio)
against the C(n+k, n) count of Eq. 16. (b) fraction of photons detected in
the adaptive measurements versus k (m = 8). 5 seeds.*

**Main finding beyond the paper.** Algorithm 1 implements the paper's
Eq. 17, which is written with the *unnormalised* post-measurement state of
Eq. 15. So it estimates `Pr_adap[q] * |<phi|psi>|^2`, not the normalised
overlap of Eq. 39 that the classical algorithm computes and the kernel needs.
Dividing by an estimate of `Pr_adap[q]` restores the kernel. This costs about
`T / (Pr[p] Pr[q]^2)` runs and leaves the complexity conclusions intact. Used
as printed, the kernel algorithms (Algorithms 4-5) would build a
non-symmetric Gram matrix.

### Consistency checks of Algorithms 2-5 (post-handoff extension)

The SVM pipeline cannot be *run* faithfully, because the paper specifies no
feature map, data or settings. But Algorithms 2-5 rely on properties that
must hold for **any** feature map, and random adaptive devices can falsify
those properties. This extension is labelled as such: it trains nothing and
makes no accuracy claim. 15 instances: (m, n, k) in {(5,3,1), (6,3,2),
(6,4,2)}, 5 seeds each. Run
`outdir/extension/svm_theory/run_20261106-100129`; code `lib/svm_checks.py`.

| Check | Question | Result | Verdict |
|---|---|---|---|
| T1 | Does Eq. 24 (label probability) equal what Algorithms 2-3 estimate by post-selection (Eq. 25)? | No, in all 15 instances. Gap median 0.14, max 0.47. Simulated sampling matches the corrected `<psi_p\|B^dagger Pi_y B\|psi_p> / Pr[p]` to within 0.003 | Eq. 24 omits the conditioning and normalisation on the adaptive outcome |
| T2 | Is the normalised overlap (Eq. 39) a valid kernel (Def. 2)? | Yes, 15/15: symmetric, diagonal 1, min eigenvalue 0.30 | Valid |
| T3 | Is the Gram matrix Algorithm 4 actually estimates a valid kernel? | No, 0/15: it equals Pr[p_l']·O, asymmetric by up to 0.14, diagonal 0.10-0.58 | Not a kernel as printed |
| T4 | Does prediction (Algorithm 5) use the training kernel? | No: it uses exactly the transpose. Mismatch up to 0.14 | Train/predict mismatch as printed |

All four failures share one cause: the paper's formulas leave out the
normalisation by the adaptive-outcome probability (see the Algorithm 1
finding above). Dividing each estimate by the empirical outcome probability
restores a valid, consistent kernel O. Reading assumption for T1:
BS(theta) acts on the unmeasured modes and N bins the final outcome.

## Fair Baselines

The paper's comparative claims are about **computational cost**: running the
adaptive device versus simulating it with the paper's own classical
algorithms (Eq. 28, Lemma 1, Gurvits). Those algorithms are the fair baseline
for these claims, and they were reproduced above, so the baseline state is
`FAIR_AND_REPRODUCED`. No new baseline was needed. The protocol was frozen
before the comparison (`LOG.md`, "Phase 5 Comparison Plan"). It matches the
same quantity at the same additive precision ε (0.01, 0.05) and failure
probability δ = 0.05, and uses a predeclared polynomial/super-polynomial
rule. The tables come from `utils/compare_costs.py` and are in
[`results/phase05_comparison.md`](results/phase05_comparison.md).

![Cost comparison](results/phase05_cost_comparison.png)

*Fig. 4: (a) inner-product terms at m = 2n. (b) At fixed (n, r, k), Lemma 1's
term count is constant in m while Eq. 34 grows. (c) The overlap window: the
quantum outcome count C(n+k, n) stays polynomial for k = 1, while the
classical Lemma 1 cost explodes for n = m/2. Analytic counts, no hardware.*

| Claim | Outcome |
|---|---|
| **CC1, Table 2.** A quantum advantage for probability estimation needs both n and k > log m | **Supported** as a scaling statement relative to the paper's algorithm. The classical cost is C(k+r-1, r) terms (exact, time linear in it). The quantum cost is a fixed 18,445 shots at ε = 0.01. The regime map matches Table 2 in 9/9 cells |
| **CC2, Tables 3-4.** Overlap advantage window at k = O(1), n = O(m) | **Partially supported.** The counting and the window reproduce exactly (9/9 window cells). But Algorithm 1 as printed estimates Pr[q] × overlap, and correcting it costs about T / (Pr[p] Pr[q]^2) runs. The window also needs many photons to land on the adaptive modes, while only 6-17% do on Haar devices at k = 1 |
| **CC3, Lemma 1.** The inner product needs C(n, r)^2 terms, with no explicit k dependence | **Supported.** Time varies 1.2% over k = 1-6, and the count is constant in m while Eq. 34 grows (it overtakes Lemma 1 at m = 20 for n = 8). Near m = 2n, Eq. 34 can have fewer terms but is still slower from n = 3 on |

Commensurability:

- Quantum vs classical cost: partially commensurable. The cost units differ,
  so only scaling is compared.
- Quantum wall-clock: evidence missing (no hardware).
- Lemma 1 vs Eq. 34: commensurable.
- MerLin vs the classical algorithms: incomparable on the advantage axis,
  because MerLin is itself a classical simulator.

**No quantum advantage is claimed.** All quantum-vs-classical statements are
asymptotic counting statements relative to the paper's own classical
algorithms, and better classical algorithms may exist (as the paper notes).
At every size we could simulate, the classical computation is far cheaper:
0.04 ms per Lemma 1 inner product for n <= 4, against 3e4-9e5 device runs for
Algorithm 1 at ε = 0.01.

## Photonic Assessment and MerLin Extension

**Status: `PARTIAL_MERLIN_TRANSLATION`.** This is an adaptation, not part of
the reproduction.

The paper is natively linear optics, so the MerLin adaptation builds its
device directly (`lib/adaptive_merlin.py`):

- U_0 is a `pcvl.Unitary`.
- Each adaptive stage j adds a photon-number-resolving detector on mode j-1
  and an `FFCircuitProvider` that selects U_j from the outcome.
- The resulting `perceval.Experiment` is simulated with
  `merlin.FeedForwardBlock` in FOCK space.

**Result.** On 175 seeded instance pairs (m 4-8, n 2-4, k 1-3, 5 seeds),
MerLin matches the independent oracle and the closed forms to machine
precision. Max differences:

- joint and final probabilities (Eqs. 27-28): 5e-16;
- branch states: 6e-16;
- Lemma 1 inner products: 4e-16;
- kernel (Eq. 39): 1.7e-15;
- Algorithm 1 success probability (8,870 pairs): 7e-16.

Every check passes the 1e-10 tolerance. Tables are in
[`results/phase04_merlin_summary.md`](results/phase04_merlin_summary.md).

**Why partial.** MerLin 0.4.1 has two limitations, both pinned by tests in
`tests/test_adaptive_merlin.py` and reported in
`ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md`:

1. **Silent wrong results.** When a stage's interferometer depends on
   *earlier* outcomes (the paper's general U_j(p_1..p_j)), MerLin silently
   uses the all-zero default configuration. Probabilities are off by up to
   about 0.1. Perceval's own feed-forward simulator handles these cases
   correctly and agrees with our oracle. The adaptation is therefore
   restricted to interferometers that depend only on the latest outcome, a
   valid sub-family of the paper's model.
2. **Spurious error.** MerLin raises
   `ValueError: Cannot place N photons into M modes` whenever more photons
   than remaining modes can survive to a later stage (n > m - k), which is a
   valid Fock situation.

Not translated:

- the classical-cost experiments (E4);
- outcome counting (E5);
- the classical permanent estimator (E7).

These have no photonic counterpart. The SVM pipeline (E8) is BLOCKED.

## Hardware-Aware Settings

| Field | Value |
|---|---|
| Computation space | FOCK (required for PNR; the only space `FeedForwardBlock` supports) |
| Detector model | PNR on the k adaptive modes; final modes read as full Fock occupations |
| Photons / modes | n = 2-4 / m = 4-8 (per configuration in the Phase 04 summary) |
| Input state | \|1^n 0^(m-n)> |
| Encoding | none (fixed Haar unitaries; the paper specifies no data encoding) |
| Measurement strategy | `MeasurementStrategy.probs(FOCK)`, `MeasurementStrategy.amplitudes()` |
| Postselection | none |
| Simulator / QPU | MerLin 0.4.1 `FeedForwardBlock`, Perceval 1.3.1, CPU, complex128; simulated, not hardware |
| Shots | n/a (analytic) |
| Wall-clock | 1,098 s for the full run; 0.014-0.35 s per instance (median per configuration) |
| Seeds | 0-4 |
| Noise / loss | none (ideal, lossless; `FeedForwardBlock` requires a noise-free experiment) |

Run it:

```bash
python implementation.py --paper adaptive_linear_optics_qml --config configs/merlin_crosscheck_merlin.json
```

## Limitations

- Sizes are small: m <= 24 and n <= 12 for timings, m <= 8 for exact checks.
  The scaling claims are asymptotic, so the measurements show finite-size
  trends, not proofs. Asymptotic regimes are covered only by the analytic
  regime map.
- Instances are Haar-random. These spread photons over many adaptive
  outcomes. The CC2 advantage window needs interferometers that concentrate
  photons on the adaptive modes, which we did not construct.
- Lemma 3 (the Aaronson-Hance estimator) is not tested. The SVM pipeline
  (Algorithms 2-5) is not run as a classifier; only its structural
  consistency is checked (T1-T4).
- The corrected Algorithm 1 estimator (dividing by the empirical
  `Pr_adap[q]`) is costed analytically, not run.
- The MerLin adaptation covers only interferometers that depend on the
  latest adaptive outcome, with n <= m - k (MerLin 0.4.1 bugs). Everything is
  simulated, ideal and lossless; there was no hardware run.

## Tests

```bash
cd papers/adaptive_linear_optics_qml
pytest -q    # 59 tests
```

The tests cover:

- the oracle against Perceval SLOS, plus the homomorphism and normalisation
  checks;
- each closed-form equation against the oracle;
- the estimators (Gurvits unbiasedness, Algorithm 1 converging to its
  expectation);
- the MerLin adaptation (exact probabilities, branch states and Lemma 1
  inner products; FOCK and PNR actually used; unsupported devices rejected;
  both MerLin bugs pinned);
- the Algorithms 2-5 consistency checks (probabilities, the appended-stage
  equivalence, the kernel relations K = Pr·O and F = K^T);
- a tiny end-to-end run of every experiment through `train_and_evaluate`.

## Citation and License

```bibtex
@article{chabaud2021quantum,
  title   = {Quantum machine learning with adaptive linear optics},
  author  = {Chabaud, Ulysse and Markham, Damian and Sohbi, Adel},
  journal = {Quantum},
  volume  = {5},
  pages   = {496},
  year    = {2021},
  doi     = {10.22331/q-2021-07-05-496}
}
```

The paper is CC BY 4.0. Cite it when reusing this reproduction.
