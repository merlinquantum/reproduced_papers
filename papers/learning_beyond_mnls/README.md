# When Quantum and Classical Models Disagree: Learning Beyond Minimum Norm Least Square - Reproduction

Status: complete: theorem checks E1-E10, extension E11, MerLin photonic adaptation P5/P11, fair
comparison and an executed walkthrough notebook `notebook.ipynb`. Every number below comes from the run
summaries in `results/`.

## Reference and Attribution

- Paper: When Quantum and Classical Models Disagree: Learning Beyond Minimum Norm Least Square (arXiv preprint, v3 dated 25 Jun 2026)
- Authors: Slimane Thabet, Léo Monbroussou, Eliott Z. Mamon, Jonas Landman
- arXiv: https://arxiv.org/abs/2411.04940 (v3)
- Published version: npj Quantum Information 12, 81 (2026), DOI 10.1038/s41534-026-01217-y (not accessed; arXiv v3 is reproduced)
- Original repository: none found (paper, arXiv, Hugging Face and web searched in Phase 01)
- License and attribution: cite the arXiv paper (see Citation and License). The local PDF copy is kept under `data/learning_beyond_mnls/sources/` and is not committed.

## Original Paper

The paper views variational quantum circuits (VQCs) as linear models
f_Q(x) = beta_Q . phi(x) over a fixed feature map phi. Classical gradient descent or
kernel ridge regression on the same features converges to the minimum norm least
square (MNLS) estimator beta_MNLS = Phi^T (Phi Phi^T)^-1 y. The authors show that
random-feature regression dequantizes the MNLS solution (Thm 1), that a quantum
separation requires ||beta_Q|| >> ||beta_MNLS|| (Thm 2), and bound these norms for
Fourier models (Thms 3-5), with a norm estimator from samples of f_Q (Prop 1), a
discrete-log example, and a concentration discussion (Thm 6).

## Reproduction Scope, Claims, and Deviations

The paper has no numerical experiments, so the reproduction checks its theorems numerically
in the paper's own setting, against pass rules fixed before any run (listed below the table):

| ID | Paper result | Check |
|---|---|---|
| E1 | Thm. 7 | GD, heavy-ball momentum and KRR converge to beta_MNLS; Adam (not covered by the paper) is also run |
| E2 | Thm. 1, Eq. 16 | RF regression error against f_MNLS vs D (uniform and importance sampling) |
| E3 | Thms. 3, 9, Lemma 8 | lambda_min(K), s^2 and ||beta_MNLS|| over (M, p) |
| E4 | Thms. 4, 10, 11 | ||beta_Q||^2 of Haar-random ternary and Golomb models |
| E5 | Thms. 5, 14, 15 | re-uploading model norms against Eq. H5 |
| E6 | Prop. 1 | norm estimator from samples, exact and with shot noise |
| E7 | Sec. V A | concentration Var_x f vs n |
| E8 | Sec. IV E, App. I | discrete-log model identities |
| E9 | Thm. 6 | norm, variance and sup of random-coefficient functions |
| E10 | Thm. 8, Cor. 1 | sup-distance vs norm-gap inequalities |
| E11 | **extension** | do trained VQCs leave the MNLS? Baselines: MNLS, RF, ridge-CV, RBF-CV |

Pass rules, fixed before any run:
- Exact identities (Prop. 1, Lemma 8 E[s^2], the discrete-log expansion, the Thm. 7 limit): relative error
  <= 1e-8 when deterministic, within 3 Monte Carlo standard errors when sampled.
- Expectations (Thms. 10, 11, 14 / Eq. H5, Thm. 6 item 1): the analytic value lies in the 95% CI of the
  sample mean.
- Scaling laws (Thms. 1, 3, 4, 5, 9): the fitted exponent or base is reported with a 95% CI; a law counts as
  contradicted only if the CI excludes it.
- Inequalities (Thm. 8 / Cor. 1, Thm. 6 items 2 and 3): the fraction of instances that satisfy them, with
  sup norms computed as lower bounds.
- C11 (E11 and P11): a configuration is "far from MNLS" if the median of
  ||beta_Q - beta_MNLS|| / ||beta_MNLS|| over seeds exceeds 0.1 and the 5-seed range excludes 0.05, on
  interpolating fits only (train MSE <= 1e-8); a test-MSE difference counts only beyond 2 SE.

Deviations and conventions fixed in code (details in the `lib/` docstrings):
- Ternary encoding generator H = sum_k 3^k Z_k / 2, Golomb generator diag(ruler) (the paper's
  factors 1/2 would give non-integer frequencies).
- Golomb rulers: optimal for N <= 16, Erdos-Turan construction for N = 32, 64.
- The paper counts p inconsistently in Thms. 4/10/11, so every norm is reported under three
  p conventions.
- Sup norms are lower bounds (FFT grid plus local refinement).
- Discrete-log map completed by the identity outside Z_q^*, q the largest prime <= 2^n.

## Project Layout

```text
papers/learning_beyond_mnls/
|-- cli.json, configs/            runtime CLI schema; one JSON per experiment (paper, smoke, timing, MerLin)
|-- lib/
|   |-- runner.py                 train_and_evaluate(cfg, run_dir): dispatches E1-E11, P5, P11
|   |-- data.py, seeding.py       synthetic Fourier data, keyed random streams
|   |-- quantum.py, vqc.py        exact quantum Fourier models (E4-E8), trainable VQC (E11)
|   |-- linear_models.py          MNLS, GD/momentum/Adam, RF regression, ridge-CV, RBF-CV (B1-B4)
|   |-- analysis.py               Fourier grids, sup estimates, statistics helpers
|   |-- experiments.py            E1-E11
|   |-- photonic_merlin.py        MerLin photonic Fourier model and permanent-based reference
|   |-- photonic_experiments.py   P5, P11
|   `-- experiment_logging.py     run.log / run_status.json contract
|-- tests/                        126 tests (pytest)
|-- utils/                        summaries, plots, Phase 5 comparison, readout checks
|-- results/                      curated tables, JSON and figures (README links point here)
`-- outdir/                       raw runs (not committed)
```

## Install and How to Run

```bash
pip install -r papers/learning_beyond_mnls/requirements.txt

# From the repo root
python implementation.py --paper learning_beyond_mnls --help
python implementation.py --paper learning_beyond_mnls --config configs/smoke.json
python implementation.py --paper learning_beyond_mnls --config configs/e4_random_quantum_norms_original.json --device cuda:0

# From inside papers/learning_beyond_mnls
python ../../implementation.py --config configs/smoke.json
```

The walkthrough notebook `notebook.ipynb` is the entry point to the results. It recomputes small live versions
of the experiments and loads the full runs from `results/`. To execute it top to bottom in a fresh kernel
(under a minute on one CPU):

```bash
python papers/learning_beyond_mnls/utils/execute_notebook.py \
  --output papers/learning_beyond_mnls/outdir/notebook_exec/notebook.ipynb
```

## Configuration

- `configs/defaults.json`: light runnable default (tiny E3).
- `configs/<experiment>_original.json`: paper setting for E1-E10.
- `configs/e11_vqc_vs_mnls_extension.json`: the full E11 extension protocol (kept as the reference, not run).
- `configs/e11_vqc_vs_mnls_reduced.json`: the E11 grid that was run (reduced, lr not tuned).
- `configs/<experiment>_smoke.json`: tiny code-path checks (not evidence); `configs/smoke.json` is a tiny E11.
- `configs/*_timing.json`: Phase 2 timing probes (not evidence).
- `configs/p5_photonic_random_norms_parity_merlin.json`, `configs/p11_photonic_vs_mnls_parity_merlin.json`:
  the Phase 4 photonic adaptation (MerLin, parity readout), kept separate from the paper configs. The
  `*_smoke.json` variants also use parity. `readout` (`parity_n0` or `mean_n0`) is required.
- `configs/p5_photonic_random_norms_merlin.json`, `configs/p11_photonic_vs_mnls_merlin.json` and
  `configs/p11_photonic_vs_mnls_many_modes*.json`: the superseded single-photon readout (`mean_n0`), kept so
  those runs stay reproducible.
- Experiment parameters live under `params.<experiment name>`; `experiment.name` selects one.
- `cli.json`: authoritative CLI schema (`--experiment` overrides `experiment.name`). Global flags
  (`--seed`, `--device`, `--outdir`, ...) come from the shared runtime.

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `config_snapshot.json`, `run.log`,
`run_status.json`, `metrics.json` (summary with the paper's analytic values) and `records.json`
(one record per draw or fit).

## Data

The paper is purely theoretical and ships no dataset, splits or pretrained weights, so
there is nothing to download. Every experiment generates synthetic data on the fly from
the distributions that the theorems define:

- inputs x ~ U[0, 2 pi)^d;
- integer Fourier spectra with features phi(x) = p^-1/2 [cos(omega^T x), sin(omega^T x)];
- random Fourier targets rescaled so that sup |f*| <= 1, with no label noise;
- Haar-random unitaries for the quantum models;
- iid U[-sigma, sigma] coefficients for Thm. 6.

This is the paper's own setting, not a substitute dataset. Generation is deterministic
given the config `seed`; rerunning a config regenerates its data. The generators are in
`lib/data.py` and `lib/quantum.py`, the keyed seeding in `lib/seeding.py`, and their required
properties are tested in `tests/test_data.py` and `tests/test_quantum.py`.

`data/learning_beyond_mnls/sources/` holds only the paper PDF, which is not committed.

Limitation: results cover synthetic Fourier-model data only. The paper makes no
real-dataset claim, and this reproduction makes none either.

## Results Obtained and Comparison with the Paper

All runs ran on the remote machine reproduced-papers-2 (E11 on its CPU), seed 42. Scope labels: E1-E10 are
**synthetic-data, paper setting, multi-seed** (the theorems' own distributions). E11 is a **partial RED-tier
run** (extension, reduced grid, lr not tuned). The paper reports no numerical values, so "paper value" is
the analytic statement. Run directories and the generated table: `results/phase3_summary.md`
(`utils/summarize_results.py`).

"Paper value" is the paper's analytic statement, since the paper reports no numbers. Delta is the measured
value minus the analytic one where a single number exists. Every run uses base seed 42 with keyed
per-draw streams (`lib/seeding.py`). The repetitions column gives the independent draws behind each
statistic.

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds / repetitions | Comment |
|---|---|---:|---:|---:|---|---|---|---|---|
| Thm. 7 (E1) | C1: GD / momentum / KRR converge to beta_MNLS | rel. distance -> 0 | max 4.1e-10 over 60 fits | 4.1e-10 | yes (rule <= 1e-8) | yes | supported | 5 data reps | Adam (not covered by the paper) ends a median 0.74 away |
| Thm. 1, Eq. 16 (E2) | C2: \|\|f_RF - f_MNLS\|\| = O(M / sqrt(D)) | slope -0.5 in D | -0.508 to -0.683 | -0.008 to -0.183 | 95% CI contains -0.5 in 5/6 groups | yes | supported | 10 data seeds x 10 RF draws | -0.68 at M = 20 (double-descent point D = M/2); D >= 4M fits -0.503 to -0.506 |
| Thms. 3, 9, Lemma 8 (E3) | C3: lambda_min(K) > 1/2 w.h.p. for p >> M^2; \|\|beta_MNLS\|\| = O(M); E[s^2] = (M-1)/(2p) | analytic | s^2 inside CI at 28/32 points; \|\|beta\|\| <= sqrt(2M) in 100% of draws with lambda_min > 1/2 | inside CI (28/32) | yes | yes (one curve in p / M^2) | supported; O(M) bound loose (O(sqrt M) seen) | 200 draws per point | 4 misses from heavy-tailed s^2 at p >= 10^4 |
| Thms. 4, 10, 11 (E4) | C4: E\|\|beta_Q\|\|^2 = p/(N+1) | growth base 1.535 (ternary), 2.204 (Golomb) | inside CI 28/28; bases 1.534, 2.20 | -0.001, -0.004 | yes | yes | supported | 1000 Haar draws (200 for n = 9, 10) | p = full spectrum size resolves the paper's p-counting inconsistency |
| Thms. 5, 14, 15 (E5) | C5: E\|\|beta\|\|^2 ~ p/N (Eq. H5) | H5 | p/(N+1) inside CI 14/14; H5 inside 11/14 | H5 too high by N^2/(N^2-1) at N <= 8 | partial (H5 prefactor) | yes | supported asymptotically | 500 Haar draws | p/(N+1) is exact |
| Prop. 1 (E6) | C6: \|\|beta\|\| = sqrt(p (2 E f^2 - E[f]^2)) | exact identity | rel. error <= 0.18% (K = 10^5 exact f) | <= 0.0018 | yes | yes | supported | 5 models x 20 estimates | finite shots bias it upward, up to 14.3% (not stated in the paper) |
| Sec. V A (E7) | C7: Var_x f = \|\|beta\|\|^2 / p ~ 2^-n | base 0.5 per qubit | identity to machine precision; bases 0.510 (ternary), 0.524 (Golomb) | +0.010, +0.024 | yes | yes | supported | 100 models, 10^4 x | |
| Sec. IV E, App. I (E8) | C8: DLP expansion, RF factor sqrt(2)^n, Var = 1/4 | exact | expansion error 1.1e-15; factor exact; Var = 1 | 1e-15; Var x4 | identities yes; Var no | - | identities supported | deterministic, n = 3-8 | Var = 1/4 holds for the projector (1+Z)/2, Var = 1 for +-1 labels |
| Thm. 6 (E9) | C9: \|\|beta\|\|^2 ~ (2/3) p sigma^2; Var bound; \|f\| <= 1 w.h.p. | analytic | items 1, 2 hold 24/24 groups; item 3 holds for c <= 1 (except p = 4) | inside CI | yes (items 1, 2) | yes | supported; item 3 constant-dependent | 100 draws | the paper leaves the constant unstated |
| Thm. 8, Cor. 1 (E10) | C10: E34, E35 | inequalities hold | both hold 30/30 (and 39/39 on E11 models) | - | yes | - | supported | 5 reps x 20 point sets | c = P = 400 for p = 200 makes Cor. 1 item 2 weak |
| Fig. 1, Sec. III B (E11, extension) | C11: trained VQCs leave MNLS | none (no evidence in the paper) | 39/360 fits interpolate; far from MNLS in 4/4 eligible groups (rel. distance 0.61-3.48) | N/A | N/A | - | partially supported (Phase 5) | 5 seeds per configuration | test MSE worse than MNLS by > 2 SE in 4/4; partial RED-tier run, lr not tuned |
| E4/E5/E7 laws, photonic (P5, MerLin adaptation) | C4/C5/C7 for linear optics | 2-design value (Tr O^2 + (Tr O)^2)/(N(N+1)); slope -1 | ratio 0.96-1.06; slopes -0.75, -0.86 | -4% to +6%; +0.25, +0.14 | R1 not evaluable (control 9/12) | approximately | adaptation; not a reproduction | 200 draws per group | hardware fields: "Hardware-Aware Settings" |
| E11, photonic (P11, MerLin adaptation) | C11 for linear optics | none | 12/50 fits interpolate; 0 eligible groups | N/A | N/A | - | unresolved (Phase 5) | 5 reps x 2 inits | parity readout; hardware fields: "Hardware-Aware Settings" |

Figures (each stamped with its scope label and source run):

- `results/e2_rf_convergence.png`: RF error vs D.
- `results/e3_kernel_concentration.png`: P(lambda_min > 1/2) and the MNLS norm vs p / M^2.
- `results/e4_norm_scaling.png`: measured / predicted E\|\|beta_Q\|\|^2.
- `results/e9_thm6_sup.png`: sup \|f\| and P(sup <= 1) vs p.
- `results/e11_vqc_vs_mnls.png`: distance from MNLS and test MSE of interpolating VQCs.

Classical Adam on the same features (E1) also ends 72-79% away from MNLS. So E11's "beyond MNLS" reflects
the optimisation dynamics and parameterisation, not quantumness as such.

## Photonic Assessment and MerLin Extension

**Status: `PARTIAL_MERLIN_TRANSLATION`** (an adaptation, not part of the paper). The decision rules R1
(norm law), R2 (concentration) and R3 (the C11 rule above, applied to the photonic fits) were fixed before
the photonic runs.

**The model.** The photonic counterpart of the paper's re-uploading model (Eq. 18) is the photonic Fourier
model of Gan et al. (2022):

f(x) = <psi_in| U1^dag S(x)^dag U2^dag O U2 S(x) U1 |psi_in>

- n photons in m modes, entering as one photon in each of modes 0..n-1;
- U1, U2 are linear-optical interferometers;
- S(x) is a set of phase shifters, w_k x on mode k;
- O = (-1)^{n_0}, the photon-number parity of mode 0. It is read with photon-number-resolving (PNR)
  detectors from the Fock outcome probabilities: f(x) = sum_t (-1)^{t_0} p_t(x).

**Why the paper's framework still applies.** The spectrum is the set of differences of sum_k w_k s_k, so it
is integer, and the model is a linear model on Fourier features. Its beta_Q, beta_MNLS and the classical
baselines are therefore defined exactly as in the paper. Parity is nonlinear in n_0, so multiphoton
(permanent) terms enter f. A test checks that f reaches every frequency of the Fock spectrum, which is the
MNLS feature map.

**Two encodings.**
- `photon_number`: one phase shifter. Spectrum {-n..n}, the Pauli analogue.
- `exponential`: w_k = (n+1)^k. W = n (n+1)^(m-2), the ternary analogue. The spectrum has gaps from m = 4.

**What is tested.** Haar-random interferometers are Haar on U(m), not on the N-dimensional Fock space, so
the paper's 2-design laws need not transfer.

| Item | Paper analogue | Translated? |
|---|---|---|
| P5: random photonic models, Haar U(m) (MerLin) vs Haar U(N) on the same Fock space (control) | E5, E7 (and E4's law) | yes |
| P11: trained MZI meshes vs MNLS, same data, baselines and rules as E11 | E11, E10 on trained models | yes |
| E1-E3 | classical GD / RF / kernel statements | no photonic content |
| E6 | Prop. 1 estimator | translatable, excluded to keep scope tight |
| E8 | discrete-log permutation | no linear-optical implementation (fundamental) |
| E9 | Thm. 6 | the paper gives no circuit |

### P5: random photonic models (parity readout)

Run `outdir/run_20261208-193920/`: 12 groups x 200 draws x 2 arms, 34 s on the rp-2 CPU. Scope: photonic
adaptation, simulated lossless PNR, multi-draw. Generated table: `results/phase4_summary_parity_p5.md`.
Figure: `results/p5_photonic_norms_parity.png`.

- MerLin agrees with an independent permanent-based Fock simulation to 2.1e-15.
- **R1, norm law: not evaluable.** The 2-design control contains the predicted E Sum|c|^2 =
  (Tr O^2 + (Tr O)^2)/(N(N+1)) in only 9/12 groups, below the predeclared validity threshold of 10/12.
  Descriptively, the photonic arm contains it in 10/12, and the measured/predicted ratios are 0.96-1.06
  (photonic) and 0.96-1.09 (control).
- **R2, concentration.** These are log-log slopes of E Var_x f against N; the 2-design reference is -1.

  | Arm, encoding | Slope | 95% CI |
  |---|---:|---|
  | photonic, exponential | -0.75 | [-0.91, -0.58] |
  | photonic, single-mode | -0.86 | [-1.05, -0.66] |
  | control, exponential | -0.90 | [-0.97, -0.83] |
  | control, single-mode | -0.96 | [-1.10, -0.83] |

- **Post hoc** (labelled as such). The photonic Var_x f is 0.89-1.26 times the control's for N <= 70. At
  (n, m) = (4, 6), N = 126, it rises to 1.97 (exponential) and 1.57 (single-mode).

**P5 verdict.** With a multiphoton readout, random linear-optical Fourier models reproduce the 2-design mean
square to within 10%. They concentrate with N at about the 2-design rate, slightly slower for the
exponential encoding. A departure appears only at the largest m tested. Reduced scope: N <= 126.

### P11: trained photonic models vs MNLS (parity readout)

Run `outdir/run_20261208-194031/`: 50 fits plus 25 baseline rows, 1 h 29 min on the rp-1 CPU. Scope: photonic
adaptation, synthetic data, reduced-scope validation, lr not tuned. Generated table:
`results/phase4_summary_parity.md`. Figure: `results/p11_photonic_vs_mnls_parity.png`.

- **Interpolation: 12/50 fits**, after 272 to 16489 Adam steps.

  | Case | M | Interpolated (small / uniform init) | Median rel. distance to MNLS |
  |---|---:|---|---:|
  | exponential, 2 photons, 3 modes | 6 | 2/5 / 0/5 | 1.94 (small) |
  | exponential, 2 photons, 4 modes | 10 | 2/5 / 1/5 | 3.06 / 1.57 |
  | exponential, 3 photons, 4 modes | 16 | 0/5 / 0/5 | - |
  | single-mode, 3 photons, 4 modes | 4 | 2/5 / 3/5 | 1.06 / 0.94 |
  | single-mode, 4 photons, 5 modes | 5 | 1/5 / 1/5 | 0.54 / 1.27 |

- **Rule R3 is not evaluable**: no (case, init) group interpolates in all 5 repetitions.
- **Descriptively**, all 12 interpolating models end away from MNLS. Each has a larger norm (ratio >= 1.14)
  and a higher test MSE than MNLS, and none is closer to beta* than MNLS. That is the paper's C11 picture,
  but it is not a test of C11.
- **Thm. 8 on the interpolating fits.** E35 holds 12/12 and E34 holds 9/12. The 3 E34 misses (by 3-16%) are
  single-mode cases with a constant feature. There ||phi(x)||^2 = (p+1)/p, so the Cauchy-Schwarz bound
  carries an extra factor sqrt((p+1)/p) = 1.155 (p = 3) or 1.118 (p = 4). Two misses lie within that
  factor. The third exceeds it by 0.4%, which is plausibly an effect of interpolation not being exact; that
  is not verified. This explanation was found post hoc.
- **Fit quality.** Only 1/50 fits is worse than predicting the label mean. On identical data, the parity
  fit has a lower train MSE than the superseded single-photon-readout fit in 49/50 pairs
  (`utils/p11_paired_readout_comparison.py`, `results/p11_paired_parity_vs_mean_n0.json`).

**P11 verdict (C11, photonic): not testable by the predeclared rule.** All interpolating trained photonic
models leave MNLS with a larger norm and worse generalisation. That is consistent with C11 and with E11,
but it covers 12 fits. More steps or a tuned lr would be needed for whole groups to interpolate.

### Superseded: single-photon readout O = (2 n_0 - n)/n

The first P5/P11 runs read O = (2 n_0 - n)/n. They are kept for the record; the readout was replaced by
parity once the root cause below was found.

- **Root cause (verified).** For a Fock input, <n_0> = sum_i s_i |V_0i|^2. The readout is therefore
  single-photon interference:
  - no multiphoton terms enter;
  - the spectrum contains only the single-photon phase differences, which is 6 of the 45 MNLS frequencies
    for exponential (3,4) and 435 of 3186 for Golomb at m = 30;
  - f <= 2/n - 1.

  `utils/check_single_particle_readout.py` confirms this against the permanent reference to about 1e-15
  (`results/single_particle_readout_check.json`).
- **P5** (`outdir/run_20261208-125731/`, `results/phase4_summary.md`, `results/p5_photonic_norms.png`):
  - R1: the control 10/12, photonic 7/12.
  - R2 slopes: photonic -0.68 and -0.90, control -1.25 and -1.28 (inflated by the large Tr O of this
    observable).
- **P11** (`outdir/run_20261208-152734/`, `results/p11_photonic_vs_mnls.png`): 0/50 fits interpolate. In 3 of
  the 5 cases every fit is worse than the constant predictor (`results/p11_fit_vs_constant.json`). This is
  explained by the readout above, not by the lr.
- **Exploratory many-modes run** (Golomb, 2 photons, m = 10, 20, 30, M = 20). It
  was stopped by user decision after 6 of 9 fits and is not a validated run. 0/6 fits interpolate, with train
  MSE 0.44-1.03 times the label variance (`results/p11_many_modes_fit_vs_constant_*.json`).

## Hardware-Aware Settings (MerLin runs)

| Field | P5 parity (photonic arm) | P11 parity |
|---|---|---|
| Computation space | `ComputationSpace.FOCK` | `ComputationSpace.FOCK` |
| Detector model | photon-number resolving, ideal (efficiency 1, no dark counts) | same |
| Photon number | 2, 3, 4 | 2, 3, 4 |
| Number of modes | 3-6 | 3-5 |
| Input state | \|1,...,1,0,...,0> (one photon in each of modes 0..n-1) | same |
| Encoding | phase shifters w_k x: `photon_number` (mode 0) or `exponential` ((n+1)^k, modes 0..m-2) | same |
| Interferometers | fixed Haar U(m) as `pcvl.Unitary` | two trainable rectangular MZI meshes (`pcvl.GenericInterferometer`), 2 m (m-1) phases |
| Measurement strategy | `MeasurementStrategy.probs(computation_space=FOCK)`, then O = (-1)^{n_0} weighted over outcomes matched through `layer.output_keys` | same |
| Postselection | none | none |
| Simulator / QPU | MerLin 0.4.1 (merlinquantum 0.4.2) analytic simulator, float64, CPU of reproduced-papers-2 | same simulator, CPU of reproduced-papers-1 |
| Shot count | n/a (exact probabilities, shots = 0) | n/a |
| Gradients | n/a | exact autograd through the simulator |
| Wall-clock | 34 s total | 1 h 29 min total (5354 s of fitting) |
| Seeds | seed 42, keyed streams per draw | seed 42, 5 data repetitions x 2 inits, data keyed by (case, repetition) |

Simulated, lossless, perfectly indistinguishable photons; not hardware validation. Parity needs PNR
detectors: threshold detection cannot read it. The superseded runs used the same settings except the
measurement strategy (`mode_expectations(FOCK)`, reading <n_0>).

**Machines.** Two remote machines were used overall. Both have an NVIDIA L4 GPU and driver 580.126.20.
- **reproduced-papers-2:** every E1-E11 run, both P5 runs, and the P11 smoke run.
- **reproduced-papers-1:** both P11 runs. It was used because rp-2 was occupied.

The photonic metrics are exact float64 CPU simulations, so they do not depend on the machine. Only the
wall-clock times are not comparable across machines.

## Fair Baselines

The paper makes no empirical comparative claim, so the comparison is per claim. The protocol (baselines,
matching criterion and the decision rules above) was fixed before the table was generated. Table:
`results/phase5_comparison.md`, produced by

```bash
python utils/compare_phase5.py --e11 outdir/run_20261207-163420 --p11 outdir/run_20261208-194031 \
  --p11-superseded outdir/run_20261208-152734 --phase3-summary results/phase3_summary.json
```

- **Baselines.**
  - For C2 and the C3/C4 norm laws, the baseline is the paper's own analytic quantity, reproduced in E2-E4.
  - For C11, the paper gives none. The Phase 1 plan's B1 MNLS, B2 RF regression, B3 ridge-CV and B4 RBF-CV
    ran inside the E11 and P11 runs, on the same training set, target, 10^4-point test set and machine.
  - B1-B3 use exactly the quantum model's Fourier feature map, so they share its hypothesis space. C11 is
    about where training lands in that space, so this, not parameter count, is the matching criterion.
  - B3 and B4 tune on training folds only.
- **Not compared.** VQC vs photonic: different spectra, data and M. B4 at M <= 6, where its CV is degenerate.
- **Extension labels.**
  - C11 is an extension; the paper gives no evidence for it.
  - E11 (qubit) and P11 parity (photonic) are both **advantage evidence**, because B1-B4 ran under identical
    conditions. Both find no advantage.
  - The mean_n0 run is **superseded**, and the stopped many-modes run is **characterisation** only. Neither is
    used for any outcome.

| Claim | Systems compared | Outcome |
|---|---|---|
| C2: RF approximates MNLS at O(M / sqrt(D)) | RF vs exact f_MNLS (E2) | supported |
| C3 + C4: random quantum norms p/(N+1) vs MNLS norm O(M) | analytic laws (E3, E4) | supported, as two laws checked in their own settings |
| C11 (extension): trained quantum models leave MNLS | qubit VQC (E11) vs B1-B4 | partially supported: far from MNLS in 4/4 eligible groups, n <= 3 and Pauli n = 4 only; classical Adam also leaves MNLS (E1) |
| C11 (extension), photonic | MerLin parity model (P11, adaptation) vs B1-B4 | unresolved: no group interpolates in every repetition; the 12 interpolating fits are away from MNLS |

**Generalisation.** Every quantum and photonic model is worse than, or tied with, MNLS or ridge-CV on test
MSE in every case. For the VQC eligible groups the gap is +0.035 to +0.075, beyond 2 SE. For the photonic
interpolating fits it is +0.015 to +0.081 per case, with 2 of 4 cases tied within 2 SE. **No quantum or
photonic advantage is claimed or observed.**

**Cost.** E11 took 27329 s for 360 VQC fits on the rp-2 CPU. P11 parity took 5356 s, of which 5354 s was
photonic fitting (rp-1 CPU). B1-B4 are closed-form or small-CV solves on M <= 40 points and take seconds.

## Limitations

- Results cover synthetic data from the theorems' own distributions only.
- E11 is an extension with a chosen ansatz (hardware-efficient RY/RZ + CNOT ladder); its conclusions depend on that choice.
- E11 ran a reduced grid (depths {1, 2, 4}, one untuned lr per optimiser, 20000 steps). Only 39/360 fits
  interpolated, none for ternary n >= 4 or Pauli n = 6, so C11 is untested at larger n.
- Sup norms are lower bounds.
- Photonic adaptation (Phase 4): simulated, lossless, perfect PNR detection; Fock dimension N <= 126, so
  the P5 scaling fits span less than two decades.
- The first Phase 4 readout was single-photon interference. It was replaced by parity before the current
  runs. The superseded results are kept and labelled.
- P5 parity: R1 is not evaluable, because the 2-design control fell below its own validity threshold (9/12).
  The photonic-vs-control comparison is post hoc.
- P11 parity: only 12/50 fits interpolate and no group does so in every repetition. The predeclared C11 rule
  (R3) is therefore not evaluable. The lr is not tuned and the step cap is 20000.
- Thm. 8 E34 is checked with the factor-1 bound, which assumes ||phi(x)|| <= 1. With a constant feature the
  valid factor is sqrt((p+1)/p). One parity miss exceeds even that by 0.4%, and the cause is not verified,
  because the trained beta_Q is not saved.

## Tests

```bash
cd papers/learning_beyond_mnls
pytest -q
```

126 tests: generator properties from the synthetic-data specification, exact-coefficient
reconstruction against direct circuit simulation, linear-model convergence, the VQC, the
MerLin photonic model against an independent permanent-based Fock simulation, and a
smoke run of every experiment (including P5 and P11).

## Citation and License

```bibtex
@article{thabet2024quantumclassicaldisagree,
  title   = {When Quantum and Classical Models Disagree: Learning Beyond Minimum Norm Least Square},
  author  = {Thabet, Slimane and Monbroussou, L{\'e}o and Mamon, Eliott Z. and Landman, Jonas},
  journal = {arXiv preprint arXiv:2411.04940},
  year    = {2024}
}
```
