# Quantum Kernel Methods under Scrutiny: A Benchmarking Study

All in-scope experiments of the paper were run at paper scale with one seed.
Two additions go beyond the paper: a fair classical baseline and a MerLin
photonic adaptation. [`notebook.ipynb`](notebook.ipynb) walks through the
evidence and runs in about 4 minutes on a CPU.

## Reference and Attribution

- Paper: Jan Schnabel, Marco Roth (Fraunhofer IPA), "Quantum Kernel Methods
  under Scrutiny: A Benchmarking Study", arXiv:2409.04406 (v3, 28 Apr 2025),
  https://arxiv.org/abs/2409.04406
- Original code: QKMTuner,
  https://gitlab.cc-asp.fraunhofer.de/ipa-quantum/qkmtuner (cited by the
  paper). An earlier public copy is at https://github.com/JanSchnabel/QKMTuner.
  It was read for settings the paper does not state; no code is copied.
- Data: NH3 potential energy surface from G. Schmitz, Harvard Dataverse,
  https://doi.org/10.7910/DVN/C9ISSX (CC0 1.0). Fashion-MNIST from Zalando
  Research (MIT). The classification generators follow Bowles et al.,
  arXiv:2403.07059 (https://github.com/XanaduAI/qml-benchmarks, Apache-2.0).

## Original Paper

The paper asks which design choices make quantum kernel methods work. It
tunes and compares:

- two kernels: the fidelity quantum kernel (FQK), $|\braket{\psi(x)|\psi(x')}|^2$,
  and the projected quantum kernel (PQK), a classical kernel applied to
  Pauli expectation values of the encoded state;
- three kernel machines: kernel ridge regression (KRR), support vector
  regression (SVR) and support vector classification (SVC);
- data encoding circuits with 1 to 8 layers and up to 15 qubits;
- five dataset families, 64 datasets: two curves diff and hidden manifold
  diff (classification), Friedman #1, QFMNIST and the NH3 potential energy
  surface (regression). Each has 240 training and 60 test points (NH3: 155
  and 38).

Every model is tuned with Optuna (TPE) on five-fold cross-validation (CV).
The metrics are test MSE (targets scaled to [0, 1]) and test ROC-AUC. More
than 20,000 models are trained, all in noiseless statevector simulation.

Main claims:

- FQK and PQK perform alike.
- Neither beats tuned classical RBF kernels clearly.
- Regularization and the feature-scaling width (bandwidth, `w_e`) are the
  hyperparameters that matter; the numbers of qubits and layers matter least.
- Encoding circuits without entanglement are on par with entangling ones.
- For PQKs, both the measurement operator and the outer kernel matter.

## Reproduction Scope (including Updates and Deviations)

Each study is one dataset, model, kernel, circuit and layer count. It is a
100-trial Optuna TPE search on 5-fold CV. The best trial is refit on the
training set and scored once on the test set. All runs use seed offset 0
unless stated.

| Experiment | Paper | Config | Studies |
|---|---|---|---:|
| Performance grid: 64 datasets x 9 circuits x layers 1-8 x FQK / PQK, with RBF baselines | Figs. 4, 7, 8, G10-G12 | `performance_grid_original.json` | 13,050 |
| Hyperparameter importance (`n_qubits`, `n_layers` tuned too) | Figs. 5, 6 | `importance_original.json` | 792 |
| PQK design: 3 outer kernels x 9 measurement operators | Table 1, Table G1, Figs. 9, G19-G22 | `pqk_design_original.json` | 9,720 |
| Fair classical baseline, plus seed offsets 1 and 2 on five datasets (added) | claim C2 | `fair_baseline_classical.json`, `fair_seeds_e1min.json`, `fair_seeds_e1min_merlin.json` | 7,742 |
| MerLin photonic grid (added) | counterpart of Fig. 4 | `photonic_grid_original_merlin.json` | 28,320 |
| MerLin photonic importance (added) | counterpart of Figs. 5, 6 | `photonic_importance_merlin.json` | 440 |
| MerLin photonic PQK design (added) | counterpart of Table 1, Fig. 9 | `photonic_pqk_design_merlin.json` | 5,760 |
| Encoding strategies (App. G.4), kernel-target alignment training (App. H) | Figs. G14-G18, Table H2 | none | not run |

### Updates and deviations

- **Simulator.** The paper uses sQUlearn with the PennyLane statevector
  device. sQUlearn 0.12 needs 25-110 s for one 240 x 240 PQK Gram matrix,
  so `lib/statevector.py` simulates the same circuits in batches with
  PyTorch. Tests check its FQK and PQK Gram matrices against sQUlearn for
  all nine circuits (agreement within 1e-8).
- **Hyperparameter ranges and trial count.** The paper does not list them.
  They are taken from QKMTuner (GitHub copy, commit `18f134a`, which predates
  the version the paper cites):
  - 100 trials;
  - `C` in [1e-2, 1e7], `epsilon` in [1e-9, 1], KRR `alpha` in [1e-10, 1e2];
  - Gaussian `gamma` in [1e-3, 1e3], Matern and RationalQuadratic parameters
    in [1e-5, 1e5].
- **libsvm iteration cap.** The paper sets none. Here SVR and SVC stop
  after 1,000,000 iterations, because without a cap single studies ran for
  up to 18 hours. On 113 SVR / SVC studies run both with this cap and with a
  higher setting, the cap moves individual models but in no systematic
  direction: median SVR MSE ratio 1.00 (IQR 0.84-1.26), median SVC ROC-AUC
  change 0.000 (`results/iteration_cap_study_comparison_reduced.csv`).
- **ChebyshevPQC features** are clipped to [-1, 1] after scaling, because
  validation and test points can leave the fitted range and `arccos` is
  undefined there. The paper does not say how it handles this.
- **ROC-AUC.** The paper computes it from prediction scores; QKMTuner uses
  hard labels. Both are stored (`roc_auc_test`, `roc_auc_from_labels_test`),
  and the score-based one is reported.
- **ParamZFeatureMap** is built with `entangling=True`, following the
  paper's App. C.5 rather than the sQUlearn default.
- **Seeds.** The paper uses one unpublished seed. The base seeds here are
  those of the QKMTuner demo; `--seed-offset` gives independent repetitions.
- **Datasets.** The generator seeds, the QFMNIST preprocessing and the NH3
  internal coordinates are not published and are assumed (see Data).

## Project Layout

```text
papers/quantum_kernel_benchmark/
|-- README.md, INSIGHTS.md, requirements.txt, cli.json, notebook.ipynb
|-- configs/   defaults.json and the named runs: gate-based, photonic (*_merlin),
|              fair comparison (fair_*) and smoke configs
|-- lib/       runner.py (train_and_evaluate), data.py, circuits.py,
|              statevector.py, kernels.py, photonic_kernels.py (MerLin),
|              estimators.py, hpo.py, work_sharing.py, experiment_logging.py
|-- utils/     run_shards.py (sweep coordinator), analysis and plotting scripts
|-- tests/     pytest suite
|-- results/   curated figures and tables, and one per-study table per sweep
|-- assets/    photonic circuit drawings
`-- outdir/    raw runs (git-ignored)
```

## Install and How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r papers/quantum_kernel_benchmark/requirements.txt
```

Smoke run (Friedman d=5, one circuit, 5 trials, about 15 s):

```bash
# From the repository root
python implementation.py --paper quantum_kernel_benchmark --config configs/defaults.json

# From inside papers/quantum_kernel_benchmark
python ../../implementation.py --config configs/defaults.json
```

Notebook (needs the QFMNIST and NH3 files of "Data"):

```bash
cd papers/quantum_kernel_benchmark
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Paper-scale runs take hundreds of CPU-hours (the gate grid about 1,300,
the photonic grid about 500). Run them in shards, or let several jobs share
one study list with `utils/run_shards.py`:

```bash
# One shard of the gate grid; give each shard its own --outdir
python implementation.py --paper quantum_kernel_benchmark \
  --config configs/performance_grid_original.json \
  --shard-count 200 --shard-index 0 --outdir outdir/grid/shard_000

# A whole sweep on 6 local workers; jobs that share --claims-dir never run the same study
python papers/quantum_kernel_benchmark/utils/run_shards.py \
  --config configs/photonic_grid_original_merlin.json \
  --sweep-dir papers/quantum_kernel_benchmark/outdir/<sweep> --workers 6 \
  --claims-dir papers/quantum_kernel_benchmark/outdir/<claims> --study-order cost_descending
```

- `--device cuda:0` runs the gate-based simulation on a GPU.
- On a cluster, start one `run_shards.py` per job with a shared `--claims-dir`.
  Before a GPU job, `utils/check_device_equivalence.py` checks that the GPU
  kernels match the CPU ones; after a job ends early,
  `utils/release_claims.py` frees the studies it had claimed.
- `utils/sweep_coverage.py` checks that a set of sweep directories holds
  every planned study exactly once.
- The largest photonic studies (16 modes, 5 photons, 15,504 Fock states)
  need about 17 GB of memory per worker.

Analysis scripts read one or more sweep directories and write to `results/`.
Each refuses a sweep that is incomplete or has duplicate studies.

| Script | Produces |
|---|---|
| `utils/summarize_performance.py`, `utils/plot_performance.py` | Fig. 4, Figs. 8, G10, G12 and their tables |
| `utils/plot_correlations.py` | Figs. 7, G11 |
| `utils/plot_importance.py` | Figs. 5, 6 |
| `utils/analyze_pqk_design.py` | Table 1, Table G1, Figs. 9, G19-G22 |
| `utils/compare_photonic.py`, `utils/analyze_photonic.py` | photonic comparison and post-hoc analyses |
| `utils/compare_fair.py` | fair comparison tables and figures |
| `utils/export_study_tables.py` | `results/<label>_studies.csv.gz`, every study of a sweep |
| `utils/plot_photonic_circuits.py` | the circuit drawings in `assets/` (no sweep needed) |

Example, run from inside the paper folder with `PYTHONPATH=../..`:

```bash
python utils/summarize_performance.py --config configs/performance_grid_original.json \
  --sweep-dir outdir/<sweep> [more sweep directories] --out-dir results --label original_grid_offset0
```

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `config_snapshot.json`,
`run.log`, `run_status.json`, `results.jsonl` / `results.csv` (one row per
study) and `metrics.json`.

## Configuration

`cli.json` is the authoritative CLI schema. Paper-specific flags:

| Flag | Config key | Meaning |
|---|---|---|
| `--n-trials` | `hpo.n_trials` | Optuna trials per study (paper: 100) |
| `--shard-index`, `--shard-count` | `shard.*` | Split the study list over jobs |
| `--seed-offset` | `seeds.offset` | Added to every split, CV, sampler, circuit and SVC seed |
| `--svr-max-iter`, `--svc-max-iter` | `hpo.svr_max_iter`, `hpo.svc_max_iter` | libsvm iteration caps (-1: none) |
| `--min-features`, `--max-features` | `work_sharing.*_features` | Only datasets whose width is in this range |
| `--study-order` | `work_sharing.order` | `index`, `cost_ascending` or `cost_descending` |
| `--claims-dir` | `work_sharing.claims_dir` | Shared claim files for concurrent jobs |
| `--skip-studies-in` | `work_sharing.skip_studies_in` | Skip studies already finished in earlier sweeps |

Main config keys (`configs/defaults.json`):

- `datasets`: list of `{family, variables, generation_seed}`.
- `circuits`: the nine gate circuits (`YZ_CX`, `HighDim`, `HZY_CZ`,
  `ChebyshevPQC`, `ParamZFeatureMap`, `SeparableRx`, `HardwareEfficientRx`,
  `ZFeatureMap`, `ZZFeatureMap`) or the photonic `PhotonicMesh`,
  `PhotonicBeamSplitter`; `num_layers`; `num_photons` (photonic only).
- `kernels`: `FQK`, or `PQK` with an outer kernel (`gaussian`, `matern`,
  `rationalquadratic`) and a measurement: `X1`, `Z1`, `XZ1`, `XYZ1`, `X2`,
  `Z2`, `XZ2`, `XYZ2`, `XYZ12` for gate circuits, `C1`, `C2`, `C12`, `N1`,
  `N2`, `N12` for photonic ones.
- `methods`: subset of `KRR`, `SVR`, `SVC`.
- `classical_baseline`: classical kernels tuned with the same protocol.
- `hpo.ranges`: search bounds.
- `artifacts.save_gram_matrices`, `artifacts.save_trials`: keep the Gram
  matrices (for Fig. 9) or every Optuna trial (for Figs. 5, 6).

Smoke configs (`*smoke*.json`) run a few studies of the large ones.
`performance_grid_reduced.json` and `photonic_grid_reduced_merlin.json` are
smaller grids (one dataset per family) for a quicker check.
`nh3_variant_g32n2.json` reruns NH3 on the second candidate data file.

## Data

Datasets are not committed. They are read from
`data/quantum_kernel_benchmark/` under the repository data root
(git-ignored; `--data-root` overrides the root). Friedman #1
(`sklearn.datasets.make_friedman1`), two curves diff and hidden manifold
diff are generated at run time. QFMNIST and NH3 need a download, from the
repository root (the Fashion-MNIST step needs `torchvision`, which the code
itself does not use):

```bash
D=data/quantum_kernel_benchmark
mkdir -p $D/nh3_pes $D/fashion_mnist
curl -L -o $D/nh3_pes/ammonia-DZ-F12-STATIC-g32n-1M_PES-DZERO.xyz  https://dataverse.harvard.edu/api/access/datafile/3402055
curl -L -o $D/nh3_pes/ammonia-DZ-F12-STATIC-g32n2-1M_PES-DZERO.xyz https://dataverse.harvard.edu/api/access/datafile/3403916
python -c "import torchvision; [torchvision.datasets.FashionMNIST('data/quantum_kernel_benchmark/fashion_mnist', train=t, download=True) for t in (True, False)]"
```

`lib/data.py` builds QFMNIST from the Fashion-MNIST images at run time:
PCA, the Havlicek encoding and the quantum labels.

## Results Obtained and Comparison with the Paper

Paper values are read from the figures; the paper tabulates only Table 1,
Table G1 and Table H2. Every number here comes from one seed unless stated.
`results/*_studies.csv.gz` holds every study of each sweep.

### Claim verdicts

| ID | Paper claim | Status here | Evidence |
|---|---|---|---|
| C1 | FQK and PQK perform alike; only QFMNIST d=2 shows a gap | Reproduced, with a wider exception: QFMNIST d=2-5 and two curves diff D >= 11 favour PQK | Fig. 4 |
| C2 | No clear advantage over tuned classical RBF kernels | Supported at an equal selection budget (0 of 12 cells). Budget-dependent: with CV over all 72 gate configurations, PQK beats the classical baseline on Friedman | Fig. 4, Fair Baselines |
| C3 | Regularization matters most for regression, `w_e` for classification; `n_qubits`, `n_layers` least | Partly: `w_e` first for classification and `n_qubits` last reproduced; regularization first in only 4 of 12 regression cells | Figs. 5, 6 |
| C4 | The test score correlates with regularization and often `w_e`; `n_layers` weakly | Reproduced as a pattern; the individual QFMNIST coefficients are not | Figs. 7, G11 |
| C5 | Circuits differ per dataset, are comparable per family; no-entanglement circuits on par | Reproduced, with more exceptions | Figs. 8, G12 |
| C6 | For PQKs the outer kernel and the measurement operator matter | Operator effects reproduced (Spearman 0.82 with Table 1); outer-kernel effects weaker | Table 1, Table G1 |
| C7 | Poor PQK models come from flat Gram matrices, at small `w_e` and large `gamma` | Flat Grams with poor models and small `w_e` reproduced; large `gamma` not | Fig. 9 |
| C8 | Mean feature-target correlation tracks dataset difficulty | Partly: falls with D and m on 8 datasets; QFMNIST values differ | Fig. 3 |
| C9, C10 | Redundant encoding and kernel-target alignment can help | Not tested (out of scope; reasons under Limitations) | none |

### Paper versus reproduction

| Paper item | Paper | Reproduction | Agreement |
|---|---|---|---|
| Fig. 4(a) Friedman, MSE | 1e-5 to 1e-4 at d=5, plateau about 5e-3 from d=11 | same shape and scale | yes |
| Fig. 4(b) QFMNIST, MSE | d=2: FQK 1.4e-3, PQK 1.2e-5 | d=2: FQK 0.046, PQK 0.0057 | trend only (PQK better, factor 8 vs 100) |
| Fig. 4(c) two curves diff, ROC-AUC | 1.0 down to 0.65-0.7 at D=17-20 | 1.0 down to about 0.8 | trend |
| Fig. 4(d) hidden manifold diff, ROC-AUC | non-monotone, 0.98 to 0.55 | non-monotone, 1.0 to 0.6 | trend |
| Fig. 3, QFMNIST complexity | 0.075, 0.238, 0.107 (d=2, 5, 8) | 0.045, 0.091, 0.092 | no |
| Fig. 7, QFMNIST correlations | 41 coefficients | same sign in 21 of 41 | no (pattern yes) |
| Table 1, 60 coefficients | e.g. Friedman X^{k=1} +0.237, P^{1+2} -0.352 | Spearman 0.77 with the paper; same sign in 31 of 32 with paper abs(rho) >= 0.1 | yes (operators), partial (outer kernels) |
| Fig. 9, flat Gram matrices | poor models, small `w_e`, large `gamma` | 107 of 648 flat, small `w_e` yes, large `gamma` no | partial |

The QFMNIST gap comes from our label generator, which differs from the
authors' in component order and likely in angle scale. The relative
behaviour is reproduced, but absolute QFMNIST values are not comparable.

### Fig. 4: test score versus dataset complexity

Each box is the spread over the nine circuits of one model's test score,
with the layer count per circuit chosen by test score as in the paper. RBF
baselines are dashed.

![Fig. 4 reproduction](results/original_grid_offset0_fig4_models.png)

- C1: FQK and PQK interquartile ranges overlap in 71 of 90 dataset-method
  pairs. QKRR vs QSVR has no winner (SVR better in 26 of 52 pairs).
- C2: the best quantum median beats RBF on 53 of 64 datasets with the
  paper's test-score layer choice and on 39 of 64 with the CV choice
  ([figure](results/original_grid_offset0_fig4_models_cv_rule.png)). Both
  favour the quantum side; the matched comparison is under Fair Baselines.
- Training MSE reaches 1e-14 to 1e-20 for some Friedman and QFMNIST models
  ([Fig. G10](results/original_grid_offset0_figG10_train.png)): they
  overfit, as in the paper.

### Figs. 8 and G12: encoding circuits (C5)

![Fig. 8 reproduction](results/original_grid_offset0_fig8_circuits.png)

The paper's examples reappear. HighDim and ZZFeatureMap are the worst on
Friedman d=15 (MSE 0.025-0.042 against 0.001-0.010), and ChebyshevPQC is the
worst on two curves diff D=13. Per family most circuits are level, and the
circuits without entanglement are on par or best. ChebyshevPQC also lags for
PQK on two curves, and ZZFeatureMap is clearly worse on Friedman
([Fig. G12](results/original_grid_offset0_figG12_circuits.png)).

### Figs. 7 and G11: hyperparameter correlations (C4)

![Fig. 7 reproduction](results/original_grid_offset0_fig7_correlations_qfmnist.png)

Across the 16 family-model matrices
([Fig. G11](results/original_grid_offset0_figG11_correlations.png)), the
test score correlates significantly with regularization in 14, `w_e` in 12
and `n_layers` in 6 (abs(rho) <= 0.15). The individual QFMNIST coefficients
differ from the paper's
(`results/original_grid_offset0_fig7_vs_paper.csv`), because our QFMNIST
datasets differ.

### Figs. 5 and 6: hyperparameter importance (C3)

![Fig. 5, regression](results/importance_offset0_fig5_importance_regression.png)

![Fig. 6, classification](results/importance_offset0_fig6_importance_classification.png)

- Classification: `w_e` is the most important for QSVC-FQK and QSVC-PQK
  (median 0.40-0.59), as in the paper.
- Regression: regularization is first in 4 of 12 cells (NH3 and QFMNIST),
  `w_e` in 6. "Regularization first" does not hold on Friedman.
- `n_qubits` is the least or second-least important everywhere.
- The `w_e` importance depends on how the feature range is parameterized,
  which the paper does not state. With (width, centre) instead of
  (min, max), `w_e` stays first in only 6 of 16 cells
  (`results/importance_offset0_importance_we_check.csv`).

### Table 1, Table G1, Figs. G19 and G20: PQK design (C6)

Semi-partial Spearman correlations between each design choice and the test
score, on five datasets (`results/pqk_design_offset0_table1.csv` lists ours
next to the paper's).

- Spearman correlation with the paper's 60 values: 0.77 (operators 0.82,
  outer kernels 0.61).
- X^{k=1} is insufficient on all five datasets (Friedman +0.245, paper
  +0.237). P^{1+2} improves on four (Friedman -0.232, paper -0.352).
- Gaussian is not automatically the best outer kernel, as in the paper.
- The outer-kernel effects are weaker (median abs(rho) 0.048 against
  0.126), in particular RationalQuadratic on classification.
- Table G1: 143 of 223 hyperparameter pairs are significant.
  Figures: [G19](results/pqk_design_offset0_figG19_regression.png),
  [G20](results/pqk_design_offset0_figG20_classification.png).

### Fig. 9: Gram matrices on QFMNIST d=8 (C7)

![Fig. 9](results/pqk_design_offset0_fig9_gram_qfmnist_d8.png)

- 107 of 648 Gaussian-kernel models have a flat Gram matrix (var(F) < 1e-6).
  Their median MSE is 0.029, the mean-predictor level, against 0.021 for the
  rest.
- Most are structural: ChebyshevPQC (69 of 72), and Rx-only circuits with X
  measurements, whose features are constant.
- Small `w_e` goes with flat Grams (median 0.76 against 1.57). Large
  `gamma` does not; the optimizer picks it freely once the features are
  constant.

## Fair Baselines

The paper's C2 test compares the best of 72 quantum configurations (9
circuits x 8 layer counts) with one RBF model. The comparison below matches
the selection budget. The rule was fixed before any of its runs and is not
part of the paper.

- Classical side: an RBF, Matern 3/2 or RationalQuadratic kernel, each tuned
  like the quantum models; the one with the best CV objective is used.
- Quantum side (primary rule): the expected test score of the CV-best of 3
  configurations drawn at random from the 72, computed exactly. Both sides
  choose among 3 candidates by CV only.
- Effect per dataset: log10(MSE ratio quantum / classical), or the ROC-AUC
  difference. Tie band: factor 1.1 or 0.02.
- Decision per family and method: Wilcoxon signed-rank over the family's
  datasets, Holm-corrected over the 12 gate cells.
- Seeds: offsets 0, 1 and 2 on one dataset per family (Friedman d=5,
  QFMNIST d=5, NH3, two curves diff D=13, hidden manifold diff m=13).

![Fair comparison](results/fair_comparison_effects.png)

| Selection rule | Quantum advantage | Classical advantage | C2 |
|---|---:|---:|---|
| CV-best of 3 on each side (primary) | 0 | 2 | **supported** |
| CV-best of all 72 quantum vs CV-best of 3 classical | 5 | 1 | partially supported |
| CV-best of all 72 quantum vs the paper's single RBF | 6 | 0 | unsupported |

- **C2 holds at an equal selection budget.** No quantum kernel beats the
  classical baseline in any of the 12 gate cells.
- **The outcome depends on the budget.** With CV over all 72 gate
  configurations, PQK beats the classical baseline on every Friedman dataset
  from d=6, by a factor of 6 to 47 in MSE. The median Friedman effect moves
  from classical-better at 1 candidate to quantum-better as the candidate
  count grows. Feature products are not the reason: `ZZFeatureMap`, which
  encodes them, is the worst gate PQK circuit on Friedman (median test MSE
  5.0e-3 KRR), and `ZFeatureMap`, which encodes each feature on its own
  qubit, is the best (4.0e-5). A remaining, untested candidate is that the
  classical kernels tried are isotropic.
- **Seeds:** no gate effect is quantum-better in more than one of the three
  seeds.
- **MerLin photonic kernels:** no advantage in any of the 30 photonic cells
  under any rule.
- **Cost:** the classical baseline took 2.3 CPU-hours, the gate grid 1,277
  CPU/GPU-hours.

Tables: `results/fair_comparison_cells.csv` and `_effects.csv`; per-seed
effects: [`results/fair_comparison_seeds.png`](results/fair_comparison_seeds.png).

## Photonic Assessment and MerLin Extension

This is an adaptation, not part of the paper. The benchmark protocol stays
the same; only the kernels change, from gate circuits to photonic circuits
simulated with MerLin (`lib/photonic_kernels.py`).

| Paper (gate model) | Photonic counterpart |
|---|---|
| FQK | probability of returning to the input Fock state, `\|<s\|U(x')^dagger U(x)\|s>\|^2` |
| PQK on one-qubit, two-qubit or both Pauli expectations | Gaussian kernel on one-mode, two-mode or both detector statistics: `C1`, `C2`, `C12` (threshold clicks) or `N1`, `N2`, `N12` (photon-number moments) |
| `n_qubits = d` | `d + 1` optical modes; the photon number (2-5) is a new setting |
| `n_layers` | re-uploading depth `L` |
| feature range `w_e` | phase range of the encoding |
| 9 encoding circuits | 2 architectures: `PhotonicMesh` (fixed random MZI meshes), `PhotonicBeamSplitter` (fixed 50:50 beam-splitter staircases) |

Both architectures use the circuit `U(x) = V_L P(x) ... V_1 P(x) V_0`, where
`P(x)` puts phase `x_k` on mode `k < d`. They differ only in the fixed
interferometers `V_l`. The drawings below are for d = 3 (modes 0-3) and
L = 2, made by `utils/plot_photonic_circuits.py` from the same builder the
runs use.

**`PhotonicBeamSplitter`, whole circuit.** Each `V_l` is two staircase passes
of 50:50 beam splitters on the neighbouring mode pairs. It has no phase
shifters, so all `V_l` are equal and the encoded features (`px..`) are the
only phases. Perceval draws elements on separate modes in the same column,
so the two passes overlap in the drawing.

![PhotonicBeamSplitter circuit](assets/photonic_beamsplitter_circuit.png)

**`PhotonicMesh`, one interferometer `V_0`.** Each `V_l` is a rectangular
(Clements) mesh of `m(m-1)/2` Mach-Zehnder interferometers with fixed random
phases. Every `V_l` gets its own phases from the parameter seed. The full
circuit has the same encoding phases between three such meshes.

![One PhotonicMesh interferometer](assets/photonic_mesh_interferometer.png)

- **Reference mode.** Mode `d` carries no phase. Without it, a uniform shift
  of all features would be a global phase and the kernel could not see it.
- **Simulation.** Exact amplitudes over the full Fock space from MerLin's
  `QuantumLayer`, using `MeasurementStrategy.amplitudes(ComputationSpace.FOCK)`.
  The kernels are computed from these amplitudes. Tests check the amplitudes
  against Perceval's unitary and the permanent formula.
- **`N1` is a no-interference control.** `<n_k>` equals its value for
  distinguishable photons.
- **Not used:** MerLin's `FidelityKernel` (0.4.2), which composes the two
  unitaries in the wrong order and so returns the kernel of the adjoint
  circuit. The `UNBUNCHED` space was not used either, because it gives
  non-PSD fidelity Gram matrices.

### Full photonic grid

The grid covers 64 datasets, 2 architectures, 2-5 photons and layers 1-8,
with FQK and Gaussian PQKs on `C1`, `C12`, `N1`, `N12`. That is 28,320
studies, with the same splits, seeds and HPO as the gate grid. Both sides
are summarised the same way: every gate circuit and every photonic encoding
(architecture x photon number) is taken at its best layer count. Per
dataset, the grey bar is the range of the nine gate circuits, each coloured
bar the range of one photonic kernel's encodings (8; 4 or 6 on QFMNIST
d = 2, 3), and ticks are medians. RBF is orange.

![Full photonic grid against the gate-based circuits and RBF](results/photonic_full_offset0_families.png)

There are 450 cells: 90 dataset-method pairs x 5 photonic kernels
(`results/photonic_full_offset0_comparison.csv`). The first two columns
compare like with like. The last three set the best photonic encoding
against the spread of the gate circuits or against one RBF model, so they
favour the photonic side.

| Selection rule | Best vs best: photonic ahead | Median vs median: photonic ahead | Photonic best inside the gate range | Photonic best worse than all | Photonic best beats RBF |
|---|---:|---:|---:|---:|---:|
| best test (Fig. 4 rule) | 77 | 99 | 368 | 5 | 69 % |
| best CV | 67 | 88 | 377 | 6 | 61 % |

- **By family (like for like).** The photonic kernels trail the gate
  circuits except on hidden manifold diff, where they are on par:

  | Family (cells) | Best vs best: photonic ahead | Median vs median: photonic ahead | Median vs median gap |
  |---|---:|---:|---|
  | hidden manifold diff (95) | 49 | 55 | ROC-AUC +0.001 |
  | two curves diff (95) | 14 | 14 | ROC-AUC -0.009 |
  | QFMNIST (140) | 9 | 25 | error x 1.11 |
  | NH3 (10) | 5 | 2 | error x 1.65 |
  | Friedman (110) | 0 | 3 | error x 8.7 |

  Best test rule. The regression median error ratio is 1.39 for median vs
  median and 2.69 for best vs best. The Friedman gap is underfitting; the
  photonic training error is 20-300 times higher there.
- **FQK vs PQK:** no consistent winner, as in C1.
- **Two-body features help:** `C12` beats `C1` in 77 % of pairs, `N12`
  beats `N1` in 71 %.
- **PNR vs threshold detection** makes little difference (`N12` vs `C12`
  median error ratio 0.98).
- **Interference matters mainly on Friedman.** The no-interference `N1`
  matches FQK on the classification sets and QFMNIST, but is 2.3 times
  worse on Friedman.
- **Encodings are more uniform than gate circuits.** `PhotonicMesh` wins
  311 of 450 cells. For FQK the worst encoding's median error is at most 1.7
  times the best (NH3 KRR: 10.8 times); across the gate circuits it reaches
  14 times (NH3: far more).

#### Why the photonic kernels trail

This is a post-hoc diagnosis from the stored results; no run was made for
it. Median vs median, the photonic / gate error ratio per kernel (best test
rule) is:

| Family | FQK | `C12` / `N12` (two-body) | `C1` / `N1` (one-body) |
|---|---:|---:|---:|
| Friedman | 1.5 | 14.6 / 13.5 | 38.4 / 36.8 |
| NH3 | 0.48 | 1.7 / 1.3 | 3.2 / 3.6 |
| QFMNIST | 1.05 | 1.12 / 1.13 | 1.14 / 1.16 |

On the classification sets every kernel is within 0.04 ROC-AUC of the
gate median.

Confirmed in the stored results:

- **The gap sits in PQK, not in FQK.** FQK, the overlap of the full photonic
  state, stays close to the gate circuits (better on NH3). The loss grows as
  the PQK readout gets poorer: two-body 14x, one-body 37-38x on Friedman.
- **Friedman underfits.** Median training MSE over all configurations is
  3.0e-5 for gate FQK and 6.4e-5 for gate PQK. For photonic FQK it is 6e-4,
  for `C12` / `N12` 2.5e-3, and for `C1` / `N1` 1.5e-2 to 1.7e-2.
- **More photons do not help PQK.** Friedman median test MSE from 2 to 5
  photons: `C12` 5.9e-3 to 5.7e-3, `N12` 6.0e-3 to 4.9e-3, FQK 3.5e-3 to
  2.5e-3.
- **QFMNIST favours the gate side.** Its labels are `<Z>` of the first qubit
  after the Havlicek IQP gate circuit (`lib/data.py`).
- **The photonic encodings give little to choose from.** On Friedman the worst
  photonic encoding's median error is 6 times the best; for the gate circuits
  it is 343 times. Best vs best therefore favours the gate side.

Likely mechanism, not tested:

- Photonic one-body features are `d + 1` numbers (`N1` sums to the photon
  number). Each mixes all features through the fixed interferometers, and
  photon counts carry no phase. In linear optics the mean photon numbers
  equal those of distinguishable photons. Multi-photon interference first
  appears in two-body correlations.
- The best gate PQK circuit on Friedman is `ZFeatureMap`, which has no
  entanglement. Its `XYZ1` readout gives `3d` numbers, and the X, Y, Z
  values of each qubit depend on that qubit's feature only. Its edge is a
  richer, per-feature readout, not entanglement.
- A test would use three-body correlations or the full output distribution
  as PQK features on Friedman. It was not run.

### Photonic importance and PQK design

These runs use the paper's datasets for Figs. 5, 6 and Table 1, with the
photon number tuned in place of `n_qubits`.

- **Importance**
  ([Fig. 5](results/photonic_importance_offset0_fig5_importance_regression.png),
  [Fig. 6](results/photonic_importance_offset0_fig6_importance_classification.png)):
  - Regularization is first in 8 of 12 regression cells, against 4 of 12
    for the gate circuits; `w_e` is first for classification.
  - The photon number matters little (median importance 0.00-0.08).
- **PQK design**
  ([Fig. G19](results/photonic_pqk_design_offset0_figG19_regression.png),
  [Fig. G20](results/photonic_pqk_design_offset0_figG20_classification.png)):
  - One-body features alone are worse on all five datasets, the
    counterpart of X^{k=1} being insufficient.
  - Every measurement with two-mode terms has the better sign on all five
    datasets (significant in 18 of 20).
  - The outer kernel matters on NH3, QFMNIST and two curves.
- **Gram matrices**
  ([Fig. 9](results/photonic_pqk_design_offset0_fig9_gram_qfmnist_d8.png)):
  - No photonic model has a flat Gram matrix (0 of 384, against 107 of 648
    for the gate circuits).
  - QFMNIST d=8 stays near the mean predictor for both.

## Hardware-Aware Settings

Every MerLin result is simulated, not hardware-executed.

| Field | Value |
|---|---|
| Computation space | `FOCK`, exact amplitudes |
| Detector model | threshold for FQK and `C1`, `C2`, `C12`; photon-number resolving for `N1`, `N2`, `N12` |
| Input state | collision-free: photon `i` in mode `floor(i m / n)` |
| Modes | `d + 1`, from 3 to 16 |
| Photons | 2 to 5, at most the mode count |
| Encoding | phase `x_k` on mode `k < d`, re-uploaded `L` times between fixed interferometers |
| Postselection | none |
| Simulator | MerLin 0.4.2 `QuantumLayer` (Perceval 1.3.1), CPU, complex128 |
| Shots, noise, loss | none: exact probabilities, indistinguishable lossless photons |
| Gradients | none: no circuit parameter is trained |

| Run | Studies | Wall-clock | CPU time | Seed offsets |
|---|---:|---|---:|---|
| Full grid | 28,320 | 20.8 h on 32 cluster workers | 497.5 h | 0 |
| Importance | 440 | 17.6 min on 32 workers | 8.0 h | 0 |
| PQK design | 5,760 | 3.4 h on 32 workers | 96.0 h | 0 |
| Fair-comparison seeds | 5,120 | 2.1 h and 2.6 h on 32 workers | 146.5 h | 1, 2 |

The Fock space has up to 15,504 states (16 modes, 5 photons). Detecting up
to 5 photons with photon-number resolution in a 16-mode programmable
interferometer is an assumption of the simulation, not a property of a
given device.

## Limitations

- **One seed.** Every paper-scale sweep has one seed. Seed variation is
  measured only on five datasets in the fair comparison.
- **Datasets are regenerated, not the paper's samples.**
  - The paper's generator seeds are unpublished (except Friedman d=5), so
    the generated datasets follow its procedure but differ sample by sample.
  - QFMNIST follows Jerbi et al.'s code. The sign of each principal
    component is not fixed by any source, but it cannot change the labels
    (the label is even in every feature). Absolute QFMNIST values differ
    from the paper's.
  - The paper's NH3 file label does not match a Dataverse file exactly. Two
    candidates exist; `g32n-1M` is used and `g32n2-1M` is a sensitivity
    check.
  - The NH3 internal coordinates are assumed to be the three N-H bond
    lengths and the three H-N-H angles.
- **Weak classical family.** The classical side of the fair comparison has
  three isotropic kernels. ARD or product-feature kernels, which might
  remove the Friedman advantage of the full quantum pool, were not tested.
- **Importance boxes are small.** Each regression family in the importance
  study has one dataset, so a box holds 9 points (photonic FQK: 2).
- **Not run: App. G.4 and App. H (claims C9, C10).**
  - App. G.4, redundant feature encoding: the paper itself finds the effect
    small compared with hyperparameter tuning, and testing it needs a large
    qubit x layer grid.
  - App. H, training circuit parameters by kernel-target alignment (KTA):
    this is well covered in prior work and was not expected to add insight
    here. Its gain is not guaranteed either: alignment training can make the
    kernel too sharp for the downstream model, and the paper's Table H2
    shows ROC-AUC rising on two curves diff but falling on hidden manifold
    diff.

## Tests

```bash
cd papers/quantum_kernel_benchmark
pytest -q
```

The 151 tests cover several groups:

- **Kernels against references:** gate kernels against sQUlearn for all
  nine circuits; photonic amplitudes against Perceval and the permanent
  formula; click and photon-number features against Fock probabilities.
- **Data, search and configs:** dataset determinism, the hyperparameter
  search, study counts of every config and the CLI wiring.
- **Runs:** tiny gate and photonic runs, and work sharing between
  concurrent jobs.
- **Analysis code:** the fair-comparison rules (exact best-of-3 weights,
  tie band, Holm correction, a planted advantage).

QFMNIST and NH3 tests are skipped when the data files are absent.

## Citation and License

```bibtex
@article{schnabel2024quantum,
  title   = {Quantum Kernel Methods under Scrutiny: A Benchmarking Study},
  author  = {Schnabel, Jan and Roth, Marco},
  journal = {arXiv preprint arXiv:2409.04406},
  year    = {2024}
}
```

Repository code is covered by the repository `LICENSE`.
