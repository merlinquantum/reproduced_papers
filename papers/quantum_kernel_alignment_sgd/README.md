# Quantum Kernel Alignment with Stochastic Gradient Descent - Reproduction

Status (2026-12-14): experiments, photonic adaptation, baseline comparison
and the walkthrough notebook are done.

- Both figures are reproduced qualitatively over seeds 0 to 9. The paper's
  single-run numbers are not typical of the seeds.
- The cost claim against nested dual alignment is partially supported.
- A photonic adaptation with MerLin (translation status
  `MERLIN_IMPLEMENTATION`, simulation only) preserves the behaviour of the
  method. No photonic advantage is claimed.

`notebook.ipynb` is the recommended entry point: it walks through the claims,
reruns the decisive experiments and checks them against `results/`. Durable
observations are in `INSIGHTS.md`; the work record is `LOG.md`.

## Reference and Attribution

- Paper: Quantum Kernel Alignment with Stochastic Gradient Descent
  (2023 IEEE International Conference on Quantum Computing and Engineering, QCE)
- Authors: Gian Gentinetta, David Sutter, Christa Zoufal, Bryce Fuller, Stefan Woerner
- DOI: [10.1109/QCE57702.2023.00036](https://doi.org/10.1109/QCE57702.2023.00036)
- arXiv: [2304.09899](https://arxiv.org/abs/2304.09899) (v1, 19 Apr 2023, 10 pages, 4 figures)
- Original repository: [gentinettagian/PegasosQKA](https://github.com/gentinettagian/PegasosQKA)
  v0.1.0, archived at Zenodo DOI [10.5281/zenodo.7804477](https://doi.org/10.5281/zenodo.7804477)
  (Apache-2.0), cited in the paper's "Code availability" paragraph. It ships the
  two dataset files used here.
- License and attribution notes: the arXiv version is distributed under the
  arXiv non-exclusive distribution license. This reproduction is an independent
  implementation; cite the paper (see Citation and License).

## Original Paper

Quantum support vector machines need a quantum kernel that fits the dataset.
Choosing the parameters of a parametrized quantum feature map so that the kernel
fits the data is called kernel alignment. Earlier quantum kernel alignment
methods train a full QSVM inside an outer optimization loop over the kernel
parameters.

The paper extends Pegasos, a stochastic gradient descent solver for the SVM
problem, to quantum kernels. With Pegasos the SVM is trained and the kernel is
aligned at the same time. The authors report that this aligns quantum feature
maps with high accuracy, outperforms existing quantum kernel alignment
techniques, and is particularly effective on non-stationary data.

The method (Algorithm 1) keeps one support vector per margin-violating
iteration, each with the kernel parameter `theta` it was sampled with, and
updates `theta` with one SPSA step whenever the margin is violated. Two
experiments use the covariant dataset of Glick et al.
([arXiv:2105.03406](https://arxiv.org/abs/2105.03406)):

- Fig. 3: 10 qubits, statevector simulation, stationary data. The paper reports
  100% test accuracy (25 held-out points) and `theta` close to the optimum
  `pi/2` after about 100 iterations.
- Fig. 4: 7 qubits on `ibm_nairobi`, with an optimum drifting as
  `sin(2 pi t / 1000)` and a window of 100 iterations. The paper reports
  accuracy above 90% over about 1700 iterations.

## Reproduction Scope, Claims, and Deviations

Implemented, each as one config:

| Experiment | Config | Source |
|---|---|---|
| 1. Stationary, 10 qubits (Fig. 3), plus unaligned-kernel baseline | `configs/stationary_10q_original.json` | paper |
| 2. Drifting optimum, 7 qubits (Fig. 4), simulated | `configs/drifting_7q_simulated.json` | paper, hardware replaced |
| 2, control. Window 150 and 8192 shots, as left in the authors' notebook | `configs/drifting_7q_notebook_settings.json` | added |
| 3. Nested dual kernel alignment baseline (Glick et al.), tuned on validation rows | `configs/stationary_10q_dual_baseline.json` | added |
| 3, control. The selected dual candidate on 175 training rows | `configs/stationary_10q_dual_175_rows.json` | added |
| 4. Drifting task without window, and with frozen `theta` | `configs/drifting_7q_ablations.json` | added |
| 4b. The same with 27 held-out rows scored under the current drift | `configs/drifting_7q_heldout.json` | added |
| 5. Sensitivity of experiment 1 | `configs/stationary_10q_sensitivity.json` | added |
| 5b. The same settings grid with one variant selected on validation rows, and its confirmation on seeds 10 to 29 | `configs/stationary_10q_selection.json`, `configs/stationary_10q_selected.json` | added |
| 3, sizes. Pegasos QKA, nested dual alignment and RBF SVM at 25, 50, 100 and 175 training rows | `configs/stationary_10q_scaling.json`, `configs/stationary_10q_scaling_dual.json`, `configs/stationary_10q_scaling_classical.json` | added |
| 6. Classical RBF SVM | `configs/stationary_10q_classical.json`, `configs/drifting_7q_classical.json` | added |
| MerLin adaptation of experiments 1, 2, 3 and 4b (photonic kernel, not the paper's method) | `configs/stationary_10q_merlin.json`, `configs/drifting_7q_merlin.json`, `configs/stationary_10q_dual_merlin.json`, `configs/stationary_10q_dual_175_rows_merlin.json`, `configs/drifting_7q_heldout_merlin.json` | added, photonic |
| MerLin adaptation of the size comparison | `configs/stationary_10q_scaling_merlin.json`, `configs/stationary_10q_scaling_dual_merlin.json` | added, photonic |
| MerLin adaptation of experiment 5b | `configs/stationary_10q_selection_merlin.json`, `configs/stationary_10q_selected_merlin.json` | added, photonic |

Every stochastic experiment uses seeds 0 to 9, and the two confirmation configs
of experiment 5b use seeds 10 to 29; the paper shows one unseeded run per
figure.

Claims of the paper and their status here (details in "Results Obtained and
Comparison with the Paper" and "Fair Baselines"):

| Claim | Evidence in the paper | Tested by | Status |
|---|---|---|---|
| Claim 1 (primary): one Pegasos loop trains the SVM and aligns the kernel | Fig. 3, one run | Experiment 1, 10 seeds, with frozen-`theta` and RBF controls | Partially supported, qualitatively reproduced |
| Claim 2 (primary): the method tracks non-stationary data | Fig. 4, one run on `ibm_nairobi` | Experiment 2, simulation only | Partially supported, trend reproduced in simulation |
| Claim 3 (primary, comparative): cheaper than existing kernel alignment | No experiment; a cited scaling law | Experiment 3 at four training-set sizes | Partially supported |
| Claim 4 (secondary): forgetting old iterations helps on drifting data | Argument in Sec. 3.3 | Experiments 4 and 4b | Not supported in this setting |
| Claim 5 (secondary): works on current hardware without error mitigation | Fig. 4 | Not testable (no access to the device) | Unresolved |

Updates and deviations:

- The simulator and the Pegasos loop are re-implemented with PyTorch and NumPy.
  The authors' code (Qiskit 0.42) is read as a reference and not executed.
- Where the paper is silent, the authors' code is followed: CZ entangling gates
  (the paper's text says CNOT), data rotations `Rz(-2 x_{2k+1})` then
  `Rx(-2 x_{2k})`, `C = 1/lambda = 500` (Fig. 3) and `1000` (Fig. 4), SPSA
  perturbation 0.1, a warm start by a dual SVC on 10 samples, a `+1` kernel
  offset, and training on only the first 25 rows. Each of these is a config key,
  and experiment 5 measures its effect. The paper's plain Algorithm 1 is the
  variant `paper_algorithm_1`.
- The authors' code gives test rows a structure value of 1.0 instead of `pi/2`.
  The main variant uses `pi/2`; the variant `authors_test_structure` reproduces
  their value.
- The `ibm_nairobi` run cannot be repeated (no QPU access). Experiment 2 is a
  simulated substitute: exact, 1024 shots, and 1024 shots with a global
  depolarizing decay of the fidelity (assumed values 0.7 and 0.5, not device
  calibrations).
- The drift is injected through the feature map, `Ry(theta + pi/2 - structure)`,
  as in the authors' code. The dataset itself is fixed.
- The paper gives no experiment for its claim of outperforming existing kernel
  alignment. Experiment 3 adds the comparison, with cost counted in kernel
  evaluations (one evaluation is one fidelity circuit).

## Project Layout

```text
papers/quantum_kernel_alignment_sgd/
|-- README.md, INSIGHTS.md, CONFLUENCE.md, FEEDBACK.md
|-- ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md
|-- requirements.txt, cli.json
|-- notebook.ipynb      # scientific walkthrough, runs in about 5 minutes on CPU
|-- configs/            # defaults.json and one file per experiment
|-- lib/
|   |-- runner.py                  # train_and_evaluate(cfg, run_dir)
|   |-- data.py                    # covariant dataset, splits, sample stream
|   |-- feature_map.py, kernels.py # qubit statevector feature map and kernel
|   |-- photonic_kernel_merlin.py  # MerLin adaptation of the kernel
|   |-- photonic_shift_rule.py     # extension: photonic parameter-shift rule
|   |-- pegasos.py                 # Pegasos QKA (Algorithm 1) with SPSA
|   |-- dual_alignment.py          # nested dual alignment baseline
|   |-- classical.py               # RBF SVM baseline
|   `-- metrics.py, experiment_logging.py
|-- utils/              # summarize_run.py, plot_trajectories.py, compare_methods.py, plot_shift_rule.py
|-- tests/
|-- results/            # curated tables and figures
`-- outdir/             # raw runs (git-ignored)
```

`LOG.md` and `VISITED_URLS.md` are kept locally; the repository `.gitignore`
excludes them.

## Install and How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r papers/quantum_kernel_alignment_sgd/requirements.txt
```

Quick smoke run (experiment 1 with one seed, a few seconds on a laptop CPU):

```bash
# From the repo root
python implementation.py --paper quantum_kernel_alignment_sgd --help
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/defaults.json
```

Walkthrough notebook (about 5 minutes on a laptop CPU, no GPU). It needs the
two dataset files (section "Data") and must be started from the paper folder:

```bash
cd papers/quantum_kernel_alignment_sgd
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

The notebook calls `lib.runner.train_and_evaluate` on the configs of this
folder, writes its runs to a temporary directory, and fails if a live result
differs from the stored table in `results/`. The dual tuning sweep, the
sensitivity sweep, the two settings-selection sweeps, the decay variants of
Fig. 4 and the photonic held-out run are loaded from `results/`, not rerun.

Paper-scale runs (10 seeds each):

```bash
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/stationary_10q_original.json
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/drifting_7q_simulated.json

# From inside papers/quantum_kernel_alignment_sgd
python ../../implementation.py --config configs/stationary_10q_dual_baseline.json
```

Each run creates:

```text
outdir/run_YYYYMMDD-HHMMSS/
|-- config_snapshot.json   # resolved configuration
|-- run.log                # lifecycle and progress records
|-- run_status.json        # structured status, hashes of config and metrics
|-- metrics.json           # per-seed metrics and mean/std of every variant
`-- trajectories.npz       # per-step arrays, keys <variant>/seed_<seed>/<array>
```

`outdir/` holds raw runs and is git-ignored; curated figures and tables go to
`results/`. To tabulate a run and to plot it in the style of the paper's figures
(both scripts also write their output into the run directory):

```bash
python utils/summarize_run.py outdir/run_YYYYMMDD-HHMMSS results/table.md --label paper-accurate --metrics final_test_accuracy final_theta_error_mod_pi
```

```bash
python utils/plot_trajectories.py outdir/run_YYYYMMDD-HHMMSS results/figure.png --label paper-accurate --fold mod_pi --rolling-window 50
```

## Configuration

- `configs/defaults.json`: experiment 1 with the top-level seed only. Every other
  config overlays it.
- `experiment`: `method` is `pegasos_qka`, `dual_qka`, `rbf_svm` or
  `shift_rule_gradient_error` (extension, no training); `seeds` is a
  list, or null to use `--seed`; `evaluation_splits` lists the splits scored
  during training.
- `dataset`: file, number of qubits, `drop_first_row` (the authors' loader drops
  the first CSV row), `test_size` (last rows), `train_size` (first rows, null
  for all non-test rows), `drift` and `evaluation_structure`.
- `feature_map`: `kind` (`covariant_qubit`, the paper's feature map, or
  `covariant_photonic_merlin`, the MerLin adaptation), `entangler_gate` (`cz` or
  `cnot`) and `entangler_map`. The photonic kind has no entangler: the gate must
  be null and the map empty.
- `kernel`: `shots` (null for exact fidelities) and `fidelity_decay` (must be
  1.0 for the photonic kind).
- `pegasos`: `regularization_c`, `num_steps`, `window`, `initial_theta`,
  `train_theta`, `spsa_learning_rate`, `spsa_perturbation`, `warm_start_size`,
  `kernel_offset`, `evaluate_every`.
- `theta_gradient` (extension): `estimator` is `spsa` (the paper's method,
  default), `photonic_shift_general` or `photonic_shift_reduced`; the last two
  need the photonic kind. `shots_per_circuit` is the shot count of each shifted
  circuit (null for exact probabilities) and must be null with `spsa`, whose
  shots are `kernel.shots`.
- `gradient_error` (extension): settings of the `shift_rule_gradient_error`
  method; null otherwise.
- `variants`: named override sets. One run executes every variant over every
  seed, so compared variants share their random samples.
- `selection`: null, or the metric and split used to pick one variant (only the
  dual baseline uses it, on the validation rows).
- `cli.json`: authoritative CLI schema. It exposes `--num-steps`, `--window`,
  `--regularization-c`, `--spsa-lr` and `--shots`. Global options (`--config`,
  `--outdir`, `--seed`, `--dtype`, `--device`, `--log-level`, `--data-root`)
  come from the shared runtime.

## Data

Both paper experiments use the covariant dataset shipped with the authors' code
(Zenodo DOI [10.5281/zenodo.7804477](https://doi.org/10.5281/zenodo.7804477),
`gentinettagian/PegasosQKA` v0.1.0, Apache-2.0). These are the original files,
not a substitute. They live under the repository-level data root, which is
git-ignored:

```text
data/quantum_kernel_alignment_sgd/
|-- covariant/
|   |-- dataset_graph10.csv   # Fig. 3: 200 lines, 20 features + label in {-1, +1}
|   |-- dataset_graph7.csv    # Fig. 4: 128 lines, 14 features + label in {-1, +1}
|   `-- LICENSE               # Apache-2.0, from the authors' archive
`-- sources/                  # cached paper, TeX source and authors' archive
```

To obtain them again, from the repository root:

```bash
mkdir -p data/quantum_kernel_alignment_sgd/sources data/quantum_kernel_alignment_sgd/covariant
curl -L -o data/quantum_kernel_alignment_sgd/sources/PegasosQKA-v0.1.0.zip \
  https://zenodo.org/api/records/7804477/files/gentinettagian/PegasosQKA-v0.1.0.zip/content
md5 data/quantum_kernel_alignment_sgd/sources/PegasosQKA-v0.1.0.zip  # b917657745944d88a30b8e18c45c9ca7
for f in data/dataset_graph10.csv data/dataset_graph7.csv LICENSE; do
  unzip -p data/quantum_kernel_alignment_sgd/sources/PegasosQKA-v0.1.0.zip \
    "gentinettagian-PegasosQKA-311a7d7/$f" \
    > "data/quantum_kernel_alignment_sgd/covariant/$(basename "$f")"
done
```

Limitations that affect results:

- The files have no header line, and the authors' code reads them with the pandas
  default, which uses the first row as column names. The authors' runs therefore
  used 199 rows (10 qubits) and 127 rows (7 qubits). `dataset.drop_first_row`
  reproduces this.
- The script that generated the data is not released. The data follow the
  covariant construction of Glick et al. ([arXiv:2105.03406](https://arxiv.org/abs/2105.03406)).
- The archive also holds the pickled `ibm_nairobi` results behind Fig. 4. They are
  not loaded; the hardware curve is read from the published figure.

## Results Obtained and Comparison with the Paper

All numbers are mean ± sample standard deviation over seeds 0 to 9, computed from
each run's `metrics.json` by `utils/summarize_run.py`. Full tables are in
`results/*.md`. The paper reports one unseeded run per figure and no baseline, so
its values are read from Fig. 3 and Fig. 4. Runs date from 2026-12-11 and
2026-12-14.

### Summary of reproduced items

Delta is the reproduced mean minus the paper value. "Metric agreement" says
whether the paper value lies within one standard deviation of the seeds.

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 3, test accuracy after 120 iterations | Claim 1 | 100% | 92.8 ± 16.0% | -7.2 points | Yes | Yes | Partially supported | 10 | Paper-accurate settings. 5 seeds at 100%, 1 at 48% |
| Fig. 3, rolling-50 training accuracy at the end | Claim 1 | 100% | 95.0 ± 3.2% | -5.0 points | No (1.6 standard deviations) | Yes | Partially supported | 10 | Paper-accurate settings |
| Fig. 3, distance of final `theta` to `pi/2` | Claim 1 | about 0.12 rad | 0.42 ± 0.34 rad (modulo `pi`) | +0.30 rad | Yes | Yes | Partially supported | 10 | Paper value read from the figure |
| Fig. 4, lowest rolling-150 accuracy, caption settings | Claim 2 | about 90% | 83.4 ± 9.7% | -6.6 points | Yes | Yes | Partially supported | 10 | Simulated substitute for `ibm_nairobi`, 1024 shots |
| Fig. 4, same, authors' notebook settings | Claim 2 | about 90% | 93.0 ± 3.3% | +3.0 points | Yes | Yes | Partially supported | 10 | Simulated substitute, window 150 and 8192 shots |
| No figure: cost against nested dual alignment | Claim 3 | N/A (no number in the paper) | Dual cost / Pegasos cost: 1.6 at 25 rows to 57 at 175 rows | N/A | N/A | N/A | Partially supported | 10 | Added comparison, exact kernel values |
| No figure: effect of the window under drift | Claim 4 | N/A (argument only) | Held-out accuracy 96.0 ± 1.3% with the window, 99.7 ± 0.4% without | N/A | N/A | No | Not supported in this setting | 10 | Added ablation, simulated, 1024 shots |
| Fig. 4 on hardware | Claim 5 | above 90% on `ibm_nairobi` | not run | N/A | N/A | N/A | Unresolved | 0 | No access to the device |

### Sweeps

Every sweep is one run that holds all candidates and seeds. All five are
complete. Aggregation is the mean over seeds 0 to 9 of the value at the last
step; exact ties go to the candidate listed first in the config.

| Sweep | Config | Candidates x seeds | Metric (direction), split | Runs observed / expected | Selected | Ties and uncertainty | Full table |
|---|---|---|---|---|---|---|---|
| Dual baseline tuning, qubit kernel | `stationary_10q_dual_baseline.json` | 15 x 10 | `final_validation_accuracy` (maximize), 149 validation rows | 150 / 150 | `c1_lr0.05`, by the tie rule only | All 15 candidates tied at 100%. Deterministic method: the 10 seeds are identical runs | `results/stationary_10q_dual_baseline.md` |
| Dual baseline tuning, photonic kernel | `stationary_10q_dual_merlin.json` | 15 x 10 | same | 150 / 150 | `c1_lr0.05`, by the tie rule only | 6 candidates tied at 99.3%. Deterministic method | `results/stationary_10q_dual_merlin.md` |
| Sensitivity of Fig. 3 | `stationary_10q_sensitivity.json` | 16 x 10 | `final_test_accuracy`, test rows; descriptive | 160 / 160 | none (no selection) | Differences within one standard deviation, except the CNOT entangler and `C` = 100 | `results/stationary_10q_sensitivity.md` |
| Settings selection, qubit kernel | `stationary_10q_selection.json` | 14 x 10 | `final_validation_accuracy` (maximize), 149 validation rows | 140 / 140 | `cold_start`, 98.0 ± 3.4% | No exact tie. Next candidate (`steps_400`, 97.3%) is within the seed spread | `results/stationary_10q_selection.md` |
| Settings selection, photonic kernel | `stationary_10q_selection_merlin.json` | 14 x 10 | same | 140 / 140 | `c500_lr0.2`, 97.6 ± 3.7% | No exact tie. Next candidates (96.6% and 95.8%) are within the seed spread | `results/stationary_10q_selection_merlin.md` |

The size comparison of "Fair Baselines" is a grid without selection (280 of 280
cells); its table is `results/comparison_cost_scaling.md`.

### Fig. 3: stationary data, 10 qubits (paper-accurate settings, statevector)

Config `stationary_10q_original.json`; table `results/stationary_10q_original.md`.

| Quantity | Paper (one run) | Reproduction (10 seeds) |
|---|---|---|
| Test accuracy after 120 iterations | 100% | 92.8 ± 16.0%; 5 seeds at 100%, 4 at 92 to 96%, 1 at 48% |
| Rolling-50 training accuracy at the end | 100% | 95.0 ± 3.2% |
| Final `theta` (optimum `pi/2` = 1.571) | about 1.45 | distance to `pi/2` modulo `pi`: 0.42 ± 0.34 |
| Same model with `theta` frozen at 0 (added) | not run | test accuracy 42.0 ± 3.4% |
| Classical RBF SVM, same 25 training rows (added) | not run | test accuracy 79.2 ± 2.5% |

![Fig. 3 reproduction](results/fig3_stationary_10q.png)

Verdict for Claim 1 (one loop trains and aligns): partially supported, and
qualitatively reproduced. Alignment is what makes the classifier work (93% against
42% with `theta` frozen), and the paper's run looks like one of our better seeds:
`theta` jumps for about 80 iterations and then settles. The "100% within 120
iterations" result is not typical: half of the seeds reach it, and one seed ends at
chance level. With 400 iterations the mean rises to 95.6 ± 12.6% (9 seeds at 96%
or more).

### Fig. 4: drifting data, 7 qubits (simulated substitute for `ibm_nairobi`)

Config `drifting_7q_simulated.json`; table `results/drifting_7q_simulated.md`.
The hardware run cannot be repeated, so these are simulations.

| Setting | Accuracy over 1700 iterations | Lowest rolling-150 accuracy | Tracking error modulo `pi` | Seeds staying at or above 90% |
|---|---|---|---|---|
| Paper, hardware, one run | not stated | about 90% | not stated | (one run) |
| Exact kernel | 95.7 ± 0.9% | 84.9 ± 5.1% | 0.159 ± 0.020 | 2 of 10 |
| 1024 shots | 95.6 ± 1.3% | 83.4 ± 9.7% | 0.165 ± 0.020 | 5 of 10 |
| 1024 shots, decay 0.7 | 95.6 ± 1.1% | 88.3 ± 5.2% | 0.130 ± 0.017 | 6 of 10 |
| 1024 shots, decay 0.5 | 94.2 ± 1.5% | 83.9 ± 6.0% | 0.129 ± 0.017 | 1 of 10 |
| Window 150, 8192 shots (`drifting_7q_notebook_settings.json`) | 97.7 ± 0.7% | 93.0 ± 3.3% | 0.161 ± 0.027 | 9 of 10 |

![Fig. 4 reproduction](results/fig4_drifting_7q_simulated.png)

Verdict for Claim 2 (tracking drifting data): partially supported, trend
reproduced in simulation. `theta` follows the sine wave after a noisy first 300
iterations and the accuracy averages 96%. With the settings named in the figure
caption (window 100, 1024 shots) the rolling accuracy dips below 90% in half of
the seeds; with the settings left in the authors' notebook (window 150, 8192
shots) it stays above 90% in 9 of 10. The decay values 0.7 and 0.5 are assumptions,
not a model of the device, so Claim 5 (works on hardware) stays untested.

### Window and alignment under drift (added ablation, simulated, 1024 shots)

Config `drifting_7q_heldout.json`; table `results/drifting_7q_heldout.md`. The
last 27 rows are held out and classified every 25 iterations under the drift value
of that iteration.

| Variant | Accuracy on drawn training rows | Mean held-out accuracy | Tracking error modulo `pi` |
|---|---|---|---|
| Aligned, window 100 (the paper's setting) | 96.0 ± 0.7% | 96.0 ± 1.3% | 0.162 ± 0.015 |
| Aligned, no window | 99.6 ± 0.4% | 99.7 ± 0.4% | 0.280 ± 0.038 |
| `theta` frozen, window 100 | 88.1 ± 0.5% | 81.9 ± 1.3% | 0.632 |
| `theta` frozen, no window | 97.3 ± 0.3% | 93.9 ± 1.2% | 0.632 |

![Held-out accuracy under drift](results/drifting_7q_heldout.png)

Verdict for Claim 4 (forgetting old iterations helps on drifting data): not
supported in this setting. The window makes `theta` follow the optimum more
closely, but it lowers accuracy with and without alignment. The reason is the way
the authors' code creates the drift: each support vector keeps the `theta` and the
drift value of its own iteration, so a support vector recorded while the model was
aligned stays valid later. Alignment itself helps in both cases.

### Cost against nested dual alignment (added baseline)

Configs `stationary_10q_dual_baseline.json` (complete sweep, 150 of 150 runs) and
`stationary_10q_dual_175_rows.json`. Cost is counted in kernel evaluations, one
per fidelity circuit. The dual method is deterministic here (full batch, one
parameter), so its spread over seeds is zero.

| Training rows | Method | Final test accuracy | Kernel evaluations to reach 95% test accuracy |
|---|---|---|---|
| 25 | Pegasos QKA | 92.8 ± 16.0% | 2233 ± 1845 (8 of 10 seeds reach it) |
| 25 | Nested dual alignment, `C` = 1, learning rate 0.05 | 100% | 3600 |
| 175 | Pegasos QKA | 88.8 ± 23.7% | 2423 ± 2288 (9 of 10 seeds reach it) |
| 175 | Nested dual alignment, same candidate | 100% | 137025 |

All 15 dual candidates reach 100% validation accuracy, so they are tied; the
selected one is the first in the config, as the tie rule fixed before the sweep
says. The others need 1800 to 19800 evaluations on 25 rows.

Verdict for Claim 3 (cheaper than existing kernel alignment): partially
supported. The cost of Pegasos QKA does not grow with the training-set size,
while the dual method's cost grows with its square, so on 175 rows Pegasos QKA
reaches 95% with about 57 times fewer kernel evaluations. On the 25 rows the
paper trains on, the two cost the same within the spread. The dual method is
also more reliable: it reaches 100% on every seed, where one or two Pegasos
seeds in ten end near chance level.

The section "Fair Baselines" below repeats this comparison at four
training-set sizes, with Pegasos QKA tuned in the same way as the dual method.

### Sensitivity of Fig. 3 to choices found only in the authors' code (added)

Config `stationary_10q_sensitivity.json` (complete sweep, 160 of 160 runs); table
`results/stationary_10q_sensitivity.md`; figure
`results/stationary_10q_sensitivity.png`.

| Variant | Final test accuracy |
|---|---|
| Reported (warm start, kernel offset, `C` = 500, learning rate 0.1) | 92.8 ± 16.0% |
| Cold start | 97.2 ± 4.6% |
| No kernel offset | 83.6 ± 15.4% |
| Algorithm 1 as printed (cold start, no offset) | 91.6 ± 10.1% |
| CNOT entangler, as the paper's text says | 34.4 ± 11.0% |
| Test rows embedded as in the authors' code | 79.2 ± 23.5% |
| `C` = 100 (three learning rates) | 47.6 to 76.0% |
| `C` = 1000 (three learning rates) | 78.8 to 86.8% |

The CNOT result confirms that the data need the CZ gates of the authors' code.
The differences between the other variants are within one standard deviation,
except `C` = 100, which is clearly worse.

Experiment 5b repeats 14 of these variants with the 149 validation rows scored
(`stationary_10q_selection.json`, complete sweep, 140 of 140 runs; table
`results/stationary_10q_selection.md`) and selects the one with the highest mean
validation accuracy: the cold start (98.0%). On seeds 10 to 29, which took no
part in the selection (`stationary_10q_selected.json`, table
`results/stationary_10q_selected.md`), the cold start ends at 95.4 ± 7.3% test
accuracy and the reported settings at 85.6 ± 18.8%. Over all 30 seeds the
reported settings give 88.0 ± 18.0%, so the 92.8% of seeds 0 to 9 is on the
favourable side of the seed spread.

### Reproducibility confidence

- Reproduction confidence: MEDIUM. The qualitative behaviour of both figures is
  reproduced; the exact curves cannot be, and the paper gives no spread.
- Implementation confidence: HIGH for the simulator (tested against a dense
  reference) and for the data conventions (CZ control run); MEDIUM for the
  parts read from the authors' code without running it.

## Fair Baselines

The paper runs no baseline: no classical model, no unaligned kernel, and no run
of the dual alignment method it says it outperforms. Its one comparative claim
is about cost: fewer kernel evaluations than the nested dual alignment of Glick
et al. All baselines here are additions, planned before the method was
implemented (`LOG.md`, "Fair Baseline Plan") and compared under a protocol
frozen before the runs (`LOG.md`, "Phase 5 Comparison Plan").

- Matching: same kernel, same training and test rows, same starting `theta`,
  exact kernel values. Cost is counted in kernel evaluations, one per fidelity
  circuit, up to the first step at which the 25 test rows are classified at 95%.
- Tuning: the dual method uses the candidate selected on validation rows (15
  candidates, all tied). Pegasos QKA is shown with the authors' settings and
  with the settings selected on validation rows (cold start). Nothing is tuned
  on test rows, and nothing is re-tuned at other sizes.
- Sizes: 25, 50, 100 and 175 training rows, seeds 0 to 9. The dual method and
  the RBF SVM are deterministic given the rows, so their ten seeds are not ten
  independent runs.

Qubit kernel (the paper's method), from `results/comparison_cost_scaling.md`:

| Training rows | Pegasos QKA, authors' settings | Pegasos QKA, cold start | Nested dual alignment | Dual cost / Pegasos cost | RBF SVM |
|---:|---|---|---|---|---|
| 25 | 2233 ± 1845 evaluations (8 of 10 seeds), final 92.8 ± 16.0% | 876 ± 613 (7 of 10), 97.2 ± 4.6% | 3600, 100% | 1.6 (within the spread); 4.1 | 79.2 ± 2.5% |
| 50 | 1760 ± 1247 (9 of 10), 87.2 ± 20.9% | 574 ± 513 (10 of 10), 97.2 ± 5.0% | 11025, 100% | 6.3; 19.2 | 68.0% |
| 100 | 1878 ± 1176 (9 of 10), 97.6 ± 5.4% | 1086 ± 928 (10 of 10), 100% | 29700, 100% | 15.8; 27.4 | 99.6 ± 1.3% |
| 175 | 2423 ± 2288 (9 of 10), 88.8 ± 23.7% | 775 ± 414 (10 of 10), 100% | 137025, 100% | 56.5; 176.8 | 98.0 ± 2.1% |

![Cost and accuracy against the number of training rows](results/comparison_cost_scaling.png)

- The cost of Pegasos QKA does not grow with the number of training rows
  (slope of log cost against log rows: 0.04), while the dual method's cost
  grows about as the rows to the power 1.8. The ratio goes from 1.6 at 25 rows
  to 57 at 175 rows with the authors' settings, and from 4.1 to 177 with the
  cold start.
- At the budget Pegasos QKA uses for its 120 steps, the dual method has not
  finished one iteration from 100 rows on.
- On the 25 rows the paper trains on, with the authors' settings, the two
  costs are not distinguishable.
- The dual method reaches 100% test accuracy at every size. Pegasos QKA with
  the authors' settings misses 95% on one seed of ten at every larger size.
- The RBF SVM is below the aligned kernel at 25 and 50 rows and level with it
  at 100 and 175 rows. The paper claims no advantage over classical models and
  none is claimed here.

Verdict for the cost claim: partially supported. The scaling advantage is
clear and grows with the training-set size. The claim does not hold at the
paper's own training size with the authors' settings, and Pegasos QKA is less
reliable than the dual method. Shot noise was not part of this comparison.

MerLin adaptation (described in the next section): the same comparison with
the photonic kernel gives the same pattern (ratio 6.3 to 75 with the authors' settings, 9.0 to 131 with learning
rate 0.2; the dual cost grows as the rows to the power 1.55). The photonic
kernel is classically computable, so this is not evidence of a photonic
advantage. Evaluation counts of the two kernels are not a common hardware
cost: one photonic evaluation is a 20-fold coincidence.

Wall-clock time on a laptop CPU, ten seeds, with the per-step test evaluation
included: Pegasos QKA 4 to 7 s per size (qubit) and 1 to 2 s (photonic); dual
method 11, 20, 34 and 57 s (qubit) and 3 to 7 s (photonic); RBF SVM 2 s or
less. These are simulation times, not device times.

```bash
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/stationary_10q_scaling.json
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/stationary_10q_scaling_dual.json
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/stationary_10q_scaling_classical.json
cd papers/quantum_kernel_alignment_sgd
python utils/compare_methods.py results/comparison_cost_scaling \
  --kernel qubit outdir/<pegasos run> outdir/<dual run> \
  --kernel photonic outdir/<pegasos merlin run> outdir/<dual merlin run> \
  --classical outdir/<rbf run>
```

## Photonic Assessment and MerLin Extension

Translation status: `MERLIN_IMPLEMENTATION` (simulation only, added 2026-12-11).
This section describes an adaptation. It is not the paper's method and none of
its numbers reproduce a number of the paper.

### Mapping

The Pegasos loop, SPSA, the pseudo-kernel, the window and every hyperparameter
are unchanged: they only need kernel values. The kernel is replaced.

- Each qubit of the original circuit becomes one pair of optical modes holding
  two photons, `|1,1>`. The 10-qubit file uses 20 photons in 20 modes, the
  7-qubit file 14 photons in 14 modes.
- The data rotation of a qubit, `Rx(-2 x) Rz(-2 z)`, is the same 2x2 matrix
  applied to its mode pair: two phase shifters and a beam splitter.
- The trainable parameter is one beam splitter of angle `(theta - structure) / 2`
  on every pair, before the data. The kernel is aligned at
  `theta = structure + k pi`, as the original kernel.
- A kernel entry is the probability that every pair returns to `|1,1>` after
  `U^dag(y) U(x)`. It is the product over pairs of a two-photon interference
  term.

Why this works on the covariant dataset: a Pauli X on a qubit is a swap of the
two modes of its pair, and a Pauli Z is a pi phase on one mode. The state
`|1,1>` is unchanged by both, up to a sign, so the reference state is invariant
under the stabilizer subgroup that defines the two classes. The qubit kernel
needs an entangled graph state for the same invariance; the photonic one does
not need entanglement between pairs.

Mappings rejected (numerical probe on both files, recorded in `LOG.md`):
dual-rail qubits with postselected CZ gates (success probability about 2.6e-9
for the 9-edge graph); one photon per pair with beam splitters along the graph
edges (best SVM accuracy 58 to 87% against 100% for the qubit kernel, and worse
with more interference); a generic trainable interferometer (no known optimum
to track).

Code: `lib/photonic_kernel_merlin.py` (`merlin.QuantumLayer` on 2 modes and 2
photons, evaluated for every pair of every sample). Run, for example:

```bash
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/stationary_10q_merlin.json
```

### Results (mean ± standard deviation over seeds 0 to 9, simulated)

| Experiment | Metric | Original method (Phase 3) | MerLin adaptation |
|---|---|---|---|
| Fig. 3 settings, 25 training rows | Final test accuracy | 92.8 ± 16.0% | 77.6 ± 24.5% |
| Same, `theta` frozen at 0 | Final test accuracy | 42.0 ± 3.4% | 19.6 ± 2.3% |
| Same, 175 training rows | Final test accuracy | 88.8 ± 23.7% | 96.4 ± 4.4% |
| Fig. 4 settings, 1024 shots | Accuracy over 1700 steps | 95.6 ± 1.3% | 97.4 ± 1.1% |
| Fig. 4 settings, 1024 shots | Lowest rolling-150 accuracy | 83.4 ± 9.7% (at or above 90% in 5 of 10 seeds) | 91.5 ± 3.8% (7 of 10 seeds) |
| Held-out rows under drift, window 100 | Mean held-out accuracy | 96.0 ± 1.3% | 95.8 ± 2.6% |
| Held-out rows under drift, no window | Mean held-out accuracy | 99.7 ± 0.4% | 99.0 ± 1.4% |
| Held-out rows, frozen `theta`, no window | Mean held-out accuracy | 93.9 ± 1.2% | 98.4 ± 0.9% |
| Held-out rows, frozen `theta`, window 100 | Mean held-out accuracy | 81.9 ± 1.3% | 85.5 ± 2.3% |

Cost against nested dual alignment with the same photonic kernel (kernel
evaluations to reach 95% test accuracy; the dual method is deterministic):

| Training rows | Pegasos QKA | Nested dual alignment |
|---|---|---|
| 25 | 1990 ± 1511 (5 of 10 seeds reach it) | 12600, final test accuracy 100% |
| 175 | 3051 ± 1473 (8 of 10 seeds reach it) | 228375, final test accuracy 96% |

The dual sweep is complete (150 of 150 runs). Six of its 15 candidates tie at
99.3% validation accuracy; the tie rule fixed beforehand selects the first one
(`C` = 1, learning rate 0.05). The other tied candidates need 7200 to 11700
evaluations on 25 rows.

Figures: [Fig. 3 settings](results/fig3_stationary_10q_merlin.png),
[Fig. 4 settings](results/fig4_drifting_7q_merlin.png),
[held-out rows under drift](results/drifting_7q_heldout_merlin.png). Tables:
`results/*_merlin.md`.

What the comparison shows:

- The behaviour of the method is preserved under the tolerances written in
  `LOG.md` before the runs. Alignment in the loop lifts the test accuracy from
  19.6% (frozen) to 77.6%, and the drifting optimum is tracked (mean tracking
  error 0.13 rad at 1024 shots).
- On the 25 rows of Fig. 3, with the authors' settings and seeds 0 to 9, the
  photonic kernel ends 15.2 points below the qubit kernel on average, inside
  the seed spread of either (paired difference -15.2 ± 33.7 points). Only 1
  seed of 10 ends at 100%, against 5 for the qubit kernel. With 175 rows the
  order is reversed. The next subsection shows that most of this gap is seed
  noise and that the rest closes when each kernel gets settings selected for
  it.
- A frozen, fully misaligned photonic kernel classifies the test rows at 20%,
  well below chance: it still carries the class structure, with the wrong sign.
- The window lowers the held-out accuracy here too: 3.1 ± 1.7 points lower than
  without a window, in all 10 seeds. Without a window, the frozen kernel scores
  98.4%, so on this task the alignment matters little once old support vectors
  are kept.

### Fig. 3 settings re-examined: more seeds and settings selected per kernel (added)

The 15-point gap above was examined after the first report. In both kernels the
low seeds are those whose `theta` stays near its start, the most misaligned
point. With the authors' `C` and learning rate, the mean SPSA step on a margin
violation is 0.26 rad for the photonic kernel against 0.49 rad for the qubit
kernel: settings taken from the authors' qubit code move `theta` half as far.

Protocol, written in `LOG.md` before the runs: the settings grid of the
sensitivity study (14 variants), run for both kernels on seeds 0 to 9; per
kernel, the variant with the highest mean accuracy on the 149 validation rows
is selected (test rows are not used); the selected variant is then run on seeds
10 to 29. Both sweeps are complete (140 of 140 runs each).

| Kernel | Selected variant | Validation accuracy, seeds 0 to 9 |
|---|---|---|
| Qubit | cold start (no warm start) | 98.0 ± 3.4% (reported settings: 93.4 ± 15.3%) |
| Photonic | SPSA learning rate and perturbation 0.2 instead of 0.1 | 97.6 ± 3.7% (reported settings: 89.6 ± 13.2%) |

Final test accuracy on seeds 10 to 29 (mean ± standard deviation, 20 seeds):

| Settings | Qubit kernel | Photonic kernel (MerLin) | Paired difference, photonic minus qubit |
|---|---|---|---|
| Authors' settings (`reported`) | 85.6 ± 18.8% | 84.4 ± 20.8% | -1.2 ± 33.4 points |
| Selected for each kernel | 95.4 ± 7.3% (cold start) | 92.8 ± 14.5% (learning rate 0.2) | -2.6 ± 16.8 points |
| Cold start on both | 95.4 ± 7.3% | 84.0 ± 21.1% | -11.4 ± 21.9 points |
| Learning rate 0.2 on both | 81.2 ± 21.7% | 92.8 ± 14.5% | +11.6 ± 26.0 points |

- With the authors' settings and 20 new seeds the two kernels are level. Over
  all 30 seeds they give 88.0 ± 18.0% (qubit) and 82.1 ± 21.9% (photonic), a
  paired difference of -5.9 ± 33.6 points (standard error 6.1). The gap of
  seeds 0 to 9 was mostly the draw of seeds.
- With settings selected per kernel the photonic kernel ends 2.6 points below
  the qubit kernel (standard error 3.8), and 11 seeds of 20 end at 100% for
  each. Its spread stays larger: 2 seeds end below 60% (52% and 56%), none for
  the qubit kernel.
- The selected settings do not transfer: each kernel does worse with the other
  kernel's choice than with its own.
- The selection used 10 seeds and the spread over seeds is large, so the
  ranking of the close candidates (photonic: `C` = 1000 with learning rate 0.1
  at 96.6% validation accuracy, cold start at 95.8%) is not established.

Tables: `results/stationary_10q_selection_merlin.md`,
`results/stationary_10q_selected_merlin.md`, `results/stationary_10q_selection.md`,
`results/stationary_10q_selected.md`.

```bash
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/stationary_10q_selection_merlin.json
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/stationary_10q_selected_merlin.json
```

### Photonic parameter-shift rule in place of SPSA (added extension, not in the paper)

This extension was added after the reproduction was complete and was not part
of its predeclared plans, so it is exploratory: it is reported descriptively and
no claim verdict depends on it.

The paper estimates the derivative with respect to `theta` with SPSA, which
for one parameter is a finite difference of half-width 0.1. Linear optics has
an exact alternative, the photonic parameter-shift rule of Pappalardo et al.
([arXiv:2410.02726](https://arxiv.org/abs/2410.02726), Phys. Rev. A 111,
032429): with `n` photons, an expectation value is a trigonometric polynomial
of degree at most `n` in each phase, and its derivative is a combination of
`2n` evaluations at the shifts `2 pi p / (2n + 1)`.

How it applies to this kernel (`lib/photonic_shift_rule.py`):

- The beam splitter `BS.Ry(a)` of a pair is a phase shifter of phase
  `a = (theta - structure) / 2` between two fixed beam splitters. The pairs do
  not interact, so only the 2 photons of a pair cross its phase shifter:
  4 shifts per pair (`photonic_shift_general`).
- The same `theta` enters every pair, so
  `dK/dtheta = 1/2 * sum over pairs of dK/da_k`: 28 circuits per kernel entry
  with 7 pairs and 40 with 10 pairs, against 2 for SPSA.
- For the input `|1, 1>` a pair overlap only contains the frequencies 0 and 2,
  and 2 shifts of `+-pi/4` per pair are enough (`photonic_shift_reduced`, 14
  and 20 circuits). This shortcut holds for this input state only.
- Both rules agree with a fine finite difference of the kernel to 1e-8 or
  better (`tests/test_photonic_shift_rule.py`) and with each other to 3e-15.

Everything else is unchanged: the margin condition, the objective, the learning
rate, the data, the seeds. All runs are complete (10 of 10 seeds per variant).

Fig. 3 settings, exact probabilities, seeds 0 to 9
(`results/stationary_10q_shift_rule_merlin.md`):

| Estimator | Final test accuracy | Distance of `theta` to the optimum, modulo pi (rad) | Training circuits |
|---|---:|---:|---:|
| SPSA (as above) | 77.6 ± 24.5% | 0.63 ± 0.54 | 4251 ± 1287 |
| Shift rule, 4 shifts per pair | 78.4 ± 25.7% | 0.40 ± 0.50 | 16262 ± 6918 |
| Shift rule, 2 shifts per pair | 78.4 ± 25.7% | 0.40 ± 0.50 | 9542 ± 3673 |

Fig. 4 settings, seeds 0 to 9 (`results/drifting_7q_shift_rule_merlin.md`).
"Shots per kernel value" applies to every kernel value, including the two of an
SPSA step. One derivative estimate of the rule gets at most the shots of an
SPSA step, spread over its circuits and rounded down:

| Shots per kernel value | Estimator (shots per shifted circuit) | Accuracy over 1700 iterations | Lowest rolling-150 accuracy | Tracking error, modulo pi (rad) |
|---:|---|---:|---:|---:|
| 1024 | SPSA | 97.4 ± 1.1% | 91.5 ± 3.8% | 0.131 ± 0.018 |
| 1024 | 4 shifts (73) | 97.0 ± 1.3% | 90.3 ± 5.3% | 0.133 ± 0.018 |
| 1024 | 2 shifts (146) | 97.6 ± 0.9% | 91.5 ± 3.3% | 0.124 ± 0.015 |
| 1024 | 4 shifts (1024, 14 times the shots) | 96.4 ± 1.5% | 89.7 ± 4.6% | 0.130 ± 0.019 |
| 64 | SPSA | 96.9 ± 1.6% | 86.8 ± 7.2% | 0.168 ± 0.021 |
| 64 | 4 shifts (4) | 97.4 ± 1.4% | 91.6 ± 4.7% | 0.147 ± 0.019 |
| 64 | 2 shifts (9) | 97.2 ± 1.4% | 90.4 ± 6.2% | 0.144 ± 0.024 |
| 16 | SPSA | 94.3 ± 2.7% | 78.2 ± 8.9% | 0.265 ± 0.063 |
| 16 | 4 shifts (1) | 96.6 ± 1.1% | 83.5 ± 8.9% | 0.192 ± 0.022 |
| 16 | 2 shifts (2) | 97.0 ± 0.8% | 86.4 ± 7.6% | 0.183 ± 0.026 |

Error of the derivative of single kernel entries at equal total shots
(`results/shift_rule_extension_gradient_error.md`; root mean square over 200
entries and 200 shot samples, mean over seeds 0 to 9; the exact derivative has
a root-mean-square size of 0.32):

| Mode pairs | Total shots | 4 shifts per pair | 2 shifts per pair | Finite difference 0.1 (SPSA) | Finite difference 0.01 |
|---:|---:|---:|---:|---:|---:|
| 7 | 128 | 0.215 | 0.189 | 0.320 | 3.22 |
| 7 | 2048 | 0.051 | 0.047 | 0.080 | 0.80 |
| 7 | 32768 | 0.013 | 0.012 | 0.020 | 0.20 |
| 10 | 128 | 0.268 | 0.251 | 0.304 | 3.07 |
| 10 | 2048 | 0.065 | 0.061 | 0.076 | 0.77 |
| 10 | 32768 | 0.016 | 0.015 | 0.020 | 0.19 |

![Gradient error and drift tracking of the shift rule against SPSA](results/shift_rule_extension.png)

- The exact derivative does not change the Fig. 3 outcome: same mean and same
  spread. The seed spread is therefore not an effect of the estimator. Single
  seeds move a lot (seed 7 from 44% to 88%, seed 8 from 100% to 48%), which
  shows how sensitive a run is to small changes of the step. The two rules
  give identical runs, at 3.8 and 2.2 times the circuits of SPSA.
- Under drift at equal gradient shots the rule gives no gain at 1024 shots and
  a lower tracking error at 64 shots (0.147 and 0.144 rad against 0.168) and
  at 16 shots (0.192 and 0.183 against 0.265). The differences at 1024 shots
  are within the seed spread.
- Per kernel entry, the error of SPSA's step is 1.5 to 1.6 times that of the
  4-shift rule with 7 pairs and 1.1 to 1.2 times with 10 pairs. The gain
  shrinks with the number of pairs because the shared angle needs shifted
  circuits on every pair. A finite difference of half-width 0.01 is 10 times
  worse than SPSA's: the large sampling gain of a shift rule is against small
  steps, and the authors' half-width of 0.1 is large, with a bias (0.004 to
  0.006) far below the shot noise.
- Limits: one kernel, one trainable parameter, 10 seeds, ideal simulation.
  With several independent parameters SPSA estimates one random direction per
  step and the comparison could differ; this was not run. A rule circuit
  count is not a hardware cost: every circuit is still a 14-fold or 20-fold
  coincidence.

```bash
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/stationary_10q_shift_rule_merlin.json
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/drifting_7q_shift_rule_merlin.json
python implementation.py --paper quantum_kernel_alignment_sgd --config configs/shift_rule_gradient_error_merlin.json
cd papers/quantum_kernel_alignment_sgd
python utils/plot_shift_rule.py --gradient-error-run outdir/<gradient error run> --drifting-run outdir/<drifting run> --output-stem results/shift_rule_extension
```

## Hardware-Aware Settings

These fields hold for every executed MerLin configuration.

| Field | Value |
|---|---|
| Computation space | `FOCK` for each simulated pair (the bunched states `|2,0>` and `|0,2>` are populated inside the circuit) |
| Detector model | Coincidence of one click on every mode. Threshold detectors are sufficient for this outcome when no photon is lost |
| Photon number | 20 (10-qubit file), 14 (7-qubit file): 2 per mode pair |
| Number of modes | 20 and 14 |
| Input state | `[1, 1, ..., 1]` |
| Encoding | Per pair `k`: `BS.Ry((theta - structure) / 2)`, `PS(z_k)` and `PS(-z_k)`, `BS.Rx(2 x_k)`. Features are not rescaled |
| Measurement strategy | `MeasurementStrategy.amplitudes(FOCK)` per pair; kernel entry = product over pairs of the squared overlaps, equal to the probability of `[1, 1, ..., 1]` after `U^dag(y) U(x)` |
| Postselection | none |
| Simulator or QPU | MerLin `QuantumLayer` (SLOS), noiseless, CPU. No hardware run |
| Shot count | 1024 joint shots per kernel entry (`drifting_7q_merlin.json` variant `shots_1024`, `drifting_7q_heldout_merlin.json`); exact probabilities elsewhere |
| Gradients | SPSA on kernel values, as in the paper. No autograd. In the three `*shift_rule*` configs only: photonic parameter-shift rule on kernel values, with 73, 146, 4, 9, 1 or 2 shots per shifted circuit under drift (1024 in one variant) and exact probabilities on the stationary task |
| Seeds | 0 to 9 in every config; 10 to 29 in `stationary_10q_selected_merlin.json` |
| Wall-clock time (laptop CPU, all seeds and variants) | `stationary_10q_merlin` 5 s; `drifting_7q_merlin` 23 s; `drifting_7q_heldout_merlin` 47 s; `stationary_10q_dual_merlin` 280 s; `stationary_10q_dual_175_rows_merlin` 45 s; `stationary_10q_selection_merlin` 41 s; `stationary_10q_selected_merlin` 8 s; `stationary_10q_shift_rule_merlin` 4 s; `drifting_7q_shift_rule_merlin` 115 s; `shift_rule_gradient_error_merlin` 27 s |

Assumptions and limits of this report:

- Photons are indistinguishable and no photon is lost. Neither loss nor partial
  distinguishability was simulated.
- One shot is a joint detection over all pairs, a 14-fold or 20-fold
  coincidence. Its rate falls as the transmission to the power 14 or 20.
  Estimating each pair separately and multiplying is cheaper but is a different
  estimator; it was not studied.
- The pairs do not interact, so a kernel entry costs `n` evaluations of a 2x2
  permanent on a classical computer.
- Not run for the adaptation: the `cnot_entangler` and `train_175_rows`
  variants of the settings grid (no entangler; no validation row left), the
  authors'-notebook control, and the depolarizing variants of
  Fig. 4 (a qubit noise model).

## Limitations

- Fig. 4 is only reproduced in simulation; the noise model is a single global
  decay factor and does not represent `ibm_nairobi`.
- Fig. 3 cannot be matched trajectory for trajectory, because the authors' run
  used an unseeded generator. Agreement is judged over 10 seeds.
- The dataset is separable by construction at `theta = pi/2`, so high accuracy
  says nothing about an advantage over classical models on other data.
- The cost comparison counts kernel evaluations in an exact simulation. It does
  not include shots, and it stops at 175 training rows.
- The accuracy that Fig. 4 plots is measured on training rows that are drawn
  again and again (127 rows, 1700 draws). The held-out run above separates
  memorizing from generalizing.
- The code was run from an uncommitted working tree on commit `e7beb6a`.
- The MerLin adaptation is simulated without loss or partial distinguishability,
  and its kernel is a product of two-photon terms that a classical computer
  evaluates directly. It shows that the algorithm carries over to a photonic
  kernel, not that photonics brings an advantage.

## Tests

```bash
cd papers/quantum_kernel_alignment_sgd
pytest -q
```

The tests compare the statevector feature map with a dense gate-by-gate
reference (CZ and CNOT), check the kernel, shot noise and decay, the dataset
splits, the first Pegasos steps (cold start, offset, window, frozen `theta`),
and run each method end to end through `lib/runner.py::train_and_evaluate`.
`tests/test_photonic_kernel_merlin.py` compares the MerLin kernel with a
two-photon permanent reference and with `merlin.FidelityKernel`, and checks the
computation space, the Pauli invariance of the aligned reference state, the shot
seeding and the config wiring. `tests/test_compare_methods.py` checks the
decision rule and the aggregation of `utils/compare_methods.py`.
`tests/test_photonic_shift_rule.py` checks the shift rules against analytic
derivatives of trigonometric polynomials and against a finite difference of
the kernel, the circuit count and the update of one training step, the
gradient-error measurement, and the validation of `theta_gradient`.

## Citation and License

```bibtex
@inproceedings{gentinetta2023quantum,
  title     = {Quantum Kernel Alignment with Stochastic Gradient Descent},
  author    = {Gentinetta, Gian and Sutter, David and Zoufal, Christa and Fuller, Bryce and Woerner, Stefan},
  booktitle = {2023 IEEE International Conference on Quantum Computing and Engineering (QCE)},
  year      = {2023},
  doi       = {10.1109/QCE57702.2023.00036},
  eprint    = {2304.09899},
  archivePrefix = {arXiv}
}
```

The code in this folder follows the repository license (see the root `LICENSE`).
