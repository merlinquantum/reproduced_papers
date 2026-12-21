# Dynamic Quantum Federated Learning for Satellite-Ground Integrated Systems Using Slimmable Quantum Neural Networks - Reproduction

Status: reproduction (Phase 3), MerLin photonic adaptation (Phase 4), fair
comparison (Phase 5), documentation (Phase 6) and the walkthrough notebook
(Phase 7, `notebook.ipynb`) done. Every result here is an `inferred-protocol` simulation: the paper
does not name its dataset or classical model, so absolute accuracies are not
comparable with the paper's. Reusable lessons: `INSIGHTS.md`.

## Reference and Attribution

- Paper: Dynamic Quantum Federated Learning for Satellite-Ground Integrated
  Systems Using Slimmable Quantum Neural Networks, IEEE Access, vol. 12,
  pp. 58239-58247, 2024.
- Authors: Soohyun Park, Soyi Jung, Joongheon Kim.
- DOI: https://doi.org/10.1109/ACCESS.2024.3392429
- Original repository: none found (searched 2026-12-07: paper text, web
  search, GitHub repository and code search). The paper used torchquantum 0.1.2; this reproduction uses its own
  torch statevector simulator.
- Lineage papers used to fill gaps: SlimQFL (arXiv 2207.10221), QM2ARL
  (arXiv 2208.11510), SlimFL (arXiv 2203.14094).
- License: the paper is published under CC BY-NC-ND 4.0. This reproduction
  cites the paper and does not redistribute it; a local copy for analysis is
  cached under the git-ignored `data/sqfl_satellite_ground/sources/`.

## Original Paper

The paper proposes slimmable quantum federated learning (SQFL) over LEO
satellite-ground uplinks. Each ground device trains a slimmable QNN (sQNN) with
two parameter groups: 80 PQC "angle" parameters and 2 trainable-measurement
"pole" parameters, trained pole first, then angle. The two groups are sent with
superposition coding (SC) and recovered at the satellite by successive decoding
(SD), so that the pole parameters still arrive when the channel is too weak for
both. The paper compares SQFL with quantum FL without SC (one message) and with
classical SlimFL, across average SNR (10-20 dB, Fig. 4), over training rounds
(Fig. 5) and across Dirichlet non-IID levels (Figs. 6-7). Its claims: SQFL is
more robust to low SNR (C1), quantum beats classical at the same parameter
count (C2), SQFL is robust to non-IID data (C3), SQFL is efficient (C4, no
metric) and pole-to-angle training helps (C5, conjecture). Results are single
runs read from figures, with no error bars.

## Reproduction Scope, Claims, and Deviations

- **Experiments run:** E1 (Fig. 4, accuracy vs SNR, four channel-threshold
  variants), E2 (Fig. 5, learning curves and final accuracy), E3 (Fig. 7,
  accuracy vs Dirichlet alpha) and an added ablation E4 (pole-to-angle vs joint
  vs angle-only local training). Fig. 6 (per-device label histograms) is a data
  illustration and is not reproduced.
- **Seeds:** 0-4 for every reported cell, paired across methods (same
  partitions, device subsets and fading draws); tuning on seeds 0-2.
- **Deviations (all labelled `inferred-protocol`):** the dataset (MNIST 0-3 at
  4x4, from the parent paper), the Classical SlimFL model (our parameter-matched
  slimmable MLP), the channel calibration (literal constants give almost no
  outage, so normalized thresholds u'=1, 2, 3 are added), the power-split rule
  (numerical minimiser; a fixed split of 0.9 is a diagnostic), and tuned
  hyperparameters (validation-only tuning, comparable budgets per model family;
  the sQNN had the most configs). Gradients are
  autograd through an exact float32 statevector, the same estimator family as
  the authors' torchquantum stack.
- **Photonic adaptation (Phase 4, status `MERLIN_IMPLEMENTATION`):** the sQNN
  is mapped to a 4-photon, 8-mode MerLin circuit that keeps the 2-parameter
  pole group (message 1), the 80-parameter angle group (message 2) and the
  pole-to-angle training order. Two circuits: the planned `dual_rail_sqnn` and
  a `pair_mixing_sqnn` variant added by a plan amendment after the first
  photonic results. Simulation only. E1 is run at u'=2 and u'=3 only, and E4 is
  not run (reduced scope).
- **Claims tested:** C1, C2, C3 and C5; C4 has no metric in the paper and is
  not tested; C6 (first application) is a literature claim, out of scope.

## Project Layout

```text
papers/sqfl_satellite_ground/
|-- README.md, INSIGHTS.md
|-- cli.json, requirements.txt, notebook.ipynb (claim-by-claim walkthrough; about 3 min on CPU)
|-- configs/        defaults, e1_*/e2_*/e3_*/e4_* per method; suffix _original (gate sQNN),
|                   _classical, _merlin (dual-rail photonic), _mixing (pair-mixing photonic); smoke_*
|-- lib/            runner.py (entry point), data.py, channel.py (SC/SD, power split),
|                   federated.py (Eq. 21 aggregation, local training), simulator.py, models.py,
|                   models_merlin.py, models_merlin_mixing.py, analysis.py, plotting.py,
|                   experiment_logging.py
|-- utils/          run_sweep.py and sweep_plans/, paired_statistics.py, plot_figures.py,
|                   plot_photonic.py, compare_phase5.py, collect_sweep_tables.py
|-- tests/          channel, simulator, models and training, MerLin models, CLI, smoke
|-- results/        curated figures, paired statistics, Phase 5 comparison, sweep_tables.md
|-- models/         empty (trained parameters stay in each run's final_parameters.pt)
`-- outdir/         raw run and sweep directories (disposable, not committed)
```

## Install and How to Run

```bash
pip install -r papers/sqfl_satellite_ground/requirements.txt

# From the repository root
python implementation.py --paper sqfl_satellite_ground --help
# Default config: E2 Proposed for 2 rounds (seconds; pipeline check, not evidence)
python implementation.py --paper sqfl_satellite_ground

# One experiment (method config), e.g. E2 Proposed and Quantum FL
python implementation.py --paper sqfl_satellite_ground --config configs/e2_proposed_original.json --seed 0
python implementation.py --paper sqfl_satellite_ground --config configs/e2_quantum_fl_original.json --seed 0

# Smoke run (2 rounds, 3 devices; pipeline check only, not evidence)
python implementation.py --paper sqfl_satellite_ground --config configs/smoke_reduced.json

# Photonic adaptation (MerLin): primary dual-rail circuit and pair-mixing variant
python implementation.py --paper sqfl_satellite_ground --config configs/e2_proposed_merlin.json --seed 0
python implementation.py --paper sqfl_satellite_ground --config configs/e2_proposed_mixing.json --seed 0 --lr 0.03
python implementation.py --paper sqfl_satellite_ground --config configs/smoke_mixing.json

# Full photonic sweeps (local CPU; plans in utils/sweep_plans/), then the comparison figure
python papers/sqfl_satellite_ground/utils/run_sweep.py --plan papers/sqfl_satellite_ground/utils/sweep_plans/merlin_mixing_e2.json --workers 9 --device cpu
python papers/sqfl_satellite_ground/utils/plot_photonic.py --sweeps-dir papers/sqfl_satellite_ground/outdir/sweeps --results-dir papers/sqfl_satellite_ground/results

# From inside papers/sqfl_satellite_ground
python ../../implementation.py --config configs/smoke_reduced.json
```

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `run.log`,
`run_status.json`, `config_snapshot.json`, `metrics.json` (final and per-round
accuracy, decode rates, channel summary) and `final_parameters.pt`. Measured
median time for a full 100-round run on one core of an Apple M5 CPU: about
4 min for the gate sQNN, 0.2-0.9 min for the classical models and 5-7 min for
the photonic models (`results/phase5_comparison.md`).

Rebuild the curated result files from the sweep directories (from the
repository root):

```bash
python papers/sqfl_satellite_ground/utils/plot_figures.py --e1 papers/sqfl_satellite_ground/outdir/sweeps/e1_main --e2 papers/sqfl_satellite_ground/outdir/sweeps/e2_main --e3 papers/sqfl_satellite_ground/outdir/sweeps/e3_main --results-dir papers/sqfl_satellite_ground/results
python papers/sqfl_satellite_ground/utils/paired_statistics.py --e1 papers/sqfl_satellite_ground/outdir/sweeps/e1_main --e2 papers/sqfl_satellite_ground/outdir/sweeps/e2_main --e3 papers/sqfl_satellite_ground/outdir/sweeps/e3_main --out papers/sqfl_satellite_ground/results
python papers/sqfl_satellite_ground/utils/compare_phase5.py --sweeps-dir papers/sqfl_satellite_ground/outdir/sweeps --results-dir papers/sqfl_satellite_ground/results
python papers/sqfl_satellite_ground/utils/collect_sweep_tables.py --sweeps-dir papers/sqfl_satellite_ground/outdir/sweeps --output papers/sqfl_satellite_ground/results/sweep_tables.md
```

Walkthrough notebook: start Jupyter from `papers/sqfl_satellite_ground` with
the `.venv` kernel and run `notebook.ipynb` top to bottom (about 3 min on a
recent laptop CPU; about 13 min on a slower 6-thread server CPU).
It runs the sanity checks, three 40-round live training runs and a photonic
forward pass. Every other number is read from the committed files in
`results/` (`phase5_comparison.json`, `paired_statistics.json`,
`diag_power_split.json`, `sweep_tables.md` and the figures), so the notebook
does not need the raw sweep directories. Headless execution:

```bash
cd papers/sqfl_satellite_ground
JUPYTER_PATH=../../.venv/share/jupyter ../../.venv/bin/jupyter-execute --inplace --kernel_name=python3 notebook.ipynb
```

## Configuration

- `configs/defaults.json`: E2 Proposed (alpha 100, 20 dB) for 2 rounds, so a
  bare run is a quick pipeline check. Paper-stated values (Adam, lr 0.01, 80
  angle + 2 pole parameters, 10 devices, satellite constants) plus the Phase-1
  choices, each with a `_comment_*` key. Every experiment config (`e1_*` to
  `e4_*`) sets `training.rounds` to the paper's 100.
- Experiment configs, one per experiment and method: `e1_*` (Fig. 4, SNR via
  `--snr-db`), `e2_*` (Fig. 5), `e3_*` (Fig. 7, alpha via `--alpha`, includes
  `e3_standalone_original`), `e4_joint_original` and `e4_angle_only_original`
  (ablation). Suffix `_original` = quantum sQNN, `_classical` = classical
  controls (`classical_slimfl`: parameter-matched slimmable MLP, 88 params;
  `linear`: softmax regression, 68 params). `smoke_reduced.json`: reduced
  pipeline check.
- Photonic configs (Phase 4): suffix `_merlin` selects `dual_rail_sqnn`
  (`lib/models_merlin.py`; `model.computation_space` `unbunched` or `fock`) and
  suffix `_mixing` selects `pair_mixing_sqnn` (`lib/models_merlin_mixing.py`,
  `fock`, `model.angle_blocks`). `smoke_merlin.json` and `smoke_mixing.json`
  are 2-round pipeline checks. The tuned values (lr 0.01 for `_merlin`, 0.03
  for `_mixing`; T_Local 5; beta 5.0) are set by the sweep plans.
- `cli.json` is the authoritative schema: `--rounds`, `--lr`, `--local-epochs`,
  `--beta`, `--encoder-layout` (`row`/`column`, gate sQNN only), `--snr-db`,
  `--channel-kind` (`rayleigh`/`ideal`),
  `--threshold-mode` (`literal`/`normalized`), `--normalized-rate`, `--alpha`,
  plus the global runtime flags (`--config`, `--seed`, `--device`, `--dtype`,
  `--outdir`, `--data-root`, `--log-level`).
- Channel: `literal` uses the stated W, u and N; `normalized` uses
  `log2(1 + SINR) >= u'` (parent-paper convention). The paper's constants give
  almost no outage at its SNRs (see `lib/channel.py`), so results are reported per
  variant.

## Data

The paper does not name its dataset. Following its parent paper SlimQFL
(arXiv 2207.10221), this reproduction uses MNIST classes 0-3 downsampled to
4x4 ("mini-MNIST"); this choice is inferred, not stated by the paper, and every
result is labelled accordingly.

- Location: `data/sqfl_satellite_ground/mnist/raw/` under the repository root
  (four standard MNIST IDX `.gz` archives; git-ignored).
- Acquisition (from the repository root):

  ```bash
  D=data/sqfl_satellite_ground/mnist/raw; mkdir -p "$D"
  for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    curl -fsSL -o "$D/$f.gz" "https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz"
  done
  (cd "$D" && md5sum -c - <<'EOF'
  f68b3c2dcbeaaa9fbdd348bbdeb94873  train-images-idx3-ubyte.gz
  d53e105ee54ea40749a09fcbcd1e9432  train-labels-idx1-ubyte.gz
  9fb629c4189551a2d022fa330f9573f3  t10k-images-idx3-ubyte.gz
  ec29112dd5afa0611ce80d1b7f02629c  t10k-labels-idx1-ubyte.gz
  EOF
  )
  ```

  These are the files and MD5 sums torchvision uses for `torchvision.datasets.MNIST`.
- Verified: MD5 sums equal the torchvision values; 60,000 train and 10,000 test
  images of 28x28; classes 0-3 give 24,754 train and 4,157 test images.
- License: MNIST (LeCun, Cortes, Burges) has no formal license file; cite
  LeCun et al. 1998.

## Results Obtained and Comparison with the Paper

**Result label: `inferred-protocol`.** The paper's stated schedule is used: 100
rounds, Adam, 10 devices. Values are mean ± sample std of final-round (100)
top-1 test accuracy (%) over 5 paired seeds (0-4). Paper values were read off
the published figures (single runs). All numbers come from structured sweep
artifacts; every sweep is a COMPLETE SWEEP that passed `validate_logging.py`.

### Summary against the paper

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 5, Proposed final acc. | C2 | 63.1 | 82.4 ± 0.7 | +19.3 | No | n/a | n/a | 5 | Easier inferred dataset (a linear model reaches 89.2) |
| Fig. 5, Quantum FL final acc. | C2 | 62.7 | 82.4 ± 0.7 | +19.7 | No | n/a | n/a | 5 | Same as Proposed: no outage at 20 dB |
| Fig. 5, Classical SlimFL final acc. | C2 | 59.4 | 84.8 ± 4.5 | +25.4 | No | n/a | n/a | 5 | Our 88-parameter MLP; the paper's model is unspecified |
| Fig. 5, Proposed - Classical | C2 | +3.7 | -2.3 (Holm p 0.28) | -6.0 | No | No (sign reversed, n.s.) | Unsupported | 5 | Linear model (68 params) is above the sQNN, Holm p < 0.001 |
| Fig. 4, Proposed - QFL at 10 dB | C1 | +2.0 | literal -0.05; u'=2 -50.9 (Holm p 0.035) | -2.0 / -52.9 | No | No | Unsupported | 5 | No outage under the literal constants; reversed under u'=2, 3 |
| Fig. 4, Proposed - QFL at 20 dB | C1 | +0.4 | literal 0.00; u'=2 -0.09 | -0.4 | No | Yes (gap closes at high SNR) | Unsupported | 5 | |
| Fig. 7, Proposed at alpha 0.1 / 10 | C3 | 58.9 / 63.4 | 68.6 ± 8.3 / 82.7 ± 0.8 | +9.7 / +19.3 | No | Yes (rises with alpha) | Partially supported | 5 | Literal threshold, 20 dB |
| Fig. 7, Standalone at alpha 0.1 | C3 | 24.7 | 39.9 ± 4.3 | +15.2 | No | Yes (federated > Standalone, Holm p <= 0.022) | Partially supported | 5 | Proposed vs QFL: no clear separation at any alpha |
| E4 (added), pole-to-angle vs joint | C5 | n/a (no experiment in the paper) | -0.07 pts (p 0.58) | n/a | n/a | n/a | No clear separation | 5 | Ablation added by this reproduction |

Metric agreement: **not reproduced.** Absolute accuracies are about 10-25 points
above the paper's (+9.7 to +25.4 in the table). The likeliest cause is a different, easier dataset: a linear model
reaches 89 % on it (gap diagnosis sweeps in `results/sweep_tables.md`). Every sweep, with every candidate, run counts,
selection rule and ties, is listed in
[`results/sweep_tables.md`](results/sweep_tables.md).

### Fig. 5 analogue (E2: alpha 100, 20 dB, literal threshold)

| Method | Paper | Reproduced |
|---|---:|---:|
| Proposed (SQFL, SC/SD) | 63.1 | 82.4 ± 0.7 |
| Quantum FL (single message) | 62.7 | 82.4 ± 0.7 |
| Classical SlimFL (our slimmable MLP, 88 params) | 59.4 | 84.8 ± 4.5 |
| Linear softmax, 68 params (lr 0.03 / paper lr 0.01) | - | 89.2 ± 0.3 / 88.1 ± 0.4 |
| E4: joint / angle-only local training | - | 82.5 ± 0.8 / 82.2 ± 0.8 |
| Encoder check: Proposed / Quantum FL, column pixel layout (sensitivity) | - | 75.6 ± 0.5 / 75.6 ± 0.5 |

**Encoder layout check.** The paper does not say how the 16 pixels map to
qubits. Our encoder gives qubit q image row q. torchquantum's `4x4_ryzxy`,
which the authors' stack provides, gives wire q image column q. In the parent
paper's reproduction (`papers/slimqfl_pole_angle`), the column assignment
raised the QNN by about 11 points. Here, with the same frozen settings
(sweep `encoder_layout_check`), the column assignment *lowers* both quantum
methods by 0.068 (5/5 seeds, Holm p 0.0002), to 0.756. The predeclared rule
treats this as a sensitivity result: the row layout stays primary, and no
verdict changes. Under the column layout the QNN is further below the MLP
(-0.092) and the linear model (-0.136), so C2 stays unsupported. The column
layout was not retuned. Select it with `model.encoder_layout` /
`--encoder-layout column`.

![Fig. 5 analogue](results/fig5_learning_curves_and_final.png)

### Fig. 4 analogue (E1: alpha 100, accuracy vs SNR)

| Method | Threshold | 10 dB | 12.5 dB | 15 dB | 17.5 dB | 20 dB |
|---|---|---:|---:|---:|---:|---:|
| Proposed | paper | 53.9 | 59.3 | 59.4 | 60.0 | 62.0 |
| Quantum FL | paper | 51.9 | 56.9 | 57.7 | 58.9 | 61.6 |
| Classical SlimFL | paper | 35.2 | 44.7 | 52.2 | 52.8 | 59.5 |
| Proposed | literal | 82.4 ± 0.7 | 82.5 ± 0.7 | 82.4 ± 0.7 | 82.4 ± 0.7 | 82.4 ± 0.7 |
| Quantum FL | literal | 82.4 ± 0.7 | 82.4 ± 0.7 | 82.4 ± 0.7 | 82.4 ± 0.7 | 82.4 ± 0.7 |
| Proposed | u' = 2 | 31.4 ± 11.2 | 82.4 ± 1.5 | 81.9 ± 1.4 | 82.3 ± 0.9 | 82.3 ± 0.6 |
| Quantum FL | u' = 2 | 82.3 ± 0.8 | 82.4 ± 0.6 | 82.4 ± 0.6 | 82.4 ± 0.6 | 82.4 ± 0.6 |
| Proposed | u' = 3 | 30.9 ± 11.6 | 31.5 ± 11.1 | 31.6 ± 11.0 | 80.9 ± 1.9 | 81.8 ± 1.7 |
| Quantum FL | u' = 3 | 81.9 ± 1.4 | 82.2 ± 1.1 | 82.3 ± 0.6 | 82.4 ± 0.6 | 82.4 ± 0.5 |
| Proposed, fixed lambda 0.9 (diagnostic) | u' = 3 | 69.4 ± 4.7 | 80.6 ± 1.0 | 80.6 ± 1.6 | - | - |

The full table, which also covers u' = 1 and both classical schemes, is in
[`results/sweep_tables.md`](results/sweep_tables.md) (sweep `e1_main`).

![Fig. 4 analogue](results/fig4_accuracy_vs_snr.png) ![Decode rates](results/fig4_decode_rates.png)

### Fig. 7 analogue (E3: 20 dB, literal threshold, accuracy vs Dirichlet alpha)

| Method | Source | alpha 0.1 | 0.5 | 1 | 10 |
|---|---|---:|---:|---:|---:|
| Proposed | paper | 58.9 | 59.8 | 62.8 | 63.4 |
| Proposed | reproduced | 68.6 ± 8.3 | 79.9 ± 2.3 | 80.8 ± 1.4 | 82.7 ± 0.8 |
| Quantum FL | paper | 58.3 | 58.0 | 58.9 | 63.0 |
| Quantum FL | reproduced | 69.2 ± 9.0 | 79.9 ± 2.3 | 80.9 ± 1.4 | 82.7 ± 0.8 |
| Classical SlimFL | paper | 44.5 | 44.9 | 46.0 | 59.5 |
| Classical SlimFL | reproduced | 50.3 ± 20.1 | 74.1 ± 9.6 | 73.1 ± 15.2 | 85.0 ± 4.5 |
| Standalone | paper | 24.7 | 25.2 | 43.0 | 58.3 |
| Standalone | reproduced | 39.9 ± 4.3 | 58.4 ± 5.6 | 65.1 ± 4.2 | 76.7 ± 0.7 |

Results under the normalized u' = 2 threshold are in
[`results/sweep_tables.md`](results/sweep_tables.md) (sweep `e3_main`); the conclusions are the same.

![Fig. 7 analogue](results/fig7_accuracy_vs_alpha.png)

### Claim verdicts (gate sQNN, Phase 3)

All p-values are from paired t-tests, Holm-adjusted within each experiment family.

| Claim | Verdict | Evidence |
|---|---|---|
| C1: SQFL is more robust to low SNR than QFL | **Unsupported (direction)** | With the paper's literal threshold there is no outage, so no SNR effect can appear. With stricter thresholds, SC/SD scores *below* the single-message Quantum FL: by 0.51 (Holm p <= 0.041) with our power-split rule, and by 0.01-0.12 with the planned fixed split lambda = 0.9 |
| C2: quantum beats classical at equal parameter count | **Unsupported** | The 88-parameter MLP is level with the sQNN (n.s.), and the 68-parameter linear model is above it (Holm p < 0.001). The paper's classical model is not specified |
| C3: robustness to non-IID data | **Partially supported** | Trend reproduced: accuracy rises with alpha, and federated beats Standalone (Holm p <= 0.022). Proposed and QFL show no separation. Against the classical model the gap is n.s. at alpha <= 1 |
| C5: pole-to-angle training helps | **No clear separation** | Pole-to-angle, joint and angle-only training land within 0.003 of each other (n.s.) |
| C4: efficiency | Not tested | The paper defines no metric |

Metric agreement: **not reproduced.** Absolute accuracies are about 10-25 points above the paper's (+9.7 to +25.4 in the summary table above). The likeliest cause is a different, easier dataset: the paper does not name its data, and a linear model reaches 89 % on ours. The gap diagnosis sweeps are in `results/sweep_tables.md`.

## Fair Baselines


The paper's classical model is unspecified, so its baseline cannot be checked
for parameter matching. The comparison uses the baselines fixed in the Phase 1
plan and run in Phase 3: a slimmable MLP (16-4-4, 88 parameters, two widths
for SC/SD) and a linear softmax model (68 parameters). Both were tuned on the
validation split and run on the same data, partitions, seeds, channel draws
and CPU. Two dimensions are not matched, and both favour the sQNN:
- Tuning: 18 sQNN configs, against 6 at the matched MLP width and 6 for the
  linear model.
- Optimizer steps: pole-to-angle training gives the sQNN twice the Adam steps
  per round.

E4 joint training, with one phase, reaches the same accuracy, so the classical
results are conservative (`notebook.ipynb`, section 8). Quantum FL is the paper's own baseline for C1 and is
fair as specified. No new runs were needed: 435 runs from nine sweeps are
compared, with seeds paired and Holm correction within each family.

| E2 (alpha 100, 20 dB) | Params | Accuracy | vs SlimMLP w4 (Holm p) | Min per run |
|---|---:|---:|---|---:|
| gate sQNN Proposed | 82 | 0.824 ± 0.007 | -0.023 (0.28) | 3.9 |
| photonic dual-rail (unbunched) | 82 | 0.705 ± 0.011 | **-0.142 (0.013)** | 7.1 |
| photonic dual-rail (fock) | 82 | 0.710 ± 0.005 | **-0.137 (0.013)** | 5.0 |
| photonic pair-mixing (fock, post-hoc) | 82 | 0.791 ± 0.009 | -0.056 (0.061) | 6.7 |
| SlimMLP w4 | 88 | 0.848 ± 0.045 | | 0.8 |
| linear softmax | 68 | 0.892 ± 0.003 | | 0.8 |

The linear model is above every quantum and photonic model (Holm p < 0.001).
In E1, no photonic model is clearly above the classical model through the same
SC/SD channel in any cell, and the classical model collapses less at
u'=2/10 dB. In E3, the photonic models show no clear separation from the
classical model at alpha <= 1 (its seed spread is large); the dual-rail model
is lower at alpha 10. Times are median minutes per 100-round run on an Apple
M5 CPU with different worker counts, so they show simulation cost, not speed.

![Phase 5 comparison](results/phase5_comparison.png)

Full tables: `results/phase5_comparison.md` (from
`utils/compare_phase5.py`). Claim outcomes with the fair baselines:

| Claim | Outcome |
|---|---|
| C1: SC/SD makes SQFL robust to low SNR | **Unsupported.** SC/SD is below single-message Quantum FL under outage for the gate and both photonic models; the classical model through the same channel is not beaten |
| C2: quantum beats classical at the same parameter count | **Unsupported.** No gate or photonic model exceeds the 88-parameter MLP; the 68-parameter linear model beats all of them |
| C3: robust to non-IID data | **Partially supported.** The trend holds for gate and photonic models, but there is no advantage over the classical model |

No quantum or photonic advantage is supported on any tested axis. No
extensions were run; the Phase 4 detector ablation is a characterization.

## Photonic Assessment and MerLin Extension


**Result label: `inferred-protocol`, simulated.** Same data, partitions, rounds,
seeds (0-4) and metric as above. Every photonic sweep is a COMPLETE SWEEP that
passed `validate_logging.py`
(`outdir/sweeps/{merlin_e1,merlin_e2,merlin_e3,merlin_mixing_e1,merlin_mixing_e2,merlin_mixing_e3}/`).
Each model was tuned with the same 54-run budget as the gate sQNN
(`merlin_tune_cpu`, `merlin_mixing_tune`).

| | Primary `dual_rail_sqnn` | Variant `pair_mixing_sqnn` |
|---|---|---|
| Photons / modes / input | 4 / 8 / \|1,0,1,0,1,0,1,0> | same |
| Angle group (80 phases) | 10 layers of per-pair MZIs, fixed 50:50 couplers between pairs | 11 MZI blocks, trainable MZIs between pairs |
| Pole group (2 phases) | shared phase-BS rotation on every pair | shared PS + BS.Ry rotation on every pair |
| Detection | threshold, collision-free postselection (`UNBUNCHED`); PNR (`FOCK`) as an E2 ablation | PNR (`FOCK`), no postselection |
| Tuned lr | 0.01 | 0.03 |

Preservation criteria were fixed in the Phase 4 plan before any photonic run.

| Criterion | Gate sQNN | Primary photonic | Variant |
|---|---|---|---|
| (a) E2 Proposed within 0.05 of the gate model | 0.824 | 0.705 (unbunched), 0.710 (fock): **not met** (-0.119, paired t p 0.0001) | 0.791: **met** (-0.033, p 0.0002) |
| (b) E1 sign of Proposed - QFL matches the gate model | collapse in 4 of 10 cells | **met** in all 10 cells (collapse to about 0.37) | **met** in all 10 cells (collapse to about 0.23) |
| (c) E3 accuracy rises with alpha, Proposed > Standalone | yes | **met** on means (Holm p < 0.05 at alpha 0.5, 1, 10; not at 0.1) | **met** on means (same pattern) |

E3 Proposed accuracy at alpha 0.1 / 0.5 / 1 / 10: gate 0.686 / 0.799 / 0.808 /
0.827; primary 0.445 / 0.638 / 0.684 / 0.709; variant 0.538 / 0.686 / 0.740 /
0.789. The photonic deficit grows under strong non-IID partitions.

![Photonic comparison](results/photonic_comparison.png)

What this shows:
- The paper's communication structure carries over to linear optics: both
  photonic models reproduce the gate model's E1 pattern, including the C1
  reversal (SC/SD below single-message Quantum FL under strict thresholds),
  and the E3 non-IID trend. Proposed and Quantum FL stay level wherever the
  gate model shows no separation.
- Accuracy depends on the circuit. The primary circuit loses 0.12 at E2. The
  detector is not the cause: PNR detection on the same circuit gains only
  0.005 (p 0.34), although threshold detection keeps only 5-16 % of events
  (mean 11 %) for the final trained models. The variant's trainable inter-pair MZIs and two-mode
  encoding recover most of the gap (+0.086, p 0.0004), but it also uses a
  higher tuned lr (0.03 against 0.01). At the same lr its tuning accuracy is
  0.772 against 0.726, so most of the gain is likely from the circuit; the
  split is not tested directly.
- The variant was added after seeing the primary results. Its E1 and E3
  sweeps ran only because it passed a rule fixed beforehand (E2 Proposed at
  least 0.02 above the primary model).

## Hardware-Aware Settings

Hardware assumptions: ideal lossless simulation (MerLin 0.4.1, Perceval
1.3.1), indistinguishable photons, analytic probabilities (no shots), exact
autograd gradients, local CPU. Every result is simulated; nothing was run on
photonic hardware. Per-run wall-clock: `results/phase5_comparison.md`.

| Field | `dual_rail_sqnn` (primary) | `pair_mixing_sqnn` (variant) |
|---|---|---|
| Computation space | `UNBUNCHED` (E1, E2, E3); `FOCK` (E2 ablation) | `FOCK` |
| Detector model | threshold; PNR for the ablation | photon-number-resolving |
| Photons / modes | 4 / 8 | 4 / 8 |
| Input state | \|1,0,1,0,1,0,1,0> (qubit q = modes 2q, 2q+1) | same |
| Encoding | 16 pixels as phases, 4 per pair, scale pi | 16 pixels, 2 per stage, one phase per mode, scale pi |
| Measurement | logits beta (<n_2c> - <n_2c+1>), c = 0..3 | same |
| Postselection | collision-free (UNBUNCHED): 5-16 % of events kept (mean 11 %) after training | none |
| Simulator or QPU | MerLin 0.4.1 simulator, Apple M5 CPU (tuning also on an NVIDIA L4) | MerLin simulator, Apple M5 CPU |
| Shots | n/a (analytic probabilities) | n/a |
| Gradients | exact autograd | exact autograd |
| Wall-clock per 100-round run | 4.9-7.1 min median (E1-E3) | 4.7-6.7 min median |
| Seeds | 0-4 (tuning 0-2) | 0-4 (tuning 0-2) |

## Limitations

- **Inferred protocol.** The dataset, encoder layout, pole readout form, data per device, power split and channel calibration are not given in the paper; the choices made here come from the parent papers. The absolute accuracies therefore cannot be compared with the paper's.
- **Encoder layout.** The pixel-to-qubit assignment is unstated. The two natural choices differ by 0.068 in E2 accuracy (row 0.824, column 0.756, untuned). The row layout is used throughout; E1/E3 and the photonic models were not rerun under the column layout.
- **Power split.** The implemented rule, a numerical minimiser of expected undecoded messages, differs from the Phase 1 plan (the SlimFL closed form, or a fixed 0.9 fallback). It drives the near-chance collapse in E1. A controlled rerun with lambda 0.9 removes the collapse but not the C1 reversal.
- **Single-message rate accounting is untested.** Quantum FL here must meet the same per-message rate as each SC message, although it carries both payloads. A payload-proportional rate requirement would penalise Quantum FL and could change the C1 ordering. The paper does not specify this.
- **beta.** The selected beta = 5.0 lies at the upper edge of the tuning grid, so the sQNN may be slightly under-tuned.
- **Classical SlimFL.** The classical baseline is our own parameter-matched slimmable MLP, not the paper's model, which is unspecified. Its results vary strongly with the seed under non-IID data.
- **Photonic results are simulations only.** No loss, distinguishability or
  detector noise is modelled, and nothing was run on a QPU. Under threshold
  detection, collision-free postselection keeps only 5-16 % of events
  (mean 11 %, full test split) for the trained primary model, which would multiply the shots needed on
  hardware.
- **Photonic variant was added after seeing results.** `pair_mixing_sqnn`
  is reported next to the planned `dual_rail_sqnn`, never alone. Its gain is
  confounded with its higher tuned learning rate (0.03 against 0.01).
- **Photonic readout is an analogue.** With photons bunching across pairs,
  <n_2c> - <n_2c+1> is not exactly a Pauli expectation, so the pole group is
  a declared counterpart of the trainable measurement, not an equivalent.
- **Few seeds.** With n = 5 seeds, the exact Wilcoxon test cannot reach p < 0.05, so inference relies on paired t-tests.

## Tests

```bash
cd papers/sqfl_satellite_ground
pytest -q
```

48 tests: channel and power split, statevector simulator, models and local
training (gate, classical, both MerLin circuits), CLI wiring and a 2-round
smoke run.

## Citation and License

```bibtex
@article{park2024sqfl,
  title   = {Dynamic Quantum Federated Learning for Satellite-Ground Integrated Systems Using Slimmable Quantum Neural Networks},
  author  = {Park, Soohyun and Jung, Soyi and Kim, Joongheon},
  journal = {IEEE Access},
  volume  = {12},
  pages   = {58239--58247},
  year    = {2024},
  doi     = {10.1109/ACCESS.2024.3392429}
}
```
