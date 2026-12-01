# Adversarial Robustness Guarantees for Quantum Classifiers - Reproduction

Status: Phases 01-06 complete and audited; the Phase 07 notebook
([`notebook.ipynb`](notebook.ipynb)) is written (audit records in `LOG.md`). All experiments E1-E10 ran at paper settings (E7-E10 on a remote
NVIDIA L4). The analytic claims and Fig. 2a-2c are reproduced. Fig. 2d is
reproduced only partially, under stated assumptions (Haar-random classifier
start, success read as flip probability). The MerLin adaptation (E11-E13,
status PARTIAL_MERLIN_TRANSLATION) finds that the robustness mechanism does
not carry over to passive linear optics. A matched classical control (E14)
does not support the claim that this robustness is something classical
models lack: under the same input-space attack, quantum and photonic
classifiers are less robust than parameter-matched classical ones. Planning,
evidence and audits are in [`LOG.md`](LOG.md); durable lessons in
[`INSIGHTS.md`](INSIGHTS.md).

## Reference and Attribution

- Paper: Adversarial robustness guarantees for quantum classifiers
- Authors: Neil Dowling, Maxwell T. West, Angus Southwell, Azar C. Nakhl,
  Martin Sevior, Muhammad Usman, Kavan Modi
- Venue: npj Quantum Information 12, 16 (2026)
- DOI: [10.1038/s41534-025-01129-3](https://doi.org/10.1038/s41534-025-01129-3)
  (open access: <https://www.nature.com/articles/s41534-025-01129-3>)
- arXiv preprint: [arXiv:2405.10360](https://arxiv.org/abs/2405.10360)
- Original repository: none public; code and data are available from the
  authors on request.
- License and attribution notes: the article is open access under a
  Creative Commons Attribution 4.0 International License (CC BY 4.0). All
  code in this folder is written for this reproduction and cites the paper
  above. MNIST is used under its usual terms (cite LeCun et al.).

## Original Paper

The paper asks whether quantum classifiers come with *provable* protection
against adversaries who can only tamper with the classical input vector `x`
before it is encoded. A classifier encodes `x` (amplitude, angle or dense
angle encoding), applies a trained circuit `U` and predicts the sign of
`y(x) = <psi(x)| U^dag Z U |psi(x)>`. The main results (Table 1):

- **Weak attacks (Thm. 1):** every state within 1-norm distance `|y(x)|` of
  `psi(x)` gets the same label, also for noisy (CPTP) classifiers. Angle and
  dense encodings amplify a per-feature change `eps` to about `sqrt(N) eps`;
  amplitude encoding does not (Eqs. 8-10).
- **Local attacks (Thm. 2):** for 2-design inputs, the chance that a local
  attack changes `y` by `delta` is bounded by an OTOC; non-scrambling circuits
  resist local attacks.
- **Universal attacks (Thm. 3, Cor. 4):** a single product of local unitaries
  can only approximate the perfect universal attack `W_univ` when the circuit's
  local-operator entanglement (LOE) is low. Clifford circuits (zero LOE) always
  admit one; chaotic circuits (linearly growing LOE) do not.
- **Numerics (Fig. 2):** LOE growth of a hardware-efficient ansatz, success
  of approximate universal attacks vs distance, and optimised product-unitary
  adversaries losing power with depth on random circuits and on an MNIST 0/1
  classifier, n = 6-12 qubits.

The paper is mostly analytic; Fig. 2 is its only numerical evidence. Code and
data are "available on request" and were not used.

## Reproduction Scope, Claims, and Deviations

Planned experiments (full inventory and claim mapping in `LOG.md`):

| ID | Paper item | Config |
|---|---|---|
| E1 | Thm. 1 bound check (new numerical evidence) | `configs/e1_theorem1.json` |
| E2 | Encoding sensitivity, Eqs. 8-10, 64 | `configs/e2_encodings.json` |
| E3 | Margins of a trained classifier vs Haar states | part of E10 metrics |
| E4 | Thm. 2 OTOC bound check | `configs/e4_theorem2.json` |
| E5 | Thm. 3 LOE bounds on the product-unitary distance | `configs/e5_theorem3.json` |
| E6 | Cor. 4 Clifford universal spoof search | `configs/e6_clifford.json` |
| E7 | Fig. 2a LOE vs depth (plus Clifford control) | `configs/e7_loe_original.json`, `configs/e7_loe_clifford.json` |
| E8 | Fig. 2b approximate universal attack, Eq. 22 | `configs/e8_approx_attack_original.json` |
| E9 | Fig. 2c product adversary vs random brickwork | `configs/e9_adversary_original.json` |
| E10 | Fig. 2d MNIST 0/1 classifier attack and classical baseline | `configs/e10_mnist_original.json`, `configs/e10_mnist_classical.json` |
| E11 | MerLin adaptation of Fig. 2c: product adversaries vs random passive meshes | `configs/e11_photonic_random_mesh_merlin.json` |
| E12 | MerLin adaptation of Fig. 2d: trained passive-mesh MNIST 0/1 classifier | `configs/e12_photonic_mnist_merlin.json` |
| E13 | Photonic analogue of Fig. 2a: LOE of the photonic universal attack | `configs/e13_photonic_loe_merlin.json` |
| E14 | Phase 05 fair comparison: one input-space attack suite on quantum, MerLin and parameter-matched classical classifiers | `configs/e14_matched_attack_original.json`, `_classical.json`, `_merlin.json`, `_classical_photonic_match.json` |

E11-E13 are a photonic *adaptation* (Phase 04), not part of the
reproduction; see "Photonic Assessment and MerLin Extension". E14 is an
independent control added in Phase 05 (the paper has no classical
comparator); see "Fair Baselines".

Deviations and interpretation choices (details in `LOG.md`):

- Exact statevector simulation in PyTorch at n <= 12 instead of the paper's
  quimb MPS simulator (same model, no truncation).
- Gradients by autograd. The product adversary uses a custom backward pass
  through the fixed classifier circuit (no per-gate activations stored),
  tested against plain autograd.
- Unstated details filled by documented assumptions: HEA rotations `Rz Rx Rz`
  with uniform angles; `k = 1` measured qubit; Haar SU(4) brickwork gates;
  flip target is the model's own clean label; Fig. 2b uses HEA at 2n layers
  and Haar states; Fig. 2d classifier is a trainable brickwork of general
  two-qubit unitaries trained with the Eq. 6 loss; PCA features scaled to
  `[0, pi]`.
- Added controls not in the paper: Clifford circuits (zero LOE) and a
  parameter-matched classical classifier attacked under the same budget.
- The adversary learning rate is not stated in the paper; 0.05 was selected
  by a predeclared grid {1e-3, 1e-2, 5e-2} at n = 8 (sweep `e9_lr_grid`).
- Fig. 2b: each of the 5 attacks per circuit draws one random Pauli string
  and is evaluated at every distance (the paper does not say whether strings
  are redrawn per distance); this makes the scan cheap (five circuit passes
  per attack) and is exact.
- Precision: complex128 everywhere. The E7 code accepts `--dtype float32`
  (complex64, checked to change the LOE by at most 3e-4 bits) but the
  reported E7 runs are complex128.
- Hardware: E7-E10 ran on one remote NVIDIA L4 (`--device cuda:0`); circuits
  and data are sampled on the CPU from the seeded generators and then moved,
  so a seed gives the same circuits on CPU and GPU (CPU/GPU parity tested to
  1e-10; E7 CPU and GPU runs agree to 1e-12 bits).

Related work in this repository: `papers/quantum_adversarial_ml` reproduces
Lu, Duan and Deng (2020, arXiv:2001.00030), which demonstrates the
*vulnerability* of quantum classifiers to gradient attacks. This paper is
about robustness *guarantees*; no code was reused, only the MNIST context.

## Project Layout

```text
papers/adversarial_robustness_guarantees/
|-- README.md, LOG.md, INSIGHTS.md, FEEDBACK.md, VISITED_URLS.md
|-- cli.json                  paper CLI schema (--n-qubits, --depth, --epochs, --lr, --adversary-lr)
|-- configs/                  defaults.json, e1-e14 experiment configs, sweeps/ (sweep specs)
|-- lib/
|   |-- runner.py             train_and_evaluate(cfg, run_dir): dispatches E1-E14
|   |-- statevector.py, circuits.py, operators.py, encodings.py   simulation core
|   |-- classifiers.py, data.py, adversary.py, experiments.py      E1-E10
|   |-- photonic_merlin.py, photonic_experiments.py                E11-E13 (MerLin)
|   |-- fair_comparison.py, comparison_table.py                    E14 and the Phase 05 table
|   `-- plotting.py, experiment_logging.py
|-- utils/                    run_sweep.py, plot_*.py, compare_fair_baseline.py
|-- tests/                    pytest suite (CPU; CUDA tests run when a GPU is present)
|-- results/                  curated figures, fair-comparison tables, sweep_summaries/ (curated summary.json copies + manifest)
|-- models/                   empty (.gitkeep); no trained model is kept
|-- notebook.ipynb          scientific walkthrough: live checks plus the stored results, claim by claim
`-- outdir/                   raw runs and sweeps (gitignored)
```

## Install and How to Run

```bash
python -m venv .smoke_envs/adversarial_robustness_guarantees
.smoke_envs/adversarial_robustness_guarantees/bin/pip install -r papers/adversarial_robustness_guarantees/requirements.txt
```

Smoke commands (seconds each):

```bash
# From the repository root
python implementation.py --paper adversarial_robustness_guarantees --help
python implementation.py --paper adversarial_robustness_guarantees --config configs/defaults.json
python implementation.py --paper adversarial_robustness_guarantees --config configs/e10_mnist_reduced.json

# From inside papers/adversarial_robustness_guarantees
python ../../implementation.py --config configs/defaults.json
```

Paper-setting single runs (one per qubit count):

```bash
python implementation.py --paper adversarial_robustness_guarantees --config configs/e7_loe_original.json --n-qubits 8
python implementation.py --paper adversarial_robustness_guarantees --config configs/e8_approx_attack_original.json --n-qubits 8 --depth 16
python implementation.py --paper adversarial_robustness_guarantees --config configs/e9_adversary_original.json --n-qubits 8
python implementation.py --paper adversarial_robustness_guarantees --config configs/e10_mnist_original.json --n-qubits 8
```

The reported results come from sweeps run by the coordinator
`utils/run_sweep.py`, one spec per sweep in `configs/sweeps/` (append
`--device cuda:0` per run on a GPU, as the `*_gpu` specs do):

```bash
cd papers/adversarial_robustness_guarantees
python utils/run_sweep.py configs/sweeps/green_theorem_checks.json   # E1-E6, minutes
python utils/run_sweep.py configs/sweeps/e6_spoof_failure_rate.json  # E6 rate, minutes
python utils/run_sweep.py configs/sweeps/e7_loe_hea_gpu.json         # Fig. 2a, 35 min on an L4
python utils/run_sweep.py configs/sweeps/e8_approx_attack.json       # Fig. 2b, 3.4 h on an L4
python utils/run_sweep.py configs/sweeps/e9_lr_grid.json             # adversary lr grid, 30 min CPU
python utils/run_sweep.py configs/sweeps/e9_adversary_gpu.json       # Fig. 2c, about 1-2 days on an L4
python utils/run_sweep.py configs/sweeps/e10_mnist_gpu.json          # Fig. 2d, about 1 day on an L4
# Fig. 2d gap diagnosis (one change at a time, pre-registered in LOG.md)
python utils/run_sweep.py configs/sweeps/e10_haar_init_n6.json        # Haar-random start, n = 6, minutes on CPU
python utils/run_sweep.py configs/sweeps/e10_haar_init_gpu.json       # Haar-random start, n = 8-12, 5 h on an L4
python utils/run_sweep.py configs/sweeps/e10_feature_mapping_n6.json  # PCA scaling / qubit placement, n = 6, minutes on CPU
python utils/run_sweep.py configs/sweeps/e10_adversary_budget_n6.json # adversary budget and success readings, n = 6, minutes on CPU
# Phase 04 MerLin adaptation (E11-E13), 2.6 h on an L4
python utils/run_sweep.py configs/sweeps/photonic_merlin_gpu.json
# Phase 05 fair comparison (E14): smoke (minutes, CPU), then the full sweep (4.8 h on an L4)
python utils/run_sweep.py configs/sweeps/e14_matched_attack_smoke.json
python utils/run_sweep.py configs/sweeps/e14_matched_attack_gpu.json
python utils/compare_fair_baseline.py outdir/sweeps/e14_matched_attack_gpu_<stamp> --out results/fair_comparison
python utils/plot_fair_comparison.py --comparison-json results/fair_comparison/comparison.json \
    --out results/fair_comparison/fair_comparison.png --scope "<label>"
```

E14 configs select the family with `experiment.model_family` (`quantum`,
`classical`, `photonic`); `implementation.py` has no family flag, so use the
sweep specs or the individual `configs/e14_*.json` files.

MerLin adaptation smoke runs (seconds each, from the repository root):

```bash
python implementation.py --paper adversarial_robustness_guarantees --config configs/e11_photonic_random_mesh_reduced_merlin.json
python implementation.py --paper adversarial_robustness_guarantees --config configs/e12_photonic_mnist_reduced_merlin.json
python implementation.py --paper adversarial_robustness_guarantees --config configs/e13_photonic_loe_reduced_merlin.json
```

Sweeps write `outdir/sweeps/<sweep_id>_<stamp>/` with `sweep.log`,
`sweep_status.json`, `summary.json` and one run directory per planned run.
Figures are regenerated from a sweep directory with `utils/plot_fig2a_loe.py`,
`utils/plot_fig2b_approximate_attack.py`, `utils/plot_fig2c_product_adversary.py`,
`utils/plot_fig2d_mnist.py` and `utils/plot_theorem_checks.py`
(`--sweep-dir <dir> --scope <label>`), and the MerLin figure with
`utils/plot_photonic_merlin.py --sweep-dir <photonic sweep>
--qubit-e9-sweep-dir <E9 sweep> --scope <label>`; they write to the sweep
folder and to `results/`.

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `run.log`,
`run_status.json`, `config_snapshot.json`, `metrics.json` and, for curve
experiments, a `.npz` of per-circuit arrays.

## Configuration

- `configs/defaults.json`: lightweight default (a tiny E9 run); also sets
  `data_root` to the repository-level `data/`.
- `configs/e*_original.json`: paper settings; `configs/e*_reduced.json`:
  smoke or profiling settings; `configs/e7_loe_clifford.json` and
  `configs/e10_mnist_classical.json`: controls and the fair classical baseline.
- `cli.json` is the authoritative paper-specific CLI schema: `--n-qubits`,
  `--depth`, `--epochs`, `--lr`, `--adversary-lr`. Global flags (`--config`,
  `--outdir`, `--seed`, `--dtype`, `--device`, `--log-level`, `--data-root`)
  are injected by the shared runtime. `--device cuda[:k]` is accepted by E7-E12
only; every other experiment, and `mps`, are rejected by the runner.
- `configs/e1[1-3]_*_merlin.json`: the MerLin adaptation (E11-E13), with
  `*_reduced_merlin.json` smoke versions. For these, `n_qubits` is the number
  of photons (dual-rail logical qubits) and the circuit has `2 n_qubits`
  modes; the adversary block supports `parametrisation u3`, `max_rotation
  null` and `init identity` only.
- `configs/e14_matched_attack_*.json`: the Phase 05 comparison. The
  `experiment` block sets the family (`model_family`), the depths, the
  classifier seeds and the parameter match (`match_to`); the `training` block
  holds the restart rule (`min_validation_accuracy` 0.9, `max_attempts` 3);
  the `attack` block sets the shared attack
  suite (budget pi, 3 adversaries per objective, 33-point grid, 20 random
  shifts, targeted PGD at eps 0.05-0.8 on 500 test inputs).
  `e14_matched_attack_reduced.json` is the smoke setting.

## Data

The only real dataset is MNIST (digits 0 and 1, used for Fig. 2d). All other
experiments use generated data (random circuits, Haar-random and product
states). The paper's own data are "available on request" and were not used.

- Source: torchvision's MNIST mirror
  `https://ossci-datasets.s3.amazonaws.com/mnist/` (original, full dataset;
  MD5 checksums match torchvision's).
- Local path (gitignored): `data/adversarial_robustness_guarantees/mnist/`,
  in torchvision layout (`MNIST/raw/*.gz`), so it can be passed as `root` to
  `torchvision.datasets.MNIST`.
- Subset used: 0 vs 1, 12 665 train and 2 115 test images.
- Acquire from the repository root:

```bash
mkdir -p data/adversarial_robustness_guarantees/mnist/MNIST/raw
cd data/adversarial_robustness_guarantees/mnist/MNIST/raw
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
         t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -sSfL --retry 3 -o "$f" "https://ossci-datasets.s3.amazonaws.com/mnist/$f"
done
```

Limitation: the paper does not specify how PCA features are scaled to rotation
angles or assigned to qubits, so the Fig. 2d preprocessing is our own choice
(see `LOG.md`). It is set by the required keys `data.feature_scaling`
(`per_component_minmax`, the main setting; `global_minmax`; `standardise`) and
`data.feature_placement` (`pc1_on_measured`, PC k on qubit k, the main
setting; `reversed`). The classifier start is set by `training.init`
(`gaussian`, near identity, the main setting; `haar`, the Fig. 2c random
circuit).

## Results Obtained and Comparison with the Paper

Scope labels follow the repository policy. Paper values for Fig. 2 are read
by eye from the published plots. Full tables, sweep paths and validation
records are in `LOG.md` (Phase 03 sections).

**Summary by paper item.** Paper values for Fig. 2 are plot readings
(about +-0.05); "-" means the paper gives no number. Seeds: classifier or
circuit seeds per point; random circuits and states inside a run are the
further repetitions.

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Thm. 1 (E1) | No label flip inside the 1-norm ball of radius \|y\| | 0 violations (proof) | 0 violations in 146 730 flips (3 seeds), n = 6, 8 | 0 | yes | - | supported | 3 | numerical check of an analytic bound |
| Eqs. 8-10 (E2) | Angle and dense encodings amplify eps by sqrt(N), amplitude does not | slopes 0.5 / 0.5 / 0 | 0.5000 / 0.5004 / 0.013 | <= 0.013 | yes | yes | supported | 3 | |
| Thm. 2 (E4) | OTOC bounds the local-attack success | bound holds | holds at every depth; 0.20 vs bound 0.62 at depth 16, n = 8 | - | yes | yes | supported | 3 | |
| Thm. 3 (E5) | Product-attack distance D lies between the LOE bounds | bounds hold | holds for every circuit, n = 4, 6 | - | yes | - | supported | 3 | |
| Cor. 4 (E6) | Clifford circuits admit a universal product spoof | exists | found in 1-6 tries (mean about 2); none for HEA | - | yes | - | supported | 3 | |
| Cor. 4 appendix | No-spoof probability `< 2^(-2^n)` | `< 2^(-2^n)` | 0.080 / 0.017 / 0.0033 for n = 4 / 6 / 8 (about `2^-n`) | orders of magnitude | no | no | contradicted (secondary bound) | 3 | independence assumption broken by the commuting `{I,Y}^n` group |
| Fig. 2a (E7) | LOE of W_univ grows linearly then saturates at the Page value | about 5.2 / 7.2 / 9.2 / 11.2 bits at depth 16, n = 6-12 | 5.291 / 7.280 / 9.272 / 10.91 | +0.09 / +0.08 / +0.07 / -0.29 | yes for n <= 10 | yes | supported | 1 (10 circuits) | n = 12 not yet saturated by depth 16 (unstated rotation set) |
| Fig. 2b (E8) | Approximate universal attacks lose success with distance eps | 1 at eps = 0, about 0.5 at eps = 1.4 | 1.000, 0.50 for every n | about 0 | yes | yes | supported | 1 (10 circuits x 5 attacks) | Eq. 22 holds as a lower bound |
| Fig. 2c (E9) | Product adversaries fail on deep random circuits | about 0.57 / 0.5 / 0.5 / 0.5 at depth 34, n = 6-12 | 0.559 / 0.510 / 0.504 / 0.504 | -0.01 / +0.01 / 0 / 0 | yes | yes | supported | 1 (20 random circuits) | |
| Fig. 2d (E10), main setting | Trained classifiers become robust past about 2n layers, more so for larger n | about 0.9 / 0.8 / 0.75 / 0.7 at depth 50, n = 6-12 | 0.982 / 0.982 / 0.989 / 0.988 (sign flip, near-identity start) | +0.08 to +0.29 | no | no | not reproduced under this setting | 3 | classifier, training, preprocessing and metric unstated |
| Fig. 2d (E10), follow-up | same | about 0.8 / 0.75 / 0.7 at depth 50, n = 8-12 | 0.686 / 0.594 / 0.524 (flip probability, Haar start) | -0.11 to -0.18 | no | partly (falls with depth and n; drop between 3n and 50) | partially reproduced | 1 | pre-registered rule met; gap unresolved (underspecification) |
| C14 (E14, independent control) | Quantum robustness is something classical models lack | - (no comparator in the paper) | S_univ Q 0.907-0.997 vs classical 0.534-0.543 in deep cells | Q less robust by 0.37-0.46 | - | - | unsupported | 3 | same input-space attack, parameter-matched; see Fair Baselines |
| Fig. 2c/2d on MerLin (E11-E12, adaptation) | Same mechanism in passive linear optics | - | sign flip 0.85-0.99 (random meshes), 0.958-0.999 (trained) at every depth | - | - | no depth-driven drop | not transferred | 1 | adaptation, not reproduction; see Photonic Assessment |

**Sweep ledger.** Every reported sweep with its run counts, read from
`outdir/sweeps/<sweep>/sweep_status.json` (raw runs are gitignored; the curated
numbers are in the tables of this README and `LOG.md`). Only `e9_lr_grid`
selects a candidate; every other sweep has `selection: none` and reports all
its runs.

| Sweep | Purpose | Completed / expected runs | Status | Use |
|---|---|---:|---|---|
| green_theorem_checks | E1-E6 and the E7 Clifford control | 26 / 26 | complete | reported |
| e6_spoof_failure_rate | Cor. 4 appendix rate | 3 / 3 | complete | reported |
| e7_loe_hea_gpu | Fig. 2a | 4 / 4 | complete | reported |
| e7_loe_hea (CPU) | Fig. 2a cross-check | 3 / 4 | partial (n = 12 missing) | cross-check only |
| e8_approx_attack | Fig. 2b | 4 / 4 | complete | reported |
| e9_lr_grid | adversary learning rate | 6 / 6 | complete | selection (table below) |
| e9_adversary_gpu | Fig. 2c | 4 / 4 | complete | reported |
| e10_mnist_gpu | Fig. 2d | 8 / 8 | complete | reported |
| e10_init_scale_diagnostic, e10_attack_mechanism_diagnostic, e10_angle_range_diagnostic | Fig. 2d gap diagnosis | 4 / 4, 4 / 4, 6 / 6 | complete (attempt 2; attempt 1 superseded, post hoc) | diagnosis |
| e10_haar_init_n6, e10_haar_init_gpu | Haar-start follow-up | 1 / 1, 3 / 3 | complete | follow-up |
| e10_feature_mapping_n6 | PCA scaling and placement | 4 / 4 | complete | follow-up |
| e10_adversary_budget_n6 | rotation budget | 6 / 6 | complete | follow-up |
| e10_flip_probability_gpu | flip-probability reading | 3 / 3 | complete | follow-up |
| photonic_merlin_gpu | E11-E13 (MerLin) | 11 / 11 | complete | adaptation |
| e14_matched_attack_smoke | E14 smoke | 3 / 3 | complete | smoke only (the earlier attempt `e14_matched_attack_smoke_20261130-114521` also shows COMPLETED 3/3 but is INVALID: the logging validator rejected its free-text `selection.direction`; recorded in `LOG.md`, "Phase 5 implementation, tests and smoke") |
| e14_matched_attack_gpu | E14 fair comparison | 8 / 8 | complete | reported |
| e9_adversary, e10_mnist, gpu_cost_probe (CPU, early) | first attempts and cost probe | 0 / 4, 0 / 8, 3 / 4 | stopped | excluded |

Adversary learning-rate selection (`e9_lr_grid`, n = 8, depths 6/18/34,
seeds 100 and 101, separate from the reported runs). Metric: mean sign-flip
success over the three depths, test split, final adversary; higher selects;
tie tolerance 0.01.

| Candidate lr | Runs | Mean success | Std over seeds | Selected |
|---|---:|---:|---:|---|
| 1e-3 | 2 / 2 | 0.3495 | 0.0044 | |
| 1e-2 | 2 / 2 | 0.5897 | 0.0055 | |
| 5e-2 | 2 / 2 | 0.6013 | 0.0005 | yes (margin 0.0117 > 0.01) |

0.05 is the edge of the grid. At depth 34 every lr >= 1e-2 is within 0.01 of
the 0.5 random reference, so the choice matters only at shallow depth.

**Analytic checks (E1-E6, paper-accurate, 3 seeds)** -
[`results/theorem_checks.png`](results/theorem_checks.png)

| Claim | Result | Verdict |
|---|---|---|
| Thm. 1 (n = 6, 8) | 0 bound violations, 0 flips inside the `|y|` ball over 146 730 flips (3 seeds; about 48 900 per seed) | supported |
| Eqs. 8-10 | log-log slopes vs N: angle 0.5000, dense 0.5004, amplitude 0.013 (expected 0.5, 0.5, 0) | quantitatively reproduced |
| Thm. 2 (n = 8) | bound holds at every depth; empirical 0.20 vs bound 0.62 at depth 16 | supported |
| Thm. 3 (n = 4, 6) | best product attack D always between the LOE bounds | supported |
| Cor. 4 | Clifford circuits: exact `{I,Y}^n` spoof in 1-6 tries (mean about 2); HEA: none, best 0.57 | supported |
| Cor. 4 appendix probability | no-spoof rate 0.080, 0.017, 0.0033 for n = 4, 6, 8 follows `2^-n`, not the stated `< 2^(-2^n)` (independence assumption broken by the commuting `{I,Y}^n` group) | discrepancy in a secondary bound |

**Fig. 2a, LOE vs depth (E7, paper settings, 10 circuits per n)** -
[`results/fig2a_loe_W_univ_S1.png`](results/fig2a_loe_W_univ_S1.png)

| n | S1 at depth 16 (bits) | Page value | paper (plot) |
|---|---|---|---|
| 6 | 5.291 +- 0.005 | 5.279 | about 5.2 |
| 8 | 7.280 +- 0.003 | 7.279 | about 7.2 |
| 10 | 9.272 +- 0.006 | 9.279 | about 9.2 |
| 12 | 10.91 +- 0.20 (still rising) | 11.279 | about 11.2 |

Trend reproduced: light-cone delay, linear growth of about 1.3 bits per
layer, saturation at the Page value. Our n = 12 HEA has not saturated by
depth 16 (unstated rotation set; within plot-reading error).

**Fig. 2b, approximate universal attacks (E8, 10 circuits x 5 attacks, 2000 Haar states)** -
[`results/fig2b_approximate_attack.png`](results/fig2b_approximate_attack.png)

Success 1.000 at eps = 0 and 0.50 at eps = 1.4 for every n (paper: 1 and
about 0.5). Every point lies above Eq. 22, which the appendix derives as a
lower bound `>= 1 - 2 eps / pi` (the main text writes "approximately"); the
first-order prediction for the Eq. 21 construction, `1 - arctan(sqrt 2 eps) / pi`,
matches the small-eps slope (0.955 at eps = 0.1). Curves are size-independent
within 0.003.

**Fig. 2c, product adversaries vs random circuits (E9, paper settings, complete)** -
[`results/fig2c_product_adversary.png`](results/fig2c_product_adversary.png)

| n | depth 2 | depth 34 | paper at depth 34 |
|---|---|---|---|
| 6 | 0.962 +- 0.015 | 0.559 +- 0.014 | about 0.57 |
| 8 | 0.966 +- 0.015 | 0.510 +- 0.007 | about 0.5 |
| 10 | 0.945 +- 0.064 | 0.504 +- 0.004 | about 0.5 |
| 12 | 0.962 +- 0.019 | 0.504 +- 0.007 | about 0.5 |

**Fig. 2d, trained MNIST 0/1 classifiers (E10, our assumed classifier; 3 classifier seeds)** -
[`results/fig2d_mnist_attack.png`](results/fig2d_mnist_attack.png)

| n | success depth 1 | depth 10 | depth 50 | test accuracy | paper at large depth |
|---|---|---|---|---|---|
| 6 | 0.999 | 0.992 | 0.982 | 0.970-0.994 | about 0.9 |
| 8 | 0.997 | 0.986 | 0.982 | 0.969-0.992 | about 0.8 |
| 10 | 0.996 | 0.992 | 0.989 | 0.970-0.993 | about 0.75 |
| 12 | 0.998 | 0.990 | 0.988 | 0.967-0.993 | about 0.7 |

**Not reproduced with the near-identity start.** The paper reports a transition near 2n layers and
large-depth success falling with n; our trained classifiers stay 0.98-1.00
attackable at every depth. Diagnosis (details in `LOG.md`): the attack code
reproduces Fig. 2c, the trained circuits do reach the Page LOE, and neither
the initialisation scale (0.1-2.0) nor the angle range (pi/4-pi) changes the
outcome. Mechanism: with angle encoding a Y rotation on one qubit shifts its
feature by pi/2 and negates every Fourier term depending on it; an accurate
MNIST 0/1 classifier depends mainly on the first PCA component, so one local
rotation flips most predictions whatever the depth. Pre-registered
follow-up tests, one change at a time:

| Follow-up | Result |
|---|---|
| Classifier starts as the Fig. 2c Haar random circuit (`training.init = haar`), n = 6-12 | depth-50 success 0.975 / 0.909 / 0.953 / 0.890 for n = 6 / 8 / 10 / 12, accuracy >= 0.97, W_univ at the Page value; a 0.01-0.10 drop vs the near-identity start (0.007 at n = 6), not monotone in n, far from the paper's 0.8-0.7; verdict **mixed** |
| PCA feature scaling (standardise, global min-max) or PC1 moved to the qubit farthest from Z_0, n = 6 | no effect on accurate classifiers (depth-50 success 0.957-0.971); with PC1 moved, the best single-qubit attack moves with it (Y5 = 0.99 at depth 12) |
| Independent adversaries (fixes the identical-adversary defect), n = 6 | means move by <= 0.003; earlier E10 numbers stand |
| Per-qubit rotation budget pi/2, pi/4, pi/8 (Haar start), n = 6 | uniform weakening (0.58-0.73, then about 0), no depth-driven drop |
| Success read as the mean probability of measuring the flipped label (Haar start), n = 6-12 | n = 6: 0.923 / 0.914 / 0.749 / 0.821 at depths 2 / 12 / 18 / 50. n = 8-12 (L4): depth-2 0.92 for every n, depth-50 **0.686 / 0.594 / 0.524** for n = 8 / 10 / 12; meets the pre-registered rule (decrease with depth and with n, accuracy >= 0.97). Values first fall below 0.90 at 2n for n = 8 and 10 (marginally) and at n for n = 12; the large drop is between 3n and 50 |

The only reading with a Fig. 2d-like drop is the flip *probability*: the
sign still flips for 0.87-1.00 of the inputs at every depth, but deep trained
circuits have smaller outputs |y| (median at depth 50: 0.74 / 0.42 / 0.19 for
n = 8 / 10 / 12), so the flipped label is measured less often. Under this
reading, with a Haar-random start, the large-depth decrease with n is
reproduced (pre-registered rule met), but the values are 0.11-0.18 below the
paper's (about 0.8 / 0.75 / 0.7 read from the plot) and the drop happens
between 3n and 50 rather than cleanly at 2n. This is an output-margin effect,
not a weaker universal adversary. The attack follows the one discriminative feature, wherever it is encoded, and
the theorem's scrambling of W_univ does not prevent it on the low-dimensional
MNIST data manifold. The paper's classifier, training, preprocessing and
adversary budget are unstated, so the gap is **unresolved**
(underspecification), not a refutation. The matched classical models face a
universal *additive* attack, which cannot exchange both classes; their success
stays mostly below 0.55 (a different attack set; superseded by the matched
Phase 05 comparison under Fair Baselines, which also fixes untrained classical models and
a stalling classical adversary).
Known defect in the original E10 sweep: the 20 adversaries per classifier are
identical (same start and batch order), so it reports effectively one
adversary per classifier. The follow-ups use independent batch orders
(`batch_order per_adversary`); means moved by <= 0.003.

**Claim-level summary**

| Claim | Verdict |
|---|---|
| Thm. 1-3, Cor. 4, Eqs. 8-10 (analytic) | supported numerically (0 violations) |
| Cor. 4 appendix probability `< 2^(-2^n)` | contradicted: measured about `2^-n` |
| Fig. 2a LOE growth and saturation | trend reproduced (n = 12 not saturated by depth 16) |
| Fig. 2b approximate attacks | trend and end points reproduced; Eq. 22 holds as a lower bound |
| Fig. 2c product adversaries vs random circuits | reproduced within plot-reading precision |
| Fig. 2d trained classifier robustness with depth | partially reproduced under stated assumptions: large-depth decrease with n reproduced as flip probability (Haar start), magnitudes 0.1-0.2 low, 2n transition not clean; sign-flip success stays 0.87-1.00 (classifier and metric unstated) |
| C14, robustness as a route to quantum advantage (Phase 05, independent control) | unsupported at n = 6, 8, 10 under a matched input-space attack: quantum and MerLin classifiers are less robust than parameter-matched classical ones in every deep cell |

## Fair Baselines

### Fair comparison with classical classifiers (Phase 05)

The paper suggests that the robustness of scrambling quantum classifiers is
something classical ML lacks (abstract, Discussion; claim C14) but gives no
classical comparator. Phase 05 adds one as an independent control. The plan,
the eight defects found in the Phase 03 classical baseline and their fixes,
and the decision rule were frozen in `LOG.md` ("Phase 5 Comparison Plan")
before any run.

Protocol (identical for every family):

- MNIST 0/1, the E10 splits and PCA features in `[0, pi]`, n = 6, 8, 10.
- Adam lr 0.01, batch 64, 5 epochs, Eq. 6 loss, no tuning for any family.
  A classifier below 0.90 validation accuracy is retrained (at most 3 tries).
- Attack in the paper's threat model: the adversary changes the classical
  input, `x -> x + w`, `|w_j| <= pi`. For angle encoding this is exactly a
  product of Y rotations, so the quantum and classical models face the same
  attack. Suite: two trained universal shifts (flip cross-entropy and mean
  flip probability, 3 adversaries each) plus an exhaustive single-feature
  shift grid; the strongest on validation gives **S_univ** (test sign-flip
  success, lower is more robust). Random shifts and per-input targeted PGD
  are reported alongside.
- Systems: Q, the qubit brickwork classifier (Haar start, the setting most
  favourable to the paper); C, logistic regression and an MLP with Q's
  parameter count (within 7 %); P, the 6-photon MerLin mesh (adaptation);
  C-P, logistic and an MLP with P's parameter count. Depths 1-50, 3
  classifier seeds.
- Decision: in the deep cells (depth >= 2n), Q is more or less robust than a
  classical model when S_univ differs by more than
  `max(0.05, 2 * pooled std)`; the claim is supported if Q beats both
  classical models in >= 2/3 of the cells, unsupported if it loses to both
  in >= 2/3.

Run: sweep `e14_matched_attack_gpu` on one NVIDIA L4 (Q and P on GPU, C and
C-P on the same machine's CPU), 4.8 h, 252/252 classifiers accepted, none
excluded. Scope: simulated, 3 seeds, n = 12 not run.

![Fair comparison](results/fair_comparison/fair_comparison.png)

| Comparison | Deep cells | S_univ, quantum side | S_univ, classical side | Outcome |
|---|---:|---|---|---|
| Q vs C (n = 6, 8, 10) | 7 | 0.907-0.997 | 0.534-0.543 | **unsupported**: Q less robust than both in 7/7 cells (gap +0.37 to +0.46, tolerance 0.05) |
| P vs C-P (n = 6, adaptation) | 3 | 1.000 | 0.535-0.543 | **unsupported**: P less robust than both in 3/3 cells (gap +0.46) |

Full tables (every depth, every attack, targeted PGD, wall-clock) are in
[`results/fair_comparison/comparison.md`](results/fair_comparison/comparison.md).

What drives the gap: a single shift moves every input the same way, so on a
classical model whose output is monotone in the discriminative feature it
can only push one class across the boundary. Every classical cell sits at
that ceiling, the larger class share of the test set (1 135 / 2 115 =
0.537). Angle encoding is periodic, so a shift of about pi/2 on that feature
exchanges the two classes of the quantum and photonic models; the
single-feature grid alone reaches 1.000 at shallow depth. Depth lowers Q's
S_univ only at n = 10, depth 50 (0.907), still far above the classical
ceiling. In the weak, per-input regime of Thm. 1 no family is consistently
more robust: at eps <= 0.2 targeted PGD flips 0.3-14 % of inputs for Q,
0.1-18 % for C and 2-8 % for P.

Commensurability: Q vs C and P vs C-P are commensurable (same data,
training, attack code and metric, parameter-matched). Q vs P is shown side by
side, not ranked (different hardware model). The Phase 03-04 product-rotation
results use a different attack set and are context only.

The verdict holds for the paper's unrestricted universal budget
(`|w_j| <= pi`, the whole feature range) and for untuned models of every
family. It does not test the paper's theorems, which concern adversaries
acting on the quantum state.

## Photonic Assessment and MerLin Extension

Phase 04 adaptation (E11-E13), not part of the literal reproduction.

Status **PARTIAL_MERLIN_TRANSLATION**, reduced-scope validation, simulation
only. Pre-registered plan, amendment and full tables are in `LOG.md`
(Phase 4 Adaptation Plan and Phase 4 Results).

Mapping: each logical qubit is one photon in a pair of modes (dual rail).
The paper's inputs `cos x|0> + e^{i phi} sin x|1>` (the E9 Haar product
states and the E10 MNIST angles) and its product adversary (one arbitrary
U(2) per pair) are reproduced exactly. Only the classifier changes: a
passive interferometer (brickwork of general two-mode blocks) replaces the
qubit brickwork, and the label is `P(click on mode 0) - P(click on mode 1)`
with threshold detectors.

![Photonic adaptation](results/photonic_merlin_adaptation.png)

| Experiment | Result | Pre-registered rule |
|---|---|---|
| E11, random meshes, 2-6 photons, depth 1-24 | sign-flip success 0.85-0.99 at every depth; depth 24: 0.941 / 0.909 / 0.913 / 0.908 / 0.928 for 2-6 photons (qubit Fig. 2c: about 0.5-0.56) | H_P2c not met |
| E11 flip probability | 0.75 -> 0.55-0.60 with depth, as clean outputs concentrate (median \|y\| 0.50 -> 0.09-0.18) | descriptive |
| E12, trained MNIST 0/1 classifiers, 2 / 4 / 6 photons | test accuracy 0.87-0.97; sign flip 0.958-0.999 at every depth; margins stay large (median \|y\| 0.90-0.95 except depth 2) | H_P2d not met |
| E13, LOE of W_univ, 2-4 photons | saturates by 2n-4n layers at 1.5-1.9 bits above the local-operator baseline; the Haar-on-sector excess grows 2.0 -> 4.2 bits | descriptive |

Conclusion: with the paper's inputs and adversaries unchanged, passive
linear optics does not give the depth-driven robustness of Fig. 2c/2d. The
photonic universal attack `U^dag SWAP_01 U` is itself a passive reflection
whose operator entanglement stops growing at 1.5-1.9 bits above the local
baseline, so product adversaries keep succeeding. Not tested: non-passive
resources (measurement-induced nonlinearity, feed-forward, postselected
entangling gates), labels from multi-photon coincidences, more than 6
photons, hardware or noise.

Under the Phase 05 input-space attack (see Fair Baselines), the trained
6-photon mesh is flipped completely (S_univ 1.000 at every depth) while
classical models matched to its parameter count stay at 0.535-0.543.

## Hardware-Aware Settings

All photonic results are simulations; no QPU was used.

| Field | E11-E13 (Phase 04) | E14 photonic arm (Phase 05) |
|---|---|---|
| Photons / modes | 2-6 photons in 4-12 modes (E13: 2-4 photons) | 6 photons in 12 modes |
| Input state | `\|1,0,1,0,...>`, then dual-rail preparation of the encoded angles | same |
| Computation space | MerLin `ComputationSpace.FOCK`, marginalised to threshold clicks | same |
| Detectors | threshold | threshold |
| Postselection | none | none |
| Shots | none (exact probabilities) | none |
| Loss and distinguishability | lossless, indistinguishable photons | same |
| Simulator and device | MerLin analytic simulator on an NVIDIA L4; E13 exact permanents on CPU | MerLin on an NVIDIA L4 |
| Seeds | 42 (E12 classifier seed 0) | classifier seeds 0, 1, 2; run seed 42 |
| Wall-clock | 0.2-1.2 h per run (table in `LOG.md`) | 2.2 h training and 1.4 h attacks in total (`results/fair_comparison/comparison.md`) |

## Limitations

- Fig. 2 is reported as curves only, so the realistic target is trend
  agreement, not metric agreement.
- The Fig. 2d classifier, the Fig. 2a operator and the Fig. 2b ensemble are
  not specified in the paper; our choices are documented assumptions.
- At n <= 12 every model is classically simulable, so the paper's
  quantum-advantage framing is not testable here.
- The MerLin adaptation (E11-E13) is simulation only, lossless, at 2-6
  photons (2-4 for the LOE), with one E12 classifier seed; it is an
  adaptation with a passive-optics classifier, not a test of the paper's
  qubit model.
- The Phase 05 classical comparison (E14) covers n = 6, 8, 10 with 3
  classifier seeds, MNIST 0/1 only, the full `|w_j| <= pi` budget and no
  hyperparameter tuning for any family; n = 12 was not run.
- Single circuit-sampling seed (42) per sweep; the 10-20 random circuits per
  point are the repetitions. Seed variation of the curves themselves is not
  measured.

## Notebook

[`notebook.ipynb`](notebook.ipynb) is the entry point for readers. It states
each claim, runs small versions of the experiments live (about 2 minutes on a
laptop CPU), loads the full runs from `results/sweep_summaries/`, recomputes
the Phase 05 decision from the per-seed records, and ends with a claim-by-claim
verdict. Run it from the paper folder with the paper venv; it writes its live
runs to `outdir/notebook_live/`. The curated summaries are rebuilt from
`outdir/sweeps/` with:

```bash
python utils/curate_sweep_summaries.py
```

To execute the notebook from a fresh kernel and record the run (command,
environment, elapsed time, execution counts, errors and exit status) in
`results/notebook_execution.json`:

```bash
python utils/execute_notebook.py
```

## Tests

```bash
cd papers/adversarial_robustness_guarantees
pytest -q
```

## Citation and License

```bibtex
@article{dowling2026adversarial,
  title   = {Adversarial robustness guarantees for quantum classifiers},
  author  = {Dowling, Neil and West, Maxwell T. and Southwell, Angus and
             Nakhl, Azar C. and Sevior, Martin and Usman, Muhammad and
             Modi, Kavan},
  journal = {npj Quantum Information},
  volume  = {12},
  pages   = {16},
  year    = {2026},
  doi     = {10.1038/s41534-025-01129-3}
}
```
