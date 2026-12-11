# Quantum Convolutional Neural Network with Flexible Stride - Reproduction

Status: implemented and smoke-tested (Phase 02). No reproduction results yet;
see `LOG.md` for the plan, decisions and evidence.

## Reference and Attribution

- Paper: Quantum Convolutional Neural Network with Flexible Stride, arXiv
  2412.00645 v1 (1 December 2024). Journal version, retitled "A flexible quantum
  convolutional neural network", J. Phys. A: Math. Theor. 58(49), 495302 (2025)
- Authors: Kai Yu, Song Lin, Bin-Bin Cai
- arXiv: https://arxiv.org/abs/2412.00645
- DOI: https://doi.org/10.1088/1751-8121/ae1eb8
- Original repository: none linked from the paper
- License and attribution notes: this folder reimplements the method from the
  paper text; it contains no code from the authors. Cite the paper (see Citation
  and License) when using this reproduction.

## Original Paper

The paper proposes an algorithmic (fault-tolerant style) quantum convolutional
neural network, not a variational Cong-style QCNN. Its stride can be chosen freely,
and the number of qubits does not grow with the convolution window size. Its
components:

- superposition-based loading of the image data;
- quantum subroutines for the convolution, pooling and fully connected layers;
- quantum arithmetic that recovers the positions of receptive fields for an
  arbitrary stride;
- parallel amplitude estimation and swap tests that extract features in parallel.

The authors claim an exponential speedup in the data scale and lower memory use
than a classical CNN, and they validate the model by Qiskit simulation on MNIST.

## Reproduction Scope (including Updates and Deviations)

Four experiments, each selected by `experiment` in the config (inventories in
`LOG.md`):

| Experiment | Paper reference | What runs |
|---|---|---|
| `circuit_correctness` | Sec. III | Gate-level Qiskit conv, QAE, pool and FC circuits (M = 4, N = 2, strides 1 and 2) compared with the analytic QCNNFS model |
| `table3_stride_accuracy` | Table III | Digit pairs 6/9 and 3/6 at strides (1,1), (1,2), (2,1). `original`: linear CPNN trained classically, then evaluated as QCNNFS over QAE precision and shot grids. `classical`: added baselines (logistic regression, majority class, LeakyReLU CPNN) |
| `fig6_cpnn_vs_ccnn` | Fig. 6 | CPNN vs CCNN loss curves with matched data, optimiser and epochs, linear and LeakyReLU |
| `resource_audit` | Tables I-II | Qubit counts of the built circuits vs the paper's formulas |

Updates and deviations (details in `LOG.md`, Strategy and Key Decisions):

- **Weights are trained classically.** The paper does not say how the conv
  and FC weights were obtained. A bias-free, activation-free CPNN is trained
  with Adam and autograd, then loaded into QCNNFS. No parameter is trained
  through a quantum circuit.
- **Analytic QCNNFS for accuracy runs.** Table III images go through the
  exact layer formulas plus the Brassard et al. QAE outcome distribution and
  multinomial readout shots. `circuit_correctness` checks this model against
  gate-level circuits to about 1e-14.
- **Unreported settings are swept:** QAE bits t, readout shots, which 128 test
  images (5 seeded subsets plus the full test pair).
- **Downscaling:** area-weighted bilinear (`antialias=true`). Point-sampled
  bilinear leaves some images all zero; it is available with
  `dataset.antialias=false` and `dataset.drop_zero_images=true`.
- **Circuit fixes:** the stride register has `s.bit_length()` qubits, and the
  receptive-field indices are prepared in an exact uniform superposition over
  valid positions.
- **LeakyReLU instead of ReLU in the nonlinear baselines.** With unit-norm
  4x4 inputs, PyTorch's default conv bias makes every ReLU unit inactive at
  initialisation for 4 of 5 seeds, so those models never train (51-58 %).
  LeakyReLU (slope 0.01) is used instead; the switch is recorded as a sweep
  plan amendment in `LOG.md`.
- Simulated on CPU with Qiskit 2.6 / Aer 0.18; no QPU.

### Photonic adaptation (MerLin, Phase 4) — an adaptation, not the paper's method

Translation status: **`PARTIAL_MERLIN_TRANSLATION`**. QCNNFS's gate-level
machinery (QRAM loading, Draper-adder stride arithmetic, amplitude
estimation) has no photonic counterpart and is not translated. Instead,
`lib/photonic_qcnn.py` implements a photonic QCNN that plays the same role:
- the image is amplitude-encoded in two photons, one in a d-mode X
  register (row) and one in a d-mode Y register (column);
- a k-mode MZI interferometer filter slides across each register at a
  stride (shared weights);
- pooling by measuring photons and re-injecting them reduces d to d/p;
- a universal interferometer acts on the remaining 2d/p modes;
- threshold detection with two-click postselection gives the class scores.

It is a port of user-supplied photonic QCNN code (the arXiv 2504.20989 layer
family) to the installed MerLin API. A test checks that it reproduces that
code to 1e-6 when the code is available locally.

Two experiments:

| Experiment | What runs |
|---|---|
| `photonic_stride_accuracy` (`merlin`) | The Table III task (4×4, pairs 6/9 and 3/6) at photonic conv stride 1 and 2 with pooling 2, same data, seeds and training protocol as Table III. Photonic pooling stride equals its window, so the paper's pool-stride-1 settings have no counterpart. |
| `noise_size_scaling` (`merlin`, `classical`) | Extension requested for this adaptation, not in the paper. On 8×8 pairs, fresh Gaussian noise N(0, σ²) is added to every pixel each time an image is used (train and test), for σ in {0, 0.1, …, 0.6}. For each σ, the smallest photonic QCNN (16–168 MZI phases) and the smallest classical CNN (25–226 weights) reaching 80 % mean test accuracy are found. |

Not translated: the circuit-correctness and runtime claims (C1, C4) and the
classical-only Fig. 6.

## Install and How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r papers/flexible_QCNN/requirements.txt
```

The repo-level `implementation.py` is the entry point; `cli.json` is the
authoritative CLI schema.

Quick smoke runs (seconds to a minute each):

```bash
# From the repo root
python implementation.py --paper flexible_QCNN --help
python implementation.py --paper flexible_QCNN --config configs/table3_stride_accuracy_reduced.json
python implementation.py --paper flexible_QCNN --config configs/circuit_correctness_original.json
python implementation.py --paper flexible_QCNN --config configs/resource_audit_original.json

# Phase 4 photonic adaptation (MerLin). Each shard is one sweep; start parallel
# shards at least 3 s apart (run directories are named by the second).
python implementation.py --paper flexible_QCNN --config configs/noise_size_scaling_reduced.json   # smoke
python implementation.py --paper flexible_QCNN --config configs/photonic_stride_accuracy_merlin.json --shard 0/2
python implementation.py --paper flexible_QCNN --config configs/noise_size_scaling_merlin.json --shard 0/6
python implementation.py --paper flexible_QCNN --config configs/noise_size_scaling_classical.json --shard 0/2

# From inside papers/flexible_QCNN
python ../../implementation.py --config configs/table3_stride_accuracy_reduced.json
```

Paper-setting runs (5 seeds, 150 epochs, lr grid):

```bash
python implementation.py --paper flexible_QCNN --config configs/table3_stride_accuracy_original.json
python implementation.py --paper flexible_QCNN --config configs/table3_stride_accuracy_classical.json
python implementation.py --paper flexible_QCNN --config configs/fig6_cpnn_vs_ccnn_classical.json
```

Paper-specific flags: `--experiment`, `--variant` (`original`,
`classical` or `merlin`), `--shard i/n` (run every n-th planned candidate,
for parallel sweeps), `--epochs`, `--batch-size`, `--lr` (one learning rate instead
of the grid), `--stride` and `--pool-stride` (given together; replace the
stride settings), `--kernel-size`. The shared runtime adds `--config`,
`--outdir`, `--seed`, `--dtype`, `--device`, `--data-root` and `--log-level`.

Outputs in `outdir/run_YYYYMMDD-HHMMSS/`:

- `circuit_correctness`, `resource_audit`: `config_snapshot.json`, `run.log`,
  `run_status.json`, `metrics.json`.
- `table3_stride_accuracy`, `fig6_cpnn_vs_ccnn` (sweeps): `sweep.log`,
  `sweep_status.json`, `summary.json` (all records plus mean and std over
  seeds; Fig. 6 also writes `losses.csv`), and one complete run per
  (pair, seed, stride or architecture) in `candidates/<run_id>/`.

Analysis helpers (from the paper folder, after the sweeps):

```bash
python utils/sweep_ledger.py outdir/<sweep run>          # coverage check, COMPLETE/PARTIAL
python utils/report_statistics.py --original outdir/<table3 original> \
    --classical outdir/<table3 classical> --fig6 outdir/<fig6>
python utils/plot_table3.py --original outdir/<table3 original> --classical outdir/<table3 classical>
python utils/plot_fig6.py outdir/<fig6>
python utils/diagnose_qcnnfs_noise.py outdir/<table3 original>   # noise decomposition
python utils/diagnose_stride12_ceiling.py                        # stride-(1,2) model-class ceiling
```

They write figures, tables and JSON summaries to `results/`.

Phase 4 helpers (from the repository root; `D=papers/flexible_QCNN/outdir`):

```bash
python papers/flexible_QCNN/utils/merge_shards.py --sweeps $D/<shard 1> $D/<shard 2> ... --out $D/merged_<name>
python papers/flexible_QCNN/utils/report_photonic_stride.py --merged $D/merged_photonic_stride \
    --table3 papers/flexible_QCNN/results/table3_summary.csv --out papers/flexible_QCNN/results
python papers/flexible_QCNN/utils/plot_noise_scaling.py --merlin $D/merged_noise_merlin \
    --classical $D/merged_noise_classical --out papers/flexible_QCNN/results
```

`merge_shards.py` rebuilds the planned candidate list from the config and
prints `COMPLETE SWEEP` only when the shards cover it exactly.

## Configuration

- `configs/defaults.json`: lightweight runnable default (Table III, one seed,
  5 epochs) and the shared dataset, model, quantum, circuit and audit sections.
- `configs/table3_stride_accuracy_original.json`: Table III with QCNNFS;
  `qae_bits_grid` [exact, 2, 3, 4, 5, 6, 8], `shots_grid` [exact, 2, 100, 1000].
- `configs/table3_stride_accuracy_classical.json`: Table III added baselines.
- `configs/table3_stride_accuracy_reduced.json`: smoke run (one pair, one
  stride, two epochs). Not a result.
- `configs/fig6_cpnn_vs_ccnn_classical.json`: Fig. 6 re-creation.
- `configs/circuit_correctness_original.json`: gate-level circuit checks.
- `configs/photonic_stride_accuracy_merlin.json`: Phase 4 photonic QCNN on
  the Table III task (`stride_settings` entries are [conv stride, pool size]).
- `configs/noise_size_scaling_merlin.json`, `configs/noise_size_scaling_classical.json`:
  Phase 4 noise study (`noise.sigmas`, `model.kernel_sizes`,
  `model.pool_sizes` or `model.channels`).
- `configs/noise_size_scaling_reduced.json`: Phase 4 smoke run. Not a result.
- `configs/resource_audit_original.json`: M in {4, 8, 16}, N in {2, 3},
  s in {1, 2, 3}.

Key settings: `dataset.antialias`, `dataset.drop_zero_images`,
`dataset.test_subset_size` (128), `dataset.val_fraction` (0.1),
`model.stride_settings`, `quantum.qae_bits_grid` and `quantum.shots_grid`
(`null` = exact limit), `training.lr_grid`.

## Data

The paper uses MNIST (LeCun et al. 1998): test images of digits 6/9 and 3/6,
128 per task, bilinearly downscaled from 28x28 to 4x4. The training images of
each pair are used to train the conv and FC weights, which the paper does not
describe.

The original, unmodified MNIST IDX files are stored in the torchvision layout at
`data/flexible_QCNN/mnist/MNIST/raw/` (under the shared data root: `--data-root`
or `$DATA_DIR` when set, otherwise the repository `data/`). They come from the torchvision MNIST mirror, because the official LeCun
page returned 404 on 2026-12-07. Their MD5s match the values pinned in
torchvision, and SHA-256 checksums are in `data/flexible_QCNN/mnist/SHA256SUMS`.
To fetch them again from the repository root:

```bash
mkdir -p data/flexible_QCNN/mnist/MNIST/raw
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
         t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -fL -o data/flexible_QCNN/mnist/MNIST/raw/$f \
    https://ossci-datasets.s3.amazonaws.com/mnist/$f
done
(cd data/flexible_QCNN/mnist/MNIST/raw && shasum -a 256 -c ../../SHA256SUMS)
```

The accessed sources state no licence. MNIST is commonly distributed under
CC BY-SA 3.0, which was not verified here. Which 128 test images the paper
used is not stated, so test subsets are drawn by seed (see `LOG.md`).

## Results Obtained and Comparison with the Paper

All values below are **paper-accurate**: full MNIST pair data, 5 seeds (0-4),
150 epochs, lr selected on validation accuracy from {1e-3, 1e-2, 1e-1}.
Raw runs are `outdir/run_20261210-174241` (Table III, QCNNFS),
`outdir/run_20261210-175458` (baselines) and `outdir/run_20261210-175500`
(Fig. 6); statistics are in `results/statistics.md`.

**Circuits are correct (Sec. III).** The gate-level conv, pool and FC circuits
agree with the exact classical forward pass on 33/33 checks (max error
4.4e-14). Built conv registers are within +-2 qubits of the paper's Table I.

**Table III: matched only in the noise-free limit.** Exact QCNNFS gives the
same prediction as the classically trained linear CPNN on every image.
Accuracy on 128-image test subsets, mean with 95 % t-interval over 5 seeds:

| Pair | Stride (s, s') | Exact QCNNFS | Paper | Difference |
|---|---|---|---|---:|
| 6/9 | (1,1) | 93.4 [88.3, 98.6] | 89.06 | +4.4 pp |
| 6/9 | (1,2) | 81.3 [76.9, 85.6] | 88.28 | -7.0 pp |
| 6/9 | (2,1) | 97.5 [95.9, 99.1] | 96.88 | +0.6 pp |
| 3/6 | (1,1) | 97.8 [96.6, 99.1] | 92.97 | +4.8 pp |
| 3/6 | (1,2) | 96.1 [93.7, 98.5] | 89.84 | +6.3 pp |
| 3/6 | (2,1) | 97.3 [95.7, 99.0] | 89.84 | +7.5 pp |

The stride ranking matches the paper for both pairs. For 6/9 the stride
effect is large (up to 18 pp); for 3/6 it is 0.4-1.5 pp.

![Table III reproduction](results/table3_accuracy.png)

**Finite precision breaks the classifier.** At the paper's precision choice
(log(1/eps) = ceil(log M), i.e. t = 2 QAE bits) accuracy is at chance in
every cell. With t = 8 it is 66-86 %, and with 1000 readout shots 55-87 %.
About t = 12 and 1e5 shots are needed to approach the exact limit. Pooled
features are small (median 0.02-0.10) while QAE errors are amplified 8x
(conv) and 32-72x (pool) (`results/noise_diagnosis.json`).

![QCNNFS accuracy against QAE bits and shots](results/table3_noise.png)

**Baselines.** Logistic regression on the 16 pixels reaches 98.9 % (6/9) and
99.2 % (3/6) on the full test pairs; the LeakyReLU CPNN 91-98 %. The linear
QCNNFS model class is therefore never better than a plain linear classifier
on the same inputs.

**Fig. 6 is not reproduced.** Under a matched set-up the CCNN reaches lower
loss than the CPNN (final validation loss 0.03 vs 0.07-0.15), no model
overfits (validation - training loss < 0.01), and the CPNN validation curve
is the rougher one. The paper reports the opposite (single run, unspecified
set-up).

![Fig. 6 re-creation](results/fig6_losses.png)

### Photonic adaptation (MerLin, simulated) — Phase 4

These are MerLin simulations of the photonic adaptation, not results of the
paper's method. Raw runs are listed in `LOG.md` (Phase 4 Sweep Execution
Ledger): 986 of 986 planned runs completed on commit `8a1f786`.

**Table III task, photonic QCNN** (`results/photonic_stride.md`). Each cell is
the 5-seed mean ± 95 % t-interval on the 128-image subsets:

| Pair | Photonic conv s=1, pool 2 | Photonic conv s=2, pool 2 | Exact QCNNFS (1,2) | Paper (1,2) |
|---|---|---|---|---|
| 6/9 | 90.8 ± 4.0 | 95.6 ± 5.1 | 81.3 | 88.28 |
| 3/6 | 92.7 ± 6.1 | 96.9 ± 2.7 | 96.1 | 89.84 |

- **Accuracy is preserved.** Both pairs meet the declared tolerance: within
  5 pp of exact QCNNFS at the matching (1,2) geometry, or above it. On 6/9
  the photonic model is above, because its convolution does not shrink the
  register.
- **Stride.** Conv stride 2 beats stride 1 on every seed for both pairs (full
  test set: +3.8 ± 4.4 pp and +3.9 ± 3.4 pp). So the best photonic stride does
  not depend on the task, unlike the paper's Table III ranking.
- **Hardware model.** 2 photons, 8 modes, threshold detectors, two-click
  postselection with acceptance 0.30–0.92, analytic simulation, no losses.

**Smallest model reaching 80 % under pixel noise** (8×8 pairs, 3 seeds;
`results/noise_scaling.csv`). The question came from an earlier internal
study, which suggested that the smallest photonic QCNN grows more slowly with
noise than the smallest classical model. The declared test **contradicts** it
on both pairs:
- the photonic smallest size grows ×5 (6/9) and ×7 (3/6) up to the
  largest σ both families reach;
- the classical CNN's grows ×1.0 and ×1.2;
- the photonic family stops reaching 80 % at a lower σ;
- at every σ its best accuracy is below the best CNN's and below logistic
  regression's.

Up to σ = 0.4 the classical CNN is at the bottom of its size ladder
(25 weights), so its true minimum there may be smaller. The robust findings
above do not depend on that floor.

![Smallest model vs pixel noise](results/noise_scaling_min_size.png)

![Accuracy vs size per noise level](results/noise_scaling_accuracy.png)

Table views of the figures: `results/table3_summary.csv`,
`results/fig6_summary.csv`.

## Limitations

- The paper does not give the weights, training protocol, QAE precision,
  shot count or which 128 images it used. Table III can only be matched in
  distribution, and the exact-limit match is the strongest statement
  available.
- At stride (1,2) the floor-pooled model has a single FC input; its best
  achievable 6/9 accuracy is 80.4 % (`results/stride12_ceiling.json`),
  below the paper's 88.3 %. The paper's pooled geometry there is unknown.
- The 3/6 cells are 5-7.5 pp above the paper. Point-sampled downscaling
  brings the achievable accuracy down to the paper's level, but the sweeps
  keep the area-weighted choice fixed before any result.
- Fig. 6 architectures, optimiser and data are unspecified; the comparison
  is a matched re-creation, not the authors' set-up.
- Gate-level circuits are simulated only at M = 4. Wall-clock speed-up
  (claim C4) cannot be tested by classical simulation.
- Only arXiv v1 was used; the J. Phys. A version was not accessed.
- Photonic adaptation (Phase 4):
  - simulation only;
  - ideal photons, detectors and feedforward;
  - an amplitude-encoded two-photon input whose preparation is assumed, as
    the paper assumes QRAM;
  - parameter counts treat an MZI phase and a classical weight as equal,
    which is not a hardware cost;
  - the noise study uses one fixed training budget (20 epochs, 2 learning
    rates), 3 seeds and the paper's binary pairs. It does not cover the
    earlier internal study's 10-class setting.

## Tests

```bash
cd papers/flexible_QCNN
pytest -q                 # all tests, about 10 s
pytest -q -m "not slow"   # skip the gate-level circuit run
```

The tests cover the CLI, the data loader, the analytic QCNNFS (including
exact QCNNFS = linear CPNN decision), the circuits against the paper's
equations, and end-to-end runs of all four experiments. `tests/test_photonic_qcnn.py`
covers the Phase 4 photonic model:
- shapes, normalisation and parameter counts;
- gradients reaching every phase, and seeded initialisation;
- unitarity and trace preservation;
- the `UNBUNCHED` threshold-detector outcomes;
- the noise wrapper, and the sweep and shard plans.

It also compares the model with the user-supplied photonic QCNN code, and
skips that comparison when the code is not extracted under
`data/flexible_QCNN/sources/`.

## Citation and License

```bibtex
@article{yu2025flexibleqcnn,
  title   = {A flexible quantum convolutional neural network},
  author  = {Yu, Kai and Lin, Song and Cai, Bin-Bin},
  journal = {Journal of Physics A: Mathematical and Theoretical},
  volume  = {58},
  number  = {49},
  pages   = {495302},
  year    = {2025},
  doi     = {10.1088/1751-8121/ae1eb8},
  note    = {arXiv:2412.00645}
}
```

The reproduction code follows the repository license (`LICENSE` at the repo root).
