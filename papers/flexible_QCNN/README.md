# Quantum Convolutional Neural Network with Flexible Stride — Reproduction

Status: reproduction, photonic adaptation and fair-baseline comparison
complete (simulation only). The full evidence trail is in `LOG.md`, which is
kept locally and not committed.

**In one paragraph.**
- The paper's gate-level circuits are correct: they match the exact
  classical computation to 4e-14.
- Without estimation noise, QCNNFS computes exactly a linear CNN. That
  model reproduces the Table III stride ranking and lands within −7 to
  +7.5 pp of each cell.
- At the amplitude-estimation precision the paper states, the classifier is
  at chance.
- Matched classical models (a small LeakyReLU CNN, logistic regression)
  equal or beat it.
- The Fig. 6 stability claim does not hold under a matched set-up.
- A 2-photon photonic QCNN (MerLin, simulated) solves the same task at
  comparable accuracy. It does not reproduce the paper's circuitry or qubit
  savings, and shows no advantage over classical baselines.

## Reference and Attribution

- Paper: Quantum Convolutional Neural Network with Flexible Stride, arXiv
  2412.00645 v1 (1 December 2024). Journal version, retitled "A flexible quantum
  convolutional neural network", J. Phys. A: Math. Theor. 58(49), 495302 (2025)
- Authors: Kai Yu, Song Lin, Bin-Bin Cai
- arXiv: https://arxiv.org/abs/2412.00645
- DOI: https://doi.org/10.1088/1751-8121/ae1eb8
- Original repository: none linked from the paper
- License and attribution notes: the QCNNFS code reimplements the method from
  the paper text and contains no code from the authors. The photonic model
  (`lib/photonic_qcnn.py`) is a port of an internal photonic QCNN
  implementation of the arXiv 2504.20989 layer family. That source was
  supplied for this reproduction and is not redistributed here. Cite the
  paper (see Citation and License) when using this reproduction.

## Original Paper

The paper proposes an algorithmic (fault-tolerant style) quantum convolutional
neural network, QCNNFS. It is not a variational Cong-style QCNN. Its stride
can be chosen freely, and the number of qubits does not grow with the
convolution window size. Its components:

- superposition-based loading of the image data (QRAM);
- quantum subroutines for the convolution, pooling and fully connected layers;
- quantum arithmetic that recovers the positions of receptive fields for an
  arbitrary stride;
- parallel amplitude estimation and swap tests that extract features in parallel.

The authors claim an exponential speedup in the data scale and lower memory use
than a classical CNN. They validate the model by Qiskit simulation on 4x4
MNIST digit pairs (Table III) and compare two classical architectures (Fig. 6).

## Reproduction Scope, Claims, and Deviations

Claims tested (full inventory in `LOG.md`):

| ID | Claim | Tested by |
|---|---|---|
| C1 | The circuits compute the classical conv, pool and FC outputs for any stride | `circuit_correctness` |
| C2 | Table III accuracies on 4x4 MNIST 6/9 and 3/6 | `table3_stride_accuracy` |
| C3 | Stride choice matters, and the best stride depends on the task | `table3_stride_accuracy` |
| C4 | Runtime polylog in the data size | `resource_audit` (analytic only) |
| C5 | Working-memory qubit counts (Tables I, II) | `resource_audit` |
| C6 | The conv-pool-FC network (CPNN) trains more stably than conv-conv-FC (CCNN) | `fig6_cpnn_vs_ccnn` |

Experiments, each selected by `experiment` in the config:

| Experiment | Paper reference | What runs |
|---|---|---|
| `circuit_correctness` | Sec. III | Gate-level Qiskit conv, QAE, pool and FC circuits (M = 4, N = 2, strides 1 and 2) compared with the analytic QCNNFS model |
| `table3_stride_accuracy` | Table III | Digit pairs 6/9 and 3/6 at strides (1,1), (1,2), (2,1). `original`: linear CPNN trained classically, then evaluated as QCNNFS over QAE precision and shot grids. `classical`: added baselines (logistic regression, majority class, LeakyReLU CPNN) |
| `fig6_cpnn_vs_ccnn` | Fig. 6 | CPNN vs CCNN loss curves with matched data, optimiser and epochs, linear and LeakyReLU |
| `resource_audit` | Tables I-II | Qubit counts of the built circuits vs the paper's formulas |
| `photonic_stride_accuracy` | Table III task (adaptation) | Photonic QCNN in MerLin, conv stride 1 and 2 (see Photonic Assessment) |

Deviations:

- **Weights are trained classically.** The paper does not say how the conv
  and FC weights were obtained. A bias-free, activation-free CPNN is trained
  with Adam and autograd, then loaded into QCNNFS. No parameter is trained
  through a quantum circuit.
- **Analytic QCNNFS for accuracy runs.** Table III images go through the
  exact layer formulas plus the Brassard et al. QAE outcome distribution and
  multinomial readout shots. `circuit_correctness` checks this model against
  gate-level circuits to about 1e-14.
- **Unreported settings are swept:** QAE bits t, readout shots, and which 128
  test images (5 seeded subsets, plus the full test pair).
- **Downscaling:** area-weighted bilinear (`antialias=true`). Point-sampled
  bilinear leaves some images all zero; it is available with
  `dataset.antialias=false` and `dataset.drop_zero_images=true`.
- **Circuit fixes:** the stride register has `s.bit_length()` qubits, and the
  receptive-field indices are prepared in an exact uniform superposition over
  valid positions.
- **LeakyReLU instead of ReLU in the nonlinear baselines.** With unit-norm
  4x4 inputs, PyTorch's default conv bias makes every ReLU unit inactive at
  initialisation for 4 of 5 seeds, so those models never train (51-58 %).
  LeakyReLU (slope 0.01) is used instead. The switch was recorded as a plan
  amendment before the affected runs.
- Simulated on CPU with Qiskit 2.6 / Aer 0.18 and MerLin 0.5.0.dev0; no QPU.

## Project Layout

```text
papers/flexible_QCNN/
|-- README.md, requirements.txt, cli.json, notebook.ipynb
|-- configs/    defaults, *_original (paper settings), *_classical (baselines),
|               *_merlin (photonic adaptation), *_reduced (smoke)
|-- lib/        runner.py (entry point), qcnnfs.py (analytic model), circuits.py
|               (Qiskit circuits), resources.py (qubit audit), models.py
|               (classical models), photonic_qcnn.py (MerLin model), data.py,
|               experiment_logging.py
|-- utils/      sweep ledger, statistics, plots, diagnostics, shard merge,
|               photonic and Phase 5 comparison reports
|-- tests/      CLI, data, models, QCNNFS, circuits, photonic model, runner
|-- results/    curated figures, tables and JSON summaries (committed)
`-- outdir/     raw run directories (git-ignored)
```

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

# From inside papers/flexible_QCNN
python ../../implementation.py --config configs/table3_stride_accuracy_reduced.json
```

Paper-setting runs (5 seeds, 150 epochs, lr grid; each 7-11 min on a laptop
CPU):

```bash
python implementation.py --paper flexible_QCNN --config configs/table3_stride_accuracy_original.json
python implementation.py --paper flexible_QCNN --config configs/table3_stride_accuracy_classical.json
python implementation.py --paper flexible_QCNN --config configs/fig6_cpnn_vs_ccnn_classical.json
```

Photonic adaptation (20 runs of about 7 min each). Each shard is one sweep.
Start parallel shards at least 3 s apart, because run directories are named
by the second:

```bash
python implementation.py --paper flexible_QCNN --config configs/photonic_stride_accuracy_merlin.json --shard 0/2
python implementation.py --paper flexible_QCNN --config configs/photonic_stride_accuracy_merlin.json --shard 1/2
```

Paper-specific flags:
- `--experiment`;
- `--variant` (`original`, `classical` or `merlin`);
- `--shard i/n` (run every n-th planned candidate, for parallel sweeps);
- `--epochs`, `--batch-size`, `--lr` (one learning rate instead of the
  grid);
- `--stride` and `--pool-stride` (given together; they replace the stride
  settings);
- `--kernel-size`.

The shared runtime adds `--config`, `--outdir`, `--seed`, `--dtype`,
`--device`, `--data-root` and `--log-level`.

Outputs in `outdir/run_YYYYMMDD-HHMMSS/`:

- `circuit_correctness`, `resource_audit`: `config_snapshot.json`, `run.log`,
  `run_status.json`, `metrics.json`.
- Sweeps (`table3_stride_accuracy`, `fig6_cpnn_vs_ccnn`,
  `photonic_stride_accuracy`):
  - `sweep.log` and `sweep_status.json`;
  - `summary.json`: all records plus mean and std over seeds. Fig. 6 also
    writes `losses.csv`;
  - one complete run per candidate in `candidates/<run_id>/`.

Analysis helpers write figures, tables and JSON summaries to `results/`.
From the repository root, with `D=papers/flexible_QCNN/outdir`:

```bash
python papers/flexible_QCNN/utils/sweep_ledger.py $D/<sweep run>      # coverage, COMPLETE/PARTIAL
python papers/flexible_QCNN/utils/report_statistics.py --original $D/<table3 original> \
    --classical $D/<table3 classical> --fig6 $D/<fig6>
python papers/flexible_QCNN/utils/plot_table3.py --original $D/<table3 original> --classical $D/<table3 classical>
python papers/flexible_QCNN/utils/plot_fig6.py $D/<fig6>
python papers/flexible_QCNN/utils/diagnose_qcnnfs_noise.py $D/<table3 original>
python papers/flexible_QCNN/utils/diagnose_stride12_ceiling.py
python papers/flexible_QCNN/utils/merge_shards.py --sweeps $D/<shard 0> $D/<shard 1> --out $D/merged_photonic_stride
python papers/flexible_QCNN/utils/report_photonic_stride.py --merged $D/merged_photonic_stride \
    --table3 papers/flexible_QCNN/results/table3_summary.csv --out papers/flexible_QCNN/results
python papers/flexible_QCNN/utils/report_comparison.py --qcnnfs $D/<table3 original> \
    --classical $D/<table3 classical> --photonic $D/merged_photonic_stride --out papers/flexible_QCNN/results
```

`merge_shards.py` rebuilds the planned candidate list from the config and
prints `COMPLETE SWEEP` only when the shards cover it exactly.

`notebook.ipynb` is the scientific walkthrough: claim, sanity checks, a live
one-seed run, the stored 5-seed results with every seed shown, controls, the
photonic adaptation and a claim-level verdict. Start Jupyter from
`papers/flexible_QCNN`; running every cell takes about 1 minute on a laptop
CPU. Its stored results come from per-seed files in `results/`, which were
exported from the sweeps with:

```bash
python utils/export_notebook_records.py --qcnnfs outdir/<table3 original> \
    --classical outdir/<table3 classical> --fig6 outdir/<fig6> \
    --photonic outdir/merged_photonic_stride --out results
```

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
- `configs/resource_audit_original.json`: M in {4, 8, 16}, N in {2, 3},
  s in {1, 2, 3}.
- `configs/photonic_stride_accuracy_merlin.json`: photonic QCNN on the
  Table III task. Each `stride_settings` entry is [conv stride, pool size].

Key settings:
- dataset: `dataset.antialias`, `dataset.drop_zero_images`,
  `dataset.test_subset_size` (128), `dataset.val_fraction` (0.1);
- model: `model.stride_settings`;
- quantum: `quantum.qae_bits_grid` and `quantum.shots_grid` (`null` = exact
  limit);
- training: `training.lr_grid`.

## Data

The paper uses MNIST (LeCun et al. 1998): test images of digits 6/9 and 3/6,
128 per task, bilinearly downscaled from 28x28 to 4x4. The training images of
each pair train the conv and FC weights, a step the paper does not describe.

The original, unmodified MNIST IDX files are stored in the torchvision layout
at `data/flexible_QCNN/mnist/MNIST/raw/`. That path is under the shared data
root: `--data-root`, else `$DATA_DIR` when set, else the repository `data/`.
- The files come from the torchvision MNIST mirror, because the official
  LeCun page returned 404 on 2026-12-07.
- Their MD5s match the values pinned in torchvision.
- SHA-256 checksums are in `data/flexible_QCNN/mnist/SHA256SUMS`.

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
used is not stated, so test subsets are drawn by seed.

## Results Obtained and Comparison with the Paper

All values are **paper-accurate**:
- full MNIST pair data;
- 5 seeds (0-4);
- 150 epochs, Adam, batch 64;
- learning rate selected from {1e-3, 1e-2, 1e-1} by final-epoch validation
  accuracy;
- metric: test accuracy, higher is better, mean over seeds with a 95 %
  t-interval.

Every sweep is a **COMPLETE SWEEP**: every planned (pair, stride or model,
seed) run completed and was validated:

| Sweep | Runs | Full candidate table |
|---|---|---|
| Table III, QCNNFS | 30/30 | `results/table3_summary.csv` |
| Baselines | 50/50 | `results/table3_summary.csv`, `results/comparison.md` |
| Fig. 6 | 40/40 | `results/fig6_summary.csv` |
| Photonic | 20/20 | `results/photonic_stride.md` |

### Claim-level summary

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Sec. III circuits | C1 | derivation only | 33/33 checks, max error 4.4e-14 | n/a | yes | n/a | SUPPORTED | deterministic | Gate-level at M = 4 only |
| Table III 6/9 (1,1) | C2 | 89.06 | 93.44 [88.28, 98.60] | +4.38 | yes (CIs overlap) | yes | PARTIALLY SUPPORTED | 5 | Exact (noise-free) QCNNFS; 128-image subsets |
| Table III 6/9 (1,2) | C2 | 88.28 | 81.25 [76.91, 85.59] | −7.03 | yes (CIs overlap) | yes | PARTIALLY SUPPORTED | 5 | Floor-pooled geometry caps it at 80.4 % on the full test |
| Table III 6/9 (2,1) | C2 | 96.88 | 97.50 [95.91, 99.09] | +0.62 | yes | yes | SUPPORTED | 5 | |
| Table III 3/6 (1,1) | C2 | 92.97 | 97.81 [96.55, 99.08] | +4.84 | no (CIs disjoint) | yes | PARTIALLY SUPPORTED | 5 | Ours higher |
| Table III 3/6 (1,2) | C2 | 89.84 | 96.09 [93.72, 98.47] | +6.25 | yes (CIs overlap) | yes | PARTIALLY SUPPORTED | 5 | Ours higher |
| Table III 3/6 (2,1) | C2 | 89.84 | 97.34 [95.72, 98.97] | +7.50 | no (CIs disjoint) | yes | PARTIALLY SUPPORTED | 5 | Ours higher |
| Table III at the paper's precision | C2 | high accuracy (precision not reported) | 47.5-51.1 at t = 2 | about −40 | no | no | NOT SUPPORTED | 5 | Needs t ≈ 12 and about 1e5 shots |
| Table III stride ranking | C3 | 6/9: (2,1) best; 3/6: (1,1) best | same ranking; paired diffs exclude 0 on the full test | n/a | n/a | yes | SUPPORTED | 5 | 3/6 differences are 0.4-1.5 pp; the classical LeakyReLU CPNN shows the same ordering |
| Sec. IV A runtime | C4 | O(K polylog(M²N²)) | not testable by simulation | n/a | n/a | n/a | UNRESOLVED | n/a | Needs eps = 1/M, but classification needs t = 9-12 QAE bits |
| Tables I-II qubits | C5 | formulas | built conv registers within ±2 qubits | ±2 | yes | yes | SUPPORTED | deterministic | |
| Fig. 6 | C6 | CPNN smooth; CCNN overfits after epoch 70 | CCNN lower val loss (0.03 vs 0.07-0.15); no overfitting | n/a | no | no | NOT SUPPORTED | 5 | Paper set-up unspecified; matched re-creation |

![Table III reproduction](results/table3_accuracy.png)

**Finite precision breaks the classifier.**
- At the paper's precision choice (log(1/eps) = ceil(log M), i.e. t = 2 QAE
  bits), accuracy is at chance in every cell.
- With t = 8 it is 66-86 %, and with 1000 readout shots 55-87 %.
- About t = 12 and 1e5 shots are needed to approach the exact limit.
- The cause: pooled features are small (median 0.02-0.10), while QAE errors
  are amplified 8x by the conv layer and 32-72x by the pool layer
  (`results/noise_diagnosis.json`).

![QCNNFS accuracy against QAE bits and shots](results/table3_noise.png)

**Fig. 6 is not reproduced.**
- Under a matched set-up the CCNN reaches lower loss than the CPNN (final
  validation loss 0.03 vs 0.07-0.15).
- No model overfits (validation − training loss < 0.01).
- The CPNN's validation curve is the rougher one.
- The paper reports the opposite, from a single run with an unspecified
  set-up.

![Fig. 6 re-creation](results/fig6_losses.png)

Statistics: `results/statistics.md`. Table views: `results/table3_summary.csv`
and `results/fig6_summary.csv`.

## Fair Baselines

The paper reports no baseline for Table III. The baselines below were planned
before any run, and are trained on exactly the same data, splits, budget and
selection rule. Decision rule, fixed before the comparison was computed:
paired by seed, a win needs a 95 % interval excluding 0 and at least 1 pp,
otherwise the pair is a tie. Full test pair, 5 seeds (`results/comparison.md`
has every cell and pairwise test):

| System | Params | 6/9 best stride | 3/6 best stride | Wall-clock / run |
|---|---|---|---|---|
| Exact QCNNFS (= linear CPNN) | 6-12 | 97.9 (2,1) | 98.2 (1,1) | 13-15 s* |
| QCNNFS at the paper's QAE precision (t = 2) | 6-12 | 50.3 | 49.9 | 13-15 s* |
| LeakyReLU CPNN | 9-15 | 97.9 (2,1) | 98.6 (1,1) | 14-15 s |
| Logistic regression (16 pixels) | 34 | 98.9 | 99.2 | 7-8 s |
| Photonic QCNN (MerLin, simulated) | 16 | 95.9 (conv s=2) | 97.0 (conv s=2) | 372-520 s |
| Majority class | 0 | 51.3 | 51.3 | n/a |

\* One run trains the linear CPNN and evaluates the whole QCNNFS precision
grid. Timings come from the same laptop CPU with different thread and
parallel settings, so they are indicative only.

- Exact QCNNFS ties a LeakyReLU CPNN of similar size in 4 of 6 stride cells
  and loses in the other 2. It loses to logistic regression by 1-19 pp in
  5 of 6 cells. At the paper's stated precision it is at chance.
- The stride effect (C3) is real but belongs to the CPNN architecture: the
  classical LeakyReLU CPNN shows the same ordering.
- The photonic adaptation ties or loses to classical models of similar
  size, and loses to logistic regression by 2-7 pp.
- **No quantum or photonic accuracy advantage is supported.** The runtime
  claim (C4) cannot be tested without fault-tolerant hardware with QRAM.

![Comparison with fair baselines](results/comparison.png)

## Photonic Assessment and MerLin Extension

Translation status: **`PARTIAL_MERLIN_TRANSLATION`**. The photonic model is an
adaptation, not the paper's method.

- **Not translated:**
  - QCNNFS's gate-level machinery (QRAM loading, Draper-adder stride
    arithmetic, amplitude estimation) has no photonic counterpart, so the
    circuit-correctness and runtime claims (C1, C4) are out of scope;
  - the qubit savings (C5) do not carry over: the one-hot encoding uses
    2M modes, linear in the image side;
  - Fig. 6 is classical only;
  - the pool-stride-1 settings have no photonic counterpart, because
    photonic pooling has stride equal to its window.
- **Translated:** the role of a trainable convolution with a chosen stride,
  followed by pooling and a dense layer, on the Table III task.

The photonic QCNN (`lib/photonic_qcnn.py`):
- the image is amplitude-encoded in two photons, one in a d-mode row
  register and one in a d-mode column register;
- a k-mode MZI interferometer filter is shared across windows of each
  register at the chosen stride;
- pooling measures photons and re-injects them, which reduces d to d/p;
- a universal interferometer acts on the remaining 2d/p modes;
- class scores come from threshold detection with two-click postselection.

It reproduces the source implementation it was ported from to 6e-8 (a test
runs this check when that source is available locally).

5-seed mean ± 95 % t-interval on the 128-image subsets
(`results/photonic_stride.md`):

| Pair | Photonic conv s=1, pool 2 | Photonic conv s=2, pool 2 | Exact QCNNFS (1,2) | Paper (1,2) |
|---|---|---|---|---|
| 6/9 | 90.8 ± 4.0 | 95.6 ± 5.1 | 81.3 | 88.28 |
| 3/6 | 92.7 ± 6.1 | 96.9 ± 2.7 | 96.1 | 89.84 |

- **Accuracy is preserved.** Both pairs meet the tolerance declared before
  the runs: within 5 pp of exact QCNNFS at the matching (1,2) geometry, or
  above it. On 3/6 this holds on the mean; the interval reaches below the
  threshold. On 6/9 the photonic model is above QCNNFS, because its
  convolution does not shrink the register.
- **Stride.** Conv stride 2 beats stride 1 on every seed for both pairs.
  On the full test set the gain is +3.8 ± 4.4 pp (6/9) and +3.9 ± 3.4 pp
  (3/6). So the best photonic stride does not depend on the task, unlike
  the paper's Table III ranking.

## Hardware-Aware Settings

| Field | Photonic QCNN runs |
|---|---|
| Computation space | `UNBUNCHED` (dense stage) |
| Detector model | threshold detectors |
| Photon number | 2 |
| Modes | 8 input (4 + 4); 4 in the dense stage |
| Input state and encoding | two-photon amplitude encoding Σ x_ij \|i⟩\|j⟩ of the normalised image; ideal state preparation assumed |
| Measurement | pooling by measure-and-reinject (ideal feedforward); dense stage: collision-free outcome probabilities; class score = first 2 outcomes renormalised |
| Postselection | two clicks in distinct modes; acceptance 0.30-0.92 on test |
| Simulator / QPU | MerLin 0.5.0.dev0 SLOS (analytic), CPU; no QPU |
| Shots | none (analytic probabilities) |
| Gradients | exact autograd through the simulated unitaries |
| Wall-clock | 372-520 s per run (150 epochs × 3 learning rates), 1 CPU thread |
| Seeds | 0-4 |
| Loss and noise | lossless, indistinguishable photons, ideal detectors, no phase noise |

## Limitations

- The paper does not give the weights, training protocol, QAE precision,
  shot count or which 128 images it used. Table III can only be matched in
  distribution, and the exact-limit match is the strongest statement
  available.
- At stride (1,2) the floor-pooled model has a single FC input. Its best
  achievable 6/9 accuracy is 80.4 % (`results/stride12_ceiling.json`),
  below the paper's 88.3 %. The paper's pooled geometry there is unknown.
- The 3/6 cells are 5-7.5 pp above the paper. Point-sampled downscaling
  brings the achievable accuracy down to the paper's level, but the sweeps
  kept the area-weighted choice, which was fixed before any result.
- Fig. 6 architectures, optimiser and data are unspecified; the comparison
  is a matched re-creation, not the authors' set-up.
- Gate-level circuits are simulated only at M = 4. Wall-clock speed-up
  (claim C4) cannot be tested by classical simulation.
- Only arXiv v1 was used; the J. Phys. A version was not accessed.
- Photonic adaptation:
  - simulation only;
  - ideal photons, detectors and feedforward;
  - an amplitude-encoded two-photon input whose preparation is assumed,
    just as the paper assumes QRAM;
  - two-click postselection keeps 30-92 % of shots depending on the trained
    model, a sampling cost that the analytic simulation hides.
- Wall-clock comparisons are indicative: the same CPU, but different thread
  and parallel settings.

## Tests

```bash
cd papers/flexible_QCNN
pytest -q                 # all tests, about 20 s
pytest -q -m "not slow"   # skip the gate-level circuit run
```

The tests cover the CLI, the data loader, and the classical models. They
check the analytic QCNNFS, including that exact QCNNFS gives the linear
CPNN's decision, and the circuits against the paper's equations. End-to-end
runs exercise every experiment, including a sharded photonic sweep.

`tests/test_photonic_qcnn.py` checks the photonic model:
- shapes, normalisation and parameter counts;
- gradients reaching every phase, and seeded initialisation;
- unitarity and trace preservation;
- the `UNBUNCHED` threshold-detector outcomes;
- the sweep and shard plans;
- equivalence with the source implementation, which is skipped when that
  source is not available locally.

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
