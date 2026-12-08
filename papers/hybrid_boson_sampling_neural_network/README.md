# Hybrid Boson Sampling-Neural Network Architecture for Enhanced Classification — Reproduction

> **Status (2026-12-05).**
> - Reproduced: Table I, Table II and Figs. 2-9 agree with the paper. Fig. 3b is
>   `partial` (2 of 5 repetitions).
> - MerLin adaptation: `MERLIN_IMPLEMENTATION`. It gives the same accuracies as our
>   permanent kernel on Ionosphere and on MNIST at n = 3.
> - Fair comparison: the paper's advantage holds against its own untuned baselines. A
>   Gaussian kernel on the same trained embedding matches the photonic kernel, and
>   distinguishable photons give the same gain with photon number. Tuned RBF SVMs win on
>   MNIST and Fashion-MNIST.
> - Reusable lessons are in [INSIGHTS.md](INSIGHTS.md).

## Reference and Attribution

- Paper: *Hybrid boson sampling-neural network architecture for enhanced classification*
  (arXiv preprint, 2025).
- Authors: Mohammad Sharifian, Abolfazl Bayat.
- arXiv: https://arxiv.org/abs/2510.13332 (v2 used for this reproduction).
- Original repository: https://github.com/mohammadshariifian/boson-sampling-neural-network
  (Apache-2.0; reference commit 4d425bf), consulted to resolve ambiguities.
- License and attribution notes: cite the original paper (see Citation below). The PDF is
  kept locally under `data/hybrid_boson_sampling_neural_network/sources/` (git-ignored)
  and is not redistributed.

## Original Paper

The paper builds a trainable quantum kernel from a boson sampler.
- A single-layer sigmoid neural network maps min-max-normalised features to the
  beam-splitter angles (θ, scaled by π/2) and phases (φ, scaled by 2π) of a rectangular
  mesh of tunable beam-splitter units (TBUs) on `m` optical modes.
- The input state holds `n` single photons in the first `n` modes.
- The kernel is the fidelity `K(x_i, x_j) = |<φ| U†(x_j) U(x_i) |φ>|²`, which is the
  squared modulus of a permanent of an n × n submatrix.
- The network is trained for 50 full-batch epochs on the MSE between the kernel and the
  ideal kernel `δ(y_i, y_j)` (Eq. 11).
- An SVM (C = 1; one-vs-rest for multiclass) is then fitted on the precomputed kernel.

Datasets and protocol:
- Ionosphere (m = 6), Spambase (m = 11), and MNIST and Fashion-MNIST (N = 5000, m = 12);
- n = 1..5 photons, 5 runs each.

Baselines: linear and sigmoid kernel SVMs on the raw data, and a 3-layer neural network.

Main claims:
- C1: the boson-sampling kernel beats the classical kernels.
- C2: it beats an NN "of equal complexity", so the gain is quantum.
- C3: accuracy rises with n because of the growing Fock space.
- C4-C13: secondary claims on Hilbert-space size, mesh depth, convergence, Nyström
  landmarks, readout cost, class separation, robustness to noise, feature adaptation,
  network depth and hardware wall-clock.

## Reproduction Scope, Claims, and Deviations

Scope (user-approved "core + reduced sweeps"):
- Table I and Fig. 2 on all four datasets, n = 1..5, 5 runs;
- Figs. 3a, 4-9 and Table II in full;
- Fig. 3b on 2 of 5 runs (`partial`);
- the Eqs. 24-25 wall-clock arithmetic.

Beyond the paper:
- four predeclared fair controls (B1-B4, see [Fair Baselines](#fair-baselines));
- a MerLin adaptation (see [Photonic Assessment](#photonic-assessment-and-merlin-extension)).

Implementation notes:
- The kernel `|Per(U_i[:,S]† U_j[:,S])|²` is simulated exactly in PyTorch (Ryser
  permanent). It is checked against brute force and against Perceval's SLOS backend.
- Gradients come from autograd, as in the authors' code.
- The Gram-matrix loss is accumulated blockwise, which is mathematically identical to the
  dense loss.

Deviations from the paper:
- Main runs use complex64, as the authors' code does. A float64 run is kept as a
  precision control and gives identical accuracies.
- Per-epoch accuracy embeds train and test with the same, updated network. The authors'
  code is offset by one step.
- Fig. 8 noise (shots, TBU loss, phase noise, partial distinguishability) is applied in
  both training and evaluation. The paper does not say which.
- Fig. 6 readout protocol (not released): the SVM is fit on a random N_readout subset
  with the trained network fixed. This is an assumption, labelled on the figure.
- Fig. 5 uses 5 repetitions; the authors' code used 10.
- Fig. 4 uses Cartesian axes instead of the paper's polar plot.

## Project Layout

```text
papers/hybrid_boson_sampling_neural_network/
├── cli.json, configs/          # CLI schema; one JSON config per experiment (table below)
├── lib/
│   ├── runner.py               # train_and_evaluate(cfg, run_dir); sweep coordinator
│   ├── data.py                 # Ionosphere, Spambase, MNIST, Fashion-MNIST loaders and splits
│   ├── mesh.py                 # rectangular TBU mesh and angle mapping
│   ├── kernels.py              # permanent kernel (indistinguishable, distinguishable, Gaussian)
│   ├── kernels_merlin.py       # MerLin FidelityKernel adaptation (Phase 4)
│   ├── models.py, training.py  # embedding network, Eq. 11 loss, blockwise training
│   ├── svm.py, baselines.py    # precomputed-kernel SVM, paper and tuned baselines
│   ├── analysis.py             # Table II, Fig. 6/7 diagnostics, Nyström
│   ├── reporting.py            # sweep readers, paper values, plotting style
│   └── experiment_logging.py   # run/sweep status and log evidence
├── utils/                      # statistics, comparisons and figure scripts
├── tests/                      # 283 tests
├── results/                    # curated tables, figures, sweep CSVs, sweep index
└── outdir/                     # raw runs (git-ignored)
```

## Install and How to Run

```bash
pip install -r papers/hybrid_boson_sampling_neural_network/requirements.txt

# Quick smoke runs, from the repository root
python implementation.py --paper hybrid_boson_sampling_neural_network --help
python implementation.py --paper hybrid_boson_sampling_neural_network --config configs/smoke.json

# From inside papers/hybrid_boson_sampling_neural_network
python ../../implementation.py --config configs/smoke.json
```

**Start here:** [`notebook.ipynb`](notebook.ipynb) walks through the claims, sanity checks,
a live Ionosphere rerun (the whole notebook takes about 1.5 min on an L4 GPU and 2.6 min on
8 CPU cores; both reproduced the stored runs seed by seed),
the fair baselines, the controls and the MerLin adaptation. It is saved with outputs; to
rerun it, start Jupyter in this folder (`ipykernel` and `nbconvert` are in
`requirements.txt`).

Full experiments (all evidence ran on an NVIDIA L4 with `--device cuda:0`):

```bash
python implementation.py --paper hybrid_boson_sampling_neural_network \
  --config configs/table1_mnist_original.json --device cuda:0
python implementation.py --paper hybrid_boson_sampling_neural_network \
  --config configs/table1_mnist_classical.json

# MerLin adaptation (Phase 4)
python implementation.py --paper hybrid_boson_sampling_neural_network --config configs/smoke_merlin.json
python implementation.py --paper hybrid_boson_sampling_neural_network \
  --config configs/table1_mnist_merlin.json --device cuda:0   # ~3 h per run on an L4

# Fair controls (Phase 5): B3 Gaussian kernel, B4 distinguishable photons
python implementation.py --paper hybrid_boson_sampling_neural_network --config configs/smoke_controls.json
python implementation.py --paper hybrid_boson_sampling_neural_network \
  --config configs/control_mnist_distinguishable.json --device cuda:0   # likewise _gaussian, other datasets
```

Rebuild the tables and figures from finished sweeps. Run these from the paper folder.
`results/sweep_index.json` maps each role to its sweep directory.

```bash
python utils/sweep_tables.py $(python -c "import json;print(' '.join(json.load(open('results/sweep_index.json')).values()))") > results/sweep_coverage.txt
python utils/report_statistics.py --sweeps results/sweep_index.json
python utils/recheck_paired.py > results/paired_recheck.txt
python utils/plot_fig2_photons.py --sweeps results/sweep_index.json  # likewise plot_fig3..9
python utils/compare_merlin.py --sweeps results/sweep_index.json
python utils/compare_fair.py --sweeps results/sweep_index.json
python utils/plot_fair_comparison.py --comparison results/fair_comparison.json
```

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with:
- `run.log`, `run_status.json` and `config_snapshot.json`;
- `metrics.json`, with per-record histories, final accuracies, `tuned_c`, readout,
  separation and diagnostics, plus a summary over repetitions.

Sweeps also write `sweep.log`, `sweep_status.json`, `summary.json` and one `runs/<id>/`
directory per candidate.

## Configuration

`cli.json` is the authoritative CLI schema:
- paper flags: `--dataset`, `--n-modes`, `--kernel`, `--n-photons`, `--epochs`, `--lr`,
  `--n-runs`;
- the shared global flags.

| Config | Experiment |
|---|---|
| `defaults.json` | Lightweight default (Ionosphere, m=6, n=2, one run) |
| `smoke*.json` | Smoke runs for the kernel model, baselines, Nyström, controls and MerLin |
| `table1_<ds>_original.json` | Table I / Fig. 2 photonic kernel, n=1..5, 5 runs, plus Fig. 4, 6, 7 and Table II outputs; SVM at C = 1 and `tuned_c` |
| `table1_<ds>_classical.json` | Paper baselines (linear and sigmoid SVM, NN) and fair B1/B2 |
| `control_<ds>_gaussian.json`, `control_<ds>_distinguishable.json` | Phase 5 controls B3 (Gaussian kernel on the trained embedding) and B4 (distinguishable photons, n=1..5), C=1 and tuned C |
| `fig5_nystrom_<ds>.json` | Nyström approximation (Fig. 5) |
| `fig3a_hilbert_mnist.json`, `fig3b_modes_depth_mnist_reduced.json` | Hilbert-space and modes/depth sweeps (Fig. 3) |
| `fig8{a,b,c,d}_*_mnist.json` | Shots, TBU loss, phase noise, HOM visibility (Fig. 8) |
| `fig9_nn_depth_mnist.json` | Deeper embedding networks (Fig. 9) |
| `precision_check_mnist_float64.json` | complex128 precision control |
| `table1_ionosphere_merlin.json`, `table1_mnist_merlin.json` | MerLin adaptation (Phase 4); the MNIST config also runs the evaluation-only noise study (`evaluation.merlin_noise_eval`) |

`<ds>` is one of `ionosphere`, `spambase`, `mnist`, `fashion_mnist`.

## Data

Datasets live under `data/hybrid_boson_sampling_neural_network/` (git-ignored). They come
from the same sources as the authors' `data_loader.py`, so the authors' split seeds
select the same samples.

| Dataset | Local path | Source | License |
|---|---|---|---|
| Ionosphere (351 x 34) | `ionosphere/data.csv` | UCI id 52, https://archive.ics.uci.edu/static/public/52/data.csv | CC BY 4.0 |
| Spambase (4601 x 57) | `spambase/spambase.arff` | OpenML data id 44 (version 1), https://api.openml.org/data/v1/download/44 | CC BY 4.0 (UCI) |
| MNIST (60000 + 10000) | `mnist/mnist.npz` | Keras, https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz | none stated by the source |
| Fashion-MNIST (60000 + 10000) | `fashion_mnist/*-ubyte.gz` | Keras origin of the Zalando files | MIT |

Integrity and provenance:
- Files are verified against upstream checksums where the source publishes one (OpenML
  md5, Keras sha256, Zalando md5).
- `ionosphere/data.csv` (77 KB, CC BY 4.0) is committed, so the default run and the
  smoke tests work on a fresh checkout. Download the other datasets with the commands
  below; their tests skip until then.
- The commands below check the published MNIST sha256 and Spambase md5.
- No fallback or synthetic data was used.

Download, from the repository root (these are the sources the authors' `data_loader.py`
calls):

```bash
D=data/hybrid_boson_sampling_neural_network; mkdir -p $D/{ionosphere,spambase,mnist,fashion_mnist}
curl -sSfL -o $D/ionosphere/uci_api_dataset_52.json "https://archive.ics.uci.edu/api/dataset?id=52"
curl -sSfL -o $D/ionosphere/data.csv https://archive.ics.uci.edu/static/public/52/data.csv
curl -sSfL -o $D/ionosphere/ionosphere.zip https://archive.ics.uci.edu/static/public/52/ionosphere.zip
curl -sSfL -o $D/spambase/openml_data_44_description.json https://www.openml.org/api/v1/json/data/44
curl -sSfL -o $D/spambase/spambase.arff https://api.openml.org/data/v1/download/44
B=https://storage.googleapis.com/tensorflow/tf-keras-datasets
curl -sSfL -o $D/mnist/mnist.npz $B/mnist.npz
for f in train-labels-idx1-ubyte.gz train-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz; do curl -sSfL -o $D/fashion_mnist/$f $B/$f; done
echo "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1  $D/mnist/mnist.npz" | sha256sum -c
echo "d9ace01aeac3461e326a8e1b2d53fd84  $D/spambase/spambase.arff" | md5sum -c
```

Transformations and splits:
- UCI datasets: min-max normalisation, 80/20 split, seeds 110-114.
- MNIST and Fashion-MNIST: pixel values divided by 255; an N = 5000 subset split
  4286/714, seeds 135-139.
- Both follow the authors' code.

## Results Obtained and Comparison with the Paper

All numbers come from 30 complete, validated sweeps (2,530 runs, NVIDIA L4) listed in
[`results/sweep_index.json`](results/sweep_index.json).
- Coverage of every sweep: [`results/sweep_coverage.txt`](results/sweep_coverage.txt).
- Full candidate tables (every grid point, full precision):
  [`results/sweeps/`](results/sweeps).
- Statistics: [`results/statistics.md`](results/statistics.md).

Protocol:
- Metric: final-epoch test accuracy (%), higher is better, on the reference test split.
  There is no checkpoint selection.
- Aggregation: mean ± sample std over repetitions.
- Scope: `paper-accurate` unless stated.
- All sweeps are reporting sweeps: every grid point is a reported value and none is
  selected.
- Paired verdicts use the Phase 1 rule: a difference when |mean Δ| > 2 SE of the per-seed
  differences, otherwise a tie.

### Table I (photonic kernel at n = 5 and the paper's baselines)

| Dataset | Kernel: paper | Kernel: reproduced | Linear SVM (paper = reproduced) | Sigmoid SVM | NN |
|---|---:|---:|---:|---:|---:|
| Ionosphere | 93.24 | 93.52 ± 2.36 | 86.20 | 64.79 | 64.79 |
| Spambase | 90.84 | 90.88 ± 0.96 | 89.49 | 79.28 | 60.50 |
| MNIST | 92.94 | 92.86 ± 0.59 | 91.82 | 83.17 | 80.31 |
| Fashion-MNIST | 82.89 | 82.91 ± 1.07 | 80.36 | 35.77 | 60.76 |

The three paper baselines reproduce to two decimals on all four datasets, which confirms
that the splits and seeds are the authors'. The photonic kernel beats each of them on
every dataset, paired over repetitions.

![Fig. 2](results/fig2_photons.png)

### Paper item by paper item

Values in %, unless stated. "fig." means read off the paper's figure (about ±1 point).
Claim support refers to the claim as the paper states it, against the paper's own
baselines; the fair-baseline verdicts are in the next sections.

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Table I (kernel, n = 5) | C1, C2 | 93.24 / 90.84 / 92.94 / 82.89 | 93.52 / 90.88 / 92.86 / 82.91 | +0.28 / +0.04 / −0.08 / +0.02 | yes (all 16 entries) | yes | reproduced; fair verdicts: C1 partial, C2 unsupported | 5 (110-114, 135-139) | Baselines identical to two decimals |
| Fig. 2 (n = 1..5) | C3 | 20 points (fig.) | 20 points | max \|Δ\| 0.69 | yes | yes (rises with n) | reproduced; interference attribution unsupported (B4) | 5 | [table](results/statistics.md) |
| Fig. 3a | C4 | figure only | 27 % (m=2, n=1) to 93 % | N/A | N/A (no paper numbers) | yes | reproduced (qualitative) | 5 (135-139) | 49 (m, n) points; reversals only on the plateau, within 1 std |
| Fig. 3b | C5 | 119 readable cells (fig.) | 120 cells | mean \|Δ\| 0.80, max 4.3 | yes | yes (saturates at l ≥ m−1) | reproduced, `partial` | 2 (135-136) | [figure](results/fig3_hilbert.png) |
| Fig. 4 | C6 | figure only | converges within 50 epochs | N/A | N/A | yes (higher n higher) | reproduced | 5 | Cartesian axes; [figure](results/fig4_epochs.png) |
| Fig. 5 | C7 | ~20 landmarks near maximum | MNIST 90.2 at 20 vs 91.3 at 90; Fashion 80.3 vs 81.2 | N/A | yes | yes | reproduced | 5 | [figure](results/fig5_nystrom.png) |
| Fig. 6 | C8 | figure only | same shape and plateaus | N/A | N/A | yes (more n, fewer points) | reproduced, qualitative | 5 | readout protocol assumed; [figure](results/fig6_readout.png) |
| Fig. 7 (JSD) | C9 | 0.31 / 0.06 / 0.43 / 0.40 | 0.31 / 0.06 / 0.43 / 0.40 (rep 0, test pairs) | 0.00 | yes (exact) | yes | reproduced | 1 shown (paper: one iteration); 5-rep means in statistics | N_readout 10.8 / 30.4 / 2.9 / 3.8 vs 6 / 34 / 4 / 4; [figure](results/fig7_kernel_hist.png) |
| Fig. 8a-d | C10 | 21 points (fig.); M=100: 91.6 | M=100: 91.79 ± 0.34 | max \|Δ\| 0.82 | yes (21/21) | yes | reproduced | 5 (135-139) | [figure](results/fig8_robustness.png) |
| Table II | C11 | 15 entries | 15 entries | within paper std or rounding | yes (15/15) | yes | reproduced | 5 | MSE_rec agrees at the paper's 2-decimal rounding |
| Fig. 9 | C12 | 15 points (fig.) | 15 points | max \|Δ\| 1.81 | yes | yes (deeper is worse) | reproduced | 5 (135-139) | [figure](results/fig9_nn_depth.png) |
| Eqs. 24-25 | C13 | 14 min training, 1 s per test point | 14.3 min, 1 s | +0.3 min | yes (arithmetic) | N/A | arithmetic reproduced; premise unresolved | N/A | Nyström-20 (90.2) and 100 shots (91.8) tested only separately |
| Precision control | (none) | N/A | float64 = float32 | 0.00 | yes | N/A | N/A | 1 (135), `preliminary` | n = 3 and 5 identical |

Independent recheck: `utils/recheck_paired.py` recomputes the Table I means and all 28
paired verdicts from the individual run files. It finds 0 mismatches
([`results/paired_recheck.txt`](results/paired_recheck.txt)).

## Fair Baselines

The paper's baselines are untuned (C = 1), omit the RBF kernel, use an under-trained NN,
and include no control that separates the boson sampler from the trained embedding.
The baseline state was therefore `MISSING_OR_UNFAIR`.

The controls and the decision rule were predeclared:
- the Phase 1 plan, 2026-12-03, before any result;
- the frozen Phase 5 protocol, 2026-12-04T21:40Z, before the control runs.

Every comparison is paired by seed. The photonic kernel is reported at the paper's C = 1
and with C tuned by 5-fold CV (`tuned C`), which gives it the same CV access as the tuned
baselines. The full table is [`results/fair_comparison.md`](results/fair_comparison.md),
generated by `utils/compare_fair.py`.

| Control | What it tests | Matching | Runs |
|---|---|---|---|
| B1 | Tuned linear, RBF and sigmoid SVMs | Same data and splits; 5 / 25 / 50 CV configurations | 20 (Phase 3) |
| B2 | The paper's NN, trained properly (lr grid, early stopping) | Same architecture: 1,112 / 6,602 / 104,950 parameters | 20 (Phase 3) |
| B3 | Gaussian kernel exp(−γ‖x̃_i − x̃_j‖²) on the *same* trained embedding | Same network, loss, 50 steps and SVM protocol: 1,050 / 6,380 / 103,620 parameters | 20 (Phase 5) |
| B4 | Distinguishable photons in the same circuit, K = Per(\|M_SS\|²) | Same circuit, network, loss and n = 1..5 | 100 (Phase 5) |

Paired Δ = photonic n = 5 − control, in pp, at tuned C. A bold value is a difference;
"=" marks a tie.

| Control | Ionosphere | Spambase | MNIST | Fashion-MNIST |
|---|---|---|---|---|
| B1 tuned linear | **+7.89** | = (+0.33) | **+3.05** | = (+1.12) |
| B1 tuned RBF | = (+0.28) | = (−0.46) | **−2.83** | **−1.57** |
| B1 tuned sigmoid | **+8.45** | **+1.02** | **+3.19** | **+3.05** |
| B2 tuned MLP | **+7.89** | = (+0.30) | **−0.56** | = (+0.08) |
| B3 Gaussian, same embedding | = (+0.00) | = (−0.48) | **−0.84** | = (−0.39) |
| B4 distinguishable, n = 5 | = (+0.85) | = (−0.22) | = (+0.17) | = (−0.20) |
| n5−n1 gain: photonic − B4 | = (+0.85) | = (−0.24) | = (+0.20) | = (−0.20) |

At C = 1, the paper's protocol, the photonic kernel loses to more controls:
- on Spambase, to every tuned control: B1 linear, RBF and sigmoid, B2 and B3;
- on MNIST, to tuned RBF and B2;
- on Fashion-MNIST, to tuned RBF.

It still beats the paper's own untuned baselines in all 12 paired tests.

![Fair comparison](results/fair_comparison.png)

| Claim | Outcome | Evidence |
|---|---|---|
| C1: the photonic kernel beats classical kernel SVMs | **PARTIALLY_SUPPORTED** | Beats the paper's C = 1 linear and sigmoid SVMs on all four datasets, and tuned sigmoid on all four. Tuned linear: 2 wins, 2 ties. Tuned RBF (not in the paper): 2 ties, and losses on MNIST and Fashion-MNIST. |
| C2: the gain comes from the quantum kernel, not the NN | **UNSUPPORTED** | B3 ties or beats the photonic kernel in all 8 tests (both C settings, four datasets), so the trained embedding with a classical Gaussian kernel does as well. B2 is worse only on Ionosphere. |
| C3: accuracy rises with n because of interference | **PARTIALLY_SUPPORTED** | The rise is real: n = 5 > n = 1 in 8 of 8 tests. Distinguishable photons, with no interference, rise as much: the gain difference ties in 7 of 8 tests (the exception is +0.46 pp on Spambase at C = 1). The interference attribution is unsupported. |

The interference claim needs a caveat. Of the 40 per-n photonic-vs-B4 tests, 5 cross 2 SE,
all in the photonic kernel's favour, by 0.3–1.7 pp. A 2-SE threshold on 5 seeds (t with
4 degrees of freedom) lets through about 1 in 8 tests where there is no real difference,
so 5 of 40 is what chance alone would produce. These uncorrected per-n wins do not show
an interference effect.

Commensurability:
- B1-B4 and the paper's baselines are `COMMENSURABLE`: same splits, seeds and metric,
  complete sweeps, same host.
- The paper's Table I values are context only, because they have no per-seed values to
  pair with.

The B4 sanity check (at n = 1 the two kernels are the same model) is exact at C = 1.
At tuned C it differs by at most one test sample on Spambase and MNIST. CV picks a
different C from kernels that agree to floating-point precision.

## Photonic Assessment and MerLin Extension

Status: **`MERLIN_IMPLEMENTATION`** (Phase 4). The method is already a photonic circuit,
so the role to preserve is the trained fidelity kernel of an n-photon interferometer.
This is labelled as an adaptation; the permanent kernel stays the reference.

Implementation:
- `lib/kernels_merlin.py` rebuilds the same kernel with MerLin's `FidelityKernel` (kernel
  kind `merlin_fidelity`).
- The feature map is the inverse TBU mesh, because MerLin computes
  `|<s|V(x1)V†(x2)|s>|²`. The NN outputs drive raw phases.
- A local shim builds the unitaries in one batched call instead of MerLin's per-sample
  loop. It is tested against the loop and marked TODO for removal.

Each MerLin run is paired with the Phase 3 run that has the same split, seed and
initialisation. The rule, fixed beforehand: the behaviour is preserved when
|mean Δ| ≤ 1 pp and |mean Δ| ≤ 2 SE. The full table is
[`results/merlin_comparison.md`](results/merlin_comparison.md).

| Dataset | n | Repetitions | MerLin | Phase 3 | Identical pairs | Time per run (MerLin / Phase 3) |
|---|---|---|---|---|---|---|
| Ionosphere (m=6) | 2 | 5 | 88.73 ± 3.59 | 88.73 ± 3.59 | 5/5 | 7 s / 2 s |
| Ionosphere | 3 | 5 | 91.83 ± 2.71 | 91.83 ± 2.71 | 5/5 | 8 s / 2 s |
| Ionosphere | 4 | 5 | 92.39 ± 2.56 | 92.39 ± 2.56 | 5/5 | 12 s / 4 s |
| Ionosphere | 5 | 5 | 93.52 ± 2.36 | 93.52 ± 2.36 | 5/5 | 19 s / 7 s |
| MNIST (m=12, `reduced`: 3 of 5 repetitions) | 3 | 3 | 92.95 ± 0.16 | 92.95 ± 0.16 | 3/3 | 2.95 h / 82 s |

The adaptation preserves the behaviour at every point, including the trend with photon
number. Final training losses differ only by float32 rounding (≤ 2.5e-8).

Against the fair baselines:
- MerLin is `COMMENSURABLE` on Ionosphere and `PARTIALLY_COMMENSURABLE` on MNIST (n = 3,
  repetitions 0-2 only).
- Its verdicts against B1 and B2 match the permanent kernel's: above tuned linear and
  sigmoid on both datasets; tied with tuned RBF on Ionosphere but below it and B2 on
  MNIST.

**Evaluation-only MerLin noise** (characterization, not advantage evidence). The setup:
MNIST n = 3, frozen networks, a new SVM at C = 1, 3 repetitions; ideal accuracy 92.95 %.
- Indistinguishability 0.95, 0.9 and 0.8: no measurable change (within ±0.1 pp).
- Phase error e = 0.02, 0.04 and 0.06: −0.19, −0.47 and −0.65 pp.
- Transmittance η = 0.9, 0.7 and 0.5: −0.56, −1.17 and −3.27 pp.

The transmittance numbers use MerLin's lossy-kernel definition, Σ_k p(k|x1,x2) w(k), in
which K(x, x) < 1. This is not the hardware coincidence estimator ηⁿK, so these rows
describe MerLin's loss model, not a hardware loss budget.

## Hardware-Aware Settings

| Field | Ionosphere | MNIST |
|---|---|---|
| Computation space | `FOCK` | `FOCK` |
| Detector model | threshold, every mode | threshold, every mode |
| Photon number | 2, 3, 4, 5 | 3 |
| Modes (= mesh depth) | 6 | 12 |
| Input state | \|1ⁿ0^(m−n)⟩ | \|1³0⁹⟩ |
| Encoding | NN (Linear + sigmoid) → TBU θ, φ of the inverse mesh | same |
| Measurement | probability of returning to the input pattern (fidelity kernel) | same |
| Postselection | none | none |
| Simulator or QPU | MerLin 0.4.2 SLOS simulator, NVIDIA L4 | same |
| Shots | none (exact probabilities) | none |
| Gradients | exact (autograd through the simulator) | exact |
| Wall-clock per run | 7-19 s | 2.95 h |
| Seeds | 110-114 | 135-137 |

All results are simulated; nothing was run on hardware. The paper's own shot-noise, loss,
phase-noise and distinguishability study (Fig. 8) is reproduced with the permanent kernel
in the results table above.

## Limitations

Reduced scope and assumptions:
- Fig. 3b runs on 2 repetitions instead of 5.
- Fig. 6 (readout protocol) relies on a documented assumption.
- Fig. 8b (loss), Fig. 8c (phase noise) and Table II (MI estimator) also rely on
  interpretations, but their results agree with the paper.
- Figure-read paper values (Figs. 2, 3b, 8, 9) carry about ±1 point of reading
  uncertainty.
- C13's premise, Nyström with 20 landmarks *and* 100 shots together, was never tested,
  neither by the paper nor here.

Fair comparison:
- The conclusions rest on 5 paired seeds per comparison, with an uncorrected 2-SE rule.
- Several hardware-relevant axes are not assessed:
  - resource cost (B1 has no trained parameters, but RBF CV on MNIST takes about 17 min
    per run on CPU);
  - shot noise against the classical controls;
  - sample efficiency.
- The B3 Gaussian width is fixed by the median heuristic at initialisation, not tuned. A
  tuned width could only strengthen B3.

MerLin adaptation:
- It covers Ionosphere and MNIST n = 3 only, and MNIST uses 3 of 5 repetitions. Spambase
  and Fashion-MNIST were not run.
- It is about 130x slower than the permanent kernel at m = 12.
- Its results are simulated only; no QPU was used.
- The noise study is evaluation-only, and its phase-error draws are not separately
  seeded.

## Tests

```bash
cd papers/hybrid_boson_sampling_neural_network
pytest -q   # 283 tests
```

The tests cover:
- data loading and splits;
- the mesh;
- the permanent kernel against brute force and Perceval;
- blockwise-loss equivalence;
- the MerLin kernel against the permanent kernel;
- B3/B4 kernels, gradients and parameter matching;
- config wiring, CLI and smoke runs.

## Citation and License

```bibtex
@misc{sharifian2025hybridbosonsampling,
  title         = {Hybrid boson sampling-neural network architecture for enhanced classification},
  author        = {Sharifian, Mohammad and Bayat, Abolfazl},
  year          = {2025},
  eprint        = {2510.13332},
  archivePrefix = {arXiv}
}
```

The original code is Apache-2.0.
