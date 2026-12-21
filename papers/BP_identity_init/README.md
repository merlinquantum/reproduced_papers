# An Initialization Strategy for Addressing Barren Plateaus in Parametrized Quantum Circuits - Reproduction

All six experiments of the paper were run at the paper's settings with 3
repetitions. Gradient variance (Figs. 1, 3) and the VQE (Fig. 4) agree
quantitatively; the MNIST classifier (Fig. 2) agrees in ranking and final
level but not in early training speed. A random-initialization control was
added to the training experiments. On a passive MZI mesh simulated with MerLin, no
barren plateau was found between 8 and 20 modes. Durable notes are in
[`INSIGHTS.md`](INSIGHTS.md); the walkthrough is [`notebook.ipynb`](notebook.ipynb).

## Reference and Attribution

- Paper: An initialization strategy for addressing barren plateaus in parametrized quantum circuits (Quantum 3, 214, 2019)
- Authors: Edward Grant, Leonard Wossnig, Mateusz Ostaszewski, Marcello Benedetti
- DOI/ArXiv: https://doi.org/10.22331/q-2019-12-09-214, https://arxiv.org/abs/1903.05076
- Original repository: none found (the paper links no code)
- License and attribution notes: Quantum publishes under CC BY 4.0; cite the paper as given in "Citation and License".

## Original Paper

Parametrized quantum circuits with randomly initialized parameters suffer from
barren plateaus: the variance of the gradient decays exponentially with the
number of qubits (McClean et al. 2018, reproduced in
[`papers/BP_QNN`](../BP_QNN/)). The paper builds the circuit from `M` blocks of
`2L` layers in which the second half of each block is the adjoint of the first
half. Every block, and so the whole circuit, is the identity at the start, and
the gradient of a parameter then depends on a shallow effective circuit. The
guarantee covers the first update only; the rest is shown numerically.

The ansatz is the layered circuit of McClean et al.: one rotation about a
random axis in {X, Y, Z} per qubit and layer, followed by nearest-neighbour
controlled-Z gates. The paper reports:

- Fig. 1: gradient variance against the number of qubits (2 to 12) for 120
  layers, random initialization against one identity block, for a product
  input and for amplitude-encoded MNIST images (200 circuits per point).
- Fig. 2: a 10-qubit MNIST even/odd classifier (`M=2`, `L=33`, 700 images,
  Adam with learning rate 0.001, 200 trials), identity blocks against
  all-zero initialization.
- Figs. 3-4: a 7-qubit Heisenberg-ring VQE, gradient variance per parameter
  at the start and training with Adam.
- Appendix: the Haar mean and variance of the gradient.

## Reproduction Scope (including Updates and Deviations)

| Paper item | Config | Experiment |
|---|---|---|
| Fig. 1(a) | `configs/fig1a_original.json` | `gradient_variance` |
| Fig. 1(b) | `configs/fig1b_original.json` | `gradient_variance` |
| Fig. 3 | `configs/fig3_original.json` | `gradient_variance` |
| Fig. 4 | `configs/fig4_original.json` | `training` |
| Fig. 2 | `configs/fig2_original.json` | `training` |
| Appendix Eq. 33 | `configs/haar_check_original.json` | `haar_check` |

Added by this reproduction (not in the paper):

| Item | Config | Label |
|---|---|---|
| Random-initialization arm in Figs. 2 and 4 | same configs | fair-comparison control |
| Logistic regression on the Fig. 2 images | `configs/fig2_classical.json` | context only |
| Fig. 4 protocol at 10 and 12 qubits | `configs/fig4_scaling_<n>q.json` | extension |
| MZI-mesh counterparts of Figs. 1(a), 1(b), 2 | `configs/fig1a_merlin*.json`, `fig1b_merlin*.json`, `fig2_merlin*.json` | MerLin adaptation |
| Energy minimization on the mesh, 8 to 20 modes | `configs/merlin_vqe_<m>m.json` | MerLin extension |
| Dual-rail compilation with heralded CZ | `configs/dual_rail_check*.json` | MerLin adaptation |

Updates and deviations:

- Simulator: a batched PyTorch statevector simulator with exact gradients
  (adjoint-state method, tested against `torch.autograd`). The paper names
  neither its framework nor its gradient method. No shots, no noise.
- Every 200-trial statistic is repeated 3 times (seeds 1903, 2903, 3903); the
  paper shows one batch. No hyperparameter was tuned.
- Conventions the paper leaves open were fixed from the plotted values of
  Fig. 1(a): rotations are `exp(-i theta V / 2)`, the product input is the
  square root of the Hadamard gate on every qubit, and the reported gradient
  is that of the last-layer gate on qubit 0. With these the analytic
  identity-block variance is 0.0220, the paper's level.
  `configs/fig1a_ry_full_angle.json` and `configs/fig1a_eq7_order.json` run
  the alternative readings (levels 10 and 4 times higher).
- Choices of this reproduction where the paper gives nothing: a seeded random
  MNIST subset, bilinear resizing, training accuracy on the 700 images every
  50 iterations, 300 VQE iterations.
- Paper values are read from the paper's vector figures
  (`results/paper_figure_data.json`), not from tables.
- The long training experiments were run as one job per arm and repetition
  and merged with `utils/merge_training_shards.py`; a merged run equals a
  single multi-repetition run.

## Project Layout

```text
papers/BP_identity_init/
|-- notebook.ipynb   walkthrough of the claims, evidence and verdicts
|-- cli.json         paper-specific CLI flags
|-- configs/         defaults.json, *_original.json, *_reduced.json, *_scaling_*, *_merlin*, merlin_vqe_*, dual_rail_check*
|-- lib/             simulator, circuits, experiments, MerLin adaptations, runner.py
|-- tests/
|-- utils/           plotting, shard merging, summary and comparison tables
|-- outdir/          raw runs (disposable, git-ignored)
`-- results/         curated figures and summary tables
```

## Install and How to Run

```bash
pip install -r papers/BP_identity_init/requirements.txt
```

Smoke runs (seconds each, reduced settings):

```bash
python implementation.py --paper BP_identity_init                       # defaults: tiny 4-qubit VQE
python implementation.py --paper BP_identity_init --config configs/fig1a_reduced.json
python implementation.py --paper BP_identity_init --config configs/fig4_reduced.json
python implementation.py --paper BP_identity_init --config configs/merlin_vqe_reduced.json
python implementation.py --paper BP_identity_init --config configs/dual_rail_check_reduced.json
```

Paper-scale runs (CPU, 3 repetitions):

```bash
python implementation.py --paper BP_identity_init --config configs/fig1a_original.json       # ~1 min
python implementation.py --paper BP_identity_init --config configs/fig1b_original.json       # ~1 min, needs MNIST
python implementation.py --paper BP_identity_init --config configs/fig3_original.json        # seconds
python implementation.py --paper BP_identity_init --config configs/haar_check_original.json  # seconds
python implementation.py --paper BP_identity_init --config configs/fig4_original.json        # ~30 min
python implementation.py --paper BP_identity_init --config configs/fig2_original.json        # 1 to 2 h per arm and repetition, needs MNIST
```

A long experiment can be split into one job per arm and repetition
(repetition `r` of seed `s` is seed `s + 1000 r`) and merged:

```bash
python implementation.py --paper BP_identity_init --config configs/fig2_original.json \
    --arms identity_block --seed 1903 --repetitions 1 --outdir outdir/jobs/fig2_identity_block_rep0
cd papers/BP_identity_init
python utils/merge_training_shards.py --base-seed 1903 --shards outdir/jobs/fig2_*/run_* --output-dir outdir/fig2_merged
```

From inside the paper folder, use `python ../../implementation.py --config configs/<name>.json`.

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `run.log`,
`run_status.json`, `config_snapshot.json`, `metrics.json` and an `.npz` file
of curves or variance maps. Curated figures and tables are in `results/`;
`utils/plot_results.py`, `utils/summarize_results.py` and
`utils/compare_fair.py` build them from run directories (`--help` on each).

The notebook imports `lib/`, recomputes Fig. 1(a) and Fig. 3 at the paper's
settings, loads the long runs from `results/`, needs no dataset and runs in
about 5 minutes on a CPU:

```bash
cd papers/BP_identity_init
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

## Configuration

`cli.json` is the authoritative CLI schema. The experiment is chosen by
`--config`; these flags override single values:

| Flag | Config key |
|---|---|
| `--arms` | `arm_filter` (comma-separated arm names; default: all arms) |
| `--trials` | `trials` |
| `--repetitions` | `repetitions` |
| `--iterations` | `training.iterations` |
| `--lr` | `training.lr` |
| `--eval-every` | `training.eval_every` |

Global flags (`--config`, `--outdir`, `--seed`, `--dtype`, `--device`,
`--log-level`, `--data-root`) come from the shared runtime. Main config keys:
`experiment.name`, `circuit` (`num_qubits`, `num_blocks`, `block_depth`,
`angle_scale`, `block_order`), `arms` (`structure` and `init` per arm),
`input_state`, `observable`, `training`, `data`, and `photonic` for the
MerLin experiments. Named configs overlay `configs/defaults.json`.

## Data

MNIST is the only dataset (Fig. 1(b), Fig. 2 and their photonic counterparts).
It is read from `data/BP_identity_init/mnist/` under the repository root
(`--data-root` or `DATA_DIR` to change it):

```bash
python -c "from torchvision.datasets import MNIST; r='data/BP_identity_init/mnist'; MNIST(r, train=True, download=True); MNIST(r, train=False, download=True)"
```

Images are resized bilinearly to `2^ceil(n/2) x 2^floor(n/2)` pixels, flattened
and normalized; the label is 1 for even digits. The paper does not say which
images it used or how they were resized, so results on MNIST inputs cannot
match the paper sample for sample.

## Results Obtained and Comparison with the Paper

Reproduced values are means over 3 repetitions of 200 trials at the paper's
settings; paper values are read from its figures (one batch of 200 trials).
Per-size and per-iteration tables are in
[`results/summary.md`](results/summary.md).

| Paper item | Claim | Paper | Reproduced | Verdict |
|---|---|---:|---:|---|
| Fig. 1(a), identity block | variance independent of size | 0.0225 at 12 qubits | 0.0216 | supported |
| Fig. 1(a), random | exponential decay | ln-slope -0.664 per qubit | -0.651 | supported |
| Fig. 1(b), identity block | no exponential decay with MNIST inputs | 4.71e-3 at 12 qubits | 7.46e-3 | supported in trend |
| Fig. 1(b), random | exponential decay | ln-slope -0.667 | -0.679 | supported |
| Fig. 3 | identity-block variances exceed random ones | median 0.189 | 0.179 | supported |
| Fig. 4(a), identity block | VQE reaches the ground energy (-12.421) | -12.361 at iteration 290 | -12.377 | supported |
| Fig. 4(a), zeros | all-zero initialization is slower | -11.659 | -11.643 | supported |
| Fig. 2(a), identity block | classifier trains and beats zeros | 0.834 at iteration 600 | 0.808 | partially supported |
| Fig. 2(a), zeros | | 0.681 | 0.675 | supported |
| Fig. 2(b) | variance stays above the plateau level | median 1.03e-3 | 2.72e-3 | partially supported |
| Appendix Eq. 33 | Haar gradient variance | ratio 1 | 0.998 to 1.010 | supported |

![Fig. 1(a)](results/fig1a_gradient_variance.png)

![Fig. 4](results/fig4_vqe_training.png)

![Fig. 2](results/fig2_qnn_training.png)

Other figures: [Fig. 1(b)](results/fig1b_gradient_variance_mnist.png),
[Fig. 3](results/fig3_vqe_initial_variance.png).

Differences from the paper:

- Fig. 1(b): the identity-block level at 2 and 4 qubits differs (0.0066
  against 0.067 at 2 qubits). It depends strongly on how the images are
  shrunk, which the paper does not describe.
- Fig. 2(a): the identity-block curve rises more slowly than the paper's
  (0.613 against 0.741 at iteration 100) and ends 0.026 lower. The cause was
  not found; the paper's curve starts below its zeros curve although both
  circuits are the identity at the start.

## Fair Baselines

The paper compares identity blocks only with the all-zero initialization,
although the method is motivated by the plateau of random initialization. A
random-initialization arm of the same circuit was added (same parameters,
optimizer, budget, inputs and trials; nothing tuned). Two arms are called
tied when they differ by at most 3 standard deviations across repetitions;
this rule was fixed after the reproduction results were known. Full tables:
[`results/comparison.md`](results/comparison.md).

| Experiment (final value) | Identity block | Zeros | Random |
|---|---|---|---|
| 7-qubit VQE, energy (ground -12.421) | -12.384 | -11.669 | -12.416 |
| 10-qubit classifier, training accuracy | 0.808 | 0.675 | 0.826 |
| Extension: 10-qubit VQE (ground -18.369) | -16.352 | -16.651 | -12.430 |
| Extension: 12-qubit VQE (ground -22.126) | -19.195 | -19.966 | -6.987 |

- At the paper's sizes random initialization is slightly ahead of identity
  blocks, so the paper's experiments do not show a training advantage over
  random initialization.
- At 10 and 12 qubits (100 trials, 300 updates) the random arm is far behind.
  This is a speed difference under a fixed budget, not a demonstrated
  plateau: the arm is still descending at update 300.
- Zeros is ahead of identity blocks at 10 and 12 qubits; this is not
  explained.

![Final value per initialization](results/comparison_training.png)

## Photonic Assessment and MerLin Extension

Status: `PARTIAL_MERLIN_TRANSLATION`. Everything here is an adaptation
simulated with MerLin, not a reproduction of a paper experiment.

### Mirrored MZI mesh

The mesh cell is a Mach-Zehnder interferometer (coupler, internal phase,
coupler, external phase). An identity block is a forward mesh followed by its
mirror, whose phases are independent parameters set to undo the first half.
Size is m modes with m/2 photons; observables are products of photon-number
differences.

| Quantity | Identity block | Random phases |
|---|---|---|
| Squared gradient of the gate next to the detectors, 4 to 16 modes | 0.25 at every size | falls 50-fold, levels off near 0.002 |
| Classifier, 8 modes, final training accuracy (zeros: 0.735) | 0.766 | 0.777 |
| Energy minimization, 8 to 20 modes, fraction of the ground energy | 0.84 to 1.00 | 0.89 to 1.00 |

- The paper's central property carries over: with identity blocks the
  gradient next to the detectors does not depend on the size.
- The problem the method addresses was not found. The gradient variance of
  random phases at initialization follows modes^-4.06 between 8 and 20 modes
  (rms residual 0.024 in log variance, against 0.170 for an exponential), and
  training from random phases ends within 0.05 of the ground energy of the
  identity-block arm at every size, in either direction.
- The statement is limited to two observables, photons = modes / 2, the sizes
  simulated, and a fit.
- The counterpart of Fig. 1(b) with image inputs is inconclusive (sizes up to
  10 modes only).

![Gradient variance at initialization against the number of modes](results/gradient_variance_scaling.png)

![Qubit VQE against the photonic energy minimization](results/scaling_qubit_vs_photonic_vqe.png)

The Heisenberg Hamiltonian cannot be measured on a passive mesh with
photon-number detection, so the energy minimized is the sum over a ring of
mode pairs of `(n_2j - n_2j+1)(n_2j+2 - n_2j+3)`; it is a different and
easier task than the paper's VQE. Tables:
[`results/merlin_summary.md`](results/merlin_summary.md),
[`results/merlin_data_summary.md`](results/merlin_data_summary.md),
[`results/comparison.md`](results/comparison.md). Other figures:
[Fig. 1(a) counterpart](results/fig1a_merlin_adaptation.png),
[Fig. 1(b) counterpart](results/fig1b_merlin_adaptation.png),
[Fig. 2 counterpart](results/fig2_merlin_adaptation.png),
[scaling of both classifiers](results/scaling_qubit_vs_photonic.png).

```bash
python implementation.py --paper BP_identity_init --config configs/fig1a_merlin.json
python implementation.py --paper BP_identity_init --config configs/fig2_merlin.json
python implementation.py --paper BP_identity_init --config configs/merlin_vqe_8m.json
```

### Dual-rail compilation with heralded CZ

The paper's circuit was also compiled gate for gate to dual-rail qubits with
the heralded CZ of the Perceval catalog (`lib/dual_rail.py`). On 2 and 3
qubits with up to 4 CZ gates (14 modes, 11 photons), the output distribution,
`<Z0 Z1>` and every gradient agree with the qubit simulator to 1e-15, and the
success probability is `(2/27)^(number of CZ)`. The qubit results therefore
apply conditional on the heralds, at a cost that rules out running the
paper's circuits this way (834 CZ gates for the VQE circuit). Each CZ adds two
modes and two photons, so exact simulation stops at about 4 CZ gates.

```bash
python implementation.py --paper BP_identity_init --config configs/dual_rail_check.json
```

## Hardware-Aware Settings

| Field | Mesh experiments | Dual-rail check |
|---|---|---|
| Computation space | UNBUNCHED (FOCK variants for Fig. 1 counterparts) | FOCK, read out as dual-rail |
| Detector model | threshold (photon-number resolving in FOCK) | photon-number resolving heralds |
| Modes / photons | 4 to 20 / 2 to 10 | 8 to 14 / 6 to 11 |
| Input state | one photon in every other mode, or amplitude-encoded images on collision-free states (assumed prepared) | one photon per rail pair and per herald mode |
| Postselection | collision-free outcomes, renormalized | heralding |
| Backend | MerLin 0.4.1 simulator, analytic probabilities, exact gradients | same |
| Seeds | 1903, 2903, 3903 | 1903 + 1000 t for circuit t |

No run used shots, noise, loss or a QPU.

## Limitations

- Noiseless simulation with exact gradients throughout, as in the paper.
- Paper values are read from figures and come from one batch of 200 trials.
- The MNIST subset, resizing and accuracy protocol are not given in the
  paper; the early part of its Fig. 2(a) identity-block curve is not
  reproduced.
- Qubit training comparisons stop at 12 qubits and 300 updates; no size was
  tested at which a barren plateau blocks training.
- The absence of a barren plateau on the passive mesh rests on two
  observables, 7 sizes up to 20 modes and a fit. It is not a proof and says
  nothing about circuits with heralded or nonlinear gates.
- The tie rule of the fair comparison and the gradient-variance fit are
  post-hoc.

## Tests

```bash
cd papers/BP_identity_init
pytest -q
```

The tests cover the simulator, the identity property of the blocks, the exact
gradient, the Hamiltonians, every experiment at reduced size, and the
photonic models against `QuantumLayer` and the qubit simulator. Tests that
need MNIST are skipped when the dataset is absent.

## Citation and License

```bibtex
@article{Grant2019initialization,
  title = {An initialization strategy for addressing barren plateaus in parametrized quantum circuits},
  author = {Grant, Edward and Wossnig, Leonard and Ostaszewski, Mateusz and Benedetti, Marcello},
  journal = {Quantum},
  volume = {3},
  pages = {214},
  year = {2019},
  doi = {10.22331/q-2019-12-09-214}
}
```

The paper is published under CC BY 4.0. The code in this folder follows the
repository license.
