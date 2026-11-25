# Differentiable Learning of Quantum Circuit Born Machine - Reproduction

> Status: all experiments run (reproduction, MerLin adaptation, fair baselines).
> The gradient estimator and gradient-statistics claims reproduce. The paper's headline
> Bars-and-Stripes numbers reproduce only as a minority outcome over random initializations.
> The claimed advantages (Adam over CMA-ES under noise, Chow-Liu layout, circuit
> expressivity) are **not supported** against fair baselines. Evidence trail: [`LOG.md`](LOG.md);
> lessons: [`INSIGHTS.md`](INSIGHTS.md).

## Reference and Attribution

- Paper: *Differentiable Learning of Quantum Circuit Born Machine*, Jin-Guo Liu and Lei Wang,
  Phys. Rev. A 98, 062324 (2018), [arXiv:1804.04168](https://arxiv.org/abs/1804.04168).
- Original code: [GiggleLiu/QuantumCircuitBornMachine](https://github.com/GiggleLiu/QuantumCircuitBornMachine)
  (Python, ProjectQ optional, MIT licence, Copyright 2017 Leo). It was read as a reference and
  not executed; this reproduction re-implements the method in PyTorch.
- Cite the paper above when using this code.

## Original Paper

A quantum circuit Born machine (QCBM) is an implicit generative model: bit strings are drawn by
measuring a parametrized qubit circuit, and the likelihood is not available. The paper trains it
by minimizing a squared maximum mean discrepancy (MMD) with a mixture-of-Gaussians kernel (Eq. 1).
Its gradient (Eq. 2) is the difference of kernel expectations at circuit parameters shifted by
plus or minus pi/2, so it needs only samples from the circuit. The circuit has layers of
`Rz Rx Rz` rotations separated by CNOT layers laid out as the Chow-Liu tree of the data, with
`(3d + 1) n` parameters. Experiments: 3x3 Bars-and-Stripes (BAS, 9 qubits), a two-peak Gaussian
mixture (10 qubits), Adam against L-BFGS-B and CMA-ES under sampling noise, a depth sweep, and
gradient statistics at depth 100.

## Reproduction Scope, Claims, and Deviations

Claims C1 to C10 and experiments E1 to E9 are tracked in `LOG.md`.

| ID | What | Config | Status |
|---|---|---|---|
| E1 | Eq. 2 gradient vs autograd and finite differences, shot-noise scaling | `e1_gradient_check_original.json` | done |
| E2 | BAS, d=10, Adam lr 0.1 at N = 2000, 20000, infinity; L-BFGS-B reference | `e2_bas_*_original.json` | done (5 seeds; 30 for the L-BFGS-B initialization study) |
| E3 | CMA-ES vs Adam at matched measurements | `e3_bas_cmaes_*_original.json` | done, then redone with tuned optimizers in Phase 5 |
| E4 | Depth sweep d = 1..10, L-BFGS-B | `e4_bas_lbfgsb_depth_original.json` | done (5 seeds) |
| E5 | Gaussian mixture, 10 qubits, Adam, N=20000 | `e5_gaussian_mixture_adam_n20000_original.json` | done (5 seeds, 3 learning rates) |
| E6 | Layerwise gradients at depth 100, variance vs N | `e6_gradient_stats_original.json` | done (1 seed, preliminary) |
| E7 | Chow-Liu tree figure | n/a | not run as a separate figure; the tree is stored in each run's `structure.json` |
| E8 / C9 | Entangler layout ablation | `--entangler` | done in Phase 5 (10 seeds, BAS) |
| E9 | Classical baselines (RBM with matched parameters, marginals, uniform) | `e9_*_classical.json` | done in Phase 5 |

Updates and deviations from the paper:

- PyTorch statevector simulation instead of ProjectQ; the circuit is checked against an
  independent dense-matrix simulation in `tests/`.
- Finite-N training uses the explicit Eq. 2 parameter-shift estimator; `N = infinity` uses
  autograd, the same gradient with exact probabilities (verified in the tests).
- Kernel normalization: Eq. 1 writes `1/c`, but the paper's stated loss and gradient magnitudes
  (initial loss near 1e-1, gradient amplitude about 5e-3) match a plain sum of the Gaussians, so
  the `sum` normalization is used (`--kernel-normalization mean` gives the literal Eq. 1; the
  optimizers are scale invariant, sweep S0 confirms a loss ratio of 4.03 at equal valid rate).
- Hyperparameters the paper does not give are assumptions: Adam betas, parameter initialization
  (uniform in [0, 2 pi)), CMA-ES initial step and population, the Gaussian-mixture Adam learning
  rate, seeds (0 to 4). They are listed in `LOG.md`.
- The paper and the reference code disagree on kernel bandwidths and on the Gaussian target; the
  paper text is followed.
- Added beyond the paper: classical baselines, a tuned matched-budget optimizer comparison, the
  layout ablation and a MerLin photonic adaptation (see below).

## Project Layout

```text
cli.json                 paper-specific CLI flags
configs/defaults.json    lightweight smoke defaults; named configs overlay it
configs/sweeps/          sweep definitions (S0-S4, m1-m3, p4r_*, p5_*)
lib/data.py              Bars-and-Stripes and Gaussian-mixture targets, dataloader
lib/structure.py         Chow-Liu, random-tree, nearest-neighbor CNOT layouts
lib/qcbm.py              statevector QCBM circuit
lib/photonic_qcbm.py     MerLin dual-rail photonic circuit (adaptation)
lib/mmd.py               mixture-of-Gaussians MMD loss
lib/objective.py         loss, Eq. 2 gradient, sampling noise, measurement counting
lib/optimizers.py        Adam, L-BFGS-B, CMA-ES, SPSA
lib/baselines.py         RBM, independent marginals, uniform
lib/gradient_studies.py  E1 and E6
lib/runner.py            train_and_evaluate(cfg, run_dir)
utils/                   sweep coordinator, statistics, plots, comparison reports, notebook runner
tests/                   circuit, gradient, optimizer, runner, CLI and photonic tests
results/                 curated sweep summaries, ledgers, validator transcripts, figures
```

## Install and How to Run

The shared runtime imports `merlin` and `perceval`, so they are pinned in `requirements.txt`.
Note: `merlinquantum==0.4.2` installs but `merlin.__version__` reports `0.4.1`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r papers/qcbm_differentiable_learning/requirements.txt
```

Smoke run (default config: depth 3, 30 Adam steps, seconds), from the repository root:

```bash
python implementation.py --paper qcbm_differentiable_learning --config configs/defaults.json
```

Paper-setting runs:

```bash
python implementation.py --paper qcbm_differentiable_learning --config configs/e2_bas_adam_n2000_original.json
python implementation.py --paper qcbm_differentiable_learning --config configs/e2_bas_lbfgsb_exact_original.json
python implementation.py --paper qcbm_differentiable_learning --config configs/e4_bas_lbfgsb_depth_original.json --depth 5
python implementation.py --paper qcbm_differentiable_learning --config configs/e1_gradient_check_original.json
python implementation.py --paper qcbm_differentiable_learning --config configs/m1_bas_dual_rail_lbfgsb_exact_merlin.json
```

Multi-seed sweeps use the coordinator (from `papers/qcbm_differentiable_learning`; 4 workers,
at most two attempts per planned run, ledger and `sweep_status.json` written under `outdir/sweeps/`):

```bash
python utils/launch_sweep.py configs/sweeps/s1_e2_bas_original.json --validator <validate_logging.py>
python utils/report_statistics.py --sweeps-root outdir/sweeps --out-dir results/statistics
python utils/plot_figures.py --sweeps-root outdir/sweeps --e6-run-dir <e6 run dir> --out-dir results/figures
python utils/report_photonic.py --sweeps-root outdir/sweeps --out-dir results/photonic
python utils/report_comparison.py --sweeps-root outdir/sweeps --out-dir results/phase5
```

Cost on an Apple M3 CPU (float64): E2 Adam 1000 steps about 9 minutes under 4-way parallel load,
CMA-ES 10^4 generations about 8 to 10 minutes, E5 about 20 minutes, MerLin runs 1 to 3 minutes.

## Configuration

`cli.json` is the authoritative schema. Paper flags: `--experiment-type`, `--dataset`, `--depth`,
`--entangler`, `--optimizer`, `--max-steps`, `--lr`, `--measurement-batch-size` (`0` means exact
probabilities, N = infinity), `--baseline`, `--kernel-normalization`, `--model-name`
(`qcbm` or `dual_rail_photonic`), `--hidden-units`, `--rbm-lr`, `--rbm-beta1`, `--cmaes-sigma`,
`--sweep-context`. Global flags such as `--seed`, `--outdir` and `--device` come from the shared
runtime. The simulation needs `float64` (set in `defaults.json`); use `--device cpu`. Each run writes
`config_snapshot.json`, `run.log`, `run_status.json`, `metrics.json`, `losses.csv`, `theta_final.npy`
and `probabilities_final.npy` into `outdir/run_YYYYMMDD-HHMMSS/`; curated files live in `results/`.

## Data

Both targets are generated from the paper's definitions; nothing is downloaded and nothing is read
from or written to the shared data root. 3x3 Bars-and-Stripes: the 14 valid patterns of a 3x3 grid
(each row or each column uniform, all-zero and all-one counted once) give a uniform distribution over
2^9 = 512 bit strings; there is no held-out split, so the whole distribution is the target. Gaussian
mixture: the two-peak distribution of Eq. 3 over 2^10 states, from which 10^5 training samples and
10^4 validation and 10^4 test samples are drawn with fixed seeds. Cached copies of the paper and the
reference code are under `data/qcbm_differentiable_learning/sources/` (gitignored).

## Results Obtained and Comparison with the Paper

Labels: `paper-accurate` = the paper's settings with the assumptions listed above, own simulator;
all values are mean over seeds unless noted; the paper's values are single runs read from its text.
Full candidate tables for every sweep: [`results/<sweep_id>/summary.md`](results/) (generated by the
coordinator from `metrics.json`), aggregated in [`results/statistics/statistics.md`](results/statistics/statistics.md).

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| App. A (text) | C1 Eq. 2 is an unbiased gradient estimator | checked vs finite differences | shift vs autograd 8e-18, vs finite difference 5.6e-12; error scales as 1/sqrt(N); no bias | n/a | agrees | agrees | supported | 1 (5 draws, 200 copies) | preliminary (single seed) |
| Fig. 4, Adam N = 2000 | C3 valid rate | 88.6% | 0.678 ± 0.123 | -0.208 | does not agree | ordering by N not resolved | not reproduced | 5 | typical runs land in local minima; paper value is a single run |
| Fig. 4, Adam N = 20000 | C3 | 92.4% | 0.724 ± 0.193 | -0.200 | does not agree | not resolved | not reproduced | 5 | same |
| Fig. 4, Adam N = infinity | C3 | 95.4% | 0.644 ± 0.065 | -0.310 | does not agree | not resolved | not reproduced | 5 | lr 0.03 gives 0.807 ± 0.177 over 10 seeds |
| Fig. 3a, L-BFGS-B exact | C2 loss / C3 valid rate | loss 2.4e-7, 99.9% | median loss 3.8e-3, valid 0.801 ± 0.181 (30 starts); best 6.3e-9; 5/30 starts below 1e-5, 8/30 above 0.99 | typical case far worse | minority outcome | n/a | partly reproduced | 30 | the paper's value is reached by 17% to 27% of random starts |
| Fig. 3b, CMA-ES vs Adam | C4 Adam beats CMA-ES under noise | Adam better at N = 2000, 20000 | untuned: CMA-ES 0.649 / 0.725 / 0.914 (N = 2000 / 20000 / exact); tuned (Phase 5): MMD 1.74e-2 vs 1.45e-2 (N = 2000), 4.3e-2 vs 1.2e-2 (N = 20000), p = 1.0 and 0.095 | n/a | no meaningful difference | not reproduced | not supported | 5 | tuned Adam lr 0.1, CMA-ES sigma0 1.0 (both at grid edge) |
| Fig. 5, depth | C5 deeper is better | MMD falls with d | valid rate 0.23 (d=1) to 0.94 (d=6), then 0.75 to 0.83 (d = 7 to 10) | n/a | n/a | up to d = 6 | partly reproduced | 5 | plateau and large seed spread beyond d = 6 |
| Fig. 5, MMD vs KL | C6 MMD tracks KL | consistent decrease | Spearman 0.994 over 50 runs | n/a | agrees | agrees | supported | 5 | |
| Fig. 6 | C7 Gaussian mixture loss | 9.6e-2 to 6.4e-4 | final training MMD 3.5e-4 ± 0.7e-4 (lr 0.01); start 1.8e-2 | -2.9e-4 (final) | final loss agrees in order; start does not | histogram matches | supported at loss level | 5 | initialization unstated (open ambiguity) |
| Fig. 7 | C8 no vanishing gradient at d = 100 | std about 5e-3, variance falls with N | std 2.7e-3 to 3.1e-3 per layer group (max/min 1.149); variance slope -1.08 | about -2e-3 | same order | agrees | supported | 1 | preliminary (single seed) |
| Sec. II A (text) | C9 Chow-Liu beats random layout | no data | Chow-Liu 6.5e-3, random tree 9.9e-3, nearest neighbor 1.4e-2 (MMD); p = 0.31, 0.14 | n/a | n/a | numerical lead only | not supported at 10 seeds | 10 | Phase 5 |

Declared sweep conditions (all sweeps `COMPLETE SWEEP`, no second attempts except the analytic
baselines, see below): metric reported are final exact MMD, KL, total variation and valid rate, final
iterate, mean and sample standard deviation over seeds, selection only where stated. S4 (the only
Phase 3 sweep with a selection rule): metric mean validation MMD, minimize, tie tolerance 5%; selected
`lr_0.01` (6.68e-4 against 7.20e-4 for `lr_0.03` and 9.71e-4 for `lr_0.1`; `lr_0.03` is outside the
tolerance but within seed spread, so the selection is a numerical leader only).

## Fair Baselines

Plan, matching and tuning are frozen in `LOG.md` (Phase 5 Comparison Plan). Parameter counts are
matched within 5%: RBM with 27 hidden units (279 parameters for 9 visible units, 307 for 10) against
the qubit circuit (279 and 310), 30 hidden (309) and 34 hidden (384) against the MerLin circuit
(306 and 380). RBMs are trained by exact maximum likelihood (Adam, 2000 steps), tuned on disjoint
seeds (learning rate x beta1). Decision rule: a difference counts only if it exceeds the larger seed
standard deviation and the Mann-Whitney p-value is below 0.05. Source: `results/phase5/comparison.md`.

| 3x3 BAS, 5 seeds | Parameters | MMD to target | Valid rate |
|---|---:|---|---|
| QCBM d=10, L-BFGS-B exact | 279 | 9.2e-3 ± 8.5e-3 | 0.748 ± 0.162 |
| QCBM d=10, Adam exact lr 0.03 (10 seeds) | 279 | 7.1e-3 ± 8.3e-3 | 0.807 ± 0.177 |
| MerLin dual-rail, L-BFGS-B exact | 306 | 5.5e-3 ± 3.0e-3 | 0.780 ± 0.061 |
| RBM, tuned | 279 / 309 | 1.9e-5 / 8.0e-5 | 0.999 |
| independent marginals / uniform | 9 / 0 | 0.1255 | 0.027 |

Gaussian mixture test MMD: QCBM 6.9e-4, MerLin 5.9e-4, RBM 3.5e-4 (307) and 3.7e-4 (384). The tuned
RBM is meaningfully better than the circuits in 7 of 8 pairwise tests (the tuned-Adam MMD test on
BAS is not separated, while its valid-rate test is). The comparison is partly commensurable: the RBM sees the exact distribution through the
likelihood, the circuits only the MMD signal. No quantum advantage is claimed, and none is testable
at 9 to 10 qubits. SPSA was run only as a partial arm (10% of the budget) and ended near the
uniform floor. The 20 marginal and uniform planned runs failed validation twice (the sweep config
required training events for baselines with no training loop); with the user's authorization one extra
attempt ran in `p5_e9_*_analytic`, and all attempts remain in the ledgers.

## Photonic Assessment and MerLin Extension

Status `PARTIAL_MERLIN_TRANSLATION` (an adaptation, not the paper's circuit). Each qubit is a pair of
optical modes (dual-rail); a trainable MerLin interferometer (`CircuitBuilder.add_entangling_layer`)
acts on all `2n` modes; outcomes are read in `ComputationSpace.DUAL_RAIL` (threshold detection,
post-selection on one photon per pair). BAS: 18 modes, 9 photons, 306 parameters; mixture: 20 modes,
10 photons, 380 parameters. Same loss, data, optimizers, seeds and metrics as the qubit runs.
Not translated: the CNOT/Chow-Liu layout (a dual-rail CNOT is not linear optics), the Eq. 2 shift
rule (the finite-N gradient is a sampled histogram times the exact simulator Jacobian), gradient
statistics, CMA-ES under noise. Rejected mappings: outcome labelling of an unbunched space,
`merlin.models.PhotonicGenerator`.

| 3x3 BAS valid rate (5 seeds) | MerLin dual-rail (1 layer) | Qubit circuit (d=10) |
|---|---|---|
| Adam N = 2000 | 0.612 ± 0.045 | 0.678 ± 0.123 |
| Adam N = 20000 | 0.734 ± 0.076 | 0.724 ± 0.193 |
| Adam exact | 0.696 ± 0.091 | 0.644 ± 0.065 |
| L-BFGS-B exact | 0.780 ± 0.061 | 0.748 ± 0.162 |

All differences are within seed noise. Stacking 1, 2, 3 interferometers (L-BFGS-B exact) gives 0.780,
0.856, 0.908 with 306, 612, 918 parameters (not parameter matched). Mixture validation MMD: 6.1e-4
(MerLin) against 6.7e-4 (qubit). Phase 4 was run twice: the plan of the first attempt carried a heading time later than its first run, so the adaptation was redone under a plan written before any run (`LOG.md`, "Phase 4 Adaptation Plan (redo)"; sweeps `p4r_*`). The redo reproduced all 215 final metrics of the first attempt exactly (the simulation is deterministic); the first attempt's sweeps stay as superseded evidence. Plan, results, limitations and confidence: `LOG.md`; tables:
`results/photonic/photonic_comparison.md`; figure `results/photonic/fig8_photonic_vs_qubit.png`.

## Hardware-Aware Settings

| Field | Value |
|---|---|
| Computation space | `DUAL_RAIL` |
| Detector model | ideal threshold detection (unbunched outcomes restricted to code words) |
| Photons / modes | 9 / 18 (BAS), 10 / 20 (mixture) |
| Input state | `[1, 0] * n` (dual-rail |0...0>) |
| Encoding | none (generative model, no data input) |
| Measurement strategy | `MeasurementStrategy.probs(ComputationSpace.DUAL_RAIL)` |
| Post-selection | one photon per mode pair; success probability about 1.3% at initialization, 0.1% to 1% after training (not part of the loss) |
| Simulator / QPU | MerLin 0.4.1 (as reported by the package) CPU analytic simulator, float64; no QPU, no noise model |
| Shots | finite-N runs draw an N-sample histogram (2000 or 20000) from exact probabilities; exact runs use N = infinity |
| Gradients | autograd (exact) or sampled histogram times exact Jacobian; simulator only |
| Wall-clock | 68 to 82 s (1 layer), 101 s (2), 149 s (3), 96 s (mixture), 4 parallel runs on an Apple M3 CPU (redo run) |
| Seeds | 0 to 4 |

## Limitations

- BAS has no held-out split: the whole distribution is the target, and BAS tuning uses the training
  objective.
- The paper reports curves rather than tables, and its values are single runs, so only a few numbers
  in its text can be compared; the typical case differs from them (local minima, unstated
  initialization), see the gap diagnosis in `LOG.md`.
- Seed counts are small (5, 10 or 30), so the Mann-Whitney p-value cannot go below 0.008 at n = 5.
- Tuned Adam and CMA-ES selected the edge of their grids; C4 tuning used one seed.
- The RBM comparison is a capability comparison, not optimizer matched.
- Wall-clock times come from 4 parallel runs on one CPU and are not comparable across sweeps or
  implementations.
- MerLin results are simulations of an ideal lossless circuit; post-selection cost and noise are not
  modelled in the training.
- Quantum advantage is not testable at 9 to 10 qubits.

## Notebook

`notebook.ipynb` is the guided entry point: claims, sanity checks, a live BAS experiment (about 1 minute),
the headline results and the fair-baseline comparison (loaded from `results/`), controls, the MerLin
adaptation and the claim-level conclusion. Run it in a fresh kernel with
`python utils/run_notebook.py notebook.ipynb` (about 90 seconds on a CPU; needs `nbformat`, `nbclient`,
`ipykernel`, listed in `requirements.txt`).

## Tests

```bash
cd papers/qcbm_differentiable_learning && pytest -q
```

30 tests: circuit against a dense reference, parameter-shift vs autograd vs finite differences, MMD
properties, data, optimizers, baselines, runner end to end, CLI, and the MerLin dual-rail circuit
(mode-pair ordering, gradient against finite differences, runner integration).

## Citation and License

Please cite Liu and Wang, Phys. Rev. A 98, 062324 (2018). The original code is MIT licensed; this
repository follows the licence stated at its root.
