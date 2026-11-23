# Re-uploading quantum data: a universal function approximator for quantum inputs — Reproduction

Reproduction of the numerical experiments and checkable constructions of arXiv:2509.18530, with an independent classical control and a reduced-scope MerLin (photonic) adaptation. Everything here was run in exact simulation on CPU. `LOG.md` is the authoritative record of what was run, with commands, run directories and amendments; `INSIGHTS.md` keeps the reusable lessons.

## Reference and Attribution

- Paper: *Re-uploading quantum data: a universal function approximator for quantum inputs*, Hyunho Cha, Daniel K. Park, Jungwoo Lee. arXiv:2509.18530 (v1 23 Sep 2025, v7 13 Oct 2026); the v7 PDF is marked "Accepted in Quantum 2026-10-12".
- DOI / arXiv: https://arxiv.org/abs/2509.18530 (DOI 10.48550/arXiv.2509.18530).
- Original repository: https://github.com/HyunHoCha/reupload (paper ref. [49]; MIT; read at commit `4328accf03f1d1a25de87ae7daccdc3fe33a4346`).
- License and attribution: the paper is CC BY 4.0; the authors' code is MIT. This reproduction is written from the paper's equations; the authors' code was used only to cross-check conventions (initial signal state, entropy in bits, decision threshold 0.5, `exp(iH)` parameterization). The reproduced code is released under the repository's MIT license.

## Original Paper

**Problem.** Data re-uploading is known to make small circuits universal for *classical* inputs. For a *quantum* input state the information cannot be read out classically, so it is unclear whether re-uploading still works.

**Model.** One signal qubit starts in a fixed state. At each of L layers a unitary acts on the signal and a fresh copy of the n-qubit input state `rho`, the copy is discarded, and the signal stays coherent. L layers use L copies but only n + 1 qubits; the readout is `f = w . r + b`, with `r` the Bloch vector of the final signal qubit (Eq. 6). Each layer is a CPTP map on the signal, a discrete collision model.

**Datasets and metrics.** All data are synthetic state ensembles: Bloch-ball states for purity classification, Haar-random two-qubit states for Renyi-2 entanglement-entropy classification, Bloch-sphere states for two threshold rules, and a one-parameter family `lambda = 2 t^2 - 1` for polynomial fitting. Metrics are test accuracy (1000 train / 500 test, 1000 epochs, Adam lr 0.01, MSE loss) and fit quality.

**Main claims.** (1) With enough copies and layers the model approximates any bounded continuous function of the input state, using one signal qubit (Theorem 2, an existence result with the weak-upload bound of Eq. 26). (2) The model is strictly less expressive than a global (Ln + 1)-qubit unitary: at L = 2 it cannot compute the purity, although a two-copy swap test can (Observation 1). (3) Trained circuits learn nonlinear functions of the state, with accuracy rising with L (Figs. 5-10). (4) Speculatively, a small register may suffer fewer barren plateaus than parallel multicopy ansaetze (Sec. 6, not analyzed).

## Reproduction Scope, Claims, and Deviations

**Reproduced:** all four numerical experiments (Sec. 5.1-5.4) at the paper's settings with five seeds each, the untrained polynomial construction of Eq. (27), a numerical check of the weak-upload bound of Eq. (26), and a representability probe for Observation 1. Seeds 0-4; the seed fixes both the data and the initialization. Exact density-matrix simulation in PyTorch (`float32`) on one CPU thread (Apple M3), no shot noise, as in the paper.

**Claims and outcomes** (details in the sections below):

| Claim | Outcome |
|---|---|
| Accuracy rises with copies L (purity, entanglement entropy) | Supported |
| Same for the Bloch-sphere rules | Partially supported (trend yes; paper's 0.99 not reached under MSE) |
| Observation 1: L = 2 cannot compute purity, a two-copy circuit can | Supported (evidence, not proof) |
| Eq. (26) weak-upload bound; Eq. (27) construction | Supported on sampled instances (not proofs) |
| Universality (Theorem 2) | Existence proof; not re-derived |
| Trainability advantage over multicopy ansaetze | Unresolved (not tested) |
| MerLin dual-rail adaptation preserves the learning behavior | Partially supported (reduced scope) |
| Any quantum or photonic advantage over a classical model | Not claimed by the paper; not supported here |

**Deviations from the paper and additions:**

- Five seeds per candidate (the paper reports none) and a 500-state validation split. Three epoch-selection rules are recorded for every run: final epoch, best validation epoch (primary) and best test epoch (the rule of the authors' released code, which selects on the test set and therefore leaks test information).
- The accuracy decision threshold (0.5), the initial signal state (|0>) and the entropy base (bits) are not fully specified in the paper; they follow the released code. The |0> versus |+> choice (Sec. 5 versus Sec. 3.1) was tested and makes no difference to final-epoch accuracy.
- Diagnostics that change the setting and are labeled as such: a binary cross-entropy loss swap (Bloch-sphere gap), a purity-regression probe, a 5000-epoch MerLin run.
- An independent classical control and the exact swap-test circuit were added; neither is part of the paper.
- Not done: finite-shot or hardware runs, the paper's appendix proofs, tomography-plus-post-processing comparisons (the paper itself defers them), and photonic coverage beyond the Bloch-sphere rules with pure inputs.

## Project Layout

```text
papers/quantum_data_reuploading/
|-- README.md, LOG.md, INSIGHTS.md, FEEDBACK.md, CONFLUENCE.md, VISITED_URLS.md
|-- requirements.txt, cli.json, implementation.py
|-- notebook.ipynb   # guided walkthrough: claim, checks, live run, results, controls, photonic, verdict
|-- configs/
|   |-- defaults.json                      # lightweight smoke default (purity, L = 2, 100 epochs)
|   |-- <experiment>_original.json         # paper settings: purity, entanglement_entropy,
|   |                                      #   bloch_abs_z, bloch_upper_middle_lower, polynomial_*
|   |-- <experiment>_merlin.json           # MerLin dual-rail adaptation (Bloch rules)
|   |-- <experiment>_merlin_long.json      # 5000-epoch MerLin diagnostic
|   |-- <experiment>_classical.json        # classical control
|   |-- bloch_*_bce.json                   # binary cross-entropy diagnostic
|   |-- purity_regression_probe.json       # representability probe
|   `-- sweeps/<name>.json                 # sweep plans (candidates x seeds)
|-- lib/        # quantum.py, data.py, models.py, training.py, runner.py, theory.py,
|               # classical.py, photonic_merlin.py, experiment_logging.py
|-- utils/      # run_sweep.py, validate_sweep.py, report_sweep.py, compare_systems.py,
|               # report_photonic.py, theory_checks.py, export_seed_results.py, plot_*.py
|-- tests/      # 101 tests
|-- results/    # curated tables (*_summary.md, comparison_summary.*), figures, and
|               # seed_results.json / theory_checks_metrics.json / sweep_completeness.json
|               # (durable data for the notebook and the sweep totals)
|-- models/     # (empty; no trained models are kept)
`-- outdir/     # raw runs and sweeps (git-ignored, disposable)
```

## Install and How to Run

Use a dedicated environment: installing `merlinquantum`, which the shared runtime imports, can upgrade `numpy` and break other packages in a shared one.

```bash
# From the repository root
python -m venv .smoke_envs/quantum_data_reuploading
source .smoke_envs/quantum_data_reuploading/bin/activate
pip install -r papers/quantum_data_reuploading/requirements.txt
```

**Quick smoke run** (purity, L = 2, 100 epochs, reduced; seconds on CPU):

```bash
python implementation.py --paper quantum_data_reuploading --config configs/defaults.json
```

**Paper-setting runs** (one candidate per run; 1000 epochs for classification, 10000 for polynomial fitting):

```bash
python implementation.py --paper quantum_data_reuploading --config configs/purity_original.json --layers 4
python implementation.py --paper quantum_data_reuploading --config configs/entanglement_entropy_original.json --layers 4
python implementation.py --paper quantum_data_reuploading --config configs/bloch_abs_z_original.json
python implementation.py --paper quantum_data_reuploading --config configs/bloch_upper_middle_lower_original.json
python implementation.py --paper quantum_data_reuploading --config configs/polynomial_quartic_original.json
```

**Sweeps** (one run per candidate and seed, with a validated ledger), validation, reports and figures, from inside `papers/quantum_data_reuploading`:

```bash
python utils/run_sweep.py --plan configs/sweeps/purity_depth.json --outdir outdir --workers 1
python utils/validate_sweep.py --sweep-dir outdir/<sweep dir> --validator <path to validate_logging.py>
python utils/report_sweep.py --sweep-dir outdir/<sweep dir>
python utils/plot_accuracy_vs_layers.py --sweep-dir outdir/<sweep dir>
python utils/theory_checks.py --outdir outdir/theory_checks --seed 0
```

The MerLin adaptation and the classical control use the same runner (`--config configs/bloch_abs_z_merlin.json --layers 2`, `--config configs/purity_classical.json --layers 3`). `utils/compare_systems.py` and `utils/report_photonic.py` regenerate the comparison tables from the sweep directories (see their docstrings). From inside the paper folder, `python ../../implementation.py --config ...` works as well.

**Notebook.** `notebook.ipynb` is the best entry point: it states the claim and the protocol, checks the simulation against known answers, runs a small experiment live (a few seconds of training per model, about 50 s in total on CPU) and loads the full five-seed results from `results/seed_results.json`, then walks through the baseline comparison, the controls, the uncertainty, the photonic assessment and the claim-level verdict. Open it with the environment's kernel, run it from inside `papers/quantum_data_reuploading/`, or execute it headless:

```bash
cd papers/quantum_data_reuploading
python - <<'EOF'
import nbformat
from nbclient import NotebookClient
nb = nbformat.read("notebook.ipynb", as_version=4)
NotebookClient(nb, timeout=900).execute()
nbformat.write(nb, "notebook.ipynb")
EOF
```

`results/seed_results.json` is regenerated from the sweep directories with `python utils/export_seed_results.py --outdir outdir`.

**CLI.** `cli.json` is the authoritative schema. Paper flags: `--task`, `--polynomial-target`, `--layers`, `--initial-state`, `--epochs`, `--lr`, `--repetition`, `--sweep-id`; the shared runtime adds `--config`, `--seed`, `--dtype`, `--device`, `--log-level`, `--outdir`, `--data-root`.

**Outputs.** Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `config_snapshot.json`, `run.log`, `run_status.json`, `metrics.json` (per-epoch curves and results under each selection rule) and `predictions.npz`. A sweep directory adds `sweep.log`, `sweep_status.json`, `sweep_plan.json`, `summary.json` and one `runs/<candidate>_seed<k>/` directory per planned run. Curated tables and figures live in `results/`; `outdir/` is git-ignored.

## Configuration

Configs are JSON overlays merged over `configs/defaults.json`; missing required keys raise an error instead of falling back. Keys: `dataset` (task, split sizes, batch size, task-specific keys), `model` (`name`, `layers`, `initial_state`), `training` (`epochs`, `optimizer`, `loss`, `lr`, `weight_decay`), `evaluation` (`output_threshold`), `experiment` (`repetition`, `sweep_id`), `logging`, plus the top-level `seed`, `dtype` and `device`. Model names: `full_reupload` (paper, unrestricted layers), `restricted_su2_cnot` (paper, Fig. 3 circuit for polynomial fitting), `merlin_dual_rail` (adaptation), `classical_mlp` (control). Tasks: `purity`, `entanglement_entropy`, `bloch_abs_z`, `bloch_upper_middle_lower`, `polynomial`, `purity_regression`. The named configs and sweep plans are listed in the layout above.

## Data

There are no datasets to download. Every input is generated on the fly from the run seed, as in the authors' code: single-qubit states with Bloch vectors uniform in the unit ball (purity, purity regression) or on the unit sphere (Bloch rules), Haar-random two-qubit pure states (entanglement entropy), and a 201-point grid in `lambda` for polynomial fitting. Splits (1000 train, 500 validation, 500 test) come from independent seeded generators. The generator specification is in `LOG.md` (Data Acquisition Log) and the code in `lib/data.py`; labels use the purity threshold `(1 + 2^(-2/3)) / 2`, an entropy threshold of 0.3 bits, and the two `r_z` rules of Sec. 5.4. The authors' reference code is cached under `data/quantum_data_reuploading/sources/` (git-ignored) together with the paper PDF; the fetch commands are recorded in `LOG.md`. Data status: original (the paper's data is itself synthetic). The shared data root is not used.

## Results Obtained and Comparison with the Paper

**Scope.** Paper-setting hyperparameters, synthetic data as in the paper, five seeds (0-4), complete sweeps. Mean ± sample standard deviation of test accuracy; the paper's values are single runs read from the paper. "Validation-selected" picks the epoch on the 500-state validation split, "final epoch" is the last epoch. Delta is the validation-selected mean minus the paper value; metric agreement is "agrees" when the absolute delta is at most the larger of 0.03 and one seed standard deviation, otherwise "differs". The table is generated from the sweeps' `summary.json` and the theory-check run.

| Paper item | Claim tested | Paper value | Reproduced value (validation-selected; final epoch) | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---|---:|---|---|---|---:|---|
| Figs. 6a, 7 purity, L1 | accuracy rises with L | 0.51 | 0.559 ± 0.019 (final epoch 0.504 ± 0.037) | +0.049 | differs | reproduced | Supported | 5 | final-epoch value agrees (delta -0.006); validation selection inflates accuracy where the model is near chance |
| Figs. 6a, 7 purity, L2 | accuracy rises with L | 0.61 | 0.638 ± 0.011 (final epoch 0.618 ± 0.015) | +0.028 | agrees | reproduced | Supported | 5 |  |
| Figs. 6a, 7 purity, L3 | accuracy rises with L | 0.95 | 0.900 ± 0.109 (final epoch 0.908 ± 0.104) | -0.050 | agrees | reproduced | Supported | 5 |  |
| Figs. 6a, 7 purity, L4 | accuracy rises with L | 0.98 | 0.956 ± 0.014 (final epoch 0.960 ± 0.013) | -0.024 | agrees | reproduced | Supported | 5 | L = 3 spread comes from one stalled seed (0.71); the other four average 0.95 |
| Figs. 6b, 8 Renyi-2 entropy, L1 | accuracy rises with L | 0.49 | 0.518 ± 0.028 (final epoch 0.484 ± 0.014) | +0.028 | agrees | reproduced | Supported | 5 |  |
| Figs. 6b, 8 Renyi-2 entropy, L2 | accuracy rises with L | 0.84 | 0.819 ± 0.018 (final epoch 0.821 ± 0.015) | -0.021 | agrees | reproduced | Supported | 5 |  |
| Figs. 6b, 8 Renyi-2 entropy, L3 | accuracy rises with L | 0.92 | 0.911 ± 0.022 (final epoch 0.913 ± 0.023) | -0.009 | agrees | reproduced | Supported | 5 |  |
| Figs. 6b, 8 Renyi-2 entropy, L4 | accuracy rises with L | 0.93 | 0.902 ± 0.017 (final epoch 0.906 ± 0.016) | -0.028 | agrees | reproduced | Supported | 5 | L = 4 not better than L = 3, as in the paper |
| Fig. 10 rule (a), L1 | L = 2 reaches high accuracy | 0.47 | 0.588 ± 0.084 (final epoch 0.486 ± 0.036) | +0.118 | differs | reproduced | Partially supported | 5 | final-epoch value agrees (delta +0.016); validation selection inflates accuracy where the model is near chance |
| Fig. 10 rule (a), L2 | L = 2 reaches high accuracy | 0.99 | 0.934 ± 0.027 (final epoch 0.928 ± 0.015) | -0.056 | differs | reproduced | Partially supported | 5 |  |
| Fig. 10 rule (b), L2 | L = 3 reaches high accuracy | 0.53 | 0.626 ± 0.039 (final epoch 0.533 ± 0.026) | +0.096 | differs | reproduced | Partially supported | 5 | final-epoch value agrees (delta +0.003); validation selection inflates accuracy where the model is near chance |
| Fig. 10 rule (b), L3 | L = 3 reaches high accuracy | 0.99 | 0.906 ± 0.020 (final epoch 0.885 ± 0.023) | -0.084 | differs | reproduced | Partially supported | 5 | ceiling 0.906 under MSE; BCE diagnostic reaches 0.946 at 1000 epochs |
| Fig. 5a polynomial fit, cos_L2 | restricted circuit fits degree-L polynomial | plot only | final MSE 1.0e-05 ± 1.6e-06 (degree-L least squares 9.6e-06) | n/a | reaches the optimum | fits match targets | Supported | 5 | paper shows plots only |
| Fig. 5a polynomial fit, lambda_L1 | restricted circuit fits degree-L polynomial | plot only | final MSE 3.4e-06 ± 7.5e-06 (degree-L least squares 8.2e-32) | n/a | reaches the optimum | fits match targets | Supported | 5 | paper shows plots only |
| Fig. 5a polynomial fit, quartic_L4 | restricted circuit fits degree-L polynomial | plot only | final MSE 1.1e-05 ± 2.4e-05 (degree-L least squares 1.1e-15) | n/a | reaches the optimum | fits match targets | Supported | 5 | paper shows plots only |
| Fig. 5b / Eq. (27) untrained circuit | error shrinks with Delta | plot only | max error 1.7e-05 (lambda, Delta = 0.01), 3.6e-04 (quartic, Delta = 0.01) | n/a | converges | converges as Delta shrinks | Supported | exact (no seeds) | exact simulation, 201-point grid |
| Eq. (26) weak-upload bound | error at most 6 sum t_j^2 / N_j | bound | largest error-to-bound ratio 0.32 up to 1280 uploads | n/a | holds | 1/N scaling reached | Supported (sampled instances) | exact (seeded instances) | not a proof |
| Obs. 1 / Fig. 7b, purity at L = 2 | L = 2 cannot compute purity; two copies globally can | impossibility | unexplained variance at best: L = 2 0.741, L = 3 0.0035; swap test 5.3e-12 | n/a | consistent | matches Fig. 7b (L = 2 near 0.61) | Supported (evidence, not proof) | 6 restarts | training-fit probe |

Every sweep is descriptive (accuracy as a function of the number of layers); no candidate is selected and no ranking is claimed. Completeness of each sweep, from its `summary.json` and the logging validator (all passed):

| Sweep | Successful / expected runs | Completeness | Directory under `outdir/` |
|---|---:|---|---|
| purity_depth | 20/20 | COMPLETE SWEEP | `sweep_purity_depth_20261106-111659` |
| purity_depth_plus_state | 20/20 | COMPLETE SWEEP | `sweep_purity_depth_plus_state_20261106-111659` |
| entanglement_entropy_depth | 20/20 | COMPLETE SWEEP | `sweep_entanglement_entropy_depth_20261106-111659` |
| bloch_abs_z_depth | 15/15 | COMPLETE SWEEP | `sweep_bloch_abs_z_depth_20261106-111659` |
| bloch_upper_middle_lower_depth | 15/15 | COMPLETE SWEEP | `sweep_bloch_upper_middle_lower_depth_20261106-111659` |
| polynomial_fitting | 15/15 | COMPLETE SWEEP | `sweep_polynomial_fitting_20261106-111659` |
| purity_regression_depth (diagnostic probe) | 18/18 | COMPLETE SWEEP | `sweep_purity_regression_depth_20261106-112802` |
| loss_swap_diagnostic (diagnostic) | 10/10 | COMPLETE SWEEP | `sweep_loss_swap_diagnostic_20261106-113148` |
| merlin_bloch_abs_z_depth (adaptation) | 15/15 | COMPLETE SWEEP | `sweep_merlin_bloch_abs_z_depth_20261106-114749` |
| merlin_bloch_upper_middle_lower_depth (adaptation) | 15/15 | COMPLETE SWEEP | `sweep_merlin_bloch_upper_middle_lower_depth_20261106-114749` |
| merlin_long_training_diagnostic (diagnostic) | 10/10 | COMPLETE SWEEP | `sweep_merlin_long_training_diagnostic_20261106-115124` |
| classical_purity_depth (control) | 20/20 | COMPLETE SWEEP | `sweep_classical_purity_depth_20261106-141700` |
| classical_entanglement_entropy_depth (control) | 20/20 | COMPLETE SWEEP | `sweep_classical_entanglement_entropy_depth_20261106-141700` |
| classical_bloch_abs_z_depth (control) | 15/15 | COMPLETE SWEEP | `sweep_classical_bloch_abs_z_depth_20261106-141700` |
| classical_bloch_upper_middle_lower_depth (control) | 15/15 | COMPLETE SWEEP | `sweep_classical_bloch_upper_middle_lower_depth_20261106-141700` |

The complete per-candidate tables (all three selection rules, parameter counts, seeds) are in `results/<sweep>_summary.md`, generated by `utils/report_sweep.py`. Differences between neighboring depths smaller than the seed spread are not resolved with five seeds (purity L = 3 versus 4, entanglement entropy L = 3 versus 4).

![Purity accuracy versus layers](results/accuracy_vs_layers_purity_depth.png)
![Entanglement-entropy accuracy versus layers](results/accuracy_vs_layers_entanglement_entropy_depth.png)
![Polynomial fits and Eq. (27) error](results/polynomial_fits_seed0.png)

**What reproduces.** The trend of every classification experiment: near chance at the shallowest depth and a sharp rise once L is large enough; entanglement entropy agrees with the paper within 0.03 at every depth; polynomial fitting and the Eq. (27) construction; the Eq. (26) bound; Observation 1 as evidence.

**What does not reproduce, and why.** The Bloch-sphere accuracies at the deepest depth are 0.93 (rule a) and 0.89-0.91 (rule b), about 0.06-0.08 below the paper's 0.99. This is a protocol difference, not an implementation error. With MSE against 0/1 labels and threshold 0.5, the best any degree-L output can do is 0.922 (rule a) and 0.906 (rule b), and the trained circuits sit at that ceiling, while the paper's own ideal functions classify perfectly but are not MSE minimizers. Swapping only the loss to binary cross-entropy (a diagnostic, not a paper setting) gives 0.977 ± 0.011 for rule (a) and 0.946 ± 0.014 for rule (b) after 1000 epochs; rule (b) was still improving, so how close it gets to 0.99 is unresolved. Purity at L = 3 averages 0.90 ± 0.11 because one of five seeds stalls at 0.71; the other four average 0.95, the paper's value.

**Reading caveats.** Near-chance rows differ between selection rules (for example 0.59 versus 0.49 for rule (a) at L = 1) because epoch selection exploits transient outputs around the fixed threshold; that is not learning. Use the validation-selected or final-epoch columns, not the test-selected rule, for any claim.

## Fair Baselines

**What the paper claims comparatively.** Only an internal comparison: accuracy rises with L, and the L = 2 model cannot compute purity although a global two-copy circuit can. It makes no classical-advantage claim; the trainability remark (Sec. 6) is speculative and untested here. The paper's own baseline (fewer copies, down to the single-copy model) is fair for that claim and is the reproduction above. Two controls were added under a protocol frozen before they ran (`LOG.md`, Phase 5 Comparison Plan).

**Classical control.** One hidden layer of `tanh` on the exact generalized-Bloch features `lambda_alpha = tr(rho W_alpha)` of each state, with a trainable-parameter count matched to the gate model at the same L, the same data, loss, optimizer (lr 0.01), epochs, threshold and seeds. No model of any kind is tuned. It is an oracle-feature context, not an advantage test: it sees the exact state description that a quantum-input model does not get as classical numbers.

**Swap-test control.** The exact density-matrix simulation of the two-copy swap test reproduces `tr(rho^2)` of 1000 Bloch-ball states with unexplained variance 5e-12 (three qubits, two copies), against 0.741 at best for re-uploading at L = 2 (two qubits) and 0.00346 at L = 3.

| Task | L | Re-uploading gate model | Classical control | MerLin adaptation | Paper |
|---|---:|---|---|---|---:|
| Purity | 2 | 0.638 ± 0.011 | 0.821 ± 0.127 | n/a | 0.61 |
| Purity | 4 | 0.956 ± 0.014 | 0.940 ± 0.020 | n/a | 0.98 |
| Entanglement entropy | 2 | 0.819 ± 0.018 | 0.886 ± 0.040 | n/a | 0.84 |
| Entanglement entropy | 4 | 0.902 ± 0.017 | 0.804 ± 0.017 | n/a | 0.93 |
| Bloch rule (a) | 2 | 0.934 ± 0.027 | 0.978 ± 0.016 | 0.882 ± 0.095 | 0.99 |
| Bloch rule (b) | 3 | 0.906 ± 0.020 | 0.981 ± 0.004 | 0.684 ± 0.023 | 0.99 |

Validation-selected test accuracy, five seeds (a subset of rows). The full table, with every depth, parameter counts, final-epoch accuracy, wall-clock and the commensurability status of each pair, is `results/comparison_summary.md` (generated by `utils/compare_systems.py`).

![Comparison of the gate model, the classical control and the MerLin adaptation](results/comparison_accuracy_vs_layers.png)

**Outcomes.** The exact-feature classical control beats or ties the gate model on 12 of 14 task-and-depth cells. On entanglement entropy at L = 3-4 the gate model is better, but that is the classical network overfitting (train accuracy 0.978, test 0.800 at L = 4, with 256 parameters and 12 irrelevant features) under a protocol with no tuning for any model; it is unresolved and not evidence of an advantage. **No quantum or photonic advantage is claimed or supported.** Training time per run on one CPU thread: classical 1.4-3.3 s, gate model 5.4-23.5 s, MerLin 10.8-36.9 s (simulation with different implementation maturity; not a speed claim). Not tested: tomography with finite copies, noise, other datasets.

## Photonic Assessment and MerLin Extension

**Status: `PARTIAL_MERLIN_TRANSLATION`.** This is an **adaptation** of the paper's method, not part of the reproduction. Reduced scope: pure single-qubit inputs, Bloch-sphere rules (a) and (b) only; exact simulation.

**Mapping.** Every qubit is one photon in two modes (dual rail). The signal photon meets one copy photon per layer through a trainable 4-mode MZI mesh (`CircuitBuilder.add_entangling_layer`), the signal rails move one rail pair along the chain after each layer, and copies are traced out by summing over their outcomes. L layers use L + 1 photons in 2(L + 1) modes. The circuit runs in `ComputationSpace.FOCK`; outcomes with one photon per rail pair are read without renormalizing. MerLin's `DUAL_RAIL` space renormalizes after postselection, which turns the output into a ratio of polynomials and loses the paper's degree-at-most-L structure; this was probed and is tested. The readout is `a * p1 + b * p0 + c` with trainable `a, b, c`.

**Preserved:** the sequential signal-with-copy structure, the output being a polynomial of degree at most L in the input state (tested to 1e-5), same data, loss, optimizer, epochs and threshold. **Not preserved:** the CPTP/collision-model picture and the universality argument (postselected linear optics is not trace-preserving), the single reused ancilla (photons and modes grow with L), the gate model's general unitaries (12 trainable phases per mesh against 64 parameters).

**Results** (final-epoch test accuracy, five seeds, same seeds and data as the gate-model sweeps; tolerance 0.05 fixed before the runs; source `results/merlin_adaptation_summary.md`):

| Rule | L | Photons / modes | MerLin | Gate model | Within 0.05 |
|---|---:|---|---|---|---|
| (a) | 1 | 2 / 4 | 0.490 ± 0.031 | 0.486 ± 0.036 | yes |
| (a) | 2 | 3 / 6 | 0.873 ± 0.085 | 0.928 ± 0.015 | no (-0.055) |
| (a) | 3 | 4 / 8 | 0.876 ± 0.129 | 0.931 ± 0.009 | no (-0.055) |
| (b) | 1 | 2 / 4 | 0.510 ± 0.031 | 0.510 ± 0.031 | yes |
| (b) | 2 | 3 / 6 | 0.521 ± 0.031 | 0.533 ± 0.026 | yes |
| (b) | 3 | 4 / 8 | 0.607 ± 0.088 | 0.885 ± 0.023 | no (-0.278) |

![MerLin adaptation versus the gate model](results/merlin_vs_gate_bloch.png)

Most rule (a) seeds reach exactly the gate model's loss; the misses are seeds that had not converged, and with 5000 epochs rule (a) at L = 2 reaches 0.929 ± 0.013 (gate model 0.928), so that shortfall is optimization speed. Rule (b) at L = 3 does not reproduce the jump at 1000 epochs; with 5000 epochs it reaches 0.827 ± 0.107, four of five seeds at the gate model's loss and one still improving, so expressivity versus optimization is **unresolved by the pre-declared criterion** and leans toward optimization. The postselection success probability averages 0.27-0.54 over the trained models (0.077 at random initialization for four photons). Not tested: purity and entanglement entropy (mixed and two-qubit inputs need many more photons), polynomial fitting, noise, loss, finite shots, hardware.

## Hardware-Aware Settings

All MerLin runs: computation space `FOCK` with dual-rail outcomes selected from the output (not renormalized); detector model ideal photon-number resolving, postselected on one photon per rail pair (equivalent to threshold detection on the postselected outcomes); input state: signal photon in rail 0 and copy photons in the dual-rail superposition of the sample (pure states only); encoding: amplitude (dual-rail `StateVector`), no phase-shifter encoding; measurement: `MeasurementStrategy.probs(FOCK)` with the signal rails read after summing over copy outcomes; postselection: one photon per rail pair of every qubit, success probability kept in the signal; simulator: MerLin 0.4.1 CPU analytic simulation, indistinguishable lossless photons, no noise; shots: not applicable (exact probabilities); gradients: exact autograd. Simulated only, no hardware execution.

| Rule | L | Photons | Modes | Wall-clock per run (1000 epochs) | Mean test success probability | Seeds |
|---|---:|---:|---:|---:|---:|---|
| (a) | 1 | 2 | 4 | 11 s | 0.515 | 0, 1, 2, 3, 4 |
| (a) | 2 | 3 | 6 | 14 s | 0.337 | 0, 1, 2, 3, 4 |
| (a) | 3 | 4 | 8 | 37 s | 0.389 | 0, 1, 2, 3, 4 |
| (b) | 1 | 2 | 4 | 11 s | 0.544 | 0, 1, 2, 3, 4 |
| (b) | 2 | 3 | 6 | 14 s | 0.301 | 0, 1, 2, 3, 4 |
| (b) | 3 | 4 | 8 | 37 s | 0.272 | 0, 1, 2, 3, 4 |

## Limitations

- One task family: the paper's own synthetic state ensembles; CPU only; exact simulation without shot noise, loss or source imperfection.
- Five seeds per candidate: standard deviations are themselves uncertain, and no significance test beyond the standard-deviation comparison was run.
- The classical control is untuned and unregularized and is an oracle-feature context; parameter matching is approximate and is only one possible capacity match. No tomography-plus-post-processing baseline.
- The MerLin adaptation covers only pure single-qubit inputs, is not trace-preserving, and optimizes more slowly than the gate model; rule (b) at L = 3 is unresolved.
- Theorem 2 (universality) and the appendix proofs were not re-derived; the Eq. (26), Eq. (27) and Observation 1 checks are numerical evidence on sampled instances.
- The code is uncommitted, so `run_status.json` records the parent commit with `dirty: true`; `LOG.md` records code fingerprints instead.

## Tests

```bash
cd papers/quantum_data_reuploading
pytest -q          # 101 tests
ruff check . && ruff format --check .
```

Tests expect the dedicated environment above. They verify the simulation against the paper's equations (the signal-qubit channel of Eq. 17, the restricted-layer Bloch update of Eqs. 1-4, the polynomial degree of the restricted circuit, the Eq. 26 and Eq. 27 constructions), the data generators, the runner and its artifacts, the CLI, the sweep coordinator, the MerLin model (including that the output is a degree-L polynomial and that photon and mode counts follow L), the classical control and the comparison logic.

## Citation and License

Please cite the paper:

```bibtex
@misc{cha2025reuploading,
  title  = {Re-uploading quantum data: a universal function approximator for quantum inputs},
  author = {Cha, Hyunho and Park, Daniel K. and Lee, Jungwoo},
  year   = {2025},
  eprint = {2509.18530},
  archivePrefix = {arXiv}
}
```

The paper is CC BY 4.0 and the authors' code is MIT. The code in this folder is released under the repository's MIT license (see the root `LICENSE` and `THIRD_PARTY_NOTICES.md`).
