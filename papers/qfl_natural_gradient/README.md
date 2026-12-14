# Federated Quantum Natural Gradient Descent for Quantum Federated Learning — Reproduction

**Status:** complete through the fair-comparison phase. The protocol is inferred and the results are preliminary (5 paired seeds). The paper's accuracy claim is **not reproduced**, its convergence and communication claims are **partially supported** (FQNGD beats SGD only), and a parameter-matched classical model matches every quantum result. The MerLin photonic adaptation (simulated, E1 only) shows FQNGD as the best quantum optimizer on the mesh: a 15-seed extension confirms its faster convergence and its accuracy lead over SGD and Adagrad (the lead over Adam is at the 0.5-point margin), but the matched classical MLP remains significantly more accurate (`results/extension_merlin_seeds.json`).

## Reference and Attribution

- **Paper:** Jun Qi, *Federated Quantum Natural Gradient Descent for Quantum Federated Learning*, arXiv:2209.00564v1, 15 Aug 2022 (quant-ph, cs.DC, cs.LG). The arXiv comment reads "published parts of book in Federated Learning". A third-party repository cites a later "ICASSP 2023" version, but only v1 was read. https://arxiv.org/abs/2209.00564
- **Original code:** none found. The paper has no code link, there is no Hugging Face paper page, and neither GitHub nor the author's public repositories contain FQNGD code (checked 2026-12-10). A third-party hybrid CNN-QNN FQNGD baseline (`Iman-Sharei/KIQFL`, MIT) was read for context only and not used.
- **Attribution:** this is an independent reimplementation; no code from the paper or the third-party repository is included. Cite the original paper when using these results.

## Original Paper

**Problem.** In quantum federated learning (QFL), K clients each hold a copy of a variational quantum circuit (VQC) and a server aggregates their updates. Communication is the bottleneck, so an optimizer that needs fewer global updates also needs less communication.

**Method.** FQNGD (Algorithm 1, Eq. 11). Each client computes a quantum natural gradient, the inverse of a block-diagonal approximation of the Fubini-Study metric applied to the loss gradient (Eqs. 6–10), and uploads it. The server takes the weighted sum, with weights N_k/N, and updates the global circuit. The VQC encodes each input x_i in [0,1] as RY(π/2·x_i)|0⟩, then applies layers of a CNOT cascade followed by trainable RX, RY and RZ rotations, and measures Z expectations (Fig. 2).

**Experiments.** MNIST digits {2,5} (11379 train, 1924 test) and {1,3,7} (19138 train, 3173 test), 6 equal clients, 200 global updates. FQNGD is compared with SGD, Adagrad and Adam (Fig. 5: training cost; Tables 1–2: accuracy).

**Claims.**
- **C1:** FQNGD converges faster, reaching a cost of about 0.05 in about 50 updates.
- **C2:** FQNGD is more accurate. Binary: 99.32 vs 98.48 (SGD), 98.81 (Adagrad), 98.87 (Adam). Ternary: 99.12 vs 97.86, 98.63, 98.71.
- **C3:** FQNGD therefore lowers communication cost. This is inferred in the paper, never measured.
- **C4:** a theoretical advantage over SGD-type methods. No derivation is given.
- **C5:** a privacy argument for uploading gradients.

The paper gives no qubit count, circuit depth, readout, loss, image preprocessing, learning rates, seeds or variance.

## Reproduction Scope, Claims, and Deviations

| Claim | Tested here | How |
|---|---|---|
| C1 convergence | yes (E1, E2) | training cost per update; updates to a cost target; paired over 5 seeds |
| C2 accuracy | yes (E1, E2) | final test accuracy, mean ± std, paired t-test and Wilcoxon |
| C3 communication | yes, derived (E1, E2) | bytes per round, rounds to target, hardware-equivalent circuit executions |
| C4 theory | no | no derivation to check |
| C5 privacy | no | out of scope |

What was run:
- **Gate-model reproduction (E1, E2):** equal-budget learning-rate tuning on a validation split, then 5 paired seeds per optimizer on the full training pool.
- **Controls (E1):**
  - a centralized run (1 client);
  - a parameter-matched classical MLP;
  - a classical accuracy ceiling on the same features;
  - a depth probe.
- **MerLin photonic adaptation (E1 only).**

Every choice the paper leaves open is inferred, so all results carry the label `inferred-protocol` (validity level V1 on data, with an inferred model). The table below lists each inferred choice.

| Item | Paper | This reproduction |
|---|---|---|
| Image to circuit input | not stated | 8 PCA components fitted on the training pool, min-max scaled to [0,1] with training bounds |
| Qubits, depth | not stated | 8 qubits, 4 layers, 96 angles |
| Entangler | CNOT cascade (Fig. 2) | open CNOT chain before each rotation block |
| Readout, loss | not stated | cross-entropy on logits 3.0·⟨Z_c⟩ of the first C qubits |
| g⁺ (Eq. 4/11 vs Eq. 6) | called both the metric and its pseudo-inverse | damped inverse (g + 10⁻³ I)⁻¹ of the batch-averaged block metric |
| Metric factor 1/4 | omitted | kept (exact Fubini-Study metric); learning-rate tuning absorbs it |
| Baseline optimizer state | not stated | held by the server and applied to the aggregated gradient (FedOpt style) |
| Learning rates | not stated | tuned per optimizer on a validation split, identical grid and budget |
| Seeds, variance | one number per cell | 5 paired seeds, mean ± std, paired tests |
| Gradient estimator | not stated | autograd through the simulation (same forward pass); parameter-shift cost reported separately |

## Project Layout

```text
papers/qfl_natural_gradient/
|-- README.md, INSIGHTS.md
|-- cli.json, requirements.txt, notebook.ipynb
|-- configs/            # defaults, e1/e2_original, e1_merlin, e1_classical, smoke_*, sweeps/*.json
|-- lib/                # data.py, vqc.py (gate VQC), vqc_merlin.py (photonic), classical.py,
|                       # federated.py (Algorithm 1), runner.py, experiment_logging.py
|-- utils/              # run_sweep.py, sweep_summary.py, make_final_plan.py,
|                       # plot_final_comparison.py, compare_fair.py, feature_ceiling.py,
|                       # merlin_api_check.py (MerLin API behaviour checks),
|                       # extension_seeds.py (15-seed MerLin extension analysis),
|                       # export_per_seed.py (writes results/per_seed_e1.csv for the notebook)
|-- tests/              # 29 tests: data, circuit, metric, MerLin QGT, classical control, CLI, smoke runs
|-- results/            # curated figures, statistics, selections, full sweep tables (results/sweeps/)
`-- outdir/             # raw runs and sweeps (disposable, git-ignored)
```

## Install and How to Run

```bash
# From the repository root
python -m venv .venv && source .venv/bin/activate
pip install -r papers/qfl_natural_gradient/requirements.txt
```

**Quick smoke runs** (seconds; these are plumbing checks, not results):

```bash
python implementation.py --paper qfl_natural_gradient --config configs/smoke_reduced.json --optimizer fqngd
python implementation.py --paper qfl_natural_gradient --config configs/smoke_merlin.json --optimizer fqngd
python implementation.py --paper qfl_natural_gradient --config configs/smoke_classical.json
```

**Single runs:**

```bash
python implementation.py --paper qfl_natural_gradient --config configs/e1_original.json --optimizer fqngd --lr 0.1 --seed 0
python implementation.py --paper qfl_natural_gradient --config configs/e2_original.json --optimizer adam --lr 0.3 --seed 0
python implementation.py --paper qfl_natural_gradient --config configs/e1_original.json --num-clients 1   # centralized control
```

**Full reproduction**, run from inside `papers/qfl_natural_gradient`. Each sweep writes `outdir/sweeps/<id>/` with `sweep.log`, `sweep_status.json`, a ledger and `summary.csv`. Run the sweeps one after another, because each final plan is built from its tuning sweep:

```bash
python utils/run_sweep.py configs/sweeps/tune_e1_lr.json && python utils/run_sweep.py configs/sweeps/tune_e1_lr_ext.json
python utils/make_final_plan.py e1 && python utils/run_sweep.py configs/sweeps/final_e1.json
python utils/run_sweep.py configs/sweeps/tune_e2_lr.json
python utils/make_final_plan.py e2 && python utils/run_sweep.py configs/sweeps/final_e2.json
python utils/plot_final_comparison.py outdir/sweeps/final_e1 e1 && python utils/plot_final_comparison.py outdir/sweeps/final_e2 e2
# MerLin adaptation (Phase 4)
python utils/run_sweep.py configs/sweeps/merlin_tune_e1_lr.json
python utils/make_final_plan.py merlin_e1 && python utils/run_sweep.py configs/sweeps/final_merlin_e1.json
python utils/plot_final_comparison.py outdir/sweeps/final_merlin_e1 merlin_e1
# Controls and fair comparison (Phase 5)
python utils/run_sweep.py configs/sweeps/classical_tune_e1_lr.json && python utils/run_sweep.py configs/sweeps/central_tune_e1_lr.json
python utils/make_final_plan.py classical_e1 && python utils/run_sweep.py configs/sweeps/final_classical_e1.json
python utils/make_final_plan.py central_e1 && python utils/run_sweep.py configs/sweeps/final_central_e1.json
python utils/compare_fair.py
# Extension: 10 more paired seeds (5-14) for the mesh and the classical MLP, then the pooled analysis
python utils/run_sweep.py configs/sweeps/ext_merlin_e1_seeds.json && python utils/run_sweep.py configs/sweeps/ext_classical_e1_seeds.json
python utils/extension_seeds.py
```

Every run writes `outdir/run_YYYYMMDD-HHMMSS/` (inside a sweep: `outdir/sweeps/<id>/runs/<candidate>/attempt1/run_*`). Each run directory holds:
- `config_snapshot.json`
- `run.log`
- `run_status.json`
- `metrics.json` (cost curve, evaluations, final metrics, steps to cost targets, resources, timing; plus a `photonic` block for MerLin)
- `final_parameters.pt`

Approximate cost on a 10-core Apple M5 CPU, with 4 workers and one thread each:
- E1 gate tuning: about 45 minutes.
- E2 gate tuning: about 90 minutes.
- MerLin tuning: about 90 minutes.
- Each final sweep: 12–25 minutes.
- Classical sweeps: about 1 minute.

## Configuration

`configs/defaults.json` is a short runnable default: E1, FQNGD, 8 qubits, 4 layers, but on 2000 training and 1000 test images and only 10 global updates, so it finishes in well under two minutes on a CPU. It is a plumbing check, not a result. Use the overlays below for the paper's full splits and 200 updates:
- `e1_original.json`, `e2_original.json`: the paper's two tasks.
- `e1_merlin.json`: the photonic backend, 8 modes and 4 photons.
- `e1_classical.json`: the MLP 8-9-2 control.
- `smoke_*.json`: tiny runs.
- `configs/sweeps/*.json`: every sweep plan, with its fixed values, grid, seeds, selection rule and workers. The `final_*.json` plans are generated by `utils/make_final_plan.py`.

Key settings:

| Key | Meaning |
|---|---|
| `model.backend` | `gate` (paper circuit), `merlin` (photonic adaptation), or `classical` (MLP control) |
| `training.optimizer` | `fqngd`, `sgd`, `adagrad` or `adam` (server-side) |
| `natural_gradient.metric_scale`, `damping` | metric prefactor (0.25 gate, 1.0 MerLin) and damping (10⁻³) |
| `natural_gradient.metric_batch_size` | MerLin only: seeded rows per client batch used for the metric (128) |
| `federated.num_clients` | 6 (paper); 1 gives the centralized control |
| `dataset.validation_fraction` | 0.1 during tuning, 0 in final runs |
| `dtype` | float32 for gate runs (float64 was checked: cost curves agree to 4·10⁻⁷), float64 for MerLin and classical runs |

The paper-specific CLI flags are `--optimizer`, `--lr`, `--steps`, `--num-clients` and `--validation-fraction`. The shared runtime adds `--config`, `--seed`, `--dtype`, `--device`, `--outdir` and `--log-level`. `cli.json` is the authoritative schema.

## Data

- **Source:** canonical MNIST, the original four IDX gzip archives with their MD5 checksums verified, in `data/qfl_natural_gradient/mnist/raw/`. Nothing is bundled in Git.
- **Acquisition** (from the repository root; the torchvision mirror of the canonical archives, with MD5 checks):

  ```bash
  D=data/qfl_natural_gradient/mnist/raw; mkdir -p "$D"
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
- **Overriding the location:** set `DATA_DIR` or pass `--data-root`.
- **Splits:** the full standard splits for the selected digits, which reproduce the paper's counts exactly (11379/1924 and 19138/3173). Tuning holds out 10 % of the training pool as validation; final runs train on the whole pool. Clients are an IID, equal-size, seeded split of the training pool.
- **Preprocessing (a deviation, because the paper is silent):** pixels / 255, then 8 PCA components fitted on the training pool. PCA uses `eigh` of the covariance, with each component's sign fixed so its largest loading is positive. Features are then min-max scaled to [0,1] with training bounds and clipped.
- **No fallback or synthetic data** was used.

## Results Obtained and Comparison with the Paper

All values are test accuracy in %, mean ± sample std over 5 paired seeds (0–4). Each optimizer runs at its own validation-selected learning rate, after 200 global updates with 6 IID clients. Label: **inferred-protocol, preliminary**. Paper values are single, untuned runs.

| Paper item | Claim tested | Paper value | Reproduced value (lr) | Delta (points) | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Table 1, SGD | C2 | 98.48 | 96.10 ± 0.73 (0.3) | −2.38 | no | — | — | 5 | train ≈ test: underfitting |
| Table 1, Adagrad | C2 | 98.81 | 96.19 ± 0.54 (3.0) | −2.62 | no | — | — | 5 | |
| Table 1, Adam | C2 | 98.87 | 96.68 ± 0.44 (1.0) | −2.19 | no | — | — | 5 | highest gate mean |
| Table 1, FQNGD | C2 | 99.32 | 96.22 ± 0.51 (0.1) | −3.10 | no | no: FQNGD is not the most accurate | **unsupported** | 5 | FQNGD − baselines: +0.11, +0.03, −0.47 points; paired p ≥ 0.14 |
| Table 2, SGD | C2 | 97.86 | 95.56 ± 0.29 (1.0) | −2.30 | no | — | — | 5 | |
| Table 2, Adagrad | C2 | 98.63 | 95.75 ± 0.21 (0.3) | −2.88 | no | — | — | 5 | |
| Table 2, Adam | C2 | 98.71 | 95.81 ± 0.19 (0.3) | −2.90 | no | — | — | 5 | |
| Table 2, FQNGD | C2 | 99.12 | 95.51 ± 0.52 (0.3) | −3.61 | no | no: FQNGD has the lowest mean | **unsupported** | 5 | FQNGD − baselines: −0.05, −0.24, −0.30 points; paired p ≥ 0.37 |
| Fig. 5a (binary) | C1 | cost ≈ 0.05 in ≈ 50 updates | no run reaches 0.1; median updates to cost 0.2: FQNGD 59, SGD 96, Adagrad 80, Adam 34 | n/a | no | partly: FQNGD beats SGD (p = 0.012), Adam beats FQNGD | **partially supported** | 5 | the starting cost differs (about 0.79 here vs about 1.12 in the paper) because of the inferred readout |
| Fig. 5b (ternary) | C1 | similar | no optimizer reaches 0.2; updates to 0.3: FQNGD 39, SGD 33, Adagrad 23, Adam 23 | n/a | no | no | **unsupported** on E2 | 5 | |
| Sec. 3.2.3 (inferred) | C3 | no number | 4608 B per round for every optimizer; FQNGD uses 204 vs 192 circuit executions per client-step | n/a | n/a | — | **partially supported** on E1 (fewer rounds than SGD only); unsupported on E2 | 5 | any saving comes only from fewer rounds |

Figures: `results/final_comparison_e1.png`, `results/final_comparison_e2.png`. Statistics: `results/statistics_e1.json`, `results/statistics_e2.json`.

**Gap diagnosis.** The reproduction falls 2.2–3.6 points short of the paper on every optimizer.
- **It is not overfitting:** train and test accuracy agree within 0.1 point.
- **The features are not the bottleneck:** on the same 8 features, a softmax regression reaches 96.10 % (E1) and 96.63 % (E2), and an MLP with 64 hidden units reaches 99.12 % and 98.58 % (`utils/feature_ceiling.py`). So the inferred circuit behaves like a near-linear model.
- **Depth helps a little:** depth 8 gives 97.37 ± 0.23 % with Adam on E1, and depth 16 gives 96.99 ± 1.41 % (`diag_e1_depth`, 3 seeds, learning rate not re-tuned, so indicative only).

The remaining gap is unresolved (failure classes F3 underspecification and F8 divergence). The likely sources are the unknown circuit size, readout and preprocessing.

### Sweep record

Every sweep is a **COMPLETE SWEEP**: all planned runs completed, and every run and sweep passed the logging validator. All 461 evidence run directories were also validated individually (238 from Phase 3, 223 from Phases 4–5), with training and evaluation events required.

The selection rule is the same in every tuning sweep:
- validation accuracy at the final update, maximized;
- mean over seeds 100–102;
- ties within 0.002, broken by the lowest mean validation cost.

The full candidate tables are in `results/sweeps/<id>_summary.csv`.

| Sweep | Purpose | Runs | Selected lr (tied candidates) |
|---|---|---:|---|
| `tune_e1_lr` + `tune_e1_lr_ext` | E1 gate tuning; lr 10.0 added by a recorded amendment because Adagrad's pick sat at the grid edge | 84 + 12 | fqngd 0.1 (0.03, 0.1); sgd 0.3; adagrad 3.0; adam 1.0 (0.3, 1.0); lr 10.0 diverges for all |
| `tune_e2_lr` | E2 gate tuning | 96 | fqngd 0.3; sgd 1.0; adagrad 0.3 (0.3, 1.0); adam 0.3 (0.3, 1.0) |
| `final_e1`, `final_e2` | gate final runs, seeds 0–4 | 20, 20 | — |
| `diag_e1_depth` | depth probe, Adam lr 0.3, seeds 0–2 | 6 | indicative only |
| `merlin_tune_e1_lr` | MerLin tuning | 84 | fqngd 0.3; sgd 0.1; adagrad 0.1; adam 0.1 (0.03, 0.1, 0.3) |
| `final_merlin_e1` | MerLin final runs | 20 | — |
| `classical_tune_e1_lr` | MLP control tuning | 63 | sgd 1.0; adagrad 0.3 (0.03, 0.1, 0.3); adam 0.1 |
| `central_tune_e1_lr` | centralized FQNGD tuning; the other optimizers reuse the federated lrs, since their problem is mathematically identical | 21 | fqngd 0.3 (0.03, 0.1, 0.3) |
| `final_classical_e1`, `final_central_e1` | control final runs | 15, 20 | — |
| `ext_merlin_e1_seeds`, `ext_classical_e1_seeds` | extension: seeds 5–14 at the already selected learning rates (no re-tuning), MerLin mesh and classical MLP | 40, 30 | — |

No selected lr sits at a grid edge after the E1 amendment. Where candidates tie, the numerical leader is not claimed to be superior.

## Fair Baselines

Scope: E1, 5 paired seeds, preliminary. The table and figure come from `utils/compare_fair.py`: `results/comparison_e1.csv`, `results/comparison_e1.json` and `results/fair_comparison_e1.png`.

**Baselines.**
- **The paper's baselines are reused.** SGD, Adagrad and Adam on the same circuit are fair for an optimizer claim, and they were re-run with equal-budget tuning (`FAIR_AND_REPRODUCED`).
- **Two controls declared in the Phase 1 plan were added:**
  - a **centralized** run with one client;
  - a **parameter-matched classical MLP** (8-9-2, tanh, 101 parameters), within 10 % of the gate circuit's 96 and the MerLin mesh's 112. It is trained through the same federated loop with the same data, features, 200 updates and tuning. FQNGD is not defined for it.

**Matching.** All systems share:
- the PCA-8 features, splits, IID partition and update budget;
- an equal learning-rate grid with validation selection;
- paired seeds.

| System | Optimizer (lr) | Parameters | Test accuracy (%) | Median updates to cost 0.2 |
|---|---|---:|---:|---:|
| Gate VQC, federated | fqngd (0.1) | 96 | 96.22 ± 0.51 | 59 |
| | sgd (0.3) | 96 | 96.10 ± 0.73 | 96 |
| | adagrad (3.0) | 96 | 96.19 ± 0.54 | 80 |
| | adam (1.0) | 96 | 96.68 ± 0.44 | 34 |
| Gate VQC, centralized control | fqngd (0.3) | 96 | 95.55 ± 1.39 | 28 |
| | sgd (0.3) | 96 | 96.10 ± 0.73 | 96 |
| | adagrad (3.0) | 96 | 96.34 ± 0.36 | 70 |
| | adam (1.0) | 96 | 96.89 ± 0.08 | 34 |
| MerLin mesh, federated (simulated adaptation) | fqngd (0.3) | 112 | 96.31 ± 0.47 | 25 |
| | sgd (0.1) | 112 | 93.52 ± 1.91 | never |
| | adagrad (0.1) | 112 | 95.60 ± 0.71 | 93 |
| | adam (0.1) | 112 | 95.77 ± 0.58 | 40 |
| Classical MLP 8-9-2 (control) | sgd (1.0) | 101 | 95.97 ± 0.05 | 54 |
| | adagrad (0.3) | 101 | 95.89 ± 0.04 | 46 |
| | adam (0.1) | 101 | 96.82 ± 0.21 | 22 |

Paper-reported values (gate VQC, untuned, one run; not comparable in absolute terms): SGD 98.48, Adagrad 98.81, Adam 98.87, FQNGD 99.32.

**Claim outcomes.** These follow rules frozen before the runs. An advantage needs more than 0.5 points of accuracy, or fewer updates, with a paired t-test p < 0.0167 (Bonferroni over the three baselines).

| Claim | Gate VQC (paper setting) | MerLin adaptation |
|---|---|---|
| C1 faster convergence | PARTIALLY SUPPORTED: faster than SGD only (p = 0.012); Adam is faster than FQNGD | PARTIALLY SUPPORTED: faster than SGD only (SGD never reaches cost 0.2) |
| C2 higher accuracy | UNSUPPORTED: all differences within 0.5 points | UNSUPPORTED at n = 5: the largest gap, +2.79 points vs SGD (p = 0.034), does not survive the correction (a 15-seed extension changes this for the mesh, see below) |
| C3 lower communication | PARTIALLY SUPPORTED: fewer rounds than SGD only; identical bytes per round; +6 % circuits per round | UNRESOLVED: the metric-circuit count is unavailable |

- **No quantum advantage.** No quantum system or optimizer beats the matched classical MLP trained with Adam (96.82 ± 0.21 %), which also reaches cost 0.2 fastest (22 updates).
- **Federation.**
  - Centralized and federated SGD agree to float32 rounding, as the math predicts.
  - Adagrad and Adam drift apart only because their large learning rates amplify rounding differences.
  - FQNGD genuinely changes, because the server averages per-client natural gradients rather than applying the global metric. Centralized FQNGD reaches cost 0.2 in 28 updates against 59 federated, with no accuracy gain.
- **Paper gap.** Every local system, the classical MLP included, sits 2–5 points below the paper's numbers. That points to the shared, inferred protocol rather than the quantum model. The cause remains unresolved.

## Photonic Assessment and MerLin Extension

**Status:** `PARTIAL_MERLIN_TRANSLATION`, with medium-high confidence. This is an **adaptation**, not a reproduction, and it ran on a simulator only. Scope: reduced, E1 only.

- **Role preserved.** The paper's contribution is the optimizer geometry. The federated protocol, the data, all four optimizers and the exact damped natural gradient are therefore kept, and the gate VQC is replaced by a photonic interferometer.
- **Mapping chosen (A):** an entangling mesh, then angle encoding (one phase per mode, scale π), then a second entangling mesh. It uses 8 modes, 4 photons and 112 trainable phases. The 70 unbunched outcomes are folded into 2 contiguous class groups, with logits = 3.0 × group probability. The FQNGD metric is the exact quantum geometric tensor, g_ij = Re[⟨∂_iψ|∂_jψ⟩ − ⟨∂_iψ|ψ⟩⟨ψ|∂_jψ⟩], from a forward-mode Jacobian of the output amplitudes. It is estimated on a seeded 128-row subsample per client batch, and it matches a finite-difference fidelity Hessian to 10⁻⁸.
- **Mappings rejected:**
  - **Dual-rail emulation of the gate circuit (B):** a dual-rail CNOT is a probabilistic, postselected gate.
  - **The paper's block-diagonal metric (C):** it has no counterpart for a phase mesh.
  - **Classically connected blocks with a trainable readout (D):** not needed for E1.
- **E2 excluded.** The unbunched output sizes, C(8,k) = 28, 56, 70 or 56, are not divisible by 3 classes. Completing E2 would need a trainable readout head and a new tuning sweep.
- **Preservation criterion (declared before the runs): not met.**
  - Each optimizer's mean should be within 1.0 point of the gate model's. SGD fails at −2.58 points; Adagrad (−0.58), Adam (−0.91) and FQNGD (+0.09) pass.
  - The FQNGD conclusion should match the gate model's, and it does not. The gate model shows no FQNGD advantage. The mesh shows a nominal one (+2.79 points vs SGD, +0.54 vs Adam, +0.71 vs Adagrad), but at n = 5 no difference survives multiple-comparison correction. The 15-seed extension below tests exactly this.
- **Code and configs:**
  - `lib/vqc_merlin.py`
  - `configs/e1_merlin.json`, `configs/smoke_merlin.json`
  - `configs/sweeps/merlin_tune_e1_lr.json`, `configs/sweeps/final_merlin_e1.json`
  - results: `results/statistics_merlin_e1.json`, `results/final_comparison_merlin_e1.png`, `results/merlin_e1_wallclock.json`

| Optimizer (lr) | MerLin test acc. (%) | Gate test acc. (%) | MerLin − gate | Median updates to cost 0.2 | Wall-clock per run |
|---|---:|---:|---:|---:|---:|
| SGD (0.1) | 93.52 ± 1.91 | 96.10 ± 0.73 | −2.58 | never | 148 s |
| Adagrad (0.1) | 95.60 ± 0.71 | 96.19 ± 0.54 | −0.58 | 93 | 148 s |
| Adam (0.1) | 95.77 ± 0.58 | 96.68 ± 0.44 | −0.91 | 40 | 148 s |
| FQNGD (0.3) | 96.31 ± 0.47 | 96.22 ± 0.51 | +0.09 | 25 | 592 s |

### Extension: 15 seeds for the photonic comparison

Why: at n = 5 the MerLin FQNGD edge was nominal and failed the frozen Bonferroni rule. The extension was declared before any extension run: 10 more paired seeds (5–14) for the mesh and for the classical MLP, at the learning rates already selected on validation. Both sweeps are COMPLETE (40/40 and 30/30) and passed the logging validator, and all 70 runs also passed it individually. The rules are the Phase 5 rules (more than 0.5 points, or fewer updates to cost 0.2, with paired t p < 0.0167). Label: **extension, advantage evidence, simulated, E1 only**; the Phase 4 and Phase 5 verdicts above stay as recorded. Statistics: `results/extension_merlin_seeds.json` (`utils/extension_seeds.py`). The pooled analysis includes seeds 0–4, which prompted the extension, so seeds 5–14 alone are the held-out replication.

| MerLin FQNGD minus | Pooled, n = 15: accuracy (points), paired t p | Held-out, seeds 5–14: accuracy, p | Convergence (updates to cost 0.2) |
|---|---|---|---|
| SGD | +2.91, p < 1e-4 (supported) | +2.98, p = 0.0001 (supported) | 15/15 FQNGD seeds reach it, no SGD seed does (supported) |
| Adagrad | +0.65, p = 0.0017 (supported) | +0.62, p = 0.013 (supported) | not evaluable: 13/15 Adagrad seeds reach it |
| Adam | +0.51, p = 0.0010 (supported, only 0.01 above the margin) | +0.49, p = 0.016 (not supported: below the margin) | −13.6 updates, p = 0.0001 (supported); held-out −12.8, p = 0.0014 |
| Classical MLP with Adam | −0.59, p = 0.0016 (classical ahead) | −0.63, p = 0.015 | +4.9 updates, p = 0.093 (not significant) |

- **On the mesh, FQNGD is a genuinely better quantum optimizer than the tuned baselines:** clearly faster than Adam and more accurate than SGD and Adagrad. Its accuracy edge over Adam sits at the margin, and in the held-out seeds alone it is just below it.
- **It does not beat the matched classical control.** The 101-parameter MLP with Adam is significantly more accurate (+0.59 points at n = 15) and converges about as fast, and FQNGD costs about 4× more compute per run in simulation. No quantum advantage is claimed.
- This is a statement about the photonic mesh only. On the gate circuit (5 seeds, the paper's setting) FQNGD shows no accuracy advantage, so the optimizer ranking does not transfer between circuit families.

## Hardware-Aware Settings

These settings apply to all 104 MerLin runs (84 tuning, 20 final).

| Field | Value |
|---|---|
| Computation space | `ComputationSpace.UNBUNCHED` |
| Detector model | threshold detection (unbunched outcomes) |
| Photon number / modes | 4 photons, 8 modes |
| Input state | [1,0,1,0,1,0,1,0] |
| Encoding | angle encoding, one phase per mode, scale π, features in [0,1] |
| Measurement strategy | `MeasurementStrategy.amplitudes(UNBUNCHED)`; probabilities folded into class groups |
| Postselection | none |
| Simulator or QPU | MerLin analytic CPU simulator: `merlinquantum` 0.4.2 (module reports 0.4.1), Perceval 1.3.1, float64. **Not hardware validation.** |
| Shot count | n/a (analytic probabilities) |
| Gradients | exact (autograd); metric is the exact QGT on a 128-row subsample |
| Wall-clock | FQNGD 592 s per run (501–629 s), other optimizers 148 s; CPU, 4 parallel workers, one thread each |
| Seeds | tuning 100–102; final 0–4 (paired with the gate runs) |
| Scaling limits | QGT cost grows with parameters × outcomes; the outcome space grows as C(modes, photons) |
| Hardware cost not reported | the metric-circuit count of the QGT on hardware is unavailable (recorded as null, not zero); gradients would need 2 × 112 parameter-shift evaluations per client-step |

## Limitations

- **Inferred protocol (F3):** the circuit size, readout, loss, preprocessing and learning rates are all inferred. Absolute accuracies are not comparable with the paper's, and the 2–5 point gap is unexplained (F8).
- **Statistics:** n = 5 seeds. With three comparisons, only large effects can pass the frozen rule; the Wilcoxon test cannot reach p < 0.05 at n = 5.
- **Paper baselines:** the paper's baselines were untuned single runs. This reproduction tunes every optimizer with an equal budget, which is fairer but differs from the paper.
- **Scope of extra work:** the controls and the MerLin adaptation cover E1 only. The MerLin results are simulator-only, and E2 needs a trainable photonic readout. The classical control is one architecture at one capacity point.
- **Wall-clock:** these are CPU simulation costs, not hardware latencies. One centralized run per optimizer overlapped a host sleep and was excluded from its timing mean only.
- **Untested claims:** C4 (theory) and C5 (privacy).

## Notebook

`notebook.ipynb` walks through the claim, protocol, mathematics, four known-answer checks, a live reduced run (about 40 s on a CPU), the headline result, the fair-baseline comparison, controls, robustness and the photonic extension, and ends with a claim-level verdict. It runs from this folder with the repository environment and needs the MNIST archives in `data/qfl_natural_gradient/mnist/raw/` (see Data). The live cell trains on 1200 images for 60 updates and is **not** a reproduction; every headline number is loaded from durable records (`results/per_seed_e1.csv`, `statistics_e2.json`, `comparison_e1.json`, `extension_merlin_seeds.json`, `results/sweeps/*_summary.csv`). Regenerate the per-seed table with `python utils/export_per_seed.py` (it needs the raw `outdir/sweeps/`).

## Tests

```bash
cd papers/qfl_natural_gradient
pytest -q          # 29 tests
```

The suite covers:
- data splits and counts;
- the Eq. 1 encoding;
- the CNOT chain;
- the block metric of Eqs. 6–10 against the exact Fubini-Study metric (10⁻¹⁰);
- the damped natural-gradient solve;
- autograd against finite differences;
- MerLin shapes, the UNBUNCHED space, the two-photon requirement, gradient flow, the QGT against the finite-difference fidelity Hessian (< 10⁻⁶), and seeded subsampling;
- the classical control's parameter count, gradient flow, seeding, the federated = centralized gradient identity, and the rejection of FQNGD;
- the CLI;
- tiny end-to-end runs of all three backends, checked with the logging validator's required events.

## Citation and License

```bibtex
@article{qi2022fqngd,
  title   = {Federated Quantum Natural Gradient Descent for Quantum Federated Learning},
  author  = {Qi, Jun},
  journal = {arXiv preprint arXiv:2209.00564},
  year    = {2022}
}
```

The reproduction code follows the repository license. MNIST is used for research under its original terms.
