# Distributed Quantum Learning with co-Management in a Multi-tenant Quantum System - Reproduction

Status: experiments, MerLin adaptation (partial), fair comparison, documentation and notebook done; `notebook.ipynb` walks through the claims and their evidence in about a minute on a laptop CPU.

## Reference and Attribution

- Paper: "Distributed Quantum Learning with co-Management in a Multi-tenant Quantum System" (IEEE BigData 2023)
- Authors: Anthony D'Onofrio Jr., Amir Hossain, Lesther Santana, Naseem Machlovi, Samuel Stein, Jinwei Liu, Ang Li, Ying Mao
- arXiv: [2312.08158](https://arxiv.org/abs/2312.08158) (v1, 13 Dec 2023; cs.DC)
- Original repository: none linked by the paper. The paper adopts its circuits from the open-source QuClassi code (Stein et al., "QuClassi: A hybrid deep neural network architecture based on quantum state fidelity", MLSys 2022) and gives no URL for it.

## Original Paper

DQuLearn trains a hybrid quantum-classical classifier on several small quantum machines instead of one large one. Its workload is QuClassi, a classifier based on quantum-state fidelity; parameter-shift gradients turn each training epoch into a bank of independent circuits. A co-Manager sends each circuit to a registered worker that has more free qubits than the circuit needs and the lowest classical resource usage. The paper reports accuracy on four MNIST digit pairs, the runtime of one epoch with 1, 2 and 4 workers, and the gain from serving four clients at once (multi-tenancy), with simulators as workers.

## Reproduction Scope and Deviations

This reproduction runs the paper's QuClassi workload (ported from QuClassi's released code to Qiskit 2.x) through a local co-Manager (Algorithm 2) and worker processes reached over RPyC, on one laptop CPU, in simulation.

| Paper item | Reproduced | Deviation |
|---|---|---|
| Accuracy on four MNIST digit pairs (Sec. IV-B) | Yes, 3 seeds | QuClassi's released preprocessing (random 1,000-image subsample, 4 PCA features on 5 qubits), since the paper does not describe its classical front end; learning rate chosen on the validation split of seed 0 |
| Epoch time with 1, 2 and 4 workers (Fig. 5) | Yes, 5 and 7 qubits, 3 repetitions | Worker processes on one laptop instead of Google Cloud VMs |
| Multi-tenancy (Fig. 6) | Yes, 3 seeds | Same machine; the two ambiguous settings (circuits per worker at once, 7-qubit job sizes) run both ways |
| IBM-Q runs (Figs. 3–4) | No | The IBM-Q cloud simulators were retired in May 2024 |

Added, not in the paper: a logistic regression on the same features, a plain process pool, batched execution in one process, round-robin assignment, a gap diagnosis, and a partial MerLin adaptation (below).

## How to Run

### Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Command-line interface

Main entry point: the repo-level `implementation.py`. The CLI is entirely described in `cli.json`, so updating/adding arguments does not require editing Python code.

```bash
# From inside papers/DQuLearn
python ../../implementation.py --help

# From the repo root
python implementation.py --paper DQuLearn --help
```

Main flags (see `cli.json` for the authoritative list): `--config PATH`, `--seed INT`, `--qubits`, `--layers`, `--workers`, `--worker-qubits`, `--backend` (`manager`, `pool`, `batched`, `local`), `--mode` (multi-tenant: `multi`, `single`, `sequential`), `--policy` (`least_cpu`, `round_robin`), `--compile-mode`, `--cpu-slots`, `--pair`, `--lr`, `--epochs`, `--update-rule`, `--shift-schedule`, `--circuits-per-epoch`, `--exact`, the diagnostic `--latency-seconds` (a fixed wait per circuit on each worker), and for the MerLin adaptation `--workload` (`qiskit`, `merlin`) and `--gradient-rule` (`two_point`, `exact_shift`). The device must be `cpu`.

Example runs, from the repository root:

```bash
# Smoke run (defaults): one 80-circuit epoch through the co-Manager and 2 workers
python implementation.py --paper DQuLearn

# Worker scaling at the paper's circuit count (Fig. 5): 4 workers, 2 layers
python implementation.py --paper DQuLearn --config configs/worker_scaling_original.json --workers 4 --layers 2

# Multi-tenant (Fig. 6): four concurrent clients on workers of 5, 10, 15 and 20 qubits
python implementation.py --paper DQuLearn --config configs/multi_tenant_original.json

# Accuracy on a digit pair (Sec. IV-B), 2 workers, exact probabilities
python implementation.py --paper DQuLearn --config configs/accuracy_original.json --pair 3,8
```

From inside `papers/DQuLearn`, use `python ../../implementation.py` with the same flags.

The script saves a snapshot of the resolved config alongside results and logs.

### Reproduce the results

Each experiment is a sweep of repeated runs described by a spec in `utils/sweep_specs/`: `worker_scaling_5q`, `worker_scaling_7q`, `multi_tenant`, `multi_tenant_variants_rerun`, `multi_tenant_latency`, `accuracy_lr_selection`, `accuracy_final` (written after the learning-rate selection), `accuracy_parity`, `accuracy_shots`, `accuracy_diagnostics`, `accuracy_feature_ceiling`, and for the MerLin adaptation `photonic_accuracy_lr_selection`, `photonic_accuracy_final` (written after the learning-rate selection), `photonic_accuracy_parity`. From the repository root:

```bash
# One sweep, written to papers/DQuLearn/outdir/sweep_<id>/; --validator takes the experiment-logging validate_logging.py
python papers/DQuLearn/utils/run_sweep.py papers/DQuLearn/utils/sweep_specs/worker_scaling_5q.json --validator <path to validate_logging.py>

# Result tables and figures in results/
python papers/DQuLearn/utils/build_results.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results
python papers/DQuLearn/utils/plot_worker_scaling.py --sweep papers/DQuLearn/outdir/sweep_worker_scaling_5q
python papers/DQuLearn/utils/plot_multi_tenant.py --sweep papers/DQuLearn/outdir/sweep_multi_tenant
python papers/DQuLearn/utils/plot_accuracy.py --sweep papers/DQuLearn/outdir/sweep_accuracy_final

# Gap diagnosis
python papers/DQuLearn/utils/diagnose_accuracy_gap.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results
python papers/DQuLearn/utils/diagnose_runtime_gaps.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results

# MerLin adaptation table
python papers/DQuLearn/utils/build_photonic_results.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results

# Fair comparison table
python papers/DQuLearn/utils/build_comparison.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results

# Full candidate table of every sweep in results/sweeps/
for d in papers/DQuLearn/outdir/sweep_*; do cp "$d/sweep_summary.md" "papers/DQuLearn/results/sweeps/${d##*/sweep_}.md"; done
```

Runtime sweeps measure wall-clock time: run them one at a time, on a machine that stays otherwise idle and awake (on a laptop, keep the lid open).

### Data

The paper uses MNIST and links its original page, which no longer serves the files. This reproduction uses the copy that QuClassi's released code loads (`tf.keras.datasets.mnist.load_data()`): the full training (60,000 images) and test (10,000 images) splits, identical to the original MNIST files and in the same order (checked against torchvision's copies). MNIST is copyright Yann LeCun and Corinna Cortes, under the CC BY-SA 3.0 licence (as stated in the Keras loader). Download it from the repository root (11.5 MB, git-ignored):

```bash
mkdir -p data/DQuLearn/MNIST
curl -fsSL -o data/DQuLearn/MNIST/mnist.npz https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
shasum -a 256 data/DQuLearn/MNIST/mnist.npz  # expect 731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1
```

### Data location and shared code

- The shared data root defaults to the repository's `data/` folder; each paper is scoped to a subfolder named after the paper, here `data/DQuLearn/`. The runner resolves this via `runtime_lib.data_paths.paper_data_dir`, so you usually just pass `--paper` or set `dataset.root` to `null` and downloads land in the right place.
- Override the base root with `DATA_DIR=/abs/path` or `--data-root /abs/path` when calling `implementation.py`; the paper subfolder is appended automatically.
- Reusable helpers can live under `papers/shared/`; import them from the paper code to avoid duplication.

### Output directory and generated files

At each run, a timestamped folder is created under the base `outdir` (default: `outdir`):

```
outdir/run_YYYYMMDD-HHMMSS/
├── config_snapshot.json   # Resolved configuration used for the run
├── run.log                # Lifecycle, progress and evaluation events
├── run_status.json        # Run status, code and data identity, evidence hashes
├── metrics.json           # Structured results
└── worker-<i>.log         # One log per worker process (manager backend)
```

Notes:
- Change the base output directory with `--outdir` or in `configs/defaults.json` (key `outdir`).
- `outdir/` is ignored by Git (repository `.gitignore`).

## Configuration

Place configuration files in `configs/`.

- `defaults.json`: a lightweight smoke run; every named config overlays it. Named configs: `worker_scaling_original.json` and its `_pool_baseline` and `_batched_baseline` variants; `multi_tenant_original.json`, `multi_tenant_single_tenant.json`, `multi_tenant_sequential_jobs.json`, `multi_tenant_round_robin.json`, `multi_tenant_fig6_job_sizes.json` and the diagnostic `multi_tenant_latency_bound.json`; `accuracy_original.json`, `accuracy_quclassi_reference.json`, `accuracy_classical.json`, `accuracy_shots.json`; smoke sizes `multi_tenant_reduced.json` and `accuracy_reduced.json`; for the MerLin adaptation `photonic_accuracy_original.json`, `photonic_accuracy_quclassi_reference.json` and `photonic_accuracy_exact_shift.json`. Each file's `description` says what it runs.
- `cli.json` declares the CLI arguments, their types, and the config keys they mutate.
- The shared runtime automatically loads `configs/defaults.json`, `cli.json`, and calls `lib/runner.py::train_and_evaluate`, so keep that entry point in every project.
- Any config value named `dtype` is normalized into a `(label, torch.dtype)` pair at runtime via `runtime_lib.dtypes`, so you can inspect both the requested string and the resolved `torch.dtype` without duplicating conversion logic.
- Keys typically include: dataset, model, training, evaluation, logging.
- Precision control: add a top-level `"dtype"` entry (mirrors `"seed"`) to force the entire pipeline (datasets + models) to run in a specific torch dtype; individual models may still expose a `model.dtype` override if required.

**Placeholder guard:** If any config value still contains a `<<...>>` placeholder (e.g., `"teacher_path": "<<TEACHER_PATH>>"`), the shared runner aborts early with a clear error. Replace these placeholders with real paths/values before launching a run.

## Results and Analysis

Scope labels:
- Runtime results are **partial**: worker processes on one laptop instead of IBM-Q or Google Cloud VMs, at the paper's circuit counts (except the latency diagnostic, at one tenth of Fig. 6's job sizes), 3 repetitions.
- Accuracy results are **partial**: QuClassi's released preprocessing (a random 1,000-image subsample, 4 PCA features on 5 qubits), learning rate 0.01 chosen on the validation split of seed 0 alone (34–42 images per pair), 3 seeds.
- The 10,000-shot accuracy run is **preliminary**: one pair, one seed.

Paper values come from its text, or from bars measured on its rendered figures ("bars"). The full tables are in `results/`, built from the sweeps by the commands under "Reproduce the results".

Every sweep's complete candidate table (all candidates, run counts, completeness label, selection rule) is in `results/sweeps/`. The learning-rate selection picked 0.01 for every training rule, qubit and photonic. `multi_tenant_variants` is a partial sweep, stopped by a system sleep and replaced by `multi_tenant_variants_rerun`; no result is drawn from it.

### Worker scaling (Sec. IV-C2, Fig. 5)

![Epoch time saved by 4 workers, and epoch time by execution path](results/worker_scaling.png)

Epoch time saved by 4 workers instead of 1, 5 qubits (95% interval over 3 repetitions):

| Layers | This reproduction | Paper (Google Cloud, text) |
|---|---|---|
| 1 | 67.9% [56.6, 79.3] | 27.1% |
| 2 | 70.8% [69.7, 72.0] | 37.3% |
| 3 | 69.4% [60.8, 78.0] | 43.2% |

- The trend is reproduced (more workers, shorter epochs; 69.6–71.3% at 7 qubits), the magnitude is not: ours is close to the ideal 75%. The paper's own numbers imply about 0.17 s per circuit that did not run in parallel, against about 2 ms here (`results/runtime_gaps.md`): a difference of execution environment, not of method.
- Against a plain process pool with the same workers, the DQuLearn manager's epoch time differs by at most 6.2% in eight of nine cells, in both directions; the ninth (4 workers, 1 layer) is too noisy to tell (ratio 1.16 [0.59, 1.72]). Running each circuit bank as one simulator job in a single process is 39–50% faster than the manager with 4 workers (5 and 7 qubits).
- Rebuilding the compiler for every circuit, as QuClassi's code does through `qiskit.execute`, dominates the epoch: building it once per worker shortens the 1-worker epoch 8–12×.
- The paper's IBM-Q runs (Figs. 3–4) cannot be repeated, since the IBM-Q cloud simulators were retired in May 2024, and the paper gives no 7-qubit values for its Google Cloud setting.

### Multi-tenancy (Sec. IV-C2, Fig. 6)

![Completion time of each job, and its change under multi-tenancy](results/multi_tenant.png)

Change in each job's completion time, multi- vs single-tenant (95% interval, 3 seeds):

| Job | This reproduction | Paper, text | Paper, bars |
|---|---|---|---|
| 5Q/1L | −37.0% [−61.5, −12.4] | −68.7% | −75.0% |
| 5Q/2L | −22.9% [−46.7, +0.9] | — | 0.0% |
| 7Q/1L | +33.8% [+22.8, +44.7] | — | −1.6% |
| 7Q/2L | +25.1% [+15.9, +34.4] | −8.2% | −18.2% |

- On this machine multi-tenancy reorders the work instead of adding capacity: the 5-qubit jobs finish earlier, the 7-qubit jobs later, and the last job ends 19.2% later [10.7, 27.7]. The 5Q/1L job still finishes earlier and both 7-qubit jobs later in a rerun on another day (7-qubit delays of +13% to +18%) and under two readings of the paper's ambiguities: up to four circuits at once per worker, and 7-qubit jobs sized as in Fig. 6. With four circuits per worker, 5Q/2L finishes later instead (+13.1% [−0.6, +26.7]); the last job ends later on average in every case, by an interval that includes no change in the rerun (+8.0% [−0.2, +16.2]) (`results/multi_tenant.md`).
- The paper's workers spent 9–28 times longer per circuit than ours, which suggests they mostly waited rather than computed (our inference). A diagnostic with 0.3 s of emulated latency per circuit, run with jobs at one tenth of Fig. 6's sizes, gives a 5Q/1L job that finishes 73.7% earlier and runs 3.8 times more circuits per second: close to the paper's full-size headline values. Every other job also finishes earlier, by more than in the paper. The test of this explanation, fixed before the run, was not met because its compute-only control was too noisy, so the explanation stays a hypothesis (`results/runtime_gaps.md`).

### Accuracy (Sec. IV-B)

![Test accuracy per digit pair](results/accuracy.png)

Test accuracy (%), mean ± std over 3 seeds:

| Pair | DQuLearn training, 2 workers | QuClassi training, one process | Logistic regression, same 4 features | Paper (DQuLearn) | QuClassi paper (Fig. 9, bars) |
|---|---|---|---|---|---|
| 3/9 | 95.2 ± 0.7 | 94.9 ± 0.7 | 95.8 ± 0.4 | 97.5 | 97.6 |
| 3/8 | 72.6 ± 0.9 | 72.1 ± 1.2 | 75.3 ± 1.1 | 96.2 | 87.0 |
| 3/6 | 95.8 ± 0.1 | 95.8 ± 0.1 | 95.1 ± 0.2 | 98.1 | 97.6 |
| 1/5 | 93.7 ± 0.7 | 93.9 ± 0.5 | 95.0 ± 2.9 | 98.6 | 96.8 |

- Parity is reproduced. Distributed training (DQuLearn's update, 2 workers) and non-distributed training (QuClassi's update, one process) differ by at most 0.54 points on every pair. With exact probabilities, local, 1-worker and 2-worker training give bit-identical parameters (pair 3/6, seed 0; a unit test checks the same on a small random problem). With 10,000 shots (3/6, one seed, preliminary), test accuracy moves by 0.2 points.
- Accuracy is 2.3–4.9 points below the paper on three pairs, and 23.6 points below on 3/8. The 4 PCA features of QuClassi's code cap both classifiers tested, logistic regression and the quantum model, near 75% on 3/8. With more features both improve: logistic regression reaches 92–93% with 16–64 features, and the quantum model gains 5.2 points with 6 features (7 qubits; pair 3/8, 3 seeds, learning rate not re-tuned). The paper's unspecified classical front end presumably gives it richer inputs (`results/accuracy_gap.md`).

## MerLin Adaptation

Status: **partial MerLin translation**, simulation only. The workload is translated, and the runtime claims are not: a simulator's wall-clock on a laptop says nothing about photonic hardware.

Confidence: high that distribution leaves photonic training unchanged (identical runs and a unit test); medium for the photonic accuracies (3 seeds with a large spread, learning rate chosen on one seed); low on why some initializations fail, which is not identified.

Each of QuClassi's two data qubits becomes one photon in two modes (2 photons, 4 modes). A beam splitter, a phase 2·asin√x₁, a beam splitter and a phase 2·asin√x₂ prepare data states with the same overlaps as QuClassi's qubit states (checked by a test). A trainable 12-phase interferometer sets each class state. The fidelity is the probability of detecting the input state |1,0,1,0⟩ after the encoding and the interferometer, which threshold detectors measure without postselection. The co-Manager and the workers are unchanged; a worker evaluates a MerLin layer instead of a Qiskit circuit (`lib/photonic_merlin.py`).

Test accuracy (%), mean ± std over 3 seeds, learning rate 0.01 chosen on the validation split of seed 0:

| Pair | Photonic, DQuLearn rule, 2 workers | Photonic, QuClassi rule, one process | Photonic, exact shift, 2 workers | Qubit model, DQuLearn rule |
|---|---|---|---|---|
| 3/9 | 82.8 ± 22.1 | 86.9 ± 8.9 | 81.1 ± 25.0 | 95.2 ± 0.7 |
| 3/8 | 66.0 ± 12.1 | 60.9 ± 11.5 | 65.9 ± 12.2 | 72.6 ± 0.9 |
| 3/6 | 89.1 ± 11.5 | 81.7 ± 21.3 | 90.9 ± 8.5 | 95.8 ± 0.1 |
| 1/5 | 89.9 ± 6.1 | 63.6 ± 22.5 | 83.0 ± 18.3 | 93.7 ± 0.7 |

- Distribution still changes nothing: local, 1-worker and 2-worker training give identical parameters (pair 3/6, seed 0).
- The photonic model trains less reliably than the qubit model. With DQuLearn's rule, one initialization in three stays low on every pair, and both its training and test accuracy are low; the other two reach the qubit model's accuracy. With QuClassi's rule, 6 runs in 12 stay below 80%. The parity test fixed before the runs (at most 2 points between the two update rules) is therefore not met (gaps from −4 to +26 points); the cause is not identified.
- With 2 photons, Algorithm 1's two-point shift (±π/2) does not give the gradient, because a phase enters the fidelity with frequencies up to 2. The exact rule needs 4 shifted circuits per phase plus one per sample: 49 circuits per sample instead of 24, for the same accuracy here.
- Hardware-aware settings: FOCK computation space, threshold detection, 2 photons, 4 modes, input |1,0,1,0⟩, dual-rail angle encoding, probability of the input state, no postselection, MerLin CPU simulator with exact probabilities (no shots), seeds 0–2, 26–63 s per run. No loss or noise (`results/photonic_accuracy.md`).

## Fair Comparison

The paper's own references (non-distributed training, 1 worker, single-tenant mode) are the right controls for its claims; this reproduction added a classical model on the same features, a plain process pool, batched execution in one process and round-robin assignment. No new run was needed: every comparison reads the runs above, under one rule fixed beforehand (a paired ratio differs when it is more than two standard deviations from 1). Full tables: `results/comparison.md`.

| Claim | Outcome | Why |
|---|---|---|
| Accuracy kept with 2 workers | Partially supported | Parity holds (within 0.54 points; distributed training is bit-identical to local), but not the paper's accuracy levels; logistic regression on the same 4 features is within 2.7 points of the quantum model |
| More workers shorten the epoch | Partially supported | Trend reproduced at 5 and 7 qubits; the co-Manager costs no consistent time against a plain process pool, but one process running each sample's circuits as a batch is 39–50% faster than the manager with 4 workers |
| Multi-tenancy shortens concurrent jobs | Partially supported | The smallest job finishes 37–44% earlier, but the 7-qubit jobs finish later and the last job ends later; the least-CPU assignment rule does no better than round-robin |

No quantum or photonic advantage is claimed: the paper claims none over classical models, and none of these comparisons shows one.

## Limitations

- Runtime claims were tested on one laptop, not the paper's cloud machines; their magnitudes depend on the execution environment.
- Accuracy uses QuClassi's 4-feature preprocessing, which caps it below the paper's levels.
- The learning rate was chosen on one seed's small validation split (34–42 images per pair).
- The latency explanation of the multi-tenant gap is a hypothesis: its test, fixed before the run, was not met.
- MerLin adaptation: simulation only, no loss or noise, runtime claims not translated; photonic training fails on some initializations, for a cause not identified.

## Reproducibility Notes

Library versions are pinned in `requirements.txt`. `--seed` sets the subsample, the validation split, the initial parameters and every circuit's simulator seed, so a circuit gives the same counts on any worker.

## Testing

Run tests from inside the `papers/DQuLearn/` directory:

```bash
cd papers/DQuLearn
pytest -q
```

Notes:
- Tests are scoped to this paper folder and expect the current working directory to be `DQuLearn/`.
- The tests check the circuits against QuClassi's layout and an independent fidelity computation, the co-Manager rules of Algorithm 2, the training updates, the data loader, that training through two worker processes is identical to local training, and that a worker's emulated latency overlaps only when circuits share the worker. For the MerLin adaptation, they check MerLin's probability against an independent permanent computation, that the photonic data states have QuClassi's overlaps, that the exact shift rule gives the autograd gradient while the two-point rule does not, and that photonic training through two worker processes is identical to local training.
- If `pytest` is not installed: `pip install pytest`.

## Citation and License

Cite the original paper when reusing this work:

```bibtex
@misc{donofrio2023dqulearn,
  title = {Distributed Quantum Learning with co-Management in a Multi-tenant Quantum System},
  author = {D'Onofrio Jr., Anthony and Hossain, Amir and Santana, Lesther and Machlovi, Naseem and Stein, Samuel and Liu, Jinwei and Li, Ang and Mao, Ying},
  year = {2023},
  eprint = {2312.08158},
  archivePrefix = {arXiv},
  primaryClass = {cs.DC}
}
```

The code is under the repository's MIT licence; MNIST is under CC BY-SA 3.0 (see Data).
