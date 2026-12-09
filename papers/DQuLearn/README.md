# Distributed Quantum Learning with co-Management in a Multi-tenant Quantum System - Reproduction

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
| Accuracy on four MNIST digit pairs (Sec. IV-B) | Yes, 3 seeds | QuClassi's released preprocessing (4 PCA features on 5 qubits), since the paper describes its classical front end only as a filter and a dense layer, without sizes (Algorithm 1), with a random 1,000-image subsample drawn per seed instead of QuClassi's first 1,000 (about 190 images per pair remain); validation and test splits added, as QuClassi's code has none; learning rate chosen on the validation split of seed 0; 25 epochs as in QuClassi instead of Algorithm 1's 40 (the loss no longer changes after epoch 20); the paper's learning rates (10⁻⁴ in Algorithm 1, 0.001 in Sec. IV-A) leave the model barely trained after 25 epochs |
| Epoch time with 1, 2 and 4 workers (Fig. 5) | Yes, 5 and 7 qubits, 3 repetitions | Worker processes on one laptop instead of Google Cloud VMs |
| Multi-tenancy (Fig. 6) | Yes, 3 seeds | Same machine; the two ambiguous settings (circuits per worker at once, 7-qubit job sizes) run both ways |
| IBM-Q runs (Figs. 3–4) | No | The IBM-Q cloud simulators were retired in May 2024 |

Algorithm 2 sends a circuit to a worker with more free qubits than the circuit needs; we use "at least as many", otherwise a 5-qubit circuit could never run on a 5-qubit worker (`lib/comanager.py`).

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

Each experiment is a sweep of repeated runs described by a spec in `utils/sweep_specs/`: `worker_scaling_5q`, `worker_scaling_7q`, `multi_tenant`, `multi_tenant_variants_rerun`, `multi_tenant_latency`, `accuracy_lr_selection`, `accuracy_final` (written after the learning-rate selection), `accuracy_parity`, `accuracy_shots`, `accuracy_diagnostics`, `accuracy_feature_ceiling`, and for the MerLin adaptation `photonic_accuracy_lr_selection`, `photonic_accuracy_final` (written after the learning-rate selection), `photonic_accuracy_parity`, `worker_scaling_merlin_photons` (it supersedes `worker_scaling_merlin`, which varied only the epoch length). From the repository root:

```bash
# One sweep, written to papers/DQuLearn/outdir/sweep_<id>/; --validator takes the experiment-logging validate_logging.py
python papers/DQuLearn/utils/run_sweep.py papers/DQuLearn/utils/sweep_specs/worker_scaling_5q.json --validator <path to validate_logging.py>

# Result tables and figures in results/
python papers/DQuLearn/utils/build_results.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results
python papers/DQuLearn/utils/plot_worker_scaling.py
python papers/DQuLearn/utils/plot_multi_tenant.py

# Gap diagnosis
python papers/DQuLearn/utils/diagnose_accuracy_gap.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results
python papers/DQuLearn/utils/diagnose_runtime_gaps.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results

# MerLin adaptation tables
python papers/DQuLearn/utils/build_photonic_results.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results
python papers/DQuLearn/utils/build_photonic_scaling.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results
python papers/DQuLearn/utils/plot_photonic_scaling.py

# Fair comparison table and figure
python papers/DQuLearn/utils/build_comparison.py --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results
python papers/DQuLearn/utils/plot_comparison.py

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

- `defaults.json`: a lightweight smoke run; every named config overlays it. Named configs: `worker_scaling_original.json` and its `_pool_baseline` and `_batched_baseline` variants; `multi_tenant_original.json`, `multi_tenant_single_tenant.json`, `multi_tenant_sequential_jobs.json`, `multi_tenant_round_robin.json`, `multi_tenant_fig6_job_sizes.json` and the diagnostic `multi_tenant_latency_bound.json`; `accuracy_original.json`, `accuracy_quclassi_reference.json`, `accuracy_classical.json`, `accuracy_shots.json`; smoke sizes `multi_tenant_reduced.json` and `accuracy_reduced.json`; for the MerLin adaptation `photonic_accuracy_original.json`, `photonic_accuracy_quclassi_reference.json`, `photonic_accuracy_exact_shift.json` and `worker_scaling_merlin.json`. Each file's `description` says what it runs.
- `cli.json` declares the CLI arguments, their types, and the config keys they mutate.
- The shared runtime automatically loads `configs/defaults.json`, `cli.json`, and calls `lib/runner.py::train_and_evaluate`, so keep that entry point in every project.
- Any config value named `dtype` is normalized into a `(label, torch.dtype)` pair at runtime via `runtime_lib.dtypes`, so you can inspect both the requested string and the resolved `torch.dtype` without duplicating conversion logic.
- Keys typically include: dataset, model, training, evaluation, logging.
- Precision control: add a top-level `"dtype"` entry (mirrors `"seed"`) to force the entire pipeline (datasets + models) to run in a specific torch dtype; individual models may still expose a `model.dtype` override if required.

**Placeholder guard:** If any config value still contains a `<<...>>` placeholder (e.g., `"teacher_path": "<<TEACHER_PATH>>"`), the shared runner aborts early with a clear error. Replace these placeholders with real paths/values before launching a run.

## Results and Analysis

**More workers shorten the epoch, as in the paper.** With 4 workers instead of 1, one epoch is 68–71% shorter here and 27–43% shorter in the paper (5 qubits, 1–3 layers, Fig. 5). The trend is reproduced; the larger gain here most likely comes from the environment (one laptop, no network between manager and workers), not from the method.

**Multi-tenancy is not reproduced, possibly because of our implementation.** The two 5-qubit jobs finish earlier (5Q/1L: −37% here, −69% in the paper), but the 7-qubit jobs finish 25–34% later, where the paper's 7Q/2L job finishes 8% earlier. The paper does not say how a worker runs several circuits at once. Ours runs one circuit at a time, so sharing workers can only reorder the work, not add capacity.

Side result: distributed training keeps accuracy (identical parameters with 1 or 2 workers), but below the paper's levels (`Accuracy` below).

MerLin: a photonic version of the workload distributes just as exactly and speeds up with more workers, but trains less reliably (`MerLin Adaptation` below).

Scope labels:
- Runtime results are **partial**: worker processes on one laptop instead of IBM-Q or Google Cloud VMs, at the paper's circuit counts (except the latency diagnostic, at one tenth of Fig. 6's job sizes), 3 repetitions.
- Accuracy results are **partial**: QuClassi's released preprocessing (4 PCA features on 5 qubits) with a random 1,000-image subsample per seed (QuClassi keeps the first 1,000), learning rate 0.01 chosen on the validation split of seed 0 alone (34–42 images per pair), 3 seeds.

Paper values come from its text, or from bars measured on its rendered figures ("bars"). The full tables are in `results/`, built from the sweeps by the commands under "Reproduce the results".

Every sweep's complete candidate table (all candidates, run counts, completeness label, selection rule) is in `results/sweeps/`. The learning-rate selection picked 0.01 for every training rule, qubit and photonic. `multi_tenant_variants` is a partial sweep, stopped by a system sleep and replaced by `multi_tenant_variants_rerun`; no result is drawn from it.

### Worker scaling (Sec. IV-C2, Fig. 5)

![Fig. 5 on the paper's axes: runtime and circuits per second against the number of layers, paper above, this reproduction below](results/worker_scaling.png)

Epoch time saved by 4 workers instead of 1, 5 qubits (95% interval over 3 repetitions):

| Layers | This reproduction | Paper (Google Cloud, text) |
|---|---|---|
| 1 | 67.9% [56.6, 79.3] | 27.1% |
| 2 | 70.8% [69.7, 72.0] | 37.3% |
| 3 | 69.4% [60.8, 78.0] | 43.2% |

- Ours is close to the ideal 75%, and 70–71% at 7 qubits. The paper's numbers imply about 0.17 s per circuit that did not run in parallel, against about 2 ms here (`results/runtime_gaps.md`).
- On the same laptop, a plain process pool is as fast as the DQuLearn manager (within 6.2% in eight of nine cells), and running each sample's circuits as one batch in a single process is 39–50% faster than the manager with 4 workers when the manager compiles each circuit, as the paper's workers do, but 4–6 times slower than the manager with compilation cached (`results/worker_scaling.md`).

### Multi-tenancy (Sec. IV-C2, Fig. 6)

![Fig. 6 on the paper's axes: runtime and circuits per second per job, single- and multi-tenant, paper above, this reproduction below](results/multi_tenant.png)

Change in each job's completion time, multi- vs single-tenant (95% interval, 3 seeds):

| Job | This reproduction | Paper, text | Paper, bars |
|---|---|---|---|
| 5Q/1L | −37.0% [−61.5, −12.4] | −68.7% | −75.0% |
| 5Q/2L | −22.9% [−46.7, +0.9] | — | 0.0% |
| 7Q/1L | +33.8% [+22.8, +44.7] | — | −1.6% |
| 7Q/2L | +25.1% [+15.9, +34.4] | −8.2% | −18.2% |

- The result holds on a rerun and with the paper's 7-qubit job sizes. Letting a worker run up to four circuits at once, as threads of one Python process, slows every job instead, which we attribute to the interpreter lock (not isolated; `results/multi_tenant.md`). With 0.3 s of emulated network latency per circuit, the paper's headline gain appears (5Q/1L −73.7%, jobs at one tenth of Fig. 6's sizes), but the test fixed before the run was not met, so latency stays a hypothesis (`results/runtime_gaps.md`).

### Accuracy (Sec. IV-B)

The paper's claim: distributing training does not cost accuracy. Two update rules train the same model. QuClassi's rule updates one parameter at a time, so it runs in one process. DQuLearn's rule computes the shifted circuits of all parameters from the same values, then updates them together, so these circuits can be spread over workers.

Test accuracy (%), mean ± std over 3 seeds; logistic regression uses the same 4 features; QuClassi paper values are bars measured on its Fig. 9:

| Pair | DQuLearn rule, 2 workers | QuClassi rule, one process | Logistic regression | Paper | QuClassi paper |
|---|---|---|---|---|---|
| 3/9 | 95.2 ± 0.7 | 94.9 ± 0.7 | 95.8 ± 0.4 | 97.5 | 97.6 |
| 3/8 | 72.6 ± 0.9 | 72.1 ± 1.2 | 75.3 ± 1.1 | 96.2 | 87.0 |
| 3/6 | 95.8 ± 0.1 | 95.8 ± 0.1 | 95.1 ± 0.2 | 98.1 | 97.6 |
| 1/5 | 93.7 ± 0.7 | 93.9 ± 0.5 | 95.0 ± 2.9 | 98.6 | 96.8 |

- Distribution keeps accuracy: the two rules differ by at most 0.54 points. With exact probabilities (no sampling noise), training locally, with 1 worker or with 2 workers gives exactly the same parameters.
- Accuracy is below the paper's (2.3–4.9 points, and 23.6 on 3/8). The paper describes its classical front end only as a filter and a dense layer, without sizes (Algorithm 1). We use QuClassi's code, which keeps 4 PCA features; logistic regression on these features also stays near 75% on 3/8, and with more features both models improve (`results/accuracy_gap.md`).

## MerLin Adaptation

**A photonic version of the workload distributes just as exactly and speeds up with more workers, but trains less reliably.** The accuracy claim and the worker-scaling claim (Fig. 5, two figures below) are translated. Multi-tenancy (Fig. 6) is not: it is not reproduced with the qubit workload either, for a reason in our workers, not in the circuits. As for the qubit runs, these are simulations on one laptop and say nothing about photonic hardware.

QuClassi's circuit becomes a 2-photon, 4-mode circuit: each data qubit becomes one photon in two modes (dual rail), a 12-phase interferometer is the trainable class state, and the fidelity is the probability of detecting the input state |1,0,1,0⟩. The co-Manager and the workers are unchanged; a worker evaluates a MerLin layer instead of a Qiskit circuit (`lib/photonic_merlin.py`).

![Fig. 5's panels for MerLin workers: runtime and circuits per second with 1, 2 and 4 workers, for photonic circuits of 2, 3 and 4 photons](results/photonic_worker_scaling.png)

![Epoch time with 2 and 4 workers relative to one worker, qubit reproduction (5 and 7 qubits) against MerLin workers (2, 3 and 4 photons)](results/photonic_vs_qubit_scaling.png)

The photonic circuit grows from 2 photons in 4 modes to 3 photons in 6 modes and 4 photons in 8 modes (the counterparts of QuClassi's 5, 7 and 9 qubits; 60 training samples per epoch, 3 seeds). With 4 workers instead of 1, an epoch is 65.4%, 70.4% and 70.9% shorter, against 67.9% and 71.3% for the qubit workload at 5 and 7 qubits (no 9-qubit run). The larger the circuit, the closer the gain to the ideal 75%: simulating one circuit takes 0.25 to 0.73 ms, against a round trip to the worker of 0.55 to 1.04 ms, so messaging weighs less (`results/photonic_worker_scaling.md`).

Test accuracy (%), mean ± std over 3 seeds:

| Pair | Photonic, DQuLearn rule, 2 workers | Photonic, QuClassi rule, one process | Photonic, exact shift, 2 workers | Qubit model, DQuLearn rule |
|---|---|---|---|---|
| 3/9 | 82.8 ± 22.1 | 86.9 ± 8.9 | 81.1 ± 25.0 | 95.2 ± 0.7 |
| 3/8 | 66.0 ± 12.1 | 60.9 ± 11.5 | 65.9 ± 12.2 | 72.6 ± 0.9 |
| 3/6 | 89.1 ± 11.5 | 81.7 ± 21.3 | 90.9 ± 8.5 | 95.8 ± 0.1 |
| 1/5 | 89.9 ± 6.1 | 63.6 ± 22.5 | 83.0 ± 18.3 | 93.7 ± 0.7 |

- Distribution keeps photonic training identical: local, 1-worker and 2-worker training give the same parameters (pair 3/6, seed 0).
- Accuracy is lower on average and far more spread, but not significantly lower than the qubit model's. With DQuLearn's rule, one initialization in three stays low on every pair, while the other two reach the qubit model's accuracy; with QuClassi's rule, 6 runs in 12 stay below 80%. Because of this spread, the two rules differ by up to 26 points, so parity is not kept. Why some initializations fail is not identified.
- With 2 photons, the paper's two-point shift (±π/2) is not the exact gradient. The exact rule needs 49 circuits per sample instead of 24, and gives the same accuracy here.
- Simulated with exact probabilities, threshold detection, no postselection, no loss or noise (full settings: `results/photonic_accuracy.md`).

## Fair Comparison

The paper's own references (non-distributed training, 1 worker, single-tenant mode) are the right controls for its claims; this reproduction added a classical model on the same features, a plain process pool, batched execution in one process and round-robin assignment. No new run was needed: every comparison reads the runs above, under one rule fixed beforehand (a paired ratio differs when it is more than two standard deviations from 1). Full tables: `results/comparison.md`.

![Test accuracy per digit pair (logistic regression, qubit model, photonic model, paper) and 5-qubit epoch time per number of layers for four ways to run the circuits](results/comparison.png)

(a) Logistic regression on the same 4 features matches the qubit model on every pair; both stay below the paper. (b) The batched single process beats the manager only when the manager compiles each circuit; with compilation cached, the manager with 4 workers is fastest.

| Claim | Outcome | Why |
|---|---|---|
| Accuracy kept with 2 workers | Partially supported | Parity holds (within 0.54 points; distributed training is bit-identical to local), but not the paper's accuracy levels; logistic regression on the same 4 features is within 2.7 points of the quantum model |
| More workers shorten the epoch | Partially supported | Trend reproduced at 5 and 7 qubits; the co-Manager costs no consistent time against a plain process pool, one process running each sample's circuits as a batch is 39–50% faster than the manager with 4 workers when the manager compiles each circuit, as the paper's workers do, but 4–6 times slower than the manager with compilation cached (5 qubits) |
| Multi-tenancy shortens concurrent jobs | Not reproduced | The 5-qubit jobs finish earlier (5Q/1L by 37–44%, 5Q/2L by 23–31%); the 7-qubit jobs and the last job finish later. Our workers run one circuit at a time, a setting the paper does not describe; the least-CPU rule does no better than round-robin |

No quantum or photonic advantage is claimed: the paper claims none over classical models, and none of these comparisons shows one.

## Limitations

- Runtime claims were tested on one laptop, not the paper's cloud machines; their magnitudes depend on the execution environment.
- Accuracy uses QuClassi's 4-feature preprocessing, which caps it below the paper's levels.
- The learning rate was chosen on one seed's small validation split (34–42 images per pair).
- Multi-tenancy: our workers run one circuit at a time, or several as threads of one process; a worker running circuits in separate processes, closer to the paper's VMs, was not tested.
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
