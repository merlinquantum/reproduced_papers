# Quantum Computational Sensing (QSP, QNNs and Hamiltonian Engineering) — Reproduction

> **Status (2026-12-08): partial reproduction.** The static-signal qubit experiments (Figs. 2, 3, 12, 13, 14) are implemented and run at a **reduced training budget** (partial RED-tier runs, 3 seeds). Their fair-baseline comparison and a MerLin photonic adaptation of Fig. 3 are complete.
>
> The MEG, bosonic and hybrid experiments (Figs. 4–6 and Apps. A, C–F) are **not implemented**.
>
> Verdict: the paper's central claim, that a quantum computational sensor (QCS) has lower error than a conventional quantum sensor (QS) at an equal sensing budget, is **supported in direction for every reproduced experiment**. Its reported magnitudes are only **partially reproduced**.

## Reference and Attribution

- **Paper:** *Quantum computational sensing using quantum signal processing, quantum neural networks, and Hamiltonian engineering*. arXiv preprint v1, 2025-07-21, quant-ph, 22 + 39 pages.
- **Authors:** Saeed A. Khan, Sridhar Prabhu, Logan G. Wright, Peter L. McMahon.
- **arXiv:** https://arxiv.org/abs/2507.15845 (PDF: https://arxiv.org/pdf/2507.15845).
- **Original code and data:** Zenodo record https://doi.org/10.5281/zenodo.15692099 (CC-BY-4.0). There is no Git repository.
- **Attribution:** cite the paper and the Zenodo record. The MEG data derive from Yeom, Kim & Chung, *Scientific Data* 10, 552 (2023), https://www.nature.com/articles/s41597-023-02454-y, which must also be cited.
- **This reproduction:** a re-implementation in PyTorch (and MerLin for the photonic adaptation). No code from the Zenodo record is copied into `lib/`. The task generators are ports of the authors' seeded samplers, with attribution in `lib/tasks.py`.

## Original Paper

A conventional quantum sensor (QS) prepares a probe state, lets it acquire the signal once, measures, and leaves all computation to classical post-processing of the measured shots.

The paper proposes **quantum computational sensing (QCS)**: the sensor interleaves L signal-acquisition steps with trainable quantum operations, so that it computes a task-specific function of the signal before the measurement. These operations are quantum signal processing (QSP) sequences, quantum neural networks (QNNs) and Hamiltonian-engineered bosonic dynamics.

The resource being compared is the **sensing budget N = L × S** sensing periods per sensing mode (S = shots). At equal N, the paper claims lower error for:
- binary and multi-class classification of static signals: 1-qubit QSP (Fig. 2, error 15.0 % vs 41.1 % at N = 64) and 2-qubit QNN (Fig. 3: 7.8 % vs 35.5 % binary, 6.6 % vs 28.2 % 4-class);
- time-varying MEG signals (Fig. 4);
- nonlinear function estimation with bosonic sensors (Fig. 5);
- hybrid qubit-boson sensors (Fig. 6).

The advantage is claimed to grow with task complexity (Figs. 12–13). Models are trained end to end through finite-shot sampling with a straight-through estimator, down to single-shot read-out. Metrics are classification error (exact Bayes error for the 1-qubit tasks; MLP test error for 2-qubit tasks) and expected MSE for function estimation. All results are ideal, noiseless simulations.

## Reproduction Scope, Claims, and Deviations

| Claim | Paper evidence | Status here |
|---|---|---|
| C1: 1-qubit QSP QCS beats Ramsey QS at equal N; error falls with L | Fig. 2 | Reproduced (reduced budget) and compared with the paper's single-period QS: **PARTIALLY_SUPPORTED**. Stress test: a long-interrogation Ramsey sensor at the same N closes 45–62 % of the gap; an advantage over the best conventional sensor is not established |
| C2: the advantage grows with task complexity R | Figs. 12b, 13b | Reproduced against the paper's single-period QS: **PARTIALLY_SUPPORTED**. Against long-interrogation Ramsey the trend is not established |
| C3: 2-qubit QNN QCS beats QS, binary Logspirals | Fig. 3a–e | Reproduced: **SUPPORTED** against the baselines tested (reduced-budget scope); an optimized entangled-probe QS was not tested |
| C4: same, 4-class Logspirals | Fig. 3f–k | Reproduced: **PARTIALLY_SUPPORTED** against the baselines tested (direction yes, magnitude no); an optimized entangled-probe QS was not tested |
| C10: the QS post-processor is not the bottleneck; Ramsey QS is no better than entangled QS | App. G, Fig. 14 | **UNRESOLVED**. Our width-10 MLP recipe is 4–5 pp above the Bayes rule; a width-64 MLP reaches it within 0.2 pp. The n_ReLU sweep was not run (the paper's "saturates at n_ReLU = 2" detail is a provisional reading) |
| C5–C9, C11, C12: MEG, bosonic, hybrid, multivariable QSP, training-shot study, classical-polynomial analysis, Gaussian approximation | Figs. 4–7, 10, 15, 20–21, Tables I, V–VII | **Not implemented** (planned increment 2) |

Deviations, documented in `LOG.md` under "Phase 2" and "Phase 3":
- **Training budget.** 3 restarts × 2 warm-started rounds × 40 epochs, top-3 selection, 3 seeds, instead of the paper's 10 restarts × 5–6 rounds × 250 epochs, top-5. The paper budget is about 17–21 CPU-hours per configuration on this laptop. The `_original` configs keep the paper budget as runnable but unrun references.
- **Simulator.** Pure-PyTorch state-vector simulation instead of QuTiP, validated against dense `scipy.linalg.expm` circuits in `tests/test_physics.py`.
- **Selection.** An extra validation split gives leakage-free model selection, which is the primary statistic. The authors' test-ranked selection is also reported; it differs by at most 0.31 pp.
- **Fig. 3 QNN entanglers.** The authors' notebook uses fixed random entangling unitaries (`ent_gates = ent_prep = True`), detached from autograd. We run that variant ("fixed") and a fully trained variant ("trained").
- **Fig. 3 entangled QS.** The released model senses half the paper's angle and its unitaries are detached. We run it as released ("angle 1") and with the paper's angle and trained unitaries ("angle 2"), plus the uncoupled Ramsey QS of Fig. 14.
- **Added controls** (Phase 5, fair baselines): a trained single-sensing-use QS across task complexity, and a plug-in Bayes read-out of the outcome counts. A post-hoc review added baseline stress tests (separate section below), which are not reproduction results.
- **Photonic adaptation** (Phase 4, `PARTIAL_MERLIN_TRANSLATION`): Fig. 3 only. This is an adaptation, not part of the reproduction.

## Project Layout

```text
papers/QCS_quantum_sensing/
|-- README.md, LOG.md, INSIGHTS.md, FEEDBACK.md, CONFLUENCE.md, VISITED_URLS.md
|-- ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md  # MerLin API feedback (Phase 4)
|-- cli.json                     # paper-specific CLI schema
|-- requirements.txt
|-- notebook.ipynb               # scientific walkthrough: live checks + durable results (Phase 7)
|-- configs/                     # defaults, per-experiment configs, sweeps/ (sweep plans)
|-- lib/
|   |-- runner.py                # train_and_evaluate(cfg, run_dir); experiment types
|   |-- qubit_sensors.py         # QSPSensor (QCS, Ramsey QS), GeneralUnitaryQS, MultinomialSampler
|   |-- merlin_sensors.py        # MerlinSensor (Phase 4 photonic adaptation)
|   |-- count_bayes.py           # plug-in Bayes read-out on shot counts (Phase 5 control)
|   |-- bayes.py                 # exact Bayes error for 1-qubit interval tasks
|   |-- tasks.py, data.py        # task generators (ported), caching, data loaders
|   |-- training.py              # restarts x warm-started rounds, top-k selection
|   `-- experiment_logging.py
|-- utils/                       # run_sweep, summarize_sweep, export_sweep_tables, comparison_table, plots, execute_notebook
|-- tests/                       # 73 tests
|-- results/                     # curated figures, comparison tables, results/sweeps/ (full sweep tables)
|-- models/                      # (empty; trained models stay in run directories)
`-- outdir/                      # raw runs and sweeps (disposable)
```

## Install and How to Run

```bash
pip install -r papers/QCS_quantum_sensing/requirements.txt
```

The code uses torch, numpy ≥ 2.0, scipy, matplotlib and pytest. The shared runtime also imports merlinquantum (0.4.2 verified) and perceval-quandela.

Quick smoke runs, from the repository root:

```bash
python implementation.py --paper QCS_quantum_sensing --help
python implementation.py --paper QCS_quantum_sensing                                    # lightweight default, ~20 s
python implementation.py --paper QCS_quantum_sensing --config configs/smoke_reduced.json
python implementation.py --paper QCS_quantum_sensing --config configs/smoke_merlin.json   # MerLin adaptation
```

Single experiments, from inside `papers/QCS_quantum_sensing`:

```bash
python ../../implementation.py --config configs/fig2_ramsey_bayes_curve_original.json            # analytic QS, seconds
python ../../implementation.py --config configs/fig2_single_qubit_qcs_reduced.json --layers 64 --shots 1
python ../../implementation.py --config configs/fig3_logspirals_binary_qcs_reduced.json
python ../../implementation.py --config configs/fig3_logspirals_binary_merlin.json               # ~45 min
```

The reproduced results come from these sweeps, run from inside the paper folder with the repository `.venv`. Each sweep writes `outdir/sweeps/<id>_<timestamp>/`:

```bash
python utils/run_sweep.py configs/sweeps/e1_fig2_qcs_layers.json --workers 9        # Fig. 2
python utils/run_sweep.py configs/sweeps/e2_fig12_equal_regions.json --workers 9    # Fig. 12b
python utils/run_sweep.py configs/sweeps/e3_fig13_unequal_regions.json --workers 9  # Fig. 13
python utils/run_sweep.py configs/sweeps/e4e5_fig3_entangled.json --workers 9       # Fig. 3 / Fig. 14
python utils/run_sweep.py configs/sweeps/p4_merlin_fig3.json --workers 9            # MerLin adaptation
python utils/run_sweep.py configs/sweeps/p5_c2_trained_qs.json --workers 4          # fair-baseline control B-C2
python utils/run_sweep.py configs/sweeps/p5_count_bayes.json --workers 5            # fair-baseline control B-C34 (needs e4e5 sweep)
python utils/summarize_sweep.py outdir/sweeps/<sweep_dir> --verify
python utils/export_sweep_tables.py outdir/sweeps/*/
```

The `p5_count_bayes` plan points at `outdir/sweeps/e4e5_fig3_entangled_20261208-142630`. After re-running E4/E5, update its `source.sweep_dir`.

Full paper budget (not run; about 17–21 CPU-h each): the `configs/*_original.json` configs.

The notebook (`notebook.ipynb`) is the recommended entry point. It runs in about 3.5 minutes on one CPU and reads stored numbers only from `results/`. To execute it in a fresh kernel and record the execution evidence in `results/notebook_execution.{json,log}`:

```bash
cd papers/QCS_quantum_sensing
python utils/execute_notebook.py
```

Each run writes `config_snapshot.json`, `run.log`, `run_status.json`, `metrics.json` and, for training runs, `candidates.csv` and `selected_models.pt` to `outdir/run_YYYYMMDD-HHMMSS/`.

## Configuration

- `configs/defaults.json`: lightweight runnable default (1-qubit QCS, small data).
- `configs/fig*_..._original.json`: the paper or authors' settings. `_reduced`: the RED-tier budget. `_qs_original` and `_qs_angle2`: the entangled QS with the authors' half angle and with the paper's angle. `fig14_ramsey_*`: the uncoupled Ramsey QS.
- `configs/fig3_logspirals_{binary,4class}_{merlin,qs_merlin}.json`: the MerLin adaptation (2 photons, 4 modes, FOCK).
- `configs/smoke_*.json`: smoke runs. `smoke_count_bayes.json` re-evaluates one saved Phase 3 run.
- `configs/sweeps/*.json`: sweep plans (candidates, seeds, common overrides, declared metric, selection rule).
- Experiment types (`experiment.type`):
  - `qubit_classification`: training;
  - `ramsey_bayes_curve`: the analytic QS;
  - `count_bayes_postprocessing`: Bayes read-out of a source run. It requires `source.sweep_dir` and `source.candidate`, and a `task`/`model` identical to the source.
- `cli.json` is the authoritative paper CLI schema: `--epochs`, `--lr`, `--num-models`, `--num-rounds`, `--layers` (L), `--shots` (S), `--regions` (R) and `--top-k`. The shared runtime adds `--config`, `--outdir`, `--seed`, `--dtype`, `--device`, `--log-level` and `--data-root`.

## Data

**Synthetic tasks (all reproduced experiments).**
- Datasets:
  - the 1D interval tasks of Figs. 2, 12 and 13 (R regions per class, equal or unequal spacing);
  - binary Logspirals (12 000 samples);
  - the modified 4-class Logspirals (`logspirals_mc2`, 12 000 samples).
- Generation: `lib/tasks.py`, ported from the authors' seeded samplers in the Zenodo archive `QubitSensorsStatic.zip`, with the same parameters and seeds.
- Validation split: added and generated independently. Splits are 12 000 / 12 000 / 12 000 for train, validation and test.
- Caching: generated splits are cached as `.npz` under `data/QCS_quantum_sensing/generated/` (or `--data-root`/`DATA_DIR`). Each run records the cache sha256 in `run_status.json`.
- Preprocessing: none. The inputs are phases in radians.

**External resources** come from Zenodo record 15692099 (revision 4, CC-BY-4.0). They sit in `data/QCS_quantum_sensing/zenodo_15692099/`, which is git-ignored:
- `archives/`: `Classical.zip`, `BosonicSensors.zip`, `HybridSensors.zip`, `QubitSensorsStatic.zip`, `README_GEN.txt`. All are MD5-checked against Zenodo.
- `extracted/<archive>/`: unpacked code, task generators and author result arrays.
- `extracted/QubitSensorsTimeVarying/MEG_nB_10_nCh_35.npy`: the preprocessed MEG input. Shape (4, 35, 10, 540), subject 1. Fetched by HTTP range requests; not yet used.
- Not downloaded:
  - the 4.5 GB `QubitSensorsTimeVarying/data.zip` (authors' MEG training histories). It is not an input and needed explicit approval.
  - the raw Yeom et al. `.mat` files.
- Untrusted pickles in the archives (`*.p`, `*_states.npy`) are never loaded.

Re-acquisition, from the repository root (full log in `LOG.md`, "Data Acquisition Log"):

```bash
D=data/QCS_quantum_sensing/zenodo_15692099
for f in README_GEN.txt Classical.zip BosonicSensors.zip HybridSensors.zip QubitSensorsStatic.zip; do
  curl -sSL -o $D/archives/$f "https://zenodo.org/api/records/15692099/files/$f/content"; done
U="https://zenodo.org/api/records/15692099/files/QubitSensorsTimeVarying.zip/content"
python -I $D/acquisition/list_remote_zip.py "$U" 4529522688 > $D/acquisition/QubitSensorsTimeVarying_listing.tsv
python -I $D/acquisition/extract_remote_members.py "$U" $D/acquisition/QubitSensorsTimeVarying_listing.tsv $D/extracted
```

## Results Obtained and Comparison with the Paper

**Scope:**
- Every trained value is a **partial RED-tier run**: a reduced budget, 3 seeds (0, 1, 2), simulated, mean ± sample std over seeds.
- Analytic QS values are deterministic.
- Primary statistic: the error of the validation-ranked top-3 candidates.
- Metrics: exact Bayes error for the 1-qubit tasks, test error for Fig. 3. The Fig. 3 "Bayes read-out" values are **plug-in Bayes**: exact over shot noise, with class likelihoods fitted on the training inputs (about 0.3 pp pessimistic in a 1D check).
- Deterministic values (analytic QS, Bayes read-outs, "± 0.00") are deterministic **conditional on** the dataset draw, the selected model and the fitted read-out. They exclude data, test-sampling and model-selection uncertainty.
- Agreement rules:
  - **Metric agreement** is "quantitative" when |Δ| ≤ 2 × seed std, or ≤ 1 pp for deterministic values. It is "approximate" when within 1.5 pp of a value read from a figure header or fit.
  - **Trend agreement** compares ranking and scaling.
  - **Claim support** is the Phase 5 outcome.

| Paper item | Claim tested | Paper value (%) | Reproduced value (%) | Delta (pp) | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 2: Ramsey QS, N = 64, R = 6 | C1 baseline | 41.1 (text 41.0) | 40.97 | −0.13 | quantitative | — | — | analytic | exact Bayes |
| Fig. 2: QCS, N = L = 64, S = 1 | C1 | 15.0 | 20.05 ± 1.09 | +5.05 | not reproduced | yes: error falls with L (L = 1: 41.00 → L = 8: 34.19 → L = 32: 19.67 → L = 64: 20.05) | PARTIALLY_SUPPORTED | 3 | Gap G2: cause not isolated. Feasible circuits with 13.20 % exist (direct Bayes optimization, review stress test), so the gap is in our reduced training; selection breadth is one untested hypothesis. One budget-probe candidate reached 15.03 %. L = 32/S = 2 and L = 64/S = 1 are not separated |
| Fig. 2: error vs N (S = 1) | C1 | figure only | N = 8: 42.04; N = 16: 33.37; N = 32: 22.44; N = 64: 20.05 | N/A | N/A (no tabulated values) | yes: decreasing | PARTIALLY_SUPPORTED | 3 | `results/fig2_error_vs_N.png` |
| Fig. 12b: QS, equal regions, R = 1 / 2 / 3 | C2 baseline | fit 6.3 / 18.9 / 31.5 | 6.37 / 18.99 / 30.79 | +0.07 / +0.09 / −0.71 | quantitative | — | — | analytic | the Eq. B37 fit is invalid for R > 3 (√S ≳ R) |
| Fig. 12b: QCS, R = 1..6 | C2 | fit 1.5 / 4.5 / 7.5 / 10.5 / 13.5 / 16.5 | 3.54 / 9.17 / 11.19 / 17.09 / 17.41 / 17.65 | +2.0 / +4.7 / +3.7 / +6.6 / +3.9 / +1.2 | not reproduced | yes: below QS at every R; gap to QS grows 2.8 → 27.9 pp | PARTIALLY_SUPPORTED | 3 | gap G3 |
| Fig. 13: QS, unequal regions, R = 1 / 3 / 5 | C2 baseline | 6.7 / 20.0 / 38.0 | 6.37 / 21.22 / 36.71 | −0.3 / +1.2 / −1.3 | approximate | — | — | analytic | paper values from panel headers |
| Fig. 13: QCS, R = 1 / 3 / 5 | C2 | 2.7 / 8.7 / 12.0 | 3.54 / 12.74 / 16.33 | +0.8 / +4.0 / +4.3 | not reproduced | yes: gap grows 2.8 → 20.4 pp (not monotonic at R = 2) | PARTIALLY_SUPPORTED | 3 | |
| Fig. 3: binary QCS, N = 32 | C3 | 7.8 | trained ent. 6.21 ± 0.96; fixed ent. (authors' code) 11.83 ± 1.78 | −1.6 / +4.0 | quantitative (trained); not reproduced (fixed) | yes | SUPPORTED | 3 | needs entanglers: the product-state QCS gives 33.83 % |
| Fig. 3: binary QS, N = 32 | C3 baseline | 35.5 | Ramsey + MLP 37.80 ± 1.79; entangled + MLP 38.43 ± 0.77; Ramsey + Bayes read-out 32.73 | +2.3 / +2.9 / −2.8 | quantitative (Ramsey + MLP) | — | — | 3 | the authors' half-angle QS gives 45.81 % |
| Fig. 3: 4-class QCS, N = 64 | C4 | 6.6 | fixed ent. 9.33 ± 0.22; trained ent. 11.93 ± 3.88 | +2.7 / +5.3 | not reproduced | yes | PARTIALLY_SUPPORTED | 3 | gap G4; the product-state QCS gives 55.46 % |
| Fig. 3: 4-class QS, N = 64 | C4 baseline | 28.2 | Ramsey + MLP 28.79 ± 0.88; entangled + MLP 33.31 ± 1.36; Ramsey + Bayes 23.10 | +0.6 / +5.1 / −5.1 | quantitative (Ramsey + MLP) | — | — | 3 | our width-10 MLP recipe under-performs the plug-in Bayes rule for the QS |
| Fig. 14: Ramsey QS no better than entangled QS | C10 | qualitative | binary 37.80 vs 38.43 (not separated); 4-class 28.79 vs 33.31 (Ramsey better) | — | — | not reproduced on 4-class | UNRESOLVED | 3 | |
| App. G: QS post-processor not limiting | C10 | qualitative | plug-in Bayes read-out is 5.1 pp (binary) / 5.7 pp (4-class) below our width-10 MLP; a width-64, 300-epoch MLP reaches Bayes within 0.2 pp | — | — | our recipe is limiting, not classical post-processing | UNRESOLVED | 3 | the n_ReLU sweep was not run |

**Sweeps.**
- Every sweep is a **complete sweep**: all planned (candidate, seed) runs completed and validated, and `summarize_sweep.py --verify` recomputed the same summary.
- No sweep selects a hyperparameter (selection rule `none`). They are comparisons between sensors or between L/S splits, so there is no winner and no tie to report.
- Pairs are called separated only when their means differ by more than the sum of their seed stds.

Full candidate tables (every candidate, every metric, mean ± std, n):

| Sweep | Experiments | Declared metric (minimized; seed mean ± std) | Runs | Table |
|---|---|---|---:|---|
| `e1_fig2_qcs_layers` | Fig. 2, L ∈ {1..64} × S | exact Bayes error, validation-selected top-3 | 30/30 | [results/sweeps/e1_fig2_qcs_layers.md](results/sweeps/e1_fig2_qcs_layers.md) |
| `e2_fig12_equal_regions` | Fig. 12b, R = 1..6 | exact Bayes error (QCS); analytic Ramsey Bayes error (QS) | 24/24 | [results/sweeps/e2_fig12_equal_regions.md](results/sweeps/e2_fig12_equal_regions.md) |
| `e3_fig13_unequal_regions` | Fig. 13, R = 1..6 | as E2 | 24/24 | [results/sweeps/e3_fig13_unequal_regions.md](results/sweeps/e3_fig13_unequal_regions.md) |
| `e4e5_fig3_entangled` | Fig. 3 / Fig. 14 (primary) | test error, validation-selected top-3 | 36/36 | [results/sweeps/e4e5_fig3_entangled.md](results/sweeps/e4e5_fig3_entangled.md) |
| `e4e5_fig3_qcs_vs_qs` | Fig. 3 attempt 1: product-state QCS, **superseded** and kept as an ablation | as above | 24/24 | [results/sweeps/e4e5_fig3_qcs_vs_qs.md](results/sweeps/e4e5_fig3_qcs_vs_qs.md) |
| `gap_budget_probe` | longer per-restart training (gap diagnosis) | per-restart error | 6/6 | [results/sweeps/gap_budget_probe.md](results/sweeps/gap_budget_probe.md) |
| `p4_merlin_fig3` | MerLin adaptation | test error, single restart | 12/12 | [results/sweeps/p4_merlin_fig3.md](results/sweeps/p4_merlin_fig3.md) |
| `p5_c2_trained_qs` | trained L = 1 QS control, R = 1..6 | exact Bayes error | 36/36 | [results/sweeps/p5_c2_trained_qs.md](results/sweeps/p5_c2_trained_qs.md) |
| `p5_count_bayes` | Bayes read-out control, Fig. 3 | exact expected test error over shot noise | 30/30 | [results/sweeps/p5_count_bayes.md](results/sweeps/p5_count_bayes.md) |
| `smoke_sweep` | infrastructure check only | — | 3/3 | [results/sweeps/smoke_sweep.md](results/sweeps/smoke_sweep.md) |

**Figures** (all labelled partial RED-tier runs):
- [fig2_error_vs_N.png](results/fig2_error_vs_N.png)
- [fig2_error_vs_L_at_N64.png](results/fig2_error_vs_L_at_N64.png)
- [fig12_equal_regions.png](results/fig12_equal_regions.png)
- [fig13_unequal_regions.png](results/fig13_unequal_regions.png)
- [fig3_qcs_vs_qs.png](results/fig3_qcs_vs_qs.png)
- [fig3_product_state_ablation_attempt1.png](results/fig3_product_state_ablation_attempt1.png)
- [merlin_fig3_adaptation.png](results/merlin_fig3_adaptation.png)
- [phase5_comparison.png](results/phase5_comparison.png)

**Findings:**
- **The conventional-sensor baselines are reproduced quantitatively or approximately**: the Ramsey QS is within 0.7 pp of the Fig. 2 and Fig. 12b values and fits, and within 1.3 pp of the Fig. 13 headers. **The QCS advantage over the paper's single-period QS at equal N is reproduced in direction everywhere.** Error falls with L at fixed N, and the gap grows with task complexity R.
- **The QCS absolute errors are mostly 1–7 pp above the paper's.** The exception is Fig. 3 binary with trained entanglers, which is 1.6 pp below.
  - Direct optimization of the exact Bayes error finds a feasible L = 64, S = 1 circuit with 13.20 % (review stress test), so the circuit family is not the limit; the gap is in our reduced training procedure. The specific cause is not isolated: objective mismatch, straight-through gradient noise, fewer rounds/epochs and the paper's broader selection from 60 candidates all remain untested hypotheses.
  - Longer per-restart training does not separate from the reduced runs (18.61 ± 3.13 % vs 20.33 ± 2.11 % on Fig. 2). No full-budget run was made.
- **The Fig. 3 QNN QCS needs the authors' entangling unitaries.**
  - Without them, the 2-qubit sensor stays a product state and fails (33.8 % binary, 55.5 % 4-class).
  - Keeping them fixed, as the released code does, or training them gives comparable results: trained is better on binary and not separated on 4-class.
- **The released entangled-QS model senses half the angle.** It gives 45.8 % / 47.3 %, far worse than the paper's QS values. The paper's QS numbers match our Ramsey QS with an MLP read-out.

## Fair Baselines

The comparison axis is **classification error at an equal sensing budget N = L × S per sensing mode**, which amounts to equal sensing time. Parameter count is deliberately not matched (the QS has few or no quantum parameters).

The paper's baselines are conventional quantum sensors. A purely classical model on the noise-free signal is only an upper bound, not a competitor, because the task is defined by quantum sampling noise at fixed N.

Two controls were planned in Phase 1 and run in Phase 5. The plan, ledger, commands and the 64-row and 52-pair table are in `LOG.md` ("Phase 5") and [results/phase5_comparison.md](results/phase5_comparison.md).

- **B-C2: trained single-sensing-use QS** (L = 1, S = 64, trainable rotations, exact Bayes read-out) at every R, with the same budget as the QCS. Training did not reach the Bayes-optimal bias (41.00 % vs 40.30 % from a bias scan at R = 6 unequal).
- **B-C34: plug-in Bayes read-out on shot counts.** For each saved validation-selected Fig. 3 model, the MLP is replaced by the plug-in Bayes classifier on the multinomial outcome counts. The class likelihoods average over the training inputs, and the exact expected error over shot noise is reported. It is applied to both QS and QCS.

| Claim (N) | QCS | Best QS, paper-style | Best QS, fair control | QCS gap to best fair QS | Outcome |
|---|---|---|---|---|---|
| C1, Fig. 2 (64) | 20.05 ± 1.09 | Ramsey 40.97 | trained L = 1: 41.00 ± 0.01 (scanned bias: 40.30) | 20.96 pp (margin 1.10) | PARTIALLY_SUPPORTED |
| C2, Figs. 12b/13 (64) | 3.54–20.05 | Ramsey | trained L = 1, within 0.05 pp of Ramsey at every R | 1.5–27.9 pp, separated at all 12 (R, spacing) points | PARTIALLY_SUPPORTED |
| C3, Fig. 3 binary (32) | 6.14 ± 1.09 (trained ent., Bayes read-out) | Ramsey + MLP 37.80 ± 1.79 | Ramsey + Bayes 32.73 | 26.59 pp (margin 1.09) | SUPPORTED (reduced budget) |
| C4, Fig. 3 4-class (64) | 9.48 ± 0.20 (fixed ent., Bayes read-out) | Ramsey + MLP 28.79 ± 0.88 | Ramsey + Bayes 23.10 | 13.62 pp (margin 0.20) | PARTIALLY_SUPPORTED |

- The paper's Ramsey baseline for Figs. 2, 12 and 13 is **close to optimal within the single-period family**: a bias scan lowers it by 0.1–0.7 pp (40.97 → 40.30 % at R = 6 unequal). The trained L = 1 QS did not find that optimum. Allowing more than one sensing period per shot is a stronger baseline; see "Additional baseline stress tests".
- Our width-10, 2 × 40-epoch MLP read-out under-performs the plug-in Bayes rule for the Fig. 3 QS by 5.1 pp (binary) and 5.7 pp (4-class); the QCS is not affected (≤ 0.15 pp). This is a property of our recipe, not of classical post-processing: a width-64, 300-epoch MLP reaches the Bayes rule within 0.2 pp.
- With identical plug-in Bayes read-out the QCS still beats every QS variant tested, in all 12 qubit Bayes-read-out pairs, by 11.0–37.8 pp against margins ≤ 4.9 pp.
- The paper's 4-class advantage (21.6 pp) is not reproduced; we see 13.6 pp.
- **No classical-vs-quantum or hardware advantage is claimed.** This is quantum sensor against quantum sensor, at equal sensing time, in noiseless simulation.
- Timing (local CPU, Apple M4, from `run_status.json`), per run:
  - 1-qubit QCS L = 64: 730–1530 s; trained L = 1 QS: 60–220 s;
  - 2-qubit QCS: 1340–2840 s; 2-qubit QS + MLP: 60–135 s;
  - Bayes read-out evaluation: 4–550 s.

  These figures describe implementation cost; no speed claim is made.

## Additional Baseline Stress Tests (post-hoc review)

These checks come from an adversarial review run after Phases 1–8. They are **not part of the paper reproduction**: they add baselines and bounds the paper does not report, and none of their numbers replace a reproduction value above. Scripts, outputs and the full argument are in [review/ADVERSARIAL_REVIEW.md](review/ADVERSARIAL_REVIEW.md), corrected and superseded where they differ by [review/RECONCILIATION.md](review/RECONCILIATION.md). No original result was changed (`review/snapshot_before_review.sha256`).

**Independent implementation checks.** No discrepancy was found in these checks: a separately written dense-matrix simulator (agreement ≤ 2.4e-15 at small sizes and random parameters), random paper-frame circuits (Eq. B1–B3) fitted to 6e-10, autograd vs finite differences (3e-9), and the 1D Bayes error against full-record enumeration, quadrature and Monte Carlo. Scope: small instances; the dense reference shares the reviewer's reading of the gate conventions.

**1D task, R = 6 unequal regions, N = 64 — feasible configurations** (exact Bayes error %, `lib.QSPSensor` → `lib.bayes`; every row is one configuration except the aggregate):

| Configuration | Periods per shot L | Shots S | Error % |
|---|---|---|---|
| Paper's Ramsey QS (bias 3π/8) | 1 | 64 | 40.97 |
| Ramsey, scanned bias | 1 | 64 | 40.30 |
| Ramsey, same duration as the QCS | 64 | 1 | 47.85 |
| Long-interrogation Ramsey, lowest found | 16 | 4 | 27.98 |
| Trained QCS (reproduction aggregate: mean of top-3, 3 seeds) | 64 | 1 | 20.05 ± 1.09 |
| Trained QCS, best single candidate | 64 | 1 | 16.99 |
| QCS found by direct optimization of the exact Bayes error | 64 | 1 | 13.20 |

- The paper defines its QS with one sensing period per shot ("N = S for the QS scheme", Fig. 2f caption). A conventional Ramsey sensor that accumulates phase over L periods per shot, at the same total N, closes 45–62 % of the QCS–QS gap depending on which values are paired. This is an operational comparison, not a causal decomposition.
- What is established: specific QCS circuits have lower error than every conventional configuration tested; the QCS family optimum at (L, S) = (64, 1) improves on the fixed Ramsey configuration (16, 4) by at least 14.8 pp. Containment gives only "QCS optimum ≤ conventional optimum" at matched (L, S); an advantage over the best possible conventional sensor is **not established**.
- Equal regions, R = 4: long Ramsey (16, 4) gives 12.92 %, lower than our trained QCS at (64, 1) (17.09 %). At matched (16, 4) a QCS circuit started from the Ramsey solution gives 12.20 %.
- Fig. 3: optimizing the Ramsey bias and allowing longer interrogation do not improve the 2-qubit QS (best 32.56 % binary, 23.10 % 4-class), so the C3/C4 gaps hold against all baselines tested.
- Read-out capacity (Fig. 3 Ramsey QS): a width-64, 300-epoch MLP gives 32.94 ± 0.23 % (binary) and 23.20 ± 0.01 % (4-class), within 0.2 pp of the plug-in Bayes rule.
- Photonic Bayes read-out: see the photonic section.

## Photonic Assessment and MerLin Extension

Status: **`PARTIAL_MERLIN_TRANSLATION`**. This is an **adaptation**, not part of the reproduction. The assessment, the mappings considered and the plan are in `LOG.md`, "Phase 4".

- **Mapping (M3).** 2 photons in 4 modes, input |1,0,1,0⟩.
  - The signal phase 2u_x (mode 0) and 2u_y (mode 2) is applied L times by phase shifters between L + 1 trainable universal 4-mode meshes (`CircuitBuilder.add_entangling_layer`).
  - Detection is ideal photon-number resolving (`ComputationSpace.FOCK`, 10 outcomes, no postselection), followed by S-shot multinomial sampling and the same MLP.
  - The photonic QS is the same circuit with L = 1 and S = N. Code: `lib/merlin_sensors.py`.
- **Rejected or excluded:**
  - The 1-qubit experiments would be single-photon circuits only.
  - Postselected dual-rail CZ gates: their ≤ 1/9 success breaks the equal-N accounting.
  - UNBUNCHED detection: 44 % of the probability is bunched, so it would act as postselection.
  - Bosonic and hybrid sensors: no MerLin primitives, and not reproduced.
- **Results** (reduced-scope validation: 1 restart × 2 rounds × 40 epochs, top-1, 3 seeds). Full table: [results/sweeps/p4_merlin_fig3.md](results/sweeps/p4_merlin_fig3.md).

| Task (N) | Photonic QCS | Photonic QS | Qubit QCS (fixed ent.), per restart | Best qubit QS, per restart |
|---|---|---|---|---|
| Binary (32) | 12.80 ± 1.03 % (L = 32, S = 1) | 34.30 ± 1.91 % (S = 32) | 11.94 ± 1.73 % | 38.65 ± 2.19 % |
| 4-class (64) | 16.78 ± 0.38 % (L = 64, S = 1) | 25.31 ± 1.89 % (S = 64) | 9.67 ± 2.14 % | 28.95 ± 1.52 % |

- Criterion (a), photonic QCS beats photonic QS: **passes** on both tasks (21.5 and 8.5 pp; margins 2.9 and 2.3 pp).
- Criterion (b), photonic QCS within tolerance of the qubit QCS:
  - passes on binary;
  - **fails on 4-class**: 7.1 pp worse, against a tolerance of 5.0 pp. Undiagnosed; candidate causes are the restricted linear-optical processing, the short budget and the single restart.
- The photonic QS is stronger than the qubit QS. Both photons can sense the same mode, and detection resolves 10 outcomes.
- **Plug-in Bayes read-out on both sides (post-hoc review stress test).** Binary: QCS 12.44 ± 1.00 % vs QS 29.17 ± 0.08 %, a 16.7 pp gap. 4-class: QCS 16.74 ± 0.75 % vs QS 19.40 ± 1.46 %, a **preliminary** 2.66 pp gap (run-to-run s.e. 0.95 pp, n = 3 per system, descriptive interval about [−0.4, 5.7] pp; QS by Monte Carlo, 60 000 draws per run). The photonic QS output contains a 4u harmonic, so it is a two-photon probe rather than a qubit Ramsey sensor: this is an analogous comparison, not a reproduction of the qubit result.
- MerLin results are compared only pairwise, not ranked against the qubit sensors.
- MerLin API notes, collected for the MerLin team in `ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md` (not sent):
  - `add_angle_encoding(scale=...)` is ignored for single-mode encodings;
  - `add_entangling_layer(seed=...)` does not seed the mesh phases;
  - the installed `merlinquantum` 0.4.2 reports `merlin.__version__ == "0.4.1"`.

## Hardware-Aware Settings

These settings apply to every executed MerLin configuration (`configs/fig3_logspirals_*_merlin.json`):

| Field | Binary QCS | Binary QS | 4-class QCS | 4-class QS |
|---|---|---|---|---|
| Computation space / detector | FOCK / ideal PNR | FOCK / ideal PNR | FOCK / ideal PNR | FOCK / ideal PNR |
| Photons / modes / input | 2 / 4 / \|1,0,1,0⟩ | same | same | same |
| Encoding | 2u on modes 0, 2; L = 32 passes, 33 meshes | L = 1 | L = 64 passes, 65 meshes | L = 1 |
| Measurement | `probs(FOCK)`, 10 outcomes → S-shot frequencies → MLP 10-10-C | same | same | same |
| Postselection | none | none | none | none |
| Shots S / budget N | 1 / 32 | 32 / 32 | 1 / 64 | 64 / 64 |
| Backend | MerLin CPU simulator, float64, lossless, perfectly indistinguishable photons; **simulated, not hardware** | same | same | same |
| Wall-clock per run | about 44 min | about 5 min | about 93 min | about 6.5 min |
| Seeds | 0, 1, 2 | 0, 1, 2 | 0, 1, 2 | 0, 1, 2 |

Gradients are exact autograd through the outcome probabilities, with a straight-through estimator through the shot sampling. No loss, detector inefficiency, dark counts or distinguishability are modelled.

## Limitations

- **Coverage.** Only the static qubit experiments are implemented. MEG (Fig. 4), the bosonic Hamiltonian-engineering sensors (Fig. 5), the hybrid sensors (Fig. 6) and the supplementary studies (C5–C9, C11, C12) are not.
- **Training budget.** All trained results use the reduced budget. The paper-accurate configs are runnable but were not run (17–21 CPU-h each). Our QCS errors therefore overstate what the circuits can reach (feasible circuits with lower error exist).
- **Baseline definition.** C1/C2 are compared, as in the paper, with a single-period QS. A long-interrogation Ramsey sensor is a stronger conventional baseline (see the stress tests); no optimized conventional family (mixed allocations, Bayes-optimized entangled-probe QS) was searched.
- **Noise model.** None. As in the paper, the comparison assumes noiseless coherence over all L sensing periods, which favours QCS on real hardware.
- **Statistics.** 3 seeds; differences are called separated only beyond the sum of the seed stds.
- **Bayes read-out.** The control is a plug-in estimate on 12 000 training inputs. It is intractable for the photonic QS (about 10^11 count patterns).
- **MerLin adaptation.** It covers Fig. 3 only, lossless with ideal PNR detectors, at a reduced budget. Its 4-class gap is undiagnosed.

## Tests

```bash
cd papers/QCS_quantum_sensing
pytest -q        # 73 tests
```

The tests cover:
- physics: dense-matrix circuits, the Bayes error, the Ramsey response;
- the task generators;
- the CLI wiring and an end-to-end smoke run through the shared runtime;
- the Fig. 3 entanglers;
- the MerLin sensor: encoding known answer, FOCK outcome count, seeding, gradients, and the MerLin behaviours reported to the MerLin team (`seed` ignored by `add_entangling_layer`, UNBUNCHED renormalization);
- the Bayes count read-out: known answers against scipy, optimality, runner integration.

## Citation and License

```bibtex
@misc{khan2025qcs,
  title         = {Quantum computational sensing using quantum signal processing, quantum neural networks, and Hamiltonian engineering},
  author        = {Khan, Saeed A. and Prabhu, Sridhar and Wright, Logan G. and McMahon, Peter L.},
  year          = {2025},
  eprint        = {2507.15845},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```

The authors' code and data are CC-BY-4.0 (Zenodo 15692099). The MEG data must also be cited as Yeom, Kim & Chung, *Sci. Data* 10, 552 (2023).
