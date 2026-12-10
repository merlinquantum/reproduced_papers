# Hybrid Quantum-Classical Multi-Output Time-Series Forecasting at Utility Scale — Reproduction

**Status:** reproduction complete for the simulator-side claims.
- **Data:** a public substitute (GoiEner smart meters), validity level V3.
- **Hardware:** no IBM Quantum hardware results (no access).
- **Photonic adaptations:** both models were adapted to MerLin.

**Verdicts:**
- **C1** (KQRC-RM beats ESN-KRR): **partially supported**.
- **C3** (QGP beats a multi-output classical GP): **unsupported**.
- No quantum or photonic advantage is supported.

## Reference and Attribution

- **Paper.** M. Polché, V. Puram, A. Lal, W. Golletz, J. É. Arrow, V. Sahgal, K. Ghosh, G. Cortiana,
  C. O'Meara, *Hybrid Quantum-Classical Machine Learning Algorithms for Multi-Output Time-Series
  Forecasting at Utility Scale*. arXiv:[2605.24252v1](https://arxiv.org/abs/2605.24252) (quant-ph, 22 May
  2026).
- **Original code:** none released. The paper has no code or data availability statement.
- **Original data:** an anonymized E.ON Smart Meter dataset, not public.
- **Substitute data:** GoiEner smart meters, Zenodo
  [10.5281/zenodo.7362094](https://doi.org/10.5281/zenodo.7362094), CC BY-SA 4.0 (Quesada Granja, Borges
  Hernández, Astigarraga, Merveille; WHY project, H2020 grant 891943).
- **This reproduction's code:** implemented from the paper text, within this repository.

## Original Paper

The paper forecasts hourly household electricity consumption for several customers at once, with two
hybrid models.

- **KQRC-RM** (kernelized quantum reservoir computing with repeated measurement).
  - One qubit register per customer (15 system qubits plus 15 ancillas).
  - The input is encoded with RX / RZ / RY rotations and a CNOT brickwork; CNOTs couple neighbouring
    customers.
  - Every timestep each system qubit is copied onto an ancilla, which is measured and reset.
  - The shot-averaged ancilla probabilities, stacked over a time window, feed an RBF kernel ridge
    regression readout.
  - Run on an MPS simulator and on `ibm_marrakesh` ("114 qubits").
- **QGP** (Gaussian process with a projected quantum kernel).
  - One qubit per customer and a re-uploading, topology-aware feature map.
  - The kernel is the mean overlap of two-qubit reduced density matrices.
  - The trainable RY(θ) layer and the noise σ² are fitted by marginal likelihood.
  - Groups of 5 customers, plus a 100-qubit run on hardware.

**Main claims:**

| ID | Claim | Paper evidence |
|---|---|---|
| C1 | KQRC-RM (simulator) reduces MAE by 36.92% vs ESN-KRR (0.10 vs 0.16; naive 0.36) | Fig. 7(a) |
| C2 | It is operational on hardware | |
| C3 | QGP reduces MAE by 62.01% vs a multi-output classical GP (0.16 vs 0.41; naive 0.28) | Fig. 7(b) |
| C4 | QGP at 100 qubits on hardware puts 49% / 31% / 20% of customers in low / medium / high error tiers | |
| C6 | KQRC-RM error falls with qubits, and cross-stream entanglement helps | |
| C7 | Kernel diagnostics show partial signatures of a favourable quantum regime | |

The paper frames itself as a feasibility study.

## Reproduction Scope, Claims, and Deviations

**Reproduced (simulator, substitute data):**

| Experiment | Content | Paper item |
|---|---|---|
| E3 / E2 | KQRC-RM vs ESN-KRR vs persistence, triplets A, B, C, with per-horizon errors | Fig. 7(a), Fig. 5 |
| E4 | Qubit scaling with and without coupling | Fig. 10 |
| E5 / E6 / E8 | QGP vs classical GPs, groups A, B, C; training curves | Figs. 6, 7(b), 11(a) |
| E7 | 100-customer QGP by MPS, one window | Table I analogue |
| E1 | Geometric difference and model complexity | Fig. 3(b) range |

**Not reproduced:** every `ibm_marrakesh` hardware result (C2, the hardware parts of C4, E9), because
there was no access.

**Deviations and declared choices** (all fixed before any result):

| Item | Paper | This reproduction |
|---|---|---|
| Data | E.ON, 103 households | GoiEner substitute: 103 customers by a declared rule; "15 most correlated" by greedy Pearson correlation on December data |
| Windows | 5 realizations, start times unstated | Jan 8, 10, 12, 14 and 16 2018, 01:00 (15 h train, forecast hours ending 16:00-20:00) |
| Scaling | unstated | Per-customer min-max on the training window; errors reported in kWh |
| KQRC-RM simulation | MPS / hardware | Exact per-stream statevectors plus trajectory sampling. KQRC-RM is provably a classical Markov chain over measured bitstrings, because the ancilla measurement dephases the system (tested against the literal ancilla density-matrix equations) |
| KQRC-RM readout | Eqs. 11-13 (per series) vs Fig. 1 (stacked): inconsistent | Stacked by default; per-series run as a variant (tie) |
| Multi-step forecasting | unstated | KQRC-RM / ESN-KRR: direct per-horizon readout. GPs: one-step recursive rollout, with a direct variant run (same verdict) |
| Hyperparameters (phi, gamma, lambda, L, ESN grid) | unstated | Selected by closed-form LOO on training pairs only; the same grid for every KRR-type model |
| QGP gradients | parameter shift | Autograd (the same forward pass). The kernel is provably θ-invariant, so dNLL/dθ = 0 and only σ² is fitted |
| Device | MPS simulator and IBM hardware | NVIDIA H100 (KQRC-RM, PKQRC) and CPU (GPs); simulator only |

## Project Layout

```text
papers/kqrc_qgp_energy_forecasting/
|-- cli.json                 # --experiment {kqrc_benchmark, kqrc_scaling, pkqrc_scaling, qgp_groups, qgp_utility, kernel_diagnostics}
|-- configs/                 # defaults.json plus one JSON per experiment / variant (see Configuration)
|-- lib/
|   |-- runner.py            # train_and_evaluate(cfg, run_dir): run_status.json, metrics.json, records.json
|   |-- data.py              # GoiEner loader, correlated subset, windows, scaler, build_dataloader
|   |-- kqrc.py              # KQRC-RM: encoding, trajectory reservoir, exact / density-matrix references
|   |-- esn.py, readout.py   # ESN, lag features, persistence; direct multi-horizon KRR / ridge with LOO
|   |-- qgp.py, gp.py        # QGP feature map and projected kernel (statevector, MPS); GP likelihood, LMC, classical kernels
|   |-- kqrc_merlin.py       # PKQRC: photonic measured-feedforward reservoir (MerLin adaptation)
|   |-- qgp_merlin.py        # PQGP: photonic projected-kernel GP (MerLin adaptation)
|   |-- controls_classical.py# stochastic binary reservoir and moving-average controls (fair comparison)
|   |-- experiments.py       # E1-E7 experiment functions
|   `-- analysis.py          # paired 2-SE decision rule and bootstrap CIs
|-- notebook.ipynb           # guided walkthrough (runs in about 1.5 min on CPU)
|-- utils/                   # summarize_results.py, compare_phase5.py, plot_*.py, diagnose_gaps.py, export_unit_records.py,
|                            # execute_notebook.py, select_goiener_subset.py
|-- tests/                   # 63 tests
|-- results/                 # curated summaries (*.json, *.md) and figures (*.png)
`-- outdir/                  # raw runs (not curated)
```

## Install and How to Run

```bash
pip install -r papers/kqrc_qgp_energy_forecasting/requirements.txt   # includes merlinquantum; cu128 torch index
```

**Quick smoke runs** (seconds each):

```bash
python implementation.py --paper kqrc_qgp_energy_forecasting                                   # defaults: QGP, group A, one window
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/smoke.json --device cuda:0
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e3_pkqrc_merlin_smoke.json --device cuda:0
```

**Full experiments**, as run (seed 42; wall-clock on one H100):

```bash
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e3_kqrc_benchmark_original.json   --seed 42 --device cuda:0   # ~20 min
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e3_kqrc_benchmark_per_series.json --seed 42 --device cuda:0   # ~14 min
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e4_kqrc_scaling_original.json     --seed 42 --device cuda:0   # ~19 min
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e5_qgp_groups_original.json       --seed 42                   # ~1 min
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e7_qgp_utility_original.json      --seed 42                   # ~2 min
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e1_kernel_diagnostics_original.json --seed 42                  # ~1 min
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e3_kqrc_benchmark_classical.json  --seed 42 --device cuda:0   # fair-comparison controls, <1 min
```

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `config_snapshot.json`, `run.log`, `run_status.json`,
`metrics.json` and `records.json`.

**Notebook.** `notebook.ipynb` is the guided walkthrough: claims, data, equations, known-answer checks,
a live reduced experiment, and the stored full results with fair baselines, controls, robustness, the
photonic adaptation and the conclusion.
- It runs top to bottom in about 1.5 minutes on CPU, or under 1 minute on a GPU.
- Its live reservoir cells use 8 qubits per customer; the stored results use the paper's 15.
- To execute it in a fresh kernel: `python papers/kqrc_qgp_energy_forecasting/utils/execute_notebook.py
  --output <path>`.

**Summaries and figures** (from the paper folder):

```bash
python utils/summarize_results.py --run-dir outdir/<E3 run> --name e3_kqrc_benchmark
python utils/plot_forecast_comparison.py --run-dir outdir/<E3 run> --name e3_kqrc_benchmark
python utils/compare_phase5.py --c1-run outdir/<E3> --c1-run outdir/<PKQRC> --c1-run outdir/<controls> \
    --c3-run outdir/<E5> --c3-run outdir/<PQGP>
```

## Configuration

- `cli.json` is the authoritative CLI schema. `--experiment` selects the experiment; the global flags
  (`--config`, `--seed`, `--device`, `--data-root`, ...) come from the shared runtime.
- `configs/defaults.json` holds the data rules (window, exclusion < 0.05 kWh/h, 103 customers,
  correlated-subset size 15), the protocol (15 h train / 5 h forecast) and a light default run.

Named configs:

| Config | Experiment |
|---|---|
| `e3_kqrc_benchmark_original.json` | E3/E2: KQRC-RM (15 qubits/customer, 4096 shots, phi in {0, pi/4}, chain coupling, stacked readout) vs ESN-KRR, joint ESN-KRR, RBF-KRR and ridge on lags, persistence; 3 triplets x 5 windows x 3 seeds |
| `e3_kqrc_benchmark_per_series.json` | E3 variant: per-series readout (Eqs. 11-13) |
| `e4_kqrc_scaling_original.json` | E4: 2-15 qubits x {chain, none}, triplet B |
| `e4_kqrc_scaling_triplet_a_diagnostic.json` | E4 on triplet A (gap diagnostic) |
| `e5_qgp_groups_original.json` | E5/E6/E8: QGP (50 Adam iterations, lr in {0.01, 0.05}) vs LMC, RBF, Matern, RQ GPs (300 iterations x 5 restarts) and persistence |
| `e5_qgp_groups_all_pairs.json` | E5 variant: QGP kernel over all qubit pairs |
| `e5_qgp_groups_direct.json` | E5 variant: direct multi-horizon GPs |
| `e7_qgp_utility_original.json` | E7: 100 customers, MPS, one window |
| `e1_kernel_diagnostics_original.json` | E1: N = 40-140, 10 draws |
| `e3_kqrc_benchmark_classical.json` | Fair-comparison controls: stochastic binary reservoir and moving average |
| `e3_pkqrc_benchmark_merlin.json`, `e4_pkqrc_scaling_merlin.json`, `e5_pqgp_groups_merlin.json` | MerLin adaptations |
| `smoke.json`, `*_smoke.json`, `e3_kqrc_timing.json` | smoke and timing runs (not evidence) |

## Data

- **Original data: not obtained.** The E.ON Smart Meter data (hourly, 103 households, winter 2017/18) is
  not public. No copy was found on Zenodo, Hugging Face or an author repository (searched 2026-12-09).
  Every result therefore uses the substitute below and is labelled
  `substitute-data`.
- **Substitute: GoiEner smart meters** (Spanish electricity retailer, real hourly household kWh, covering
  the paper's calendar window).
  - **Location.** Path: `data/kqrc_qgp_energy_forecasting/goiener_smart_meters/`.
    - `imp_csv/<user>.csv`: 500 series (`timestamp,kWh,imputed`; each timestamp is the end of its hour).
    - `source/metadata.csv`, `subset_manifest.json` and `SHA256SUMS.txt`.
  - **Selection of the 500.**
    - Residential customers (CNAE 9820) with all 1488 hours from 2017-12-01 01:00 to 2018-02-01 00:00
      present and none imputed: 6,429 pass.
    - They are shuffled with `random.Random(0)`, and the first 500 are kept.
  - **Rules in `lib/data.py`.**
    - Customers averaging < 0.05 kWh/h are excluded.
    - The first 103 remaining customers are used, and E7 uses the first 100.
    - The paper's "15 most correlated" customers are chosen greedily by Pearson correlation on hours up to
      2018-01-01 (before every forecast window).
    - The paper's groups and triplets use the paper's index sets on that order.
- **Re-acquisition**, from the repository root (downloads about 0.8 GB; keeps about 0.3 GB):

  ```bash
  D=data/kqrc_qgp_energy_forecasting/goiener_smart_meters; mkdir -p "$D/source"
  curl -fL -o "$D/source/imp-pre.tzst" https://zenodo.org/api/records/7362094/files/imp-pre.tzst/content
  curl -fL -o "$D/source/metadata.csv" https://zenodo.org/api/records/7362094/files/metadata.csv/content
  echo "77d549a1dd9fec438505930750e712db  $D/source/imp-pre.tzst" | md5sum -c
  pip install zstandard   # only needed by the selection script
  python papers/kqrc_qgp_energy_forecasting/utils/select_goiener_subset.py "$D/source/imp-pre.tzst" "$D/source/metadata.csv" "$D/imp_csv" 500
  # The script writes subset_manifest.json and SHA256SUMS.txt next to imp_csv/.
  # This hash confirms the same 500 customers as the recorded runs:
  echo "fde9e9e1c9ea1eac1c71b7e6405c7a3e0faf84798802272b6d428e1c97e34ff6  $D/SHA256SUMS.txt" | sha256sum -c
  (cd "$D" && sha256sum -c --quiet SHA256SUMS.txt) && rm "$D/source/imp-pre.tzst"
  ```

- **If the E.ON data is ever provided,** place it in `data/kqrc_qgp_energy_forecasting/eon_smart_meter/`.

## Results Obtained and Comparison with the Paper

**Scope and statistics.**
- Every result is `substitute-data`, simulator only. **Absolute MAE/MSE values are not comparable with
  the paper**; relative improvements, rankings and trends are.
- Units are customer x window pairs. Stochastic models are averaged over their 3 seeds within each unit.
- A difference counts only if |mean paired difference| > 2 SE (predeclared). The CIs are paired-bootstrap
  95% CIs of 1 - MAE_a / MAE_b.
- All numbers are generated by `utils/summarize_results.py` and `utils/compare_phase5.py` from the runs'
  `records.json`.

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 7(a) | C1: KQRC-RM vs ESN-KRR, MAE reduction | +36.9% (triplet B) | +38.6% [27.9, 49.3] (all triplets); +63.3% (triplet B) | +1.7 pp (all triplets) | relative: yes; absolute: n/a (other data) | yes | partially supported (see Fair Baselines) | 3 | `results/e3_kqrc_benchmark_summary.json` |
| Fig. 7(a) | KQRC-RM vs naive persistence | +72% (0.10 vs 0.36) | +28.6% [7.6, 42.5]; triplet B +6.1% (tie) | -44 pp | no | partial | ranking on triplet B differs | 3 | our triplet B is nearly flat (persistence relative error 0.10) |
| Fig. 5 | C8: KQRC-RM per-horizon MAE stable (simulator) | stable | 0.058 / 0.056 / 0.050 / 0.061 / 0.090 kWh for h = 1..5; the classical regressors reach 0.142-0.189 at h = 5 | n/a | n/a | yes | supported (simulator part) | 3 | same source |
| Eqs. 11-13 vs Fig. 1 | Readout ambiguity | n/a | per-series vs stacked: +5.1% (tie) | n/a | n/a | n/a | C1 unchanged | 3 | `results/e3_kqrc_benchmark_with_per_series_summary.json` |
| Fig. 10 | C6: error falls with qubits; entanglement helps | 0.74 -> about 0.30 | flat about 0.09 (triplet B), about 0.41 (triplet A, diagnostic) for 2-15 qubits; coupling a tie at all 14 sizes | n/a | no | no | **unsupported** | 3 | `results/e4_kqrc_scaling*_summary.json` |
| Fig. 7(b) | C3: QGP vs multi-output GP, MAE reduction | +62.0% (group A) | group A +6.0% [-21.5, 25.7] (tie); all groups -18.8% (tie); direct strategy +14.3% (tie) | -56 pp (group A) | no | no | **unsupported** | 3 (identical: θ-invariant) | `results/e5_qgp_groups*_summary.json` |
| Fig. 7(b) | QGP vs naive | +43% (0.16 vs 0.28) | +0.7% [-14.1, 14.8] (tie) | -42 pp | no | no | unsupported | 3 | the classical GPs beat persistence here; the paper's did not |
| Fig. 6 | C5: QGP simulator MSE, groups A / B / C | 0.023 / 0.079 / 0.042 | 0.021 / 0.236 / 0.049 kWh² | n/a (other data) | no | group B hardest in both | partially supported (qualitative) | 3 | same source |
| Fig. 11(a) | E8: QGP NLL convergence | about 15 of 50 iterations | median 32 of 50; dNLL/dθ <= 2e-14 in every fit | +17 iterations | no | converges | partial | 3 | only σ² is effectively trained |
| Table I | C4: 100-qubit tiers (hardware) | 49 / 31 / 20% | simulator QGP 56 / 32 / 12%; classical GPs and persistence 11-15% high tier | n/a | n/a | n/a | hardware not attempted; noise attribution weakened | 1 (`preliminary`) | `results/e7_qgp_utility_summary.json` |
| Fig. 3 | C7: g_CQ grows with sqrt(N); kappa ordering | g_CQ 17 -> 36; kappa_Q < RBF, RQ; > Laplacian, Matern | g_CQ(RBF) 28.5 -> 40.9 (r = 0.43), RQ rising, Matern and Laplacian flat; kappa_Q < RBF, RQ, Matern; > Laplacian | n/a | n/a | partial | partially supported | 10 draws | `results/e1_kernel_diagnostics_summary.json` |

**Seed variability** (SD of the mean MAE across 3 seeds):
- KQRC-RM 0.0007, ESN-KRR 0.0019, joint ESN-KRR 0.0110.
- QGP 0: the seeds only set θ, which is inert.
- All are far below the unit-level SEs (0.01-0.03), so no verdict is seed-driven.

**Gap diagnostics** (`results/gap_diagnostics.json`):
- **QGP overfits.** It has a lower in-sample error than an RBF GP but a higher LOO and first-hour error.
  Its kernel has a fixed prior scale and no bandwidth, and its trainable layer is inert.
- **The paper's classical GP was weaker than persistence**, while ours beat it. This points to a weak
  baseline in the paper.
- **E4 is flat on both an easy triplet (B) and a hard one (A)**, so the missing scaling is not an artefact
  of the triplet.

Figures: `results/e3_kqrc_benchmark.png`, `results/e4_kqrc_scaling.png`, `results/e5_qgp_groups.png`,
`results/e5_qgp_groups_direct.png`, `results/e7_qgp_utility.png` and `results/e1_kernel_diagnostics.png`.

![KQRC-RM benchmark](results/e3_kqrc_benchmark.png)

## Fair Baselines

The advantage axis for both claims is forecast accuracy (MAE, 5-hour horizon, simulator). The comparison
protocol was frozen before the controls ran.
- **Matched for every model:** customers, windows, scaling and training-only hyperparameter selection.
- **Matched for every C1 reservoir:** the same RBF-KRR readout, grid and LOO.
- **Matched for the stochastic control:** the same state size (15 units per customer), shots (4096) and a
  2-value reservoir grid.

**C1 (KQRC-RM).**
- The paper's ESN-KRR does not match KQRC-RM's joint information access, so further controls were run:
  - joint ESN-KRR, RBF-KRR and ridge on lags;
  - a classical **stochastic binary reservoir** (SBR), because KQRC-RM is provably a classical Markov
    chain over measured bits;
  - a **moving-average** level forecaster, a post-hoc mechanism control from the Phase 3 diagnostics.

| System (45 units) | MAE kWh (SE) | KQRC-RM improvement [95% CI] | 2-SE verdict |
|---|---|---|---|
| KQRC-RM (paper method) | 0.0630 (0.0109) | - | - |
| ESN-KRR (paper baseline) | 0.1026 (0.0129) | +38.6% [27.9, 49.3] | KQRC-RM better |
| Joint ESN-KRR | 0.1138 (0.0204) | +44.7% [24.2, 60.1] | KQRC-RM better |
| RBF-KRR on lags | 0.0894 (0.0098) | +29.6% [11.6, 45.7] | KQRC-RM better |
| Ridge on lags | 0.0976 (0.0096) | +35.5% [17.1, 52.4] | KQRC-RM better |
| Persistence | 0.0881 (0.0170) | +28.6% [7.6, 42.5] | KQRC-RM better |
| Stochastic binary reservoir (control) | 0.0808 (0.0107) | +22.1% [12.0, 33.5] | KQRC-RM better |
| Moving average, L by training error (post-hoc control) | 0.0789 (0.0154) | +20.2% [-4.3, 37.3] | **tie** |
| PKQRC (MerLin adaptation; characterization) | 0.0732 (0.0094) | +14.0% [1.7, 26.4] | KQRC-RM better |

**C1 outcome: `PARTIALLY_SUPPORTED`.**
- The reported advantage over ESN-KRR reproduces.
- KQRC-RM beats every matched reservoir and regression baseline, and the random classical stochastic
  reservoir.
- A tuned moving average cannot be separated from it (on triplet B: +3.7%).
- KQRC-RM is exactly classically simulable, so its accuracy is not evidence of a quantum advantage.

**C3 (QGP).** LMC GP is the right baseline family when fitted competently.

| System (75 units) | MAE kWh (SE) | QGP improvement [95% CI] | 2-SE verdict |
|---|---|---|---|
| QGP (paper method) | 0.1620 (0.0266) | - | - |
| LMC GP (paper baseline) | 0.1363 (0.0150) | -18.8% [-55.1, 5.6] | tie |
| GP, shared RBF | 0.1222 (0.0143) | -32.5% [-73.0, -6.6] | tie (|diff| = 1.9 SE) |
| GP, shared Matern-5/2 | 0.1269 (0.0157) | -27.6% [-65.4, -5.1] | tie |
| GP, shared RQ | 0.1281 (0.0157) | -26.5% [-58.1, -5.8] | tie |
| Persistence | 0.1631 (0.0262) | +0.7% [-14.1, 14.8] | tie |
| PQGP (MerLin adaptation; characterization) | 0.1588 (0.0144) | -2.0% [-26.8, 19.0] | tie |

**C3 outcome: `UNSUPPORTED`.** QGP is never better than a classical GP, and it ties persistence.

**Wall-clock** (same H100 machine; per fit, from log timestamps):
- KQRC-RM about 19 s;
- ESN-KRR about 4 s (27-configuration grid);
- lag models, persistence, the moving average and SBR under 1 s;
- GPs about 1 s or less.

Full table: `results/phase5_comparison.md`. Figures: `results/phase5_c1_comparison.png` and
`results/phase5_c3_comparison.png`.

**No quantum or photonic advantage is supported by this evidence.**

![C1 fair comparison](results/phase5_c1_comparison.png)

## Photonic Assessment and MerLin Extension

**Status: `MERLIN_IMPLEMENTATION`** for both models; assessment confidence **medium-high**.
- These are photonic *adaptations* (characterization), not part of the paper reproduction.
- The mappings follow from the models' structure: KQRC-RM's memory is a measured-outcome chain, and the
  QGP kernel is a reduced-state overlap.
- Both run on the MerLin simulator (FOCK space, photon-number-resolving detection, at least 2 photons) under
  the E3 / E5 protocols.
- **Design choices that could move PKQRC's numbers**, none of which the paper can fix: mesh type, data
  encoding, feedforward form, only three sizes, ideal components.

- **PKQRC** (`lib/kqrc_merlin.py`): a measured-feedforward photonic reservoir.
  - Per customer: 6 modes and 3 photons (`[1,0,1,0,1,0]`).
  - Each step: frozen MZI mesh, phases set from the *previous* step's PNR photon counts, mesh, data phase on
    the even modes, mesh, data phase again, mesh, then PNR detection.
  - Neighbouring customers are coupled by count feedforward.
  - Features: shot-averaged photon number per mode, fed into the identical RBF-KRR.
- **PQGP** (`lib/qgp_merlin.py`): one mode per customer, 3 photons.
  - Circuit: beam-splitter ladder, data phases, ladder, data phases, ladder, trainable phases.
  - Kernel: the mean overlap of exact two-mode reduced Fock states (from MerLin FOCK amplitudes).
  - The trainable phases are inert, as θ is in QGP.

| Comparison (all units) | Result | Criterion set before the runs |
|---|---|---|
| PKQRC vs ESN-KRR | +28.6% [19.4, 37.3], better | met |
| PKQRC vs KQRC-RM | KQRC-RM better by 14.0% [1.7, 26.4] | not met (a tie was required) |
| PKQRC modes/photons 4/2, 6/3, 8/4 (triplet B) | relative error 0.161 / 0.186 / 0.154 (chain); coupling never helps | no monotone scaling |
| PQGP vs QGP | +2.0% [-23.5, 21.1], tie | met |
| PQGP vs classical GPs | worse than LMC / RBF / Matern / RQ by 16-30% (2-SE) | the same picture as QGP |

**Reading.**
- The photonic reservoir keeps about three quarters of the reported advantage over ESN-KRR, but does not
  match the qubit reservoir. It also ties the stochastic binary reservoir and the moving average.
- The photonic QGP behaves like QGP.

```bash
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e3_pkqrc_benchmark_merlin.json --seed 42 --device cuda:0
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e4_pkqrc_scaling_merlin.json --seed 42 --device cuda:0
python implementation.py --paper kqrc_qgp_energy_forecasting --config configs/e5_pqgp_groups_merlin.json --seed 42
```

Figures: `results/e3_pkqrc_merlin_vs_phase3.png`, `results/e4_pkqrc_scaling_merlin.png` and
`results/e5_pqgp_merlin_vs_phase3.png`.

## Hardware-Aware Settings

| Field | PKQRC (E3 protocol) | PKQRC sweep (E4 analogue) | PQGP (E5 protocol) |
|---|---|---|---|
| Computation space | FOCK | FOCK | FOCK |
| Detector model | ideal photon-number resolving | ideal PNR | none (exact amplitudes; the kernel is a simulation quantity) |
| Photons / modes | 3 / 6 per customer (18 modes for 3 customers) | 2/4, 3/6, 4/8 | 3 / 5 |
| Input state | `[1,0,1,0,1,0]` | `[1,0,1,0]`, `[1,0,1,0,1,0]`, `[1,0,1,0,1,0,1,0]` | `[1,0,1,0,1]` |
| Encoding | phi + pi x on even modes (twice); feedforward phases pi c/n; coupling phase on mode 0 | same | pi x_i on mode i (twice) |
| Measurement strategy | `MeasurementStrategy.probs(FOCK)`: exact transition tables, then shot sampling | same | `MeasurementStrategy.amplitudes(FOCK)`, then two-mode RDMs |
| Postselection | none | none | none |
| Simulator / QPU | MerLin simulator, H100, float64 | same | MerLin simulator, CPU, float64 |
| Shots | 4096 | 4096 | n/a (exact) |
| Wall-clock | 15.3 s (45 fits) | 31.0 s (90 fits) | 23.9 s (45 fits) |
| Seeds | 42 global; 0, 1, 2 (meshes and shots) | same | 42 global; 0, 1, 2 (phase initialisation) |
| Gradients | none (fixed reservoir, closed-form readout) | none | exact autograd |

**Assumptions.**
- Lossless components, ideal detectors and indistinguishable photons.
- Ideal feedforward latency, with the coupling applied at the next step.
- Simulation only; no hardware validation.

**Scaling limits.**
- The simulation cost grows with the Fock dimension C(m + n - 1, n): 330 at 8 modes and 4 photons.
- PQGP at E7 scale (100 modes) is out of reach for an exact Fock simulation.

## Limitations

- **Substitute data (V3).** Absolute MAE/MSE values cannot be compared with the paper. The customer
  subsets, windows and normalisation follow declared rules, because the paper does not give them.
- **No hardware.** Every `ibm_marrakesh` result (C2, the hardware tiers of C4, E9) is untested.
- **E7 is `preliminary`.** It uses one window and one QGP seed, as in the paper's fixed split.
- **E1 covers only the Fig. 3(b) range** (N = 40-140). The Fig. 3(a) range is undefined in the paper.
- **KQRC-RM features.** These are per-qubit ancilla marginals; the paper's N_b bitstring features are
  unspecified.
- **The moving-average control is post hoc.** It was motivated by a Phase 3 diagnostic and declared before
  it ran, so it qualifies C1 without refuting it.
- **The photonic adaptations are idealised simulations** with only a few design points.

## Tests

The suite has 63 tests, run on the remote GPU machine. They cover:
- the KQRC-RM encoding against dense matrices;
- the ancilla density-matrix equations against the bitstring Markov chain;
- trajectory convergence to the exact marginals;
- MPS against the statevector;
- the θ-invariance of the projected kernel;
- the GP likelihood against scipy;
- LMC against independent GPs;
- closed-form LOO against brute force;
- that no forecast hour enters any fit;
- the data rules, the CLI and smoke runs;
- the MerLin layers (FOCK space, frozen meshes, convergence to the exact Markov chain, kernel PSD and
  invariance);
- the classical controls;
- the paired decision rule.

```bash
cd papers/kqrc_qgp_energy_forecasting
pytest -q
```

## Citation and License

```bibtex
@misc{polche2026hybrid,
  title  = {Hybrid Quantum-Classical Machine Learning Algorithms for Multi-Output
            Time-Series Forecasting at Utility Scale},
  author = {Polch{\'e}, Mackenson and Puram, Varun and Lal, Aditi and Golletz, Weronika
            and Arrow, Joan {\'E}tude and Sahgal, Vardaan and Ghosh, Kumar
            and Cortiana, Giorgio and O'Meara, Corey},
  year   = {2026},
  eprint = {2605.24252},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```

The substitute data is GoiEner smart meters data (Zenodo 10.5281/zenodo.7362094), CC BY-SA 4.0. Cite the
dataset authors when reusing it.
