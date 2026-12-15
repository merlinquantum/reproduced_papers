# Machine Learning on Quantum Experimental Data toward Solving Quantum Many-Body Problems — Reproduction

## Reference and Attribution

- **Paper:** "Machine learning on quantum experimental data toward solving quantum many-body problems"
- **Authors:** Gyungmin Cho, Dohun Kim
- **Venue:** Nature Communications 15, 7552 (2024)
- **Links:** DOI [10.1038/s41467-024-51932-3](https://doi.org/10.1038/s41467-024-51932-3), arXiv [2310.19416](https://arxiv.org/abs/2310.19416)
- **Original repository:** none. The paper has no code-availability section, and its data are "available from the corresponding author upon request" (checked 2026-12-10).
- **Licence notes:** the arXiv preprint is CC BY 4.0 and the published article is CC BY-NC-ND 4.0. Cite the Nature Communications article when reusing these results. All code in this folder was written for this reproduction.

## Original Paper

The paper asks whether classical machine learning trained on noisy measurement data from a quantum processor can solve many-body problems that the device itself prepares. All data come from IBM superconducting processors (ibm_sherbrooke, up to 44 qubits), after error reduction.

| Part | Problem | Model | Data | Metric | Main claim |
|---|---|---|---|---|---|
| Fig. 2 (E1–E3) | Predict 12-mode free-fermion correlation matrices of a hopping model | Kernel ridge regression (KRR): Gaussian, neural-tangent (NTK) and modified Dirichlet kernels | 200 hardware points, post-selected and McWeeny-purified; test labels from exact diagonalization (ED) | RMSE vs ED | Test RMSE 0.0168, decreasing with N, robust across ridge λ. Transfers to the SSH model without new experiments. |
| Fig. 3 (E5–E7) | Classify 44-qubit symmetry-protected topological (SPT) vs trivial phases | Classical-shadow kernel → kernel PCA → SVM | Hardware classical shadows (T = 100 snapshots per state) | Classification error / success | ≈0 error with ℤ2⊗ℤ2 or time-reversal (TRS) symmetry, where string-order parameters (SOP) fail. Fails without symmetry (≈0.37). Generalises to cluster-Ising ground states (0.945). |
| Fig. 4 (E8–E9) | Separate a d = 5 surface-code state from trivial states | Unsupervised shadow-kernel PCA | 25-qubit hardware shadows, local-unitary depth d_LU = 0…5 | Separation along PC1 | Separable at small d_LU, fading beyond ≈2. A non-topological control does not separate. |
| Fig. 5 (E10) | Detect topological order in 9-qubit states | Linear classifier on 15 subsystem Rényi-2 entropies | Hardware tomography with measurement-error mitigation (MEM) | Classification error | Error ≈0.04, vs 0.32 for the Rényi-2 topological entanglement entropy (TEE). MEM raises success from 0.942 to 0.959. |

The paper claims no quantum advantage: the learners are classical, and the claims concern learning from noisy quantum data. A fuller analysis with locations in the paper is in `PAPER_ANALYSIS.md`.

## Reproduction Scope, Claims, and Deviations

**Status: `PARTIALLY_FEASIBLE`, run end to end on substitute data (evidence level V4).** Every experiment in scope ran to completion with 5 seeds, 10 instances or 10 repeats as listed. The paper's hardware data are not public, so every "experimental" dataset is replaced by a simulation with a noise model calibrated to the paper (see [Data](#data)). The results test whether the *methods* support the claims under hardware-like noise. They are **not** reproductions of the ibm_sherbrooke numbers.

| Experiment (paper item) | Status |
|---|---|
| E1 (Fig. 2c,d), E2 (Fig. 2e–g, S9), E3 (Fig. S8) | reproduced (V4) |
| E5 (Fig. 3c), E6 (Fig. 3d–f, S12), E7 (Fig. 3g) | reproduced (V4) |
| E8 (Fig. 4c), E9 (Fig. 4d) | reproduced (V4); E9 PARTIAL because the paper does not specify the control construction |
| E10 (Fig. 5b, SI 5.4) | reproduced (V4) |
| E4 (Fig. S10 error-reduction ablation), E11–E13 (supplementary simulations) | deferred by the user |
| E14 (hardware-only details) | excluded |

**Claims tested** (full inventory with confounders in `LOG.md` → Claim Inventory):
- C1/C2: KRR accuracy and the need for error reduction.
- C3: transfer to SSH.
- C4: SPT classification.
- C5: cluster-Ising generalisation.
- C6: surface code.
- C7: aggregate "effective up to 44 qubits". Only consistency under the noise model can be shown.
- C8: scaling.
- C9: kernel ranking.
- C10: λ robustness.
- C11: TRS dispersion.
- C12: Rényi-2 beats TEE.
- C13: MEM.

**Deviations and additions.** Each was decided and logged before the affected runs.
1. **Substitute data (V4).**
   - The noise is depolarizing at the paper's Supp. Table 1 rates, rescaled once per task family to match one hardware statistic: raw regression RMSE 0.0244, cluster stabilizer 0.876, surface-code stabilizer 0.733. These calibration targets are inputs, not results.
   - Coherent errors, crosstalk, drift and leakage are not modelled.
2. **Unspecified details fixed by one documented choice each** (`LOG.md` → Implementation decisions). These cover:
   - the RMSE definition: all 144 entries, averaged over points;
   - the NTK: analytic ReLU, depth 1–3;
   - the normalized shadow kernel with inductive kernel PCA;
   - SVM C ∈ {0.1, 1, 10} by leave-one-out;
   - the SPT gate layouts and the no-symmetry gate set;
   - the surface-code control state;
   - the E10 random-circuit layer order: single-qubit gates first, chosen in Phase 03 because the paper's printed weights only work with it.
3. **Simulator substitutions.**
   - 44-qubit states use MPS (quimb), and 44-site DMRG uses χ ≤ 100.
   - Surface-code shadows are sampled from MPS instead of statevectors. This gives the same distribution and is faster.
4. **Added metrics:**
   - AUC for the unsupervised Fig. 4;
   - an off-diagonal-only RMSE as an ambiguity check;
   - the best-length SOP threshold classifier for E5.
5. **Added baselines** (planned in Phase 1):
   - a mean-predictor floor and an exact-label ceiling for KRR;
   - local-Pauli linear and RBF SVMs on the same shadows for E6 and E7.
6. **Added ablations:**
   - E6 with equal noise in both phases;
   - E10 with the alternative layer order (`cx_first`).
7. **Photonic adaptation (not in the paper):** E1–E3 on a simulated MerLin linear-optical chip. See [Photonic Assessment and MerLin Extension](#photonic-assessment-and-merlin-extension).
8. **Precision and hardware.**
   - float64 / complex128 throughout.
   - CPU only on an Apple M2 laptop: no GPU, no QPU, no remote execution.

## Project Layout

```text
papers/ml_on_quantum_experimental_data/
├── README.md, PAPER_ANALYSIS.md, LOG.md, FEEDBACK.md, INSIGHTS.md, CONFLUENCE.md
├── cli.json                 # paper-specific CLI flags (authoritative)
├── configs/                 # defaults + one JSON per experiment / variant
├── lib/
│   ├── runner.py            # train_and_evaluate(cfg, run_dir): dispatch on cfg["experiment"]
│   ├── experiments.py       # one function per experiment family (+ timing benchmark)
│   ├── data.py              # dataset generation, caching, RNG streams
│   ├── fermions.py          # hopping/SSH models, Givens circuits, McWeeny purification
│   ├── kernels.py           # Gaussian, NTK, Dirichlet regression kernels
│   ├── shadows.py           # classical shadows, shadow kernel, local-Pauli features
│   ├── classifiers.py       # kernel PCA + SVM, feature SVMs, threshold classifier
│   ├── spt.py, mps.py       # 44-qubit SPT states, string order (MPS)
│   ├── cluster_ising.py     # DMRG ground states of H_CI
│   ├── surface_code.py      # d = 5 surface code, trivial and control states
│   ├── renyi.py             # 9-qubit Rényi-2 features, TEE, MEM
│   ├── photonic_merlin.py   # MerLin adaptation of E1–E3
│   ├── plotting.py          # shared figure code and paper target values
│   └── experiment_logging.py
├── tests/                   # 89 tests (pytest)
├── utils/                   # plotting, summary, comparison and check scripts
├── results/                 # curated figures and tables used in this README
├── outdir/                  # raw timestamped runs (disposable)
└── notebook.ipynb
```

`utils/hamiltonian.py` and `utils/Hamiltonian.jl` are the user's own files and are not used by the reproduction.

## Install and How to Run

```bash
cd papers/ml_on_quantum_experimental_data
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Tested with Python 3.13.7, MerLin (pip `merlinquantum` 0.4.2, whose `merlin.__version__` reports 0.4.1) and Perceval 1.3.2 (`requirements.txt` pins the rest).

**Smoke run** (seconds), from the repository root:

```bash
python implementation.py --paper ml_on_quantum_experimental_data --config configs/defaults.json --seed 42
```

**Paper-setting runs**, from the repository root. Wall-clock is compute time on the M2; data caches are shared between experiments.

```bash
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e1_original.json --seed 0   # E1, ~23 min
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e2_original.json --seed 0   # E2, <1 min (E1 cache)
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e3_original.json --seed 0   # E3, ~3 min
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e6_original.json --seed 0   # E5+E6, ~8 min
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e7_original.json --seed 0   # E7, ~4 min
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e8_original.json --seed 0   # E8+E9, ~25 min
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e10_original.json --seed 0  # E10, ~17 min
```

From inside the paper folder, use `python ../../implementation.py --config configs/<x>.json --seed 0`. The `--seed` flag sets the run seed; each config lists its data seeds, instances or repeats under `seeds`.

**Variants, MerLin and comparison:**

```bash
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e6_equal_noise.json --seed 0   # E6 equal-noise ablation
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e6_none_pauli_gates.json --seed 0   # C4 sensitivity: no-symmetry gate set, ~3 min
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e10_cx_first.json --seed 0     # E10 alternative layer order
python implementation.py --paper ml_on_quantum_experimental_data --config configs/e1_merlin.json --seed 0        # MerLin E1, ~16 min
python implementation.py --paper ml_on_quantum_experimental_data --config configs/fair_timing.json --seed 0      # wall-clock benchmark, ~2 min
```

Also available: `e2_merlin.json`, `e3_merlin.json`, `e1_merlin_shot_noise.json`, `merlin_smoke.json`, the `calibration_*.json` noise-scale calibrations, and the `*_reduced.json` quick variants.

**Outputs.** Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `config_snapshot.json`, `run.log`, `run_status.json` and `metrics.json`. The curated tables and figures in `results/` are regenerated from those run directories (exact run IDs in `LOG.md`):

```bash
.venv/bin/python utils/summarize_results.py outdir/<run> ...        # results/summary.{md,json}
.venv/bin/python utils/plot_paper_comparison.py outdir/<run> ...    # results/paper_comparison.png
.venv/bin/python utils/plot_results.py outdir/<run>                 # per-experiment figures
.venv/bin/python utils/lambda_grid_table.py outdir/<e3 run>         # results/e3_lambda_grid.{md,json}
.venv/bin/python utils/compare_merlin.py --e1 ... --e2 ... --e3 ... # results/merlin_comparison.*
.venv/bin/python utils/fair_comparison.py --e1 ... --timing ...     # results/fair_comparison.*
```

**Notebook.** `notebook.ipynb` is the guided walkthrough: claims, method, known-answer checks, a reduced live regression and a live 44-qubit SPT check, the headline results, fair baselines, controls, robustness, the photonic extension and claim-level verdicts. It runs top to bottom in about 4 minutes on a laptop CPU. Run it from this folder with the paper venv as its kernel (`ipykernel` is in `requirements.txt`). Full-size results are loaded from `results/notebook_evidence.json`, which is regenerated from the stored runs with:

```bash
.venv/bin/python utils/export_notebook_evidence.py --run e1=outdir/<run> --run e6=outdir/<run> ...   # exact run IDs in LOG.md
```

## Configuration

- **`configs/defaults.json`:** a lightweight runnable default (the smoke run). Named configs overlay it.
- **`cli.json`:** the authoritative CLI schema. Paper flags:
  - `--seeds INT [INT ...]` overrides `seeds`;
  - `--cache true|false` sets `data.cache`.

  The shared runtime adds `--config`, `--seed`, `--dtype`, `--device`, `--log-level`, `--outdir` and `--data-root`.
- **Required keys in every experiment config:**
  - `experiment`: the dispatch key in `lib/runner.py`. Values: `regression`, `spt_classification`, `cluster_ising`, `topological`, `renyi`, `calibration`, `timing_benchmark`.
  - `variant`
  - `seeds`
  - a `data.<family>` block with the generator parameters and the calibrated `noise_scale`.
- **Ambiguity choices exposed as keys:**
  - `data.renyi.layer_order`: `single_first` (primary) or `cx_first`;
  - `data.spt.noise_mode`: `phase` (primary, phase-dependent noise as on hardware) or `equal`;
  - `data.regression.platform`: `qubit_noise_model` (primary) or `photonic_merlin`.
- **Model selection** happens inside each run, with rules fixed before execution:
  - ridge λ from the paper's grid {0.0125 … 8} by minimum validation RMSE, per kernel, N and label source;
  - SVM C ∈ {0.1, 1, 10} by leave-one-out accuracy, ties to C = 1.

## Data

| Dataset | Paper source | What this reproduction uses | Path |
|---|---|---|---|
| E1–E3 training data | ibm_sherbrooke, 12 qubits, 200 points | Simulated Givens circuits: depolarizing + readout noise, Pauli trajectories, 20,000 shots × 12 settings, then post-selection and McWeeny. Noise scale 1.25 matches raw RMSE 0.0244. | generated, cache `data/ml_on_quantum_experimental_data/simulated_noise_model/` |
| E1–E3 validation and test labels | ED | ED: 1,000 validation and 10,000 test points; 7 SSH points | generated |
| E5–E7 SPT shadows | ibm_sherbrooke, 44 qubits, T = 100 | MPS states with end-of-circuit depolarizing per qubit (phase-dependent gate counts), scale 1.1719 matched to cluster stabilizer 0.876 | generated + cache |
| E7 test states | DMRG | DMRG χ ≤ 100, 40 states, balanced labels | generated |
| E8–E9 surface-code shadows | ibm_sherbrooke, 25 qubits, T = 300 | MPS sampling with virtual local-unitary layers; noise matched to stabilizer 0.733 | generated + cache |
| E10 tomography | ibm_sherbrooke, 9 qubits | 81-basis simulated tomography, Hradil MLE, calibrated readout response for MEM | generated |
| MerLin E1–E3 data | — (adaptation) | MerLin FOCK simulation, σ = 0.035 rad angle noise, 20,000 shots | generated + cache `s1_regression_photonic` |

- **Acquisition.** The hardware data are not deposited anywhere: we checked the journal's Source Data, Zenodo, Hugging Face and GitHub. A real substitute does not exist either. The fallback is therefore the synthetic specification in `LOG.md` → Synthetic Data Specification (Phase 2), recorded as `SYNTHETIC_FALLBACK_SPECIFIED`.
- **Generation and caching.** Data are generated on the fly from (config, seed). Every random stream is derived from `(seed, stream name)` via `lib.data.rng_for`. Caches are keyed by a hash of the generator config plus `GENERATOR_VERSION`.
- **Data root.** It defaults to `<repo>/data/ml_on_quantum_experimental_data/`. Override it with `DATA_DIR` or `--data-root`.
- **Paper sources.** The paper PDF, Supplementary Information and Peer Review File are cached in `data/ml_on_quantum_experimental_data/sources/`.
- **If the authors share the hardware data,** place them in `data/ml_on_quantum_experimental_data/ibm_sherbrooke_hardware/`. The expected layout is in `LOG.md` → Data Acquisition Log.

## Results Obtained and Comparison with the Paper

**Scope label: `substitute-data` (V4), locally executed, CPU simulation.**
- Reproduced values are mean ± 95% CI half-width (1.96·s/√n, sample std) over the stated n, read from `metrics.json` by `utils/summarize_results.py`.
- Paper values marked ≈ are read off figures. The others are stated in the paper's text: E3 0.0183, E7 0.945, E10 0.058 / 0.041 / 0.32. Locations are in `PAPER_ANALYSIS.md` §4.
- Delta = reproduced − paper.
- "Metric agreement" uses the success criteria declared before any run (`LOG.md` → Strategy and Key Decisions); where none was declared, it asks whether the paper value lies within ×1.5.

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 2d (E1) Gaussian, N=200 | C1 | ≈0.022 | 0.0223 ± 0.0003 | +0.0003 | Yes | Yes: decreases with N | PARTIALLY SUPPORTED (figure value reached; text value 0.0168 not reached) | 5 | Text value 0.0168 matches only purified predictions (0.0181, seed 0) |
| Fig. 2d (E1) NTK(2), N=200 | C1, C9 | ≈0.022 | 0.0207 ± 0.0001 | −0.0013 | Yes | Yes | SUPPORTED | 5 | |
| Fig. 2d (E1) Dirichlet, N=200 | C9 | ≈0.040 | 0.0594 ± 0.0007 | +0.019 | No (×1.49) | Yes: worst kernel | SUPPORTED (ranking) | 5 | Residual gap unresolved; kernel checked against its source |
| Fig. 2d red line (E1) raw training RMSE | C2 | 0.0244 | 0.0244 | 0 | calibration input | — | N/A | 5 | Not a result: this is the noise calibration target |
| Fig. 2d (E1) raw-label KRR, N=200 | C2 | not reported | 0.0334 ± 0.0002 | N/A | N/A | Yes: mitigation helps | SUPPORTED | 5 | Added control |
| Fig. 2d inset (E1) 1/RMSE vs log N | C8 | linear | corr 0.990 (Gaussian), 0.999 (NTK) | N/A | Yes | Yes | SUPPORTED | 5 | Only one decade of N |
| Fig. 2f (E2) SSH RMSE, Gaussian mean | C3 | ≈0.0105 | 0.0146 ± 0.0022 | +0.0041 | Yes (×1.39) | Yes | SUPPORTED | 5 | SSH is inside the hopping family: interpolation |
| Fig. 2g (E2) edge correlation at w = 1.75 | C3 | follows ED (≈0.32) | Gaussian 0.361 ± 0.015, NTK(2) 0.329 ± 0.009 (ED 0.319) | +0.042 / +0.010 vs ED | NTK yes; Gaussian overshoots | Yes | SUPPORTED (trend) | 5 | Gaussian overshoots at large w and dips slightly below 0 at small w; NTK within 0.016 of ED everywhere |
| Fig. S8 (E3) Gaussian at best λ | C10 | 0.0183 (λ≈0.05) | 0.0223 ± 0.0003 (λ=0.0125) | +0.0040 | Yes (×1.22) | Partly | PARTIALLY SUPPORTED | 5 | Full grid below |
| Fig. S8 (E3) Gaussian at λ = 8 | C10 | ≈0.038 | 0.0491 ± 0.0003 | +0.011 | Yes (×1.29) | Partly: same ×2 rise, but monotonic with no interior minimum | PARTIALLY SUPPORTED | 5 | Cleaner simulated labels need less regularisation |
| Fig. 3c (E5) best-length SOP threshold, ℤ2⊗ℤ2 / TRS / none | C4 | SOPs ≈0 in both phases: fail | 0.14 ± 0.05 / 0.015 ± 0.015 / 0.43 ± 0.08 | N/A | No on TRS | No: SOP works on TRS | weakens C4 | 10 | Exact noisy MPS SOP; favours the SOP |
| Fig. 3d (E6) shadow kernel, ℤ2⊗ℤ2 | C4 | ≈0.00 | 0.000 ± 0.000 | 0 | Yes | Yes | SUPPORTED vs SOP; tie vs Pauli SVM | 10 | |
| Fig. 3d (E6) shadow kernel, TRS | C4 | ≈0.01 | 0.015 ± 0.015 | +0.005 | Yes | Yes | tie vs SOP and Pauli RBF | 10 | |
| Fig. 3d (E6) shadow kernel, no symmetry | C4 | ≈0.37 | 0.465 ± 0.029 | +0.095 | Yes (≥ 0.25 declared) | Yes: fails | method failure reproduced with Haar-random gates; a local-Pauli RBF SVM gets 0.005. With the paper-form Pauli-rotation gates the shadow kernel succeeds (0.015 ± 0.015) and ties the SVM (0.000): see the sensitivity row in Fair Baselines | 10 | Phase 05: C4 "shadow kernel needed" UNSUPPORTED |
| Fig. 3e,f (E6) TRS vs ℤ2⊗ℤ2 dispersion | C11 | TRS more dispersed | trivial-class spread 0.31 vs 0.07 | N/A | Yes | Yes | SUPPORTED | 10 | |
| Fig. 3g (E7) cluster-Ising success | C5 | 0.945 | 0.960 ± 0.008 | +0.015 | Yes (≥ 0.85 declared) | Yes | PARTIALLY SUPPORTED | 10 | Pauli linear SVM 0.970: tie |
| Fig. 4c (E8) surface code PC1 AUC, d_LU 0…5 | C6 | separates at 0, fades after ≈2 | 1.00, 1.00, 0.62, 0.59, 0.55, 0.61 | N/A | Yes | Yes | SUPPORTED | 5 | AUC added (paper is qualitative) |
| Fig. 4d (E9) control PC1 AUC, d_LU 0…5 | C6 | no separation | 1.00, 0.56, 0.60, 0.61, 0.65, 0.71 | N/A | No at d_LU = 0 | No at d_LU = 0, Yes from d_LU = 1 | PARTIAL | 5 | Control construction unspecified; ours is entangled |
| Fig. 5b (E10) ML error, raw | C12 | 0.058 | 0.044 ± 0.024 | −0.014 | Yes | Yes | SUPPORTED | 5 × 100 test sets | |
| Fig. 5b (E10) ML error, MEM | C12, C13 | 0.041 | 0.018 ± 0.012 | −0.023 | Yes | Yes | C12 SUPPORTED; C13 UNRESOLVED | 5 × 100 | MEM gain within seed variability |
| Fig. 5b (E10) TEE error | C12 | 0.32 | 0.240 ± 0.001 | −0.080 | Yes (×0.75) | Yes: TEE much worse | SUPPORTED | 5 × 100 | Paper's printed ML weights give 0.042 |
| SI 5.4.4 (E10) MEM success | C13 | 0.942 → 0.959 | 0.956 → 0.982 (1 − error) | N/A | direction only | Yes | UNRESOLVED | 5 | Tie rule (Phase 05) |
| E1/E6/E7/E8 aggregate | C7 | effective to 44 qubits | consistent under the noise model | N/A | N/A | N/A | PARTIALLY SUPPORTED | — | "Experimental" part untestable without hardware data |

![Paper vs reproduction](results/paper_comparison.png)

Per-experiment figures are in `results/`. Each is regenerated with `utils/plot_results.py <run>`:
- `e1_original_learning_curve.png`
- `e2_original_ssh_transfer.png`
- `e3_original_lambda_sweep.png`
- `e6_original_spt_errors.png`, `e6_original_spt_projection.png`, `e6_original_string_order.png`
- `e7_original_cluster_ising.png`
- `e8_original_topological.png`
- `e10_original_renyi.png`

### E3 ridge-λ grid (complete)

E3 is a reported analysis over the paper's full λ grid, not a selection sweep. Its parameters:
- run `run_20261210-174910`, 5/5 seeds completed (complete);
- N = 200, mitigated labels;
- metric: test RMSE vs ED, lower is better;
- closed-form fit, so there are no checkpoints;
- every candidate is reported and none is selected.

The table is generated by `utils/lambda_grid_table.py`; source: `results/e3_lambda_grid.md`.

| λ | Dirichlet | Gaussian | NTK(1) | NTK(2) | NTK(3) |
|---|---|---|---|---|---|
| 0.0125 | 0.0594 ± 0.0007 | 0.0223 ± 0.0003 | 0.0205 ± 0.0001 | 0.0207 ± 0.0001 | 0.0210 ± 0.0001 |
| 0.025 | 0.0597 ± 0.0007 | 0.0224 ± 0.0003 | 0.0210 ± 0.0001 | 0.0210 ± 0.0001 | 0.0213 ± 0.0001 |
| 0.05 | 0.0604 ± 0.0007 | 0.0230 ± 0.0003 | 0.0219 ± 0.0001 | 0.0215 ± 0.0001 | 0.0217 ± 0.0001 |
| 0.125 | 0.0622 ± 0.0007 | 0.0246 ± 0.0003 | 0.0237 ± 0.0001 | 0.0229 ± 0.0001 | 0.0229 ± 0.0001 |
| 0.25 | 0.0653 ± 0.0007 | 0.0266 ± 0.0003 | 0.0255 ± 0.0001 | 0.0245 ± 0.0001 | 0.0243 ± 0.0001 |
| 0.5 | 0.0712 ± 0.0007 | 0.0290 ± 0.0003 | 0.0276 ± 0.0001 | 0.0266 ± 0.0001 | 0.0264 ± 0.0001 |
| 1 | 0.0818 ± 0.0006 | 0.0319 ± 0.0003 | 0.0301 ± 0.0002 | 0.0295 ± 0.0002 | 0.0295 ± 0.0002 |
| 2 | 0.0987 ± 0.0005 | 0.0355 ± 0.0003 | 0.0339 ± 0.0002 | 0.0338 ± 0.0002 | 0.0342 ± 0.0002 |
| 4 | 0.1215 ± 0.0003 | 0.0409 ± 0.0003 | 0.0397 ± 0.0002 | 0.0402 ± 0.0002 | 0.0408 ± 0.0002 |
| 8 | 0.1466 ± 0.0002 | 0.0491 ± 0.0003 | 0.0474 ± 0.0002 | 0.0481 ± 0.0002 | 0.0488 ± 0.0002 |

RMSE rises monotonically with λ for every kernel. At small λ the three NTK depths are within about 0.0005 of each other. No hyperparameter selection sweep was run anywhere else: λ and C are chosen inside each run by the fixed rules in [Configuration](#configuration).

### Main divergences and their diagnosis

Full detail is in `LOG.md` → Results (Phase 03) and Gap diagnosis.
- **E1 text value 0.0168 vs our 0.0223.** The paper's text value is most consistent with RMSE on McWeeny-purified *predictions*: 0.0181 on seed 0. Fig. 2d (≈0.022) matches our primary definition.
- **Dirichlet about 1.5× the paper.** The kernel was checked against its definition, and the SSH Dirichlet values do match the paper. The remaining gap is unresolved. Nothing was tuned to close it.
- **E3 has no interior minimum.** Simulated mitigated labels are cleaner than the hardware labels, so less regularisation helps. Below the paper's grid the RMSE is flat.
- **E6 local-Pauli SVMs match or beat the shadow kernel**, including in the equal-noise ablation (`run_20261211-103753`: 0, 0, 0.02). This is not a noise confound. Whether they *beat* it without symmetry depends on the unspecified gate set. With the paper's exp(iθP) gate form (`configs/e6_none_pauli_gates.json`), both the shadow kernel and the SVM succeed. See [Fair Baselines](#fair-baselines).
- **E9 control separates at d_LU = 0.** Our control is an entangled state, while d_LU = 0 trivial states are product states. The paper does not specify its control.
- **E10 random-layer order.** With single-qubit gates first (primary), the paper's printed weights give 0.042 error. With CX gates first they give 0.404 (`configs/e10_cx_first.json`, kept as a variant).

## Fair Baselines

The plan was fixed in Phase 1 and frozen with a tie rule in `LOG.md` → Phase 5 Comparison Plan before the comparison table was generated.
- **Tie rule:** |Δ| ≤ max(CI95); classification errors also tie when |Δ| ≤ 0.05.
- **Baselines used:**
  - KRR claims: mean-predictor floor, raw-label control, exact-label ceiling.
  - SPT and cluster-Ising claims: local-Pauli linear and RBF SVMs on the *same* shadows: every single-qubit and nearest-neighbour two-qubit Pauli expectation, 528 per state on the periodic 44-qubit SPT chain and 519 on the open cluster-Ising chain. They use the same splits and the same C grid as the shadow kernel, and γ = "scale" for both.
  - E10: the paper's TEE.
- **Deviation:** the Pauli SVMs were planned with a small γ grid but ran at γ = "scale" only. This weakens the baseline, so it cannot bias the comparison against the shadow kernel.

| Claim | Fair baseline | Method | Baseline | Decision | Outcome |
|---|---|---:|---:|---|---|
| C1/C2 | Mean predictor / raw labels / exact labels (ceiling) | 0.0223 ± 0.0003 | 0.0626 / 0.0334 / 0.0216 | better / better / ceiling better by 3% | SUPPORTED against the baselines (C1 overall: PARTIALLY SUPPORTED, text value) |
| C9, C3 | Dirichlet kernel, same data | 0.0223 (G), 0.0207 (NTK) | 0.0594 | better | SUPPORTED |
| C4 ℤ2⊗ℤ2 | SOP / Pauli linear / Pauli RBF | 0.000 | 0.140 / 0.000 / 0.000 | better / tie / tie | UNSUPPORTED (as "shadow kernel needed") |
| C4 TRS | SOP / Pauli linear / Pauli RBF | 0.015 ± 0.015 | 0.015 / 0.410 / 0.005 | tie / better / tie | |
| C4 none (Haar gates, primary) | SOP / Pauli linear / Pauli RBF | 0.465 ± 0.029 | 0.430 / 0.480 / 0.005 | tie / tie / baseline better | |
| C4 none (Pauli-rotation gates, sensitivity check) | SOP / Pauli linear / Pauli RBF | 0.015 ± 0.015 | 0.330 / 0.390 / 0.000 | better / better / tie | the SVM's win without symmetry depends on the gate set |
| C5 | Pauli linear SVM | 0.960 ± 0.008 | 0.970 ± 0.007 | tie | PARTIALLY SUPPORTED |
| C6 | Paper's control (our construction) | AUC 1.00 at d_LU = 1 | 0.56 | better at d_LU = 1 only | PARTIALLY SUPPORTED |
| C12 | Rényi-2 TEE | 0.018 ± 0.012 | 0.240 ± 0.001 | better | SUPPORTED |
| C13 | Same classifier on raw data | 0.018 ± 0.012 | 0.044 ± 0.024 | tie | UNRESOLVED |

![Fair comparison](results/fair_comparison.png)

**Wall-clock** (`run_20261211-120618`; Apple M2, Python 3.13.7, single process, median of 3 repeats):

| System | Workload | Median seconds |
|---|---|---|
| Shadow-kernel PCA + SVM | one E6 instance (40 states × 100 snapshots, 44 qubits) | 3.43–3.52 |
| Local-Pauli linear / RBF SVM | same instance | 0.10–0.11 |
| SOP threshold | same instance, precomputed SOP values | 0.004–0.005 |
| KRR Gaussian / NTK(2) / Dirichlet | N = 200 fit + 10,000 predictions | 0.052 / 0.406 / 1.162 |
| Data generation per point | qubit noise model vs MerLin photonic simulation | 0.415 vs 0.222 |

The full pairwise table, with run counts, commensurability statuses and paper values listed separately, is in `results/fair_comparison.md`. It is regenerated by `utils/fair_comparison.py`; the exact command is in `LOG.md` → Results (Phase 05). No quantum-advantage claim is made: the paper makes none, and none of these results would support one.

## Photonic Assessment and MerLin Extension

**Status: `PARTIAL_MERLIN_TRANSLATION`.** This is an adaptation, not part of the paper reproduction.

**Translated (E1–E3).**
- **Physics.** The paper's free-fermion state is a 6-particle Slater determinant in 12 modes, prepared by 36 Givens rotations. On a linear-optical chip the same rotations are beam splitters acting on 6 single photons. For photons injected into distinct modes, the one-body correlation ⟨a_i†a_j⟩ is identical to the fermionic one, whatever the photon statistics or distinguishability.
- **Tests.** Noiseless MerLin output equals ED to 1e-10, and is unchanged at indistinguishability 0.5 vs 1. This makes the photonic chip a native data source for the regression task.
- **Pipeline.** Everything downstream of the training data is unchanged: KRR, splits, ED labels, metrics and seeds.
- **Code:** `lib/photonic_merlin.py` and `data.regression.platform = "photonic_merlin"`.

**Not translated (E5–E10).** The SPT, surface-code and Rényi experiments use qubit stabilizer states. Linear optics can make these only with post-selected entangling gates, which keep no photonic-specific role. The 44-qubit case would also need 88 modes with 44 photons, which is beyond simulation. The reasoning and the alternatives considered are in `LOG.md` → Photonic Assessment.

| Training-data source | Gaussian | NTK(2) | Dirichlet | Train RMSE raw → mitigated |
|---|---:|---:|---:|---|
| Qubit noise model (reproduction) | 0.0223 ± 0.0003 | 0.0207 ± 0.0001 | 0.0594 ± 0.0007 | 0.0244 → 0.0058 |
| MerLin chip, σ = 0.035 rad | 0.0257 ± 0.0003 | 0.0222 ± 0.0001 | 0.0601 ± 0.0007 | 0.0215 → 0.0172 |
| MerLin chip, σ = 0 (shot noise only) | 0.0218 ± 0.0003 | 0.0204 ± 0.0001 | 0.0593 ± 0.0007 | 0.0040 → 0.0027 |

Test RMSE vs ED at N = 200, mean ± 95% CI over 5 seeds.

![MerLin comparison](results/merlin_comparison.png)

**Preservation criteria** (declared in the Phase 4 plan) all hold:
- E1 test RMSE within ×1.5 of the reproduction: ×1.15 Gaussian, ×1.08 NTK;
- kernel ranking preserved;
- learning curves decrease;
- E2 SSH RMSE within ×1.5 (×1.45, ×1.18), with the Gaussian edge correlation at w = 1.75 within 0.036 of ED (largest deviation over w: 0.040; NTK 0.015).

**The main difference.** McWeeny purification barely helps against coherent beam-splitter errors (0.0215 → 0.0172). A mis-programmed chip still prepares a valid Slater determinant, just the wrong one, and purification cannot detect that. At comparable raw error (0.0215 photonic vs 0.0244 qubit; the photonic labels are even slightly cleaner before mitigation) the photonic data therefore give 8–15% higher KRR error. No advantage is claimed.

## Hardware-Aware Settings

These settings apply to all MerLin runs: `merlin_smoke`, `calibration_regression_photonic`, `e1_merlin`, `e1_merlin_shot_noise`, `e2_merlin` and `e3_merlin`.

| Field | Value |
|---|---|
| Computation space | `ComputationSpace.FOCK` |
| Detector model | Photon-number-resolving. Threshold detectors would undercount bunched outcomes and bias ⟨n_i⟩. |
| Photon number / modes | 6 photons / 12 modes |
| Input state | \|1,1,1,1,1,1,0,0,0,0,0,0⟩ |
| Encoding | 36 Givens angles from the paper's decomposition, set as `BS.Ry(2θ)` input parameters. Not trained. |
| Measurement strategy | `MeasurementStrategy.probs(FOCK)`, 12 settings per point: identity plus 11 round-robin 50:50 pair mixers |
| Post-selection | None (lossless model) |
| Simulator or QPU | Simulator only: MerLin (`merlinquantum` 0.4.2, reports 0.4.1) / Perceval 1.3.2 exact probabilities with numpy multinomial sampling. No QPU. |
| Shots | 20,000 per setting (240,000 per data point); 2,000 in the smoke run |
| Noise | Coherent Gaussian angle error σ = 0.035 rad (calibrated towards the raw RMSE 0.0244: the calibration run gave 0.0222, within the plan's ±10%), or 0 for the shot-noise ablation |
| Gradients | None: the circuit generates data, and KRR is closed-form |
| Wall-clock | E1 15.7 min, E1 shot-noise 21.4 min, E2 47 s, E3 2.7 min, calibration 5 s, smoke 4 s. The three E1/E3 runs ran concurrently, so they include CPU contention. |
| Seeds | 0–4 |
| Scaling | The FOCK space has C(17, 6) = 12,376 outcomes and grows combinatorially. Larger systems need sampling backends or the analytic one-body formula. |

## Limitations

- **Substitute data (V4) throughout.**
  - The noise model is depolarizing plus readout, calibrated to one statistic per task. Coherent errors, crosstalk, drift and leakage are absent.
  - Agreement with the paper shows that the methods behave as claimed under this model. It does not show that the paper's hardware numbers are reproduced.
  - C7 ("effective on experimental data up to 44 qubits") cannot be tested.
- **Unspecified details** (control state, no-symmetry gate set, layer order, NTK architecture, kernel-PCA projection) are fixed by documented choices. Results that depend on them carry this caveat:
  - the no-symmetry C4 result. With Haar-random gates (primary) the shadow kernel fails and the Pauli RBF SVM wins. With the paper's own gate form exp(iθP), P over all 16 two-qubit Paulis (`configs/e6_none_pauli_gates.json`, `run_20261215-113126`), both succeed and tie. Only "no evidence that the shadow kernel is needed" holds under both;
  - the E9 control at d_LU = 0.
- **Small samples.**
  - The paper uses 10 training / 10 test states per phase for E6, and the reproduction keeps that.
  - E10 and E8 use 5 seeds. With n = 5, the MEM effect in C13 is not resolved.
- **Unresolved gaps:** Dirichlet ×1.5; E3 has no interior λ minimum.
- **Not run:** E4 and E11–E13 (deferred), and E14 (hardware-only).
- **MerLin** covers only E1–E3 and is simulated, not run on hardware.
- **Code state.** All runs used commit 8840a3ce plus uncommitted changes (`code.dirty = true` in every `run_status.json`).
- **Wall-clock** numbers are from one laptop. Long E8 and E10 runs include periods when the host was asleep; their compute times are in `LOG.md`.

## Tests

```bash
cd papers/ml_on_quantum_experimental_data
.venv/bin/python -m pytest -q
```

89 tests (about 2 min) cover:
- fermion models, Givens circuits and McWeeny purification;
- regression kernels;
- classical shadows and the shadow kernel;
- SPT states and the fast string-order contraction, against full contraction;
- the cluster-Ising DMRG;
- surface-code states;
- Rényi features, TEE and MEM;
- the classifiers and baselines;
- MerLin equivalence with ED, distinguishability invariance and seeding;
- data caching and RNG streams;
- runner and CLI wiring;
- an end-to-end tiny run of the timing benchmark.

## Citation and License

```bibtex
@article{cho2024machine,
  title   = {Machine learning on quantum experimental data toward solving quantum many-body problems},
  author  = {Cho, Gyungmin and Kim, Dohun},
  journal = {Nature Communications},
  volume  = {15},
  pages   = {7552},
  year    = {2024},
  doi     = {10.1038/s41467-024-51932-3}
}
```

This reproduction's code follows the repository licence. The paper's text and figures remain under their own licences (arXiv CC BY 4.0; Nature Communications CC BY-NC-ND 4.0) and are not redistributed here, except for the cached copies used for analysis in `data/ml_on_quantum_experimental_data/sources/`.
