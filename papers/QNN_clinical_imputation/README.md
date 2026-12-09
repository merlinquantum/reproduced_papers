# Scalable On-Hardware Training of Quantum Neural Networks and Application to Clinical Data Imputation - Reproduction

**Status:** reproduction complete in simulation (10 seeds for every AUC
result); nothing was run on quantum hardware.

- The four-term shift rule and the Table I circuit counts are reproduced.
- The simultaneous ("parallel") shift is exact for the last Butterfly layer
  only, with per-qubit readout.
- The hybrid imputers match classical imputers in downstream AUC, as the
  paper says, and so do the same networks with a classical or no central
  layer.
- A photonic (MerLin) adaptation at 8 modes gives the same AUC, but **the
  paper's gradient method is not applicable on a photonic device with
  threshold detection and postselection**.
- No quantum or photonic advantage is claimed.

The walkthrough with all evidence is [notebook.ipynb](notebook.ipynb);
reusable notes are in [INSIGHTS.md](INSIGHTS.md).

## Reference and Attribution

- Paper: N. Mathur, P. Kl. Barkoutsos, M. Yamada, M. Roetteler, I. Kerenidis,
  "Scalable On-Hardware Training of Quantum Neural Networks and Application
  to Clinical Data Imputation", [arXiv:2606.03517](https://arxiv.org/abs/2606.03517) (2 Jun 2026).
- Original repository: none found. No third-party code is reused.

## Original Paper

The paper trains quantum neural networks built from Hamming-weight-preserving
RBS gates in a Butterfly layout (`log2 n` layers of `n/2` gates on disjoint
pairs). Because the gates of one layer commute, all angles of a layer are
shifted at once, so a training step needs `O(log n)` circuits instead of four
per parameter; training proceeds layer by layer. Inputs are loaded with
`RY(2*pi*x)` and every 4-qubit block starts in the "magic" state
`(|0011> + |1100>)/sqrt(2)`.

The application is a hybrid imputer for MIMIC-III clinical data with 30% MCAR
missingness, scored by the AUC of a downstream survival classifier at 8, 16
and 32 qubits, including on-hardware training at 16 qubits on IonQ Forte
Enterprise. Main claims: the parallel shift gives all gradients of a layer
from four circuits (Eq. 6-7, Table I); the hybrid imputer matches the best
classical imputers and an equal-width classical network (Table II, Fig. 4,
Fig. 6); hardware training shows no degradation (Fig. 5).

## Reproduction Scope (including Updates and Deviations)

| Paper item | What is run | Config |
|---|---|---|
| Eq. 6-7 | Four-term and parallel shift against autograd, 8 and 16 qubits | `gradient_check_original.json` |
| Table I | Shifted circuits per optimisation step | `circuit_counts_original.json` |
| Table II, classical rows | Zero, mean, KNN, MICE, MissForest, Deep MICE, no-missingness reference | `imputation_classical.json` |
| Fig. 4, Fig. 6, Table II | 8/16/32-qubit hybrid imputer, layer-wise (paper) and joint (control) | `hybrid_{8,16,32}q_original.json` |
| Baseline and added controls | Equal-width dense layer, parameter-matched Givens Butterfly, no central layer | `hybrid_{8,16,32}q_classical.json` |
| Fig. 5 (simulation arm) | Coupling layer trained with 1000 shots and depolarising noise | `noise_16q_original.json` |
| Fig. 7 | Classical width ablation, 8 to 256 | `width_ablation_classical.json` |
| Extension | MerLin photonic Butterfly, 8 modes | `hybrid_8m_merlin.json` |

Deviations:

- **No hardware.** IonQ training and inference are not reproduced.
- **Readout.** The paper names the observable `Z^(x n)`. It is the parity,
  which RBS gates conserve, so its gradient is zero. This reproduction reads
  `<Z_i>` on every qubit (an inference).
- **Simulator.** With per-qubit readout the circuit is simulated exactly in
  `O(n log n)` (`lib/circuit.py`, checked against a full statevector). The
  paper uses an MPS simulator at 32 qubits.
- **Inferred protocol.** Optimizer, learning rate, epochs, seeds, shots,
  noise model, target feature and classifier are not given in the paper.
  Used here: Adam, learning rate chosen from {1e-3, 1e-2} on a validation
  part of the training split, 100 epochs (70 + 30 for layer-wise), batch 64,
  XGBoost defaults, 3 stratified folds per seed, 10 seeds.
- **Added controls** not in the paper: Givens Butterfly, no central layer,
  joint training, RMSE of the imputed feature.
- **Data.** A public MIMIC-III-derived table is used instead of the
  credentialed database (see "Data").

## Install and How to Run

```bash
pip install -r papers/QNN_clinical_imputation/requirements.txt
```

Quick checks (no data needed):

```bash
python implementation.py --paper QNN_clinical_imputation --config configs/defaults.json
python implementation.py --paper QNN_clinical_imputation --config configs/smoke.json
python implementation.py --paper QNN_clinical_imputation --config configs/smoke_merlin.json
```

Paper-scale runs (imputation configs need the data table):

```bash
python implementation.py --paper QNN_clinical_imputation --config configs/gradient_check_original.json
python implementation.py --paper QNN_clinical_imputation --config configs/circuit_counts_original.json

# One seed; pass the data root as an absolute path
python implementation.py --paper QNN_clinical_imputation --config configs/hybrid_16q_original.json \
  --seed 0 --data-root "$(pwd)/data"

# Ten seeds in parallel, with a sweep summary
python papers/QNN_clinical_imputation/utils/run_seeds.py \
  --config configs/hybrid_16q_original.json --seeds 0-9 --workers 10 \
  --sweep-dir outdir/sweep_hybrid_16q_original
```

The shared runtime changes into the paper folder, so single imputation runs
need an absolute `--data-root` (or `DATA_DIR`). `utils/slurm_*.sbatch` are
optional Slurm wrappers.

Notebook (about five minutes on a laptop CPU; uses a synthetic table for its
live cells when the data file is absent):

```bash
cd papers/QNN_clinical_imputation
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` (`config_snapshot.json`,
`run.log`, `run_status.json`, `metrics.json`, `training_curves.json`).
Curated tables and figures are in `results/`.

## Configuration

`configs/defaults.json` is a lightweight 8-qubit gradient check and holds the
shared dataset and classifier blocks; named configs overlay it. `*_original`
configs hold the quantum models, `*_classical` the classical methods. Runs of
the same seed share folds, masks and the MissForest base, so they are paired.
`cli.json` is the authoritative CLI schema (`--missing-rate`, `--n-folds`).

## Data

- Table: `MIMIC_rand_sub.csv`, 7,214 ICU stays x 14 vital-sign statistics
  plus a binary `outcome` (16.5% positive). The 30% MCAR masks are generated
  here per seed.
- Location: `data/QNN_clinical_imputation/mimic_iii_processed/` (git-ignored).
  **The table is not included in this repository**; the code and the notebook
  print shapes and aggregate metrics only.
- Source: Zenodo record [10.5281/zenodo.8234032](https://doi.org/10.5281/zenodo.8234032)
  (Shadbahr et al., "Classification of datasets with imputed missing values",
  v1.0), file `handling_missing_data-main.zip`
  (MD5 `32677acbbd78c76e49db39c349952b6e`), path `DATA/MIMIC_III/MIMIC_rand_sub.csv`.
  The paper's pipeline reference (Kazdaghli et al., arXiv:2303.17893) uses
  this table; that the paper itself does is inferred.

Licence status (checked 2026-12-09):

- The Zenodo record is typed "software" and tagged **CC-BY-4.0**. The
  `LICENSE` file inside the archive is a BSD-3-Clause-style software licence.
  Neither states terms for the MIMIC-derived table; the archive only says the
  table was produced from MIMIC-III with MIMIC-Extract.
- MIMIC-III v1.4 is distributed under the **PhysioNet Credentialed Health
  Data License 1.5.0**, which requires credentialing and a data use agreement
  and states that the licensee "will not share access to PhysioNet restricted
  data with anyone else". The licence text does not say whether a derived
  per-stay summary table is covered.
- The two do not settle each other, and no statement from PhysioNet about
  this Zenodo release was found. Anyone reusing this reproduction should
  obtain the table themselves and decide on that basis; the conservative
  route is PhysioNet credentialed access. Do not redistribute the table
  through this repository.

## Results Obtained and Comparison with the Paper

All numbers: **simulation only, inferred protocol**, 10 seeds x 3 folds (all
sweeps complete), mean +/- sample standard deviation over seeds. "Separated"
means the absolute mean paired per-seed difference is at least twice its
standard error (rule fixed before the runs).

### Gradient rule and circuit counts

| Paper item | Paper | Here | Verdict |
|---|---|---|---|
| Eq. 6, four-term shift | exact | error <= 3.9e-16 on every layer | reproduced |
| Eq. 7, parallel shift | exact | last layer 1.7e-16; earlier layers 0.03-0.29 (gradient norm 0.1-0.4) | last layer only |
| Gradient of `Z^(x n)` | used as observable | zero (1e-16) on every layer | not usable |
| Table I, per-parameter shift, 8-128 qubits | 48/128/320/768/1792 | same | reproduced |
| Table I, parallel shift | 12/16/20/24/28 | same | reproduced as a count; presumes Eq. 7 on every layer |

### Downstream AUC (Table II)

| Method | AUC here | AUC in the paper | Paired diff to MissForest | Separated |
|---|---:|---:|---:|---|
| No missingness | 0.7748 +/- 0.0042 | 0.7606 | +0.0519 +/- 0.0023 | yes |
| 16-qubit hybrid, layer-wise | 0.7248 +/- 0.0052 | 0.7147 +/- 0.0108 | +0.0019 +/- 0.0018 | no |
| 32-qubit hybrid, layer-wise | 0.7212 +/- 0.0062 | 0.7132 +/- 0.0161 | -0.0017 +/- 0.0013 | no |
| MissForest | 0.7229 +/- 0.0068 | 0.7127 | reference | |
| Mean | 0.7233 +/- 0.0068 | 0.7020 | +0.0005 +/- 0.0027 | no |
| MICE | 0.7171 +/- 0.0089 | 0.7143 | -0.0058 +/- 0.0029 | yes |
| Zero | 0.7139 +/- 0.0071 | 0.6998 | -0.0090 +/- 0.0030 | yes |
| KNN | 0.7128 +/- 0.0071 | 0.7091 | -0.0101 +/- 0.0035 | yes |
| Deep MICE | 0.7112 +/- 0.0091 | 0.7176 +/- 0.0041 | -0.0117 +/- 0.0030 | yes |

![AUC by method](results/auc_table2_methods.png)

- The hybrid models are not separated from MissForest: the paper's
  "comparable with classical imputers" holds.
- Values are about 0.01 higher than in the paper, including the reference
  without missing values, so the offset comes from the unstated split and
  classifier protocol.
- Not reproduced: Deep MICE is the best classical imputer in the paper and
  the worst here; mean imputation equals MissForest here.

### Quantum layer against classical controls (Fig. 4, Fig. 6)

Paired differences to the equal-width dense network (the paper's baseline):

| Width | Hybrid, layer-wise | Hybrid, joint | Givens Butterfly | No central layer |
|---|---|---|---|---|
| 8 | -0.0005 +/- 0.0019 | +0.0001 +/- 0.0015 | -0.0011 +/- 0.0013 | -0.0004 +/- 0.0014 |
| 16 | +0.0001 +/- 0.0013 | -0.0016 +/- 0.0012 | -0.0019 +/- 0.0014 | -0.0026 +/- 0.0013 |
| 32 | -0.0014 +/- 0.0014 | -0.0001 +/- 0.0016 | -0.0001 +/- 0.0016 | +0.0006 +/- 0.0017 |

![16 qubits](results/auc_16q.png)

- No hybrid model is separated from the dense network; neither are the
  classical controls, except "no central layer" at width 16, which sits
  exactly at the threshold and is absent at widths 8 and 32.
- The paper's "higher median, lower variance" than the 16-node network
  (Fig. 4) is not observed (median 0.7240 vs 0.7248, std ratio 1.14).
- Layer-wise training with the parallel shift equals joint training.
- Matching: same data, folds, epochs and learning-rate grid for all
  networks. The dense layer matches on width (272 vs 32 central parameters
  at width 16), the Givens control on parameter count. Simulation time is
  not matched (121 s vs 9 s per fold).
- No network reaches MissForest on the error of the imputed feature (RMSE
  1.70 vs 1.86-1.96); with 100 fixed epochs the networks overfit
  ([training curves](results/training_curves_16q.png)).

Full tables: [results/fair_comparison.md](results/fair_comparison.md),
[results/method_comparison.md](results/method_comparison.md).

### Noise (Fig. 5, simulation arm) and width ablation (Fig. 7)

- 16-qubit hybrid with the coupling layer trained from 1000 shots, without
  and with depolarising noise (0.005, 0.05): AUC 0.7217-0.7256, no monotone
  degradation ([table](results/noise_comparison.md)). The hardware arm is
  not reproduced.
- Classical widths 64 and 128 reach the lowest training error (0.545, 0.569);
  256 is higher (0.705). The AUC does not depend on the width
  (0.7237-0.7244).

### Verdict on the paper's claims

| Claim | Verdict |
|---|---|
| Parallel shift gives all gradients of a layer from four circuits | Last layer only, with per-qubit Z readout |
| `O(log n)` circuits per step (Table I) | Counts reproduced; rely on the claim above for every layer |
| Hybrid imputer comparable with classical imputers | Reproduced in simulation; equally true without a quantum layer |
| No degradation on hardware | Not testable here |
| 32-qubit model matches a 32-node network | Reproduced with exact simulation |
| Width 128 is the right classical capacity | Partly (64 and 128 equal) |
| Classically hard to simulate | Not supported with the readout used here |

## MerLin Photonic Adaptation

An adaptation, not part of the paper (`lib/models_merlin.py`); status
**partial translation**, 8 modes and 4 photons, exact simulation, no QPU.

| Paper (qubits) | Adaptation (photons) |
|---|---|
| qubit `i` in `\|1>` | one photon in mode `i` |
| RBS gate | beam splitter `BS.Ry(theta)` |
| magic state per four qubits | `(\|0,0,1,1> + \|1,1,0,0>)/sqrt(2)` per four modes |
| `RY(2 pi x_i)` before the circuit | phase `PS(pi * x_i)` after the first layer |
| `<Z_i>` | `1 - 2 * occupation_i`, threshold detection, `UNBUNCHED` |
| parallel shift, layer-wise | autograd of the simulator, joint training |

| Central layer (width 8) | AUC | Paired diff to 8-qubit hybrid | Separated |
|---|---:|---:|---|
| MerLin, magic input | 0.7238 +/- 0.0065 | +0.0003 +/- 0.0019 | no |
| MerLin, product input (ablation) | 0.7233 +/- 0.0053 | -0.0002 +/- 0.0012 | no |
| 8-qubit hybrid, joint | 0.7235 +/- 0.0042 | reference | |
| 8-node dense layer | 0.7235 +/- 0.0070 | -0.0001 +/- 0.0015 | no |

![MerLin adaptation](results/auc_merlin_8m.png)

Settings: `MeasurementStrategy.mode_expectations(UNBUNCHED)`, exact
probabilities (no shots), 12 trainable angles, about 216 s per fold on one
CPU core, seeds 0-9. Sizes 16 and 32 modes were not run (about 11 s per batch
at 16 modes). Full table: [results/merlin_comparison.md](results/merlin_comparison.md).

### Applicability of the paper's gradient method on a photonic device

Checked with `utils/photonic_shift_rule_check.py` (8 modes, 4 photons, one
seed, lossless; [table](results/photonic_shift_rule_check.md)):

| Readout | Needs | Per-gate shift rule (layers 1/2/3) | Whole last layer with one simultaneous shift |
|---|---|---|---|
| mean photon number | photon-number-resolving detectors | 2 / 2 / 2 circuits | yes, but the magic input gives a constant output |
| click probability, all shots kept | threshold detectors | 4 / 4 / 8 circuits | yes, 8 circuits |
| collision-free postselection (`UNBUNCHED`) | threshold detectors | 4 / 8 / 4 circuits | **no** (error 0.28-0.39) |

With threshold detection and postselection each output is a ratio whose
denominator depends on every gate, so one simultaneous shift cannot separate
the gates. The method would work with photon-number-resolving detectors;
click probabilities without postselection are a partial, unvalidated route
(not tested under loss or at larger sizes).

Simulator note: for the superposed input, MerLin 0.4.1 `UNBUNCHED`
probabilities differ from physical collision-free postselection by up to
0.031. `merlin_8m_magic` is therefore not exactly what a device would
measure; the effect on its AUC was not tested. The product input is not
affected.

## Limitations

- No hardware execution; simulated noise uses assumed strengths and shots.
- Readout, layer-wise schedule and training hyperparameters are inferred.
- Only one feature is imputed by the networks, so the AUC is weakly
  sensitive to the model and cannot attribute performance to the central
  layer.
- Causes of the differences to Table II were not isolated by dedicated runs.
- 100 fixed epochs without early stopping; the network imputers overfit.
- MerLin adaptation: 8 modes, exact lossless simulation; the shift-rule
  check uses one size and one seed.

## Tests

```bash
cd papers/QNN_clinical_imputation
pytest -q
```

37 tests: circuit and gates, fast simulator against the statevector, shift
rules, Table I counts, layer-wise training, masking, the MerLin layer and a
smoke run through the shared runtime.

## Citation and License

```bibtex
@article{mathur2026scalable,
  title   = {Scalable On-Hardware Training of Quantum Neural Networks and Application to Clinical Data Imputation},
  author  = {Mathur, Natansh and Barkoutsos, Panagiotis Kl. and Yamada, Masako and Roetteler, Martin and Kerenidis, Iordanis},
  journal = {arXiv preprint arXiv:2606.03517},
  year    = {2026}
}
```

Code in this folder follows the repository `LICENSE`. The data table is not
part of this repository; see "Data" for its terms.
