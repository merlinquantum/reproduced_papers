# A scalable advantage in multi-photon quantum machine learning — Reproduction

Status (2026-11-25): reproduction, MerLin adaptation, fair comparison and notebook complete, in
noiseless simulation plus re-analysis of the authors' raw hardware data. 8,741 sweep runs plus single runs,
all validated. No new hardware runs.

**Bottom line.**
- The capacity theory (Eq. 6) is confirmed exactly. Eq. 7 is off by one whenever n
  does not divide m - 1.
- The unitary-learning data-efficiency result holds in simulation over 20 random
  targets.
- The vowel metric-learning trend in photon number is only partly reproduced. Test
  loss falls from n = 1 to n = 3 with the released code, then stops falling.
- Against a parameter- and dimension-matched classical learner, the photonic model
  wins at every photon number, including n = 1, and one photon in an interferometer
  is classical wave optics. So that edge is not a multi-photon effect; whether it comes
  from the interferometer as a feature map or from the classical network's 2-3 unit
  bottleneck is not yet tested. The claim that capacity causes generalization stays
  unresolved.

## Reference and Attribution

- Paper: A scalable advantage in multi-photon quantum machine learning (arXiv preprint, 2025)
- Authors: Yong Wang, Zhenghao Yin, Tobias Haug, Ciro Pentangelo, Simone Piacentini,
  Andrea Crespi, Francesco Ceccarelli, Roberto Osellame, Philip Walther
- arXiv: [2511.21951](https://arxiv.org/abs/2511.21951) (v1, submitted 2025-11-26),
  DOI 10.48550/arXiv.2511.21951. No journal version; the Supplementary Information is
  not public.
- Original repository: https://github.com/light156/MultiphoQML (commit `555e9e5`, no
  license file)
- License and attribution notes: this folder is an independent reimplementation. It
  does not import or redistribute the authors' code or data. Cite the original paper
  (see Citation and License).

## Original Paper

**Problem.** Does adding photons to a linear-optical machine-learning model help it
learn? The paper argues yes, both in theory and on a photonic chip.

**Model.** An input state `S(x)|n>` is prepared by sending n photons (one per mode)
into m modes through a data-dependent circuit `S(x)`. A trainable interferometer
`U(theta)` (a mesh of Mach-Zehnder interferometers, MZIs) processes the state, and
detectors count output patterns.

**Capacity measure.** The rank of the data quantum Fisher information matrix (DQFIM)
over L training states. Its maximum `R_L(n, m)` has a closed form (Eq. 6). The number
of training states at which it saturates is the critical size `L_c` (Eq. 7).

**Tasks and metrics.**
- *Unitary learning* (m = 5): learn an unknown 5x5 unitary from L training states.
  Metric: matrix closeness `C_M` (Eq. 8), zero when the learned unitary equals the
  target up to output phases and mode permutations.
- *Metric learning* on vowel formants (7 vowels x 37 speakers, 12 features, m = 6): an
  embedding is trained so same-vowel samples are similar. Metric: pairwise hinge loss
  at similarity threshold t, pairwise accuracy.

**Claims** (the IDs are used throughout this README and in `LOG.md`):

| ID | Claim, in plain words | Paper evidence |
|---|---|---|
| C1 | The maximal capacity `R_L(n, m)` follows Eq. 6 and grows polynomially with photon number n | Eq. 6, Fig. 2c, Fig. S1 |
| C2 | The training-set size needed to saturate capacity, `L_c = ceil((m-1)/n) + 1` (Eq. 7), shrinks from about m (one photon) to 2 (many photons) | Eq. 7, Fig. 2d |
| C3 | Unitary learning: two photons learn a 5x5 unitary from 2 training states; one photon needs 4 and fails at 3 | Fig. 3b (chip) |
| C4 | The full unitary, phases and permutation included, is recovered with one extra single-photon state | Fig. S3 |
| C5 | Simulated vowel metric learning: test loss decreases as n goes from 1 to 5 | Fig. 4b (100 seeds) |
| C6 | On the chip, two photons beat one photon on vowel metric learning (test pairwise accuracy 96.58 % vs 80.67 %) | Fig. 4c, 4d |
| C7 | The C5 trend holds for every similarity threshold t = 0.5 to 0.9 | Fig. S7 |
| C8 | Higher capacity is the cause of the better generalization (interpretive) | Discussion |

## Reproduction Scope, Claims, and Deviations

**Experiments** (IDs as in `LOG.md`):

| ID | What | Paper item | Scope label |
|---|---|---|---|
| E1, E2 | QFIM / DQFIM rank vs circuit size K, m = 6 | Fig. 2c, S1 | exact numerics |
| E3, E4 | Maximal DQFIM rank vs L (m = 10, n = 1..9) and a grid over m = 3..8 | Fig. 2d, Eqs. 6-7 | exact numerics |
| E5, E10 | Hardware figures recomputed from the authors' raw data | Fig. 3b, S3, 4c, 4d, S5, S6 | raw-data re-analysis |
| E6, E7 | Unitary learning over 20 Haar targets x 5 initializations, SPSA and Adam, plus the second round | Fig. 3b, S3 | paper-accurate simulation |
| E8, E8b, E9 | Vowel metric learning, n = 1..5, 100 seeds, t = 0.5..0.9 | Fig. 4b, S7 | paper-accurate simulation |
| E11 | Hardware ansatz trained with SPSA, n = 1 vs n = 2, 20 seeds | Fig. 4c protocol | noiseless simulation |

**Added beyond the paper:**
- **Phase 04, MerLin adaptation:** a gate-for-gate port of the vowel model, plus a
  photon-distinguishability study.
- **Phase 05, fair comparison:** a matched classical learner, a frozen-circuit control
  and a raw-feature floor, with learning rates tuned on a validation split.

**Claim outcomes:**

| ID | Outcome | Basis |
|---|---|---|
| C1 | SUPPORTED | Every plateau and maximal rank equals Eq. 6 at 387 (m, n, L) points |
| C2 | PARTIALLY SUPPORTED | `L_c` falls with n as claimed. Eq. 7 matches 23 of 41 cases; `floor((m-1)/n) + 1` matches 41 of 41, including the paper's own Fig. 2d |
| C3 | SUPPORTED (simulation) | n = 1 needs L = 4, n = 2 needs L = 2 over 100 runs per point. Chip runs re-analysed only |
| C4 | SUPPORTED (simulation) | Full unitary recovered in 99-100 % of runs |
| C5 | PARTIALLY SUPPORTED | Loss falls n = 1 -> 2 -> 3 (p < 1e-3), is flat to n = 4 and rises at n = 5. The stored n = 4, 5 logs cannot be regenerated from the released code. Every n beats the matched classical learner, n = 1 included |
| C6 | PARTIALLY SUPPORTED | Chip numbers recomputed exactly. In simulation n = 2 still beats n = 1, by about 6 points instead of 16 |
| C7 | PARTIALLY SUPPORTED | Same pattern as C5 at every threshold |
| C8 | UNRESOLVED | The pre-registered rule's conditions are not met; the evidence leans against a simple causal link |

**Updates and deviations:**

- **No hardware access.** Hardware claims are checked by re-analysing the authors' raw
  data and by noiseless simulation of the same protocols.
- **Simulator.** A torch permanent (Ryser) simulator, checked against Perceval SLOS to
  1e-16. MerLin is used for the Phase 04 adaptation, which is labelled as such.
- **Closeness metric.** Fig. 3b is evaluated with the paper's Eq. 8 (minimum over
  phases and permutations). The plotted identity-permutation metric from the authors'
  script is reported alongside.
- **Fig. 4b / S7 schedule.** The authors' stored logs were made with plateau patience
  30 and a 500-epoch cap (found by replaying the scheduler on the stored losses). The
  released script uses patience 20 and 300 epochs, and the text says 10. E8b and E9
  use the stored-log settings and E8 the released ones; all are read at epoch 300.
- **Choices taken from the released code** where the text is underspecified:
  - the deterministic split (first 26 / last 11 per class);
  - global min-max scaling;
  - collision-free output post-selection;
  - both losses;
  - the n = 1 hardware input `(|1> + i|6>)/sqrt(2)`.
- **Phase 05 learning rates.** Tuned per model on a validation split carved from the
  training set. The paper uses lr 0.1 for all n.

Related reproductions in this repository: `papers/photonic_quantum_enhanced_kernels`
(same group, Fock-state feature map and noise model), `papers/fock_state_expressivity`
(expressivity vs photon number), `papers/power_of_QNN` (effective-dimension capacity
measures).

## Project Layout

```text
papers/multiphoton_qml_scaling/
|-- README.md, LOG.md, FEEDBACK.md, INSIGHTS.md, CONFLUENCE.md
|-- notebook.ipynb              # the reproduction as a runnable scientific walkthrough
|-- cli.json                    # paper-specific CLI schema
|-- configs/                    # defaults.json + one config per experiment (table below)
|-- lib/
|   |-- photonics.py            # MZI meshes, Fock bases, Ryser permanents
|   |-- capacity.py             # DQFIM (Eq. 4), maximal rank (Eq. 6), L_c (Eq. 7)
|   |-- unitary_learning.py     # Fig. 3 task, Eq. 8, SPSA / Adam, second round
|   |-- metric_learning.py      # vowel models, classical / frozen / raw-feature baselines, training
|   |-- metric_learning_merlin.py  # MerLin QuantumLayer port (Phase 04)
|   |-- data.py, raw_data.py, safe_pickle.py, optimizers.py
|   `-- runner.py               # train_and_evaluate(cfg, run_dir)
|-- utils/
|   |-- run_sweep.py, summarize_sweep.py, sweeps/*.json    # sweep launcher and specs
|   |-- report_statistics.py, report_merlin.py, report_comparison.py, select_learning_rates.py
|   |-- export_per_seed.py      # per-seed CSVs for the notebook
|   `-- plot_*.py
|-- tests/                      # 59 tests
|-- results/                    # curated tables (.md/.json), per-seed CSVs, figures (.png/.pdf)
`-- outdir/                     # raw runs and sweeps (not committed)
```

## Install and How to Run

```bash
pip install -r papers/multiphoton_qml_scaling/requirements.txt
```

The tested MerLin is `0.5.0.dev0` from a local development fork (commit `0b5ec1c`).
The PyPI release should run the same circuits, but per-seed numbers were only checked
with the fork.

The data must be in `data/multiphoton_qml_scaling/` (see Data). Every experiment is
selected by a config and runs through the shared runner:

```bash
# From the repo root
python implementation.py --paper multiphoton_qml_scaling --help
python implementation.py --paper multiphoton_qml_scaling --config configs/<name>.json

# From inside papers/multiphoton_qml_scaling
python ../../implementation.py --config configs/<name>.json
```

Quick smoke runs (seconds each):

```bash
python implementation.py --paper multiphoton_qml_scaling --config configs/defaults.json
python implementation.py --paper multiphoton_qml_scaling --config configs/capacity_reduced.json
python implementation.py --paper multiphoton_qml_scaling --config configs/unitary_learning_reduced.json
python implementation.py --paper multiphoton_qml_scaling --config configs/metric_learning_reduced.json
python implementation.py --paper multiphoton_qml_scaling --config configs/metric_learning_merlin_reduced.json
```

Paper-scale single runs:

```bash
# Fig. 2c + Fig. S1, Fig. 2d / Eq. 7, Eq. 6 grid
python implementation.py --paper multiphoton_qml_scaling --config configs/capacity_original.json
python implementation.py --paper multiphoton_qml_scaling --config configs/capacity_m10_original.json
python implementation.py --paper multiphoton_qml_scaling --config configs/capacity_grid_original.json
# Fig. 3b protocol (SPSA): n = 2, L = 2 and n = 1, L = 4
python implementation.py --paper multiphoton_qml_scaling --config configs/unitary_learning_original.json
python implementation.py --paper multiphoton_qml_scaling --config configs/unitary_learning_original.json --n-photons 1 --n-states 4
# Fig. 4b: one seed of n photons
python implementation.py --paper multiphoton_qml_scaling --config configs/metric_learning_original.json --n-photons 3 --seed 0
# Hardware figures recomputed from the authors' raw data
python implementation.py --paper multiphoton_qml_scaling --config configs/recompute_hardware_original.json
```

Multi-seed sweeps (8-9 workers on a 10-core laptop; E9 is the longest, at about 40 min):

```bash
# From the repo root; each sweep writes papers/multiphoton_qml_scaling/outdir/sweep_<id>_<timestamp>/
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/E8b_metric_t09_fig4_logs.json --workers 4
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/E9_metric_thresholds.json --workers 5
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/E8_metric_t09.json --workers 4
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/E6_unitary_spsa.json --workers 5
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/E6E7_unitary_adam.json --workers 5
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/E11_metric_spsa.json --workers 4
# Phase 04 MerLin adaptation
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/P4_merlin_t09.json --workers 5
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/P4_merlin_indistinguishability.json --workers 4
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/P4_merlin_distinguishable_control.json --workers 4
# Phase 05 fair comparison: tune lr on the validation split, then the final runs
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/P5_tune_photonic.json --workers 3
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/P5_tune_classical.json --workers 3
python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/P5_tune_frozen.json --workers 3
cd papers/multiphoton_qml_scaling/utils
python select_learning_rates.py --photonic ../outdir/sweep_P5_tune_photonic_<ts> --classical ../outdir/sweep_P5_tune_classical_<ts> --frozen ../outdir/sweep_P5_tune_frozen_<ts>
cd ../../..   # select_learning_rates.py wrote utils/sweeps/P5_final_*.json
for s in photonic classical frozen merlin raw_floor; do
  python papers/multiphoton_qml_scaling/utils/run_sweep.py papers/multiphoton_qml_scaling/utils/sweeps/P5_final_$s.json --workers 8
done
cd papers/multiphoton_qml_scaling/utils
python report_comparison.py --photonic ../outdir/sweep_P5_final_photonic_<ts> --classical ../outdir/sweep_P5_final_classical_<ts> \
    --frozen ../outdir/sweep_P5_final_frozen_<ts> --merlin ../outdir/sweep_P5_final_merlin_<ts> \
    --raw-floor ../outdir/sweep_P5_final_raw_floor_<ts> --e8 ../outdir/sweep_E8_metric_t09_<ts>
python plot_comparison.py
```

Single runs of the Phase 05 models:
- **Classical:** `--config configs/metric_learning_classical.json --hidden-width 2`.
  The embedding dimension is d = C(6, n), set through `--n-photons`.
- **Controls:** `configs/metric_learning_frozen_circuit.json` and
  `configs/metric_learning_raw_features.json`.
- **Validation:** `--split authors_validation` evaluates on the 5 validation samples
  per class instead of the test set.

**What a sweep writes.** Each sweep runs every planned candidate x repetition as its
own shared-runtime run. It writes:
- `sweep_plan.json`, `sweep.log` and `sweep_status.json` (the per-run ledger);
- `summary.json/csv`, from `utils/summarize_sweep.py`.

The statistics and figures are rebuilt from these artifacts by the `utils/report_*.py`
and `utils/plot_*.py` scripts. The exact commands are in `LOG.md`.

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `run.log`, `run_status.json`,
`config_snapshot.json`, `metrics.json` and, for training and recomputation runs,
`curves.npz`. Note that the shared runtime resolves `--outdir` relative to the paper
folder.

**Notebook.** `notebook.ipynb` walks through the claims, sanity checks, live runs of
every task, the full-scale results, the fair comparison and the MerLin study. Start
Jupyter from the paper folder (it needs the data in `data/multiphoton_qml_scaling/`).
It runs top to bottom in about 80 s on a laptop CPU:

```bash
cd papers/multiphoton_qml_scaling
python -m jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Its 100-seed evidence comes from `results/per_seed_metric_learning.csv` and
`results/per_seed_unitary_learning.csv`. These are written from the sweep directories
by `utils/export_per_seed.py` (`--e8 ... --p5-raw-floor ...`; the command is in
`LOG.md`), so the notebook does not need the uncommitted `outdir/`. The live runs in the
notebook reproduce the matching stored runs to about 1e-16 (floating-point round-off).

## Configuration

`cli.json` is the authoritative CLI schema. Global flags (`--config`, `--outdir`,
`--seed`, `--dtype`, `--device`, `--log-level`, `--data-root`) come from the shared
runtime. The simulator runs in complex128, so `dtype` must stay `float64`.

| Config | Experiment | Paper item |
|---|---|---|
| `defaults.json` | QFIM rank vs K, m = 6, L = 1, n = 1..5 (2 circuits/point) | Fig. 2c (light) |
| `capacity_original.json` | QFIM/DQFIM rank vs K, m = 6 (5 circuits/point) | Fig. 2c, Fig. S1 |
| `capacity_m10_original.json` | Maximal DQFIM rank vs L, m = 10, n = 1..9 | Fig. 2d, Eqs. 6-7 |
| `capacity_grid_original.json` | Maximal rank vs Eq. 6, m = 3..8 | Eq. 6 (beyond the paper) |
| `unitary_learning_original.json` | 5x5 unitary learning, SPSA, hardware inputs | Fig. 3b |
| `unitary_learning_adam_original.json` | Authors' simulation script: Adam, Hamming loss, second round | Fig. S3 |
| `metric_learning_original.json` | Vowel metric learning, Adam, n via `--n-photons` (released code: patience 20, 300 epochs) | Fig. 4b, S7 (E8 variant) |
| `metric_learning_fig4_logs.json` | As above with the stored-log settings (patience 30, 500-epoch cap) | Fig. 4b, S7 (primary: E8b, E9) |
| `metric_learning_spsa_original.json` | Hardware ansatz with SPSA (n = 2; n = 1 via `--input-state hardware_n1 --n-photons 1`) | Fig. 4c protocol |
| `metric_learning_merlin.json` | MerLin adaptation of the vowel model (UNBUNCHED, threshold detectors), stored-log settings | Fig. 4b (Phase 04) |
| `metric_learning_merlin_noise.json` | MerLin model in the FOCK space with a Perceval noise model (`--indistinguishability`), n-photon coincidence post-selection | Distinguishability study (Phase 04) |
| `metric_learning_classical.json` | Classical metric learner, embedding dimension matched to C(6, n) | Fair baseline (Phase 05) |
| `metric_learning_frozen_circuit.json` | Circuit frozen at random initialization, only the input affine map trained | Control (Phase 05) |
| `metric_learning_raw_features.json` | No training: L2-normalized scaled features as the embedding (d = 12) | Floor (Phase 05) |
| `recompute_hardware_original.json` | Fig. 3b, S3, 4c, 4d, S5-S6 from raw data; stored Fig. 4b/S7 logs | Hardware figures |
| `*_reduced.json` | Seconds-long smoke variants | - |

**Main flags:**
- *Tasks and inputs:* `--n-photons` (sets both the unitary-learning task and the
  metric-learning model), `--n-states`, `--training-inputs {hardware,rolled}`,
  `--unitary-loss {infidelity,hamming}`, `--target-seed`, `--init-seed`,
  `--input-state`, `--bunching`.
- *Metric learning and data:* `--threshold`, `--split
  {authors,random_balanced,authors_validation}`, `--split-seed`, `--scaling`,
  `--hidden-width`.
- *Optimization:* `--optimizer`, `--epochs`, `--iterations`, `--lr`, `--spsa-seed`.
- *MerLin model only:* `--indistinguishability`.

## Data

All data live under the shared data root `data/multiphoton_qml_scaling/` (git-ignored).
They come from the authors' repository
[light156/MultiphoQML](https://github.com/light156/MultiphoQML) at commit `555e9e5`,
which the paper links in its Data and Code Availability statements.

- `vowel_formants/`: the vowel dataset for metric learning.
  - `vowel_data.npy` is a dict with `data` (259, 12), formants in Hz, and `labels`
    (259,): 7 vowels x 37 female speakers.
  - It is the Hillenbrand et al. (1995) subset published in the supplement of Romera
    et al., Nature 563, 230 (2018). The supplement is bundled as
    `41586_2018_632_MOESM2_ESM.docx`, and its values are identical.
  - `SHA256SUMS` is checked on load.
- `authors_raw_data/`: the authors' hardware raw data and stored numerics:
  - unitary learning: per-epoch parameters and the target unitary;
  - metric learning: per-step probabilities and weights;
  - `fig2` QFIM/DQFIM ranks and the `fig4` simulation logs.

  These files are used only to recompute the published figures.
- Capacity and unitary-learning experiments use Haar-random states and targets
  generated in code. There is no fallback or synthetic data.

Transformations, following the released code:
- global min-max scaling over all 259 samples (the test set included);
- the deterministic split of the first 26 / last 11 samples per class (182 train / 77
  test);
- for Phase 05 tuning only, the validation split `authors_validation`: the first 21
  training samples per class for training and the last 5 for validation.

Acquisition (from the repository root):

```bash
git clone https://github.com/light156/MultiphoQML.git data/multiphoton_qml_scaling/sources/MultiphoQML_snapshot
git -C data/multiphoton_qml_scaling/sources/MultiphoQML_snapshot checkout 555e9e5b57ad11560024b3be54d698db5a53f379
S=data/multiphoton_qml_scaling/sources/MultiphoQML_snapshot; D=data/multiphoton_qml_scaling
mkdir -p $D/vowel_formants $D/authors_raw_data/fig2 $D/authors_raw_data/fig4
cp -p $S/metric_learning/dataset/* $D/vowel_formants/
cp -Rp $S/experimental_raw_data $D/authors_raw_data/
cp -Rp $S/fig2/qfim_data $S/fig2/dqfim.npy $D/authors_raw_data/fig2/
cp -p $S/fig4/sim_all_logs.npy $D/authors_raw_data/fig4/
(cd $D/vowel_formants && shasum -a 256 -c SHA256SUMS)
```

**Caveats:**
- The authors' repository has no license, so these files are used locally and not
  redistributed.
- Several files are Python pickles. They are loaded through a whitelist unpickler
  (`lib/safe_pickle.py`).
- The test set is small (77 samples), so test metrics have large seed variance.

## Results Obtained and Comparison with the Paper

**Sources.** Every value below is generated from run artifacts by scripts:
- `results/statistics.json` (Phase 03);
- `results/merlin_statistics.json` (Phase 04);
- `results/comparison.json` (Phase 05).

**Scope labels:**
- **exact numerics:** capacity;
- **raw-data re-analysis:** the authors' hardware files;
- **paper-accurate simulation:** paper protocol, full data, multi-seed, noiseless.

Hardware numbers come from a single chip run each, so they are preliminary.

### Summary against the paper

Delta is reproduced minus paper. "Metric agreement" refers to the numbers; "trend
agreement" refers to the direction the paper uses for its claim.

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 2c plateaus | C1 | 10, 18, 24, 28, 30 | 10, 18, 24, 28, 30 | 0 | exact | yes | SUPPORTED | 5 circuits/point | exact numerics |
| Fig. S1 plateaus | C1 | 18, 31, 35 | 18, 31, 35 | 0 | exact | yes | SUPPORTED | 5 circuits/point | exact numerics |
| Eq. 6 | C1 | closed form | equal at 387 points | 0 | exact | yes | SUPPORTED | N/A (deterministic) | m = 3..8 and 10 |
| Eq. 7 / Fig. 2d, m = 10 | C2 | L_c = 10, 6, 4, 4, 3, 3, 3, 3, 2 | 10, 5, 4, 3, 2, 2, 2, 2, 2 | 0 to -1 | 23/41 (m, n) cases | yes (falls with n) | PARTIALLY | N/A (deterministic) | floor form matches 41/41 |
| Fig. 3b, n = 2, L = 2 (chip) | C3 | ~0 | 0.0011 | ~0 | yes | yes | SUPPORTED | 1 chip run | raw-data re-analysis |
| Fig. 3b, n = 1, L = 3 (chip) | C3 | ~0.3 | 0.274 (plotted metric), 0.037 (Eq. 8) | -0.03 / -0.26 | plotted metric only | yes (fails) | SUPPORTED | 1 chip run | the plotted metric ignores permutations |
| Fig. 3b, n = 1, L = 4 (chip) | C3 | ~0 | 0.0032 | ~0 | yes | yes | SUPPORTED | 1 chip run | raw-data re-analysis |
| Fig. 3b minimal L, n = 1 / 2 | C3 | 4 / 2 | 4 / 2 | 0 | exact | yes | SUPPORTED (simulation) | 20 targets x 5 inits | success 100 % with Adam, 57-59 % with SPSA |
| Fig. S3 full unitary | C4 | learned | 99-100 % of runs | - | yes | yes | SUPPORTED (simulation) | 20 x 5 | chip second round re-analysed: 0.0092, 0.0106 |
| Fig. 4b, n = 1, t = 0.9 | C5 | 0.00163 | 0.00162 | -0.00001 | yes (KS p 0.99) | - | - | 100 | stored-log settings (E8b) |
| Fig. 4b, n = 2 | C5 | 0.00108 | 0.00110 | +0.00002 | yes (KS p 0.28) | yes (n = 1 -> 2) | - | 100 | |
| Fig. 4b, n = 3 | C5 | 0.00084 | 0.00085 | +0.00001 | yes (KS p 0.97) | yes (2 -> 3) | - | 100 | |
| Fig. 4b, n = 4 | C5 | 0.00070 | 0.00079 | +0.00009 | no (KS p 0.004) | no (3 -> 4 flat, p = 0.11) | - | 100 | stored log not regenerable (gap G1) |
| Fig. 4b, n = 5 | C5 | 0.00060 | 0.00095 | +0.00035 | no (KS p < 0.001) | no (rises, p < 1e-3) | PARTIALLY (C5 overall) | 100 | stored log not regenerable (gap G1) |
| Fig. S7, t = 0.5..0.8 | C7 | decreasing in n | falls to n = 3, then flat or rising | see `results/statistics.md` | n = 1, 2, 3: yes (KS p >= 0.28); n = 4, 5: no, except n = 5 at t = 0.6 | n = 1 -> 3 only | PARTIALLY | 100 per (t, n) | 25 conditions |
| Fig. 4d, n = 1, step 180 (chip) | C6 | 80.67 % | 80.66 % | -0.01 pt | exact (rounding) | - | - | 1 chip run | raw-data re-analysis |
| Fig. 4d, n = 2, step 180 (chip) | C6 | 96.58 % | 96.58 % | 0 | exact | yes | - | 1 chip run | raw-data re-analysis |
| Fig. 4c protocol, n = 2 vs n = 1 | C6 | +15.9 pt (chip) | +5.8 pt (94.0 vs 88.2 %) | -10.1 pt | no | yes | PARTIALLY | 20 | noiseless SPSA simulation; the chip n = 1 run is below the simulated range |
| Capacity -> generalization | C8 | asserted | see Fair Baselines | - | N/A | N/A | UNRESOLVED | 100 | Phase 05 controls |

### Sweep index

The table lists every sweep. Each sweep's full per-candidate table is in the linked
file, not only its best candidate. In every sweep all expected runs succeeded:
- Phase 03: 4,860 runs;
- Phase 04: 860 runs;
- Phase 05: 3,021 runs.

Every sweep is a comparative sweep: it reports all its candidates and does not select
one. The only sweeps that select are the Phase 05 tuning sweeps.

| Sweep (spec in `utils/sweeps/`) | Runs ok / expected | Metric, direction, split | Checkpoint, aggregation | Full table |
|---|---:|---|---|---|
| E6 `E6_unitary_spsa` | 900 / 900 | Eq. 8 success rate (C_M < 0.01), higher better, 20 Haar targets | final iteration; rate with Wilson 95 % interval | `results/statistics.md` |
| E6/E7 `E6E7_unitary_adam` | 900 / 900 | same, plus full-unitary success after the second round | same | `results/statistics.md` |
| E8 `E8_metric_t09` | 500 / 500 | test loss, lower better, authors' split | epoch 300 (last value carried); mean, std, 95 % CI, KS vs stored logs | `results/statistics.md` |
| E8b `E8b_metric_t09_fig4_logs` | 500 / 500 | same | same | `results/statistics.md` |
| E9 `E9_metric_thresholds` | 2000 / 2000 | same, t = 0.5..0.8 | same | `results/statistics.md` |
| E11 `E11_metric_spsa` | 60 / 60 | test pairwise accuracy, higher better | step 180; mean, std, range | `results/statistics.md` |
| P4 `P4_merlin_t09` | 500 / 500 | test loss vs E8b, per n | epoch 300; KS and Welch p >= 0.01 = preserved | `results/merlin_statistics.md` |
| P4 `P4_merlin_indistinguishability` + `_distinguishable_control` | 240 / 240 + 120 / 120 | test loss, per (indistinguishability, n) | epoch 300; Welch p < 0.01 vs n = 1 = advantage persists | `results/merlin_statistics.md` |
| P5 `P5_tune_{photonic,frozen,classical}` | 400 + 400 + 320 / same | validation loss, lower better, `authors_validation` | final epoch; mean over 20 seeds; ties within 5 %, closest to lr 0.1 wins | `results/p5_lr_selection.md` (all 4 lr per model) |
| P5 `P5_final_{photonic,classical,frozen,merlin,raw_floor}` | 500 + 400 + 500 + 500 + 1 / same | test loss, lower better, authors' split | final epoch; mean, std, 95 % CI; Welch + Holm over 5 at alpha 0.01 | `results/comparison.md` |

The Phase 05 learning-rate selection has no ties: every model's best lr was more than
5 % ahead of the next one. Six of the 14 selections sit at the top edge of the grid (lr 0.3): photonic n = 1, 2; frozen n = 1, 2, 3; classical d = 20, h = 1.

### Capacity (Fig. 2c, 2d, S1; Eqs. 6-7), exact numerics

Eq. 6 is confirmed exactly. Eq. 7 is off by one whenever n does not divide m - 1, and
the paper's own Fig. 2d shows it: its n = 2 curve saturates at L = 5, but the dashed
L_c line is at L = 6. The claim that more photons need fewer training states holds.
Figures: `results/fig2c_s1_capacity.png`, `results/fig2d_capacity_vs_data.png`.

### Unitary learning (Fig. 3b, S3), m = 5

Success rate (final Eq. 8 closeness < 0.01) over 20 targets x 5 initializations,
with Wilson 95 % intervals:

| n | L | SPSA (hardware protocol) | Adam (simulation script) | Adam + second round, full unitary |
|---:|---:|---|---|---:|
| 1 | 3 | 0.04 [0.02, 0.10] | 0.23 [0.16, 0.32] | 0.03 |
| 1 | 4 | 0.59 [0.49, 0.68] | 1.00 [0.96, 1.00] | 1.00 |
| 2 | 1 | 0.00 [0.00, 0.04] | 0.00 [0.00, 0.04] | 0.00 |
| 2 | 2 | 0.57 [0.47, 0.66] | 1.00 [0.96, 1.00] | 1.00 |
| 3 | 2 | 0.32 [0.24, 0.42] | 1.00 [0.96, 1.00] | 0.99 |

The data-efficiency claim (n = 2 needs half the training states of n = 1) holds over
20 random targets, not only the paper's single target. With SPSA's 1500 iterations,
success is about 60 % at the threshold L; with Adam it is 100 %.

For n >= 2 the plotted identity-permutation closeness stays at ~0.40 (n = 2) or
~0.60 (n = 3) even when Eq. 8 is ~0. Training learns the target up to a mode permutation, which the second round
then resolves. Full table, including L = 2 and 5: `results/statistics.md`. Figures:
`results/fig3b_unitary_hardware.png`, `results/fig3_unitary_success.png`.

### Metric learning (Fig. 4b, S7), test loss at epoch 300, 100 seeds

| t = 0.9 | n = 1 | n = 2 | n = 3 | n = 4 | n = 5 |
|---|---|---|---|---|---|
| Paper (authors' stored logs) | 0.00163 +- 0.00057 | 0.00108 +- 0.00038 | 0.00084 +- 0.00027 | 0.00070 +- 0.00024 | 0.00060 +- 0.00017 |
| Ours, stored-log settings (E8b) | 0.00162 +- 0.00058 | 0.00110 +- 0.00062 | 0.00085 +- 0.00027 | 0.00079 +- 0.00024 | 0.00095 +- 0.00031 |
| KS test p (ours vs stored) | 0.99 | 0.28 | 0.97 | 0.004 | < 0.001 |
| Ours, released script (E8, patience 20) | 0.00187 | 0.00125 | 0.00099 | 0.00089 | 0.00114 |

**Agreement over Fig. S7.** Across all 25 (threshold, n) conditions, ours matches the
stored distributions for n = 1, 2 and 3 (KS p >= 0.28). It differs for n = 4 and
n = 5, except n = 5 at t = 0.6, which matches (p = 0.97).

**The n = 4 and n = 5 logs.** These are the logs the released code cannot generate,
even at epoch 0 (`LOG.md`, gap G1). So the paper's monotone decrease up to n = 5 is
not reproducible from the released code. With it, test loss:
- falls from n = 1 to 2 to 3 at every threshold (p < 1e-3);
- does not fall further from n = 3 to 4;
- rises at n = 5 (p < 1e-3).

**Embedding dimension.** The dimension C(6, n) = 6, 15, 20, 15, 6 peaks at n = 3.
Whether capacity or this dimension drives the trend (C8) is tested in Fair Baselines.
Figures: `results/fig4b_metric_simulation.png`, `results/figS7_metric_thresholds.png`.

### Hardware metric learning (Fig. 4c, 4d)

| Test pairwise accuracy at step 180 | Paper | Ours, raw-data re-analysis | Ours, noiseless SPSA simulation (20 seeds) |
|---|---|---|---|
| n = 1 | 80.67 % | 80.66 % | 88.2 +- 3.0 % (range 82.7-92.1) |
| n = 2 | 96.58 % | 96.58 % | 94.0 +- 2.0 % (range 89.8-97.2) |

The published hardware numbers are recomputed exactly (80.67 vs 80.66 is rounding).
In simulation n = 2 still beats n = 1, but by about 6 points rather than 16.
Calling every pair dissimilar already scores 86.84 % (only 385 of the 2,926 test pairs
share a class), so the chip's n = 1 run is below that trivial level and the n = 2 run
above it.

The chip's n = 1 run is below the whole simulated range: it stayed near its initial
loss for about 55 steps. Feeding n = 1 a Fock state instead of the superposition
gives 89.8 +- 3.0 %. Figure: `results/fig4cd_metric_hardware.png`.

## Fair Baselines

**Why new baselines were needed.** For C1-C4 and C6, the paper's own n = 1 baseline on
the same circuits is fair and was reproduced above. For C5, C7 and C8 the paper only
compares photon numbers, all at a fixed lr 0.1. The embedding dimension also changes
with n, so a matched classical learner and two controls were added.

**Protocol.** Vowel metric learning at t = 0.9, on the paper's split, with the
released script's Adam schedule. Each model's learning rate was chosen on a validation
split from {0.3, 0.1, 0.03, 0.01} (20 seeds) before the 100 final seeds. The protocol
and decision rules were fixed in `LOG.md` before any run (Phase 5 Comparison Plan).

| n | embedding d = C(6, n) | photonic, 68 params | classical MLP at the same d | frozen random circuit, 24 params | MerLin adaptation |
|---:|---:|---|---|---|---|
| 1 | 6 | 0.00116 +- 0.00038 | 0.00289 +- 0.00276 (63 params) | 0.00277 +- 0.00149 | 0.00116 +- 0.00038 |
| 2 | 15 | **0.00077 +- 0.00028** | 0.00395 +- 0.00254 (71) | 0.00127 +- 0.00060 | 0.00075 +- 0.00027 |
| 3 | 20 | 0.00099 +- 0.00033 | 0.00370 +- 0.00261 (86) | 0.00099 +- 0.00029 | 0.00098 +- 0.00033 |
| 4 | 15 | 0.00089 +- 0.00032 | 0.00395 +- 0.00254 (71) | 0.00134 +- 0.00048 | 0.00089 +- 0.00031 |
| 5 | 6 | 0.00114 +- 0.00056 | 0.00289 +- 0.00276 (63) | 0.00198 +- 0.00079 | 0.00110 +- 0.00057 |

Final test loss, mean +- std over 100 seeds.
- The classical row at d = 20 uses width 2 (86 parameters); width 1 (53 parameters)
  scores 0.00783.
- An untrained raw-feature embedding scores 0.0573.
- Test pair accuracy: photonic 96.3-97.5 %, classical 88.0-94.0 %.

The full table, with every system, run counts, 1-NN accuracy and statuses, is in
`results/comparison.md`.

What this shows:

- **The photonic model beats the matched classical learner at every n.** Its loss is
  60-81 % lower (Holm-corrected Welch p <= 2e-8).
- **This is not a multi-photon advantage.** The single-photon model, which is
  classical wave optics, wins by the same margin. Even the random circuit with only its
  24 input weights trained beats the classical MLP. These runs do not separate the
  interferometer feature map from the MLP's narrow 2-3 unit bottleneck as the source of
  the edge (see Limitations).
- **With tuned learning rates, the photon-number trend shrinks.** n = 2, 3 and 4 beat
  n = 1 (p < 1e-3), n = 5 does not, and n = 2 is best. Part of the paper's n = 1 gap
  came from its fixed learning rate: tuning moves n = 1 from 0.00187 to 0.00116.
- **Embedding dimension does not explain the trend for the classical learner,** since
  a larger d makes it worse. Most of the photonic n trend is already present with an
  untrained random circuit. Under the pre-registered rule, C8 stays **unresolved**.
- **MerLin matches the reproduction** in distribution at every n (Welch p 0.59-0.96).

Figure: `results/p5_fair_comparison.png`. Learning-rate table:
`results/p5_lr_selection.md`.

Wall clock per run on this laptop (CPU, one thread), mostly process start-up:
- photonic 2.1-2.6 s;
- MerLin 1.9-2.1 s;
- classical 1.1-1.4 s.

## Photonic Assessment and MerLin Extension

**Status `MERLIN_IMPLEMENTATION`.** The paper is already linear optics, so the mapping
is one-to-one. The vowel model is rebuilt gate for gate as a Perceval circuit inside
`merlin.QuantumLayer`, using the same MZI convention. The affine input map stays in
torch, and the parameters and initialization are identical. Its embeddings equal the
original simulator's to 1e-12 for n = 1..5. This is an adaptation, not the
reproduction itself.

**Mappings considered.**
- *Selected:* the paper's circuit inside `QuantumLayer`.
- *Rejected:* MerLin's high-level `CircuitBuilder`. It would change the MZI layout and
  parameter count, which are part of the paper's model.
- *Not ported:* unitary learning, the capacity numerics and the SPSA hardware ansatz.
  They use the same amplitudes that the equivalence tests cover.

| n (Fig. 4b protocol, 100 seeds) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| MerLin, test loss at epoch 300 | 0.00164 | 0.00106 | 0.00087 | 0.00079 | 0.00093 |
| Original simulator (E8b) | 0.00162 | 0.00110 | 0.00085 | 0.00079 | 0.00095 |
| KS p (no difference detected) | 0.99 | 0.97 | 0.82 | 0.91 | 0.28 |

The port is equivalent for every n. The starting loss matches per seed to 2e-16, and
after training no significant difference is detected (individual seeds drift by up to
0.003 through floating-point round-off). MerLin also reproduces the upturn at
n = 5, so the upturn is not an artifact of our simulator.

**Distinguishability study.** The model is trained and tested with partially
distinguishable photons, using Perceval's noise model in the Fock space. Only events
where all n photons are detected in different modes are kept. Test loss at epoch 300,
mean +- std over 20 seeds:

| Indistinguishability | n = 1 | n = 2 | n = 3 |
|---:|---|---|---|
| 1.0 | 0.00161 +- 0.00039 | 0.00122 +- 0.00081 | 0.00084 +- 0.00024 |
| 0.95 | 0.00157 +- 0.00037 | 0.00108 +- 0.00043 | 0.00082 +- 0.00031 |
| 0.9 | 0.00157 +- 0.00037 | 0.00104 +- 0.00045 | 0.00093 +- 0.00033 |
| 0.8 | 0.00158 +- 0.00035 | 0.00093 +- 0.00025 | 0.00101 +- 0.00029 |
| 0.5 | 0.00160 +- 0.00037 | 0.00114 +- 0.00042 | 0.00116 +- 0.00033 |
| 0.0 (classical particles) | 0.00158 +- 0.00035 | 0.00139 +- 0.00049 | 0.00135 +- 0.00039 |

- **n = 1 is unaffected,** as it must be: a single photon has nothing to be
  distinguishable from.
- **The gain of n > 1 over n = 1 tolerates imperfect sources.** This is a
  characterization of the photonic model only; no classical baseline was run under
  noise. Down to indistinguishability 0.5, n = 2 and n = 3 both beat n = 1 (Welch
  p < 0.01). The exception is n = 2 at 1.0 (p = 0.06, one high-loss seed); the 100-seed
  port shows the n = 2 gain clearly.
- **The gain is no longer significant with classical particles.** At
  indistinguishability 0, neither n = 2 (p = 0.17) nor n = 3 (p = 0.06) beats n = 1
  significantly; n = 3 is still about 15 % below n = 1, too small to resolve with 20
  seeds.
- **n = 3 depends most on interference.** Its loss worsens steadily as the photons
  become more distinguishable. The n = 2 column is not monotonic (lowest at 0.8); its
  variations are within seed noise.

This is consistent with the gain of more photons over one photon needing bosonic
interference; 20 seeds cannot rule out a small residual gain at 0 (about 100 seeds would
be needed). The gain persists down to indistinguishability 0.5, well below what typical
current sources reach. The p-values above are uncorrected. With 20 seeds, differences
below about 20-25 % of the n = 1 loss are not resolved.

Full tables: `results/merlin_statistics.md`. Figures: `results/merlin_port_fig4b.png`,
`results/merlin_distinguishability.png`.

## Hardware-Aware Settings

All MerLin results are analytic simulations: exact probabilities, no shots, exact
autograd gradients. None are hardware runs.

| Hardware-aware field | Port (`metric_learning_merlin`) | Noise study (`metric_learning_merlin_noise`) |
|---|---|---|
| Computation space | `ComputationSpace.UNBUNCHED` | `ComputationSpace.FOCK` + post-selection |
| Detector model | threshold | photon-number outcomes, then collision-free n-photon post-selection (threshold-equivalent) |
| Photons / modes | n = 1..5 / 6 (n = 1 is the single-photon reference) | n = 1..3 / 6 |
| Input state | photons in the first n modes, `|1^n 0^(6-n)>` | same |
| Encoding | 12 features as MZI phases `x * k + b` (trainable k, b) | same |
| Measurement | `MeasurementStrategy.probs`, embedding `normalize(sqrt(p))` | same, with `perceval.NoiseModel(indistinguishability)` |
| Post-selection | collision-free outcomes | n-photon collision-free coincidences |
| Simulator / QPU | MerLin analytic CPU simulator (`merlinquantum 0.5.0.dev0`, fork `0b5ec1c`; Perceval 1.2.4) | same |
| Shots | n/a (exact) | n/a |
| Noise assumptions | none | source distinguishability only; no loss (it does not change the post-selected distribution), no g2, no phase or shot noise |
| Wall clock | 2.5-3.1 s per run | 3.1-5.5 s per run |
| Seeds | 0..99 | 0..19 |

## Limitations

- **No new hardware runs.** Hardware claims rest on the authors' single runs per
  setting, which are preliminary. The noiseless simulation does not model loss, partial
  distinguishability or shot noise; only the Phase 04 study adds distinguishability.
- **Unexplained stored logs.** The stored Fig. 4b/S7 logs for n = 4 and n = 5
  (t != 0.6) come from a model variant that is not in the released code. The n = 2 logs
  cannot be matched seed by seed either, although their distribution matches ours. This is an open question for the authors.
- **Missing supplement.** The Supplementary Information (the proof of Eq. 6, the Fig. S3
  ansatz) is not public, so Eq. 6 is checked numerically only.
- **Fair comparison scope.**
  - The classical baseline is one family: a small tanh MLP at about 68 trainable
    parameters, which forces a 2-3 unit bottleneck.
  - No classical model with a fixed random feature map was run at the same trainable
    budget. So the interferometer feature map and the MLP's narrow bottleneck are not
    separated.
  - For d = 20 no MLP width lands within 10 % of 68 parameters, so 53 and 86 bracket
    it.
  - Six of the 14 selected learning rates sit at the top of the pre-registered lr grid (0.3), including photonic n = 1 and 2, so a larger lr was not explored.
  - The random-split and train-only-scaling robustness variants were not run, and
    there is no classical baseline for the SPSA hardware protocol (C6).
- **Feature scaling uses the test set** (the authors' protocol). This applies to every
  model alike.
- **MerLin adaptation covers metric learning only.** The distinguishability study uses
  20 seeds and models source distinguishability only.

## Tests

```bash
cd papers/multiphoton_qml_scaling
pytest -q
```

59 tests cover:
- permanents against brute force, and amplitudes against Perceval SLOS;
- Eq. 6 on small grids, and Eq. 8 invariance;
- per-seed initial losses equal to the authors' stored logs;
- MerLin equal to the original simulator (1e-12), and the noise-model limits
  (indistinguishability 1 and 0, uniform loss);
- classical-baseline parameter matching, the validation split, the learning-rate tie
  rule and Holm correction;
- the runner contract (artifacts written) for one config per task, plus the smoke test.

## Citation and License

```bibtex
@misc{wang2025scalable,
  title         = {A scalable advantage in multi-photon quantum machine learning},
  author        = {Wang, Yong and Yin, Zhenghao and Haug, Tobias and Pentangelo, Ciro and
                   Piacentini, Simone and Crespi, Andrea and Ceccarelli, Francesco and
                   Osellame, Roberto and Walther, Philip},
  year          = {2025},
  eprint        = {2511.21951},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```

The authors' repository has no license. This reproduction reimplements the method
from the paper and the released code's behaviour, and keeps the authors' data out of
the repository.
