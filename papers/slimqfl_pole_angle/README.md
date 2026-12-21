# Quantum Federated Learning with Pole-Angle Quantum Local Training and Trainable Measurement (SlimQFL) — Reproduction

**Status: complete through Phase 7.** All runs are simulated. Phases 1-7 passed their audits; the scientific walkthrough is in [`notebook.ipynb`](notebook.ipynb). The evidence:
- 450 Phase 3 reproduction runs;
- 60 Phase 4 MerLin runs;
- 114 Phase 5 tuning and comparison runs;
- 142 encoder-layout check runs (2026-12-08; see below).

**Verdict.** The paper's central accuracy claims are not reproduced:
- **C1** (SlimQFL is more robust to a bad channel) is **unresolved**.
- **C2 and C3** (SlimQFL is best in every condition; QNN FL beats Classical FL) are **unsupported**.
- **C4** (pole-only training works) and the **Fig. 7 trends** are **supported**.

A 68-parameter logistic regression beats every quantum model by about 25 points with our encoder layout, and by 14-16 points with torchquantum's.

**Update 2026-12-08.** Our encoder turned out to be the transpose of torchquantum's `4x4_ryzxy`. With torchquantum's layout, SlimQFL reaches 71 % at −40 dB instead of 60 %, close to the paper's ~75 %. We then reran the channel sweep, the severe-outage cell, the ideal-channel controls and the tuned comparison with torchquantum's layout and applied the same rules ([`results/column_layout_verdicts.md`](results/column_layout_verdicts.md)). Every QSNN gains 10-11 pp, but no comparison moves in the paper's favour. C2-C5 keep their verdicts. **C1 becomes unsupported**: the one positive cell under our layout (u_whole 9, per-group) is inconclusive under torchquantum's. The gap to the tuned logistic regression shrinks from about 25 to 14-16 pp and stays negative in 5/5 seeds.

## Reference and Attribution

- **Paper:** S. Park, H. Lee, S. B. Son, S. Jung, J. Kim, "Quantum federated learning with pole-angle quantum local training and trainable measurement", *Neural Networks* 187 (2025) 107301. DOI [10.1016/j.neunet.2025.107301](https://doi.org/10.1016/j.neunet.2025.107301).
- **Earlier version:** arXiv [2207.10221](https://arxiv.org/abs/2207.10221).
- **Original code:** none found. We searched the paper, arXiv, Papers with Code and the web on 2026-12-07. The data availability statement says "on request".
- **License:** the paper is © Elsevier and is not redistributed. A local copy for analysis sits under the git-ignored `data/slimqfl_pole_angle/sources/`.
- **Code reused from other reproductions in this repository:**
  - Gate helpers adapted from `papers/sqfl_satellite_ground/lib/simulator.py`.
  - Sweep tooling (`utils/run_sweep.py`, `lib/analysis.py`) adapted from `papers/sqfl_satellite_ground`.
  - The MerLin per-sample-parameter pattern from `papers/qfl_entangled_superposition/lib/model_merlin.py`.

  Each reused piece is attributed in its docstring.

## Original Paper

**Problem.** In federated learning over a wireless uplink, a device whose channel is too weak loses its whole update.

**Model (QSNN).** Each device trains a 4-qubit quantum neural network with two parameter groups:
- 36 "angle" parameters in the circuit;
- 4 "pole" parameters that rotate each qubit's measurement basis, giving the observable cos θ Z − sin θ X (Eqs. 12-14).

**Training (Algorithm 1).** Each device trains the pole parameters first, then the angle parameters.

**Transmission (Algorithm 2, Eq. 18).** The uplink is Rayleigh-faded, with rate R = log2(1 + g/σ²):
- if R is above a "whole" threshold, the device sends both groups;
- if R is only above a lower "pole" threshold, it sends the 4 poles;
- otherwise it sends nothing.

The server averages each group over the devices it received.

**Comparisons.** SlimQFL is compared with:
- SlimQFL-Pole: poles only.
- Vanilla QFL: angles only, Z readout, one message.
- Classical FL: "56 parameters", architecture not stated.

**Tasks.** 4-class mini-MNIST (digits 0-3 downscaled to 4×4) and binary Medical MNIST (AbdomenCT vs HeadCT), at σ² = −40, −30 and −20 dB. Fig. 7 also varies the number of devices N, the local iterations L and the batch size B.

**Claims.**

| ID | Claim | Paper evidence |
|---|---|---|
| C1 | SlimQFL keeps more accuracy than Vanilla QFL and Classical FL as the channel worsens. | Fig. 6 |
| C2 | SlimQFL is best in every condition, with +11.7 % over Vanilla QFL. | Abstract, Fig. 6 |
| C3 | QNN-based FL beats Classical FL at about the same parameter count. | Fig. 6(a) |
| C4 | Pole-only training learns, but below the full model. | Fig. 6, Tables 4-6 |
| C5 | Pole-then-angle training beats angle-only training. | Sec. 1 |
| C6-C8 | Accuracy rises with N and L; batch size has no consistent effect. | Fig. 7 |
| C9 | On Medical MNIST, all methods score about 97 %, Classical FL about 100 %, and Pole drops at −20 dB. | Tables 4-6 |

## Reproduction Scope, Claims, and Deviations

**Reproduced:**
- E1 / Fig. 6: 6 methods × 3 noise levels.
- A1: ideal-channel ablation, a check for C5 that the paper does not run.
- E2-E4 / Fig. 7.
- E5 / Tables 4-6.
- Sensitivity sweeps over the unstated thresholds, aggregation rule and encoder scale.
- A MerLin photonic adaptation.
- An equal-budget fair comparison with tuned learning rates.

**Seeds and hardware.** Every setting runs on seeds 0-4. A seed fixes the initialisation, the device data, the batch order and the fading draws, so the methods are compared paired. Everything ran on a CPU (Apple, 10 cores) with an exact state-vector simulation and autograd.

**Deviations and assumptions.** The paper does not state these settings. Each one is our choice, and the material ones were varied.

| Setting | Paper | Reproduction |
|---|---|---|
| Rate thresholds | not stated | u_whole = 8, u_pole = 0.8 (proportional to payload). Varied: u_whole 6, 9, 9.5 and 10. |
| Aggregation rule | Algorithm 2 and Eq. 18 disagree | Algorithm 2 as written. Varied: per-group averaging as in Eq. 18. |
| Encoder | "angle encoding" | `4x4_ryzxy` gate sequence (RY, RZ, RX, RY) with angle π·pixel, **row-wise**: qubit q gets image row q. torchquantum's own layout gives wire q image column q, so ours is its transpose (see Limitations). Varied: standardised pixels. |
| Circuit depth | 36 angle parameters, gates drawn | 3 layers of RX/RY/RZ on each qubit plus a CNOT ring |
| Observable weight w = 1.6 | role not stated | logits = w·⟨O_k⟩ |
| Initialisation | not stated | angles U(−π, π), poles 0, shared by all devices |
| Learning-rate decay | "0.001", form not stated | η_t = η_0 / (1 + 0.001 t) |
| Classical FL | "56 parameters" | our MLP 16-3-4 (67 parameters), plus a 68-parameter logistic regression and a slimmable MLP control |
| Medical MNIST split and input | not stated | seeded 7,000/3,000 split per class; 64×64 images reduced to 4×4 by block mean |
| Primary metric | test accuracy at round 200 | test accuracy averaged over rounds 191-200. Round-200 accuracy is also recorded. |

**Additions beyond the paper:**
- the MerLin adaptation (Phase 4), which is not the paper's model;
- learning-rate tuning on a validation split (Phase 5).

**Workflow note.** The user asked for the reproduction to run unattended, with a separate proxy agent answering the planning questions. Those answers are proxy decisions, not user decisions.

## Project Layout

```text
papers/slimqfl_pole_angle/
|-- README.md, INSIGHTS.md
|-- cli.json                      # paper-specific CLI flags (authoritative)
|-- configs/                      # defaults.json, e1_/a1_/e2-e5_<method>_{original|classical|merlin}.json, smoke_reduced.json
|-- lib/
|   |-- runner.py                 # train_and_evaluate(cfg, run_dir)
|   |-- simulator.py              # batched 4-qubit state-vector simulator
|   |-- models.py                 # QSNN, MLP 16-3-4, logistic regression
|   |-- models_merlin.py          # photonic QSNN (MerLin adaptation)
|   |-- methods.py                # phases and messages per method
|   |-- channel.py, federated.py, data.py, analysis.py, experiment_logging.py
|-- utils/
|   |-- run_sweep.py              # sweep coordinator (plans in utils/sweep_plans/, read-only)
|   |-- report_results.py, paper_comparison_table.py, compare_merlin_gate.py, compare_fair_baselines.py
|   |-- plot_fig6.py, plot_fig7.py, diagnostics/gap_capacity.py
|   |-- build_notebook.py         # generates notebook.ipynb (Phase 7)
|-- tests/                        # 26 tests
|-- results/                      # curated tables, figures, sweep summaries (results/sweeps/)
|-- outdir/                       # raw runs and sweeps (disposable, not committed)
|-- notebook.ipynb                # scientific walkthrough: claims, live replays, baselines, controls, MerLin, verdict
```

**Notebook.** `notebook.ipynb` is the recommended entry point. It runs top to bottom on CPU in about 1.5 min: 8 live full-length runs replaying stored seeds, plus a 10-round MerLin smoke run. Everything else is loaded from `results/`. Run it from inside the paper folder:

```bash
cd papers/slimqfl_pole_angle
jupyter lab notebook.ipynb   # interactive (needs JupyterLab, not in requirements.txt)
# headless fresh-kernel execution with the pinned requirements only:
python -c "import nbformat; from nbclient import NotebookClient; nb = nbformat.read('notebook.ipynb', 4); NotebookClient(nb, timeout=1200).execute(); nbformat.write(nb, 'notebook.ipynb')"
```

## Install and How to Run

```bash
pip install -r papers/slimqfl_pole_angle/requirements.txt
```

To run from the repository root:

```bash
# discover and inspect
python implementation.py --list-papers
python implementation.py --paper slimqfl_pole_angle --help

# smoke run (3 devices, 3 rounds; a few seconds, not evidence)
python implementation.py --paper slimqfl_pole_angle --config configs/smoke_reduced.json

# one paper-accurate run: SlimQFL, E1 at -20 dB, seed 0 (about 30 s)
python implementation.py --paper slimqfl_pole_angle --config configs/e1_slimqfl_original.json --noise-db -20 --seed 0

# the same model as the MerLin adaptation (about 90 s)
python implementation.py --paper slimqfl_pole_angle --config configs/e1_slimqfl_merlin.json --noise-db -20 --seed 0
```

To run from inside `papers/slimqfl_pole_angle`:

```bash
python ../../implementation.py --config configs/e1_vanilla_qfl_original.json --noise-db -40
```

**Full reproduction** (from the repository root; each sweep takes 3-30 min with 4 workers). Run each sweep as its own command:

```bash
python papers/slimqfl_pole_angle/utils/run_sweep.py --plan papers/slimqfl_pole_angle/utils/sweep_plans/e1_main.json --workers 4
```

The plans are:
- Phase 3: `e1_main`, `a1_ideal`, `s1_sensitivity`, `s2_severe_outage`, `fig7_scaling`, `e5_medical`, `e1_std_encoding`.
- Phase 4: `merlin_e1`.
- Phase 5: `tune_slimqfl`, `tune_vanilla_qfl`, `tune_classical_fl`, `tune_logistic_fl`, `tune_classical_fl_lr03`, `tune_logistic_fl_lr03`, `p5_tuned_e1`.

Then rebuild the tables and figures:

```bash
python papers/slimqfl_pole_angle/utils/report_results.py --sweeps-dir papers/slimqfl_pole_angle/outdir/sweeps --out papers/slimqfl_pole_angle/results
```

```bash
python papers/slimqfl_pole_angle/utils/paper_comparison_table.py --summary papers/slimqfl_pole_angle/results/results_summary.json --out papers/slimqfl_pole_angle/results/paper_comparison.md
```

```bash
python papers/slimqfl_pole_angle/utils/compare_merlin_gate.py --sweeps-dir papers/slimqfl_pole_angle/outdir/sweeps --out papers/slimqfl_pole_angle/results
```

```bash
python papers/slimqfl_pole_angle/utils/compare_fair_baselines.py --sweeps-dir papers/slimqfl_pole_angle/outdir/sweeps --out papers/slimqfl_pole_angle/results
```

The figures come from `utils/plot_fig6.py` and `utils/plot_fig7.py`; see their `--help`.

**Outputs.**
- Each run writes `outdir/run_YYYYMMDD-HHMMSS/` containing `config_snapshot.json`, `run.log`, `run_status.json`, `metrics.json` and `final_parameters.pt`.
- Each sweep writes `outdir/sweeps/<id>/` containing `sweep_status.json`, which is the run ledger, plus `sweep.log`, `summary.{json,md}` and the run directories.
- Curated copies of the sweep summaries are kept in `results/sweeps/`.

## Configuration

**Configs.**
- `configs/defaults.json`: SlimQFL on E1 at −20 dB with Table 2's settings:
  - N 10 devices, 64 samples each;
  - L 10, B 32, 200 rounds;
  - SGD, lr 0.01, decay 0.001;
  - w 1.6, u_whole 8, Algorithm 2 aggregation.
- Named configs overlay the defaults, one per experiment and method. The suffix says which kind of model it is:
  - `_original`: paper methods;
  - `_classical`: classical baselines and controls;
  - `_merlin`: the photonic adaptation.

**Paper-specific CLI flags.** `cli.json` is the authoritative schema.
- `--epochs`, `--lr`, `--batch-size`, `--num-devices`, `--local-iterations`
- `--noise-db`, `--u-whole`
- `--method`, `--aggregation {algorithm2, per_group}`
- `--feature-scaling {unit, mnist_standardise}`

Global flags such as `--config`, `--seed`, `--outdir` and `--dtype` come from the shared runtime.

**Methods (`federated.method`).**
- Paper methods: `slimqfl`, `vanilla_qfl`, `slimqfl_pole`, `classical_fl`.
- Our controls: `classical_slimfl`, `logistic_fl`, `vanilla_qfl_2l`, `slimqfl_joint`.

## Data

All data lives under the git-ignored `data/slimqfl_pole_angle/`. The default run, the tests that read MNIST and the notebook need MNIST; Medical MNIST is needed only for the e5 configs.

**MNIST**, in `data/slimqfl_pole_angle/mnist/raw/`:
- Standard torchvision `.gz` files; the MD5s match torchvision's. Download them from the repository root:

  ```bash
  mkdir -p data/slimqfl_pole_angle/mnist/raw
  cd data/slimqfl_pole_angle/mnist/raw
  for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
           t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
    curl -sSfL --retry 3 -o "$f" "https://ossci-datasets.s3.amazonaws.com/mnist/$f"
  done
  ```

- **mini-MNIST:**
  - classes 0-3, 28×28 → 4×4 by exact 7×7 block mean, values in [0, 1];
  - each device draws 64 images without replacement, fixed per seed;
  - validation uses 1,000 further training images, used only for Phase 5 tuning;
  - the test set is all 4,157 test images of classes 0-3, matching Table 3.

**Medical MNIST**, in `data/slimqfl_pole_angle/medical_mnist/resized/{AbdomenCT,HeadCT}/`:
- 10,000 64×64 JPEGs per class.
- Source: the repository the paper cites, https://github.com/apolanco3225/Medical-MNIST-Classification, at commit a8942eefd6e75f8c34e88fcf2c41faa279aad346.
- The repository has no license file, so the data is used for research only and is not redistributed.
- Preprocessing:
  - 16×16 block mean to 4×4;
  - seeded 7,000/3,000 split per class;
  - cached as `derived_abdomenct_headct_4x4.npz`.

To re-acquire Medical MNIST, run from the repository root:

```bash
cd data/slimqfl_pole_angle
git clone --filter=blob:none --no-checkout https://github.com/apolanco3225/Medical-MNIST-Classification.git medical_mnist
cd medical_mnist
git sparse-checkout set --no-cone /resized/AbdomenCT/ /resized/HeadCT/ /hints.txt
git checkout a8942eefd6e75f8c34e88fcf2c41faa279aad346
```

No fallback or synthetic data was used.

## Results Obtained and Comparison with the Paper

**Scope label: paper-accurate (inferred protocol), simulated.** Full data, Table 2 hyperparameters, 5 paired seeds.

**Metric.** Test accuracy of the global model averaged over rounds 191-200, as mean ± sample std in %. Paired differences come with a 95 % t-interval, a paired t-test and an exact Wilcoxon test. With n = 5 seeds, the smallest possible two-sided Wilcoxon p is 0.0625. A difference counts as a "tie" when its CI contains 0 and |difference| < 3 pp.

**Paper values** are digitised from Figs. 6-7 (±3 pp) or taken from Tables 4-6.

**Full paper-vs-reproduction table.** [`results/paper_comparison.md`](results/paper_comparison.md), generated by `utils/paper_comparison_table.py`, lists every paper item with the claim it tests, paper value, reproduced value, delta, metric and trend agreement, claim support, seeds and a comment. Its Fig. 6 part:

| Paper item | Claim tested | Paper value | Reproduced value | Delta (pp) | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 6, SlimQFL, −40 dB | C1, C2 | 75.0 | 60.3 ± 1.4 | −14.7 | no | no | C1 unresolved, C2 unsupported | 5 | ours drops 2 pp from −40 to −20 dB; the paper's drops 23 pp |
| Fig. 6, SlimQFL, −30 dB | C1, C2 | 65.0 | 60.2 ± 1.4 | −4.8 | no | no | as above | 5 | |
| Fig. 6, SlimQFL, −20 dB | C1, C2 | 52.0 | 58.2 ± 3.3 | +6.2 | no | no | as above | 5 | |
| Fig. 6, Vanilla QFL, −40 dB | C1 | 75.0 | 59.7 ± 3.0 | −15.3 | no | no | C1 unresolved | 5 | ours drops 2 pp; the paper's drops 33 pp |
| Fig. 6, Vanilla QFL, −30 dB | C1 | 55.0 | 59.7 ± 3.0 | +4.7 | no | no | C1 unresolved | 5 | |
| Fig. 6, Vanilla QFL, −20 dB | C1 | 42.0 | 57.9 ± 4.3 | +15.9 | no | no | C1 unresolved | 5 | |
| Fig. 6, SlimQFL-Pole, −40 / −30 / −20 dB | C4 | 42 / 39 / 35 | 33.6 ± 5.5 (all) | −8.4 / −5.4 / −1.4 | no / no / yes | yes: flat and lowest | C4 supported | 5 | untrained floor 25.6 % |
| Fig. 6, Classical FL, −40 / −30 / −20 dB | C3 | 47 / 40 / 43 | 59.3 / 59.0 / 46.1 (± 15-19) | +12.3 / +19.0 / +3.1 | no | partial | C3 unsupported | 5 | our MLP 16-3-4 (paper's architecture unknown); seed 1 collapses |

Our own controls, on the same pipeline:

| Control | −40 dB | −30 dB | −20 dB |
|---|---:|---:|---:|
| Classical SlimFL | 59.2 ± 19.3 | 59.1 ± 19.2 | 49.9 ± 15.7 |
| Logistic regression FL (68 parameters) | 82.4 ± 1.3 | 82.2 ± 1.2 | 78.6 ± 4.3 |

![Fig. 6 reproduction](results/fig6_accuracy_vs_round.png)

**Where SlimQFL's advantage appears.** SlimQFL − Vanilla QFL at −20 dB, paired over seeds:

| Protocol | SlimQFL − Vanilla QFL | Seeds in favour |
|---|---|---|
| Primary | +0.3 pp [−2.3, +2.9] | 3/5 |
| u_whole 6 / 10 | +0.7 / +0.0 pp | |
| Per-group aggregation at u_whole 8 | +0.5 pp | |
| Severe outage (u_whole 9), per-group aggregation | +6.8 pp [+0.8, +12.7], p = 0.034 | 4/5 |
| Severe outage, standardised encoding | +14.5 pp [+0.2, +28.9], p = 0.048 | 5/5 |

SlimQFL gains only when two conditions hold together:
- fewer than 6 % of rounds receive any angle message;
- pole messages are averaged without angles (Eq. 18, not Algorithm 2).

Its edge then equals what pole-only training gives: at u_whole 10, per-group SlimQFL scores exactly what SlimQFL-Pole scores (33.6 %).

**Encoding sensitivity.** Standardised pixels as angles raise both QSNNs by about 5.5 pp, to about 65 %. No verdict changes ([figure](results/fig6_accuracy_vs_round_std_encoding.png)).

**Fig. 7** (SlimQFL at −20 dB):

| Factor | Ours | Paper | Trend |
|---|---|---|---|
| N = 2 / 5 / 10 / 20 | 47.1 / 55.8 / 58.2 / 59.6 | 52 / 63 / 72 / 82 | rises with N: reproduced |
| L = 2 / 5 / 10 / 20 | 46.6 / 55.3 / 58.2 / 60.1 | 47 / 42 / 55 / 72 | monotone rise; the paper's dip at L = 5 is not reproduced |
| B = 4 / 8 / 16 / 32 | 60.6 / 60.4 / 60.1 / 58.2 | 72 / 80 / 63 / 75 | no consistent effect: reproduced |

![Fig. 7 reproduction](results/fig7_scaling.png)

**Tables 4-6** (Medical MNIST, the same at all noise levels):

| Method | Ours | Paper (−40 / −30 / −20 dB) |
|---|---:|---|
| SlimQFL | 99.99 | 97.1 / 97.2 / 97.1 |
| Vanilla QFL | 99.99 | 97.1 / 97.1 / 97.0 |
| Classical FL | 100.0 | 99.98 / 99.97 / 99.97 |
| SlimQFL-Pole | 91.3 ± 8.5 | 96.0 / 96.3 / 87.0 |

At 4×4 the task is separable by mean brightness alone: a single threshold reaches 99.95 %.

**Sweeps.** Each summary in [`results/sweeps/`](results/sweeps/) lists every candidate, the successful/expected run counts, mean, std and status. All 23 sweeps (766 runs) are `COMPLETE SWEEP` with no failed attempts:

| Sweep | Runs |
|---|---:|
| `e1_main` | 90 |
| `a1_ideal` | 40 |
| `s1_sensitivity` | 50 |
| `s2_severe_outage` | 45 |
| `fig7_scaling` | 60 |
| `e5_medical` | 60 |
| `e1_std_encoding` | 105 |
| `merlin_e1` | 60 |
| tuning (6 sweeps) | 54 |
| `p5_tuned_e1` | 60 |
| `e1_column_layout` (column layout) | 10 |
| `col_e1_channel` (column layout) | 40 |
| `col_s2_severe` (column layout) | 15 |
| `col_a1_ideal` (column layout) | 20 |
| column-layout tuning (3 sweeps) | 27 |
| `col_p5_tuned` (column layout) | 30 |

The tuning sweeps are the only sweeps with a selection rule: validation, maximised, tie tolerance 0.005. All other sweeps report results without selecting a candidate.

**Claim verdicts.**

| Claim | Verdict |
|---|---|
| C1: channel robustness | **Unresolved with our row layout; unsupported with torchquantum's column layout.** Row layout: the sign depends on the threshold and the aggregation rule, and appears only in the severe-outage, per-group regime (+6.8 pp [+0.8, +12.7]). A classical slimmable MLP gains the same robustness margin, so the effect belongs to the transmission scheme, not the QNN. Column layout: that cell is +3.1 pp [−6.3, +12.5] (inconclusive) and every other cell is a tie. |
| C2: best in every condition (+11.7 %) | **Unsupported.** SlimQFL ties Vanilla QFL and trails the tuned classical models by 20-25 pp (row layout) or the tuned logistic regression by 14-16 pp (column layout). |
| C3: QNN FL beats Classical FL at equal parameters | **Unsupported** with equal tuning (see Fair Baselines). |
| C4: pole-only training learns | **Supported.** 33.6 %, above the 25.6 % untrained floor and below the full models. |
| C5: pole-then-angle training beats angle-only | **Not supported.** With every message received, SlimQFL − Vanilla QFL = +0.7 pp [−1.8, +3.1]. |
| C6-C8: effects of N, L and B | **Trends supported.** Our accuracy levels are lower than the paper's. |
| C9: Medical MNIST | **Partially supported.** All methods score high and Pole is lowest, but the channel has no effect on Pole. |

**Confidence.** Reproducibility MEDIUM; implementation MEDIUM. Validity level V1 (full data, 5 paired seeds, the paper's Table 2 hyperparameters), labelled `paper-accurate (inferred protocol)` because the settings the paper leaves unstated are inferred. Failure classes:
- **F3:** unstated thresholds, encoder, aggregation rule and classical architecture.
- **F6:** the Classical FL baseline is undefined.
- **F8 (resolved 2026-12-08):** the gap to the paper's ~75 % comes mostly from our transposed encoder layout. torchquantum's column layout gives 71 % at −40 dB (see Limitations).

## Fair Baselines

**Baseline status.**
- **Paper baselines.** Vanilla QFL and SlimQFL-Pole are fair: same circuit, data, fading draws and thresholds. Both were reproduced and reused.
- **Paper's Classical FL.** Its architecture is unknown and every method uses the same untuned lr 0.01, so it was treated as missing or unfair.
- **Our replacements:**
  - Classical FL: an MLP 16-3-4 (67 parameters).
  - A logistic regression FL (68 parameters).
  - A Classical SlimFL control: the same MLP sent as two messages, which tests whether C1's mechanism is specific to the QNN.

**Matching.** Every family gets the same data, rounds, local iterations, batch size, optimizer, checkpoint rule and lr-tuning budget:
- grid lr ∈ {0.003, 0.01, 0.03, 0.1}, extended to 0.3 when 0.1 wins;
- ideal channel, seeds 0-2;
- selection on the validation split, then rerun at −40 and −20 dB with seeds 0-4.

The parameter budgets are 40 (QSNN) vs 67-68 (classical). The protocol was frozen before any Phase 5 run.

**Selected learning rates.**
- QSNNs: lr 0.03. It tied with 0.1, and the tie rule picks the smaller lr.
- Classical models: lr 0.3, the edge of the grid.

| System (tuned) | lr | −40 dB | −20 dB | Params | Time per run |
|---|---:|---:|---:|---:|---:|
| SlimQFL | 0.03 | 61.3 ± 1.3 | 60.5 ± 1.2 | 40 | 23 s |
| Vanilla QFL | 0.03 | 60.5 ± 2.1 | 59.5 ± 2.1 | 36 | 18 s |
| SlimQFL-Pole | 0.03 | 37.0 ± 2.7 | 37.0 ± 2.7 | 4 | 11 s |
| Classical FL, MLP 16-3-4 | 0.3 | 81.5 ± 13.4 | 79.9 ± 13.9 | 67 | 5 s |
| Classical SlimFL | 0.3 | 81.6 ± 13.2 | 79.9 ± 13.7 | 67 | 5 s |
| Logistic regression FL | 0.3 | 86.7 ± 0.6 | 85.8 ± 0.7 | 68 | 4 s |

Times are on a shared 10-core CPU with 1 thread per run, and include simulator overhead. They are not an algorithmic cost comparison. The full tables with paired tests are in [`results/fair_comparison.md`](results/fair_comparison.md).

![Fair comparison](results/fig_fair_comparison.png)

**Outcomes (tuned).**
- **SlimQFL vs Vanilla QFL:** a tie. +0.9 pp [−0.7, +2.5] at −40 dB and +1.0 pp [−0.3, +2.3] at −20 dB.
- **Robustness margin:** quantum slimming minus classical slimming = +0.2 pp [−2.5, +2.8].
- **SlimQFL vs the tuned baselines:**
  - vs MLP: −20.2 pp [−35.6, −4.8];
  - vs logistic regression: −25.4 pp [−26.6, −24.1], with 0/5 seeds in SlimQFL's favour.
- **No quantum or photonic advantage** is supported on any axis tested.

## Photonic Assessment and MerLin Extension

**Status: MERLIN_IMPLEMENTATION.** This is an adaptation, not the paper's model. Scope label: **reduced-scope validation, simulated.**

**Mapping (M2).** 8 modes and 4 photons, with input |1,0,1,0,1,0,1,0⟩; mode pair q plays the role of qubit q.
- **Encoder:** pair-local phases π·x between 50:50 beam splitters.
- **Angle group:** 36 trainable phases, in two brickwork MZI layers plus 8 output phases.
- **Pole group:** one trainable `BS.Ry(θ_q)` per pair.
  - θ = 0 gives the default readout n_2q − n_2q+1.
  - For one photon in the pair, the measured observable is cos θ Z − sin θ X, which is the paper's Eq. 14. A test checks this.
- **Logits:** w(⟨n_2q⟩ − ⟨n_2q+1⟩).

Everything else is unchanged: channel, thresholds, aggregation, data, seeds and schedule.

**Rejected mappings**:
- **M1, dual-rail qubits with post-selected CNOTs.** It keeps the gates literally, but:
  - each linear-optics CNOT succeeds with probability ≤ 1/9, and a forward pass needs 12;
  - MerLin has no native controlled gate;
  - only 11.8 % of events stay in the dual-rail subspace.
- **M3, a generic MerLin classifier.** It has no measurement-basis parameter group separate from processing, so the pole/angle split and the pole-only message disappear.

**Code:** `lib/models_merlin.py`, configs `configs/e1_*_merlin.json`, tests `tests/test_merlin.py`.

**Sweep `merlin_e1`:** 60 runs at the paper's lr 0.01 ([`results/merlin_vs_gate.md`](results/merlin_vs_gate.md)).

| Method | −40 dB | −30 dB | −20 dB | Gate model (−40 / −30 / −20) |
|---|---:|---:|---:|---|
| SlimQFL (MerLin) | 59.5 ± 4.2 | 59.4 ± 4.1 | 57.3 ± 4.7 | 60.3 / 60.2 / 58.2 |
| Vanilla QFL (MerLin) | 59.4 ± 4.8 | 59.4 ± 4.7 | 54.8 ± 3.8 | 59.7 / 59.7 / 57.9 |
| SlimQFL-Pole (MerLin) | 44.3 ± 7.0 | 44.3 ± 7.0 | 44.3 ± 7.0 | 33.6 / 33.6 / 33.6 |

In the severe-outage cell, per-group SlimQFL beats Vanilla QFL by +18.3 pp [+8.4, +28.3] (5/5 seeds); the gate model gives +6.8 pp.

All 7 predeclared comparisons keep their verdict class, and the SlimQFL and Vanilla QFL levels stay within 0.05 of the gate model. **So the adaptation preserves the gate-model behaviour.**

Pole-only training is stronger photonically, because the readout beam splitter acts on multi-photon pair states. That is not a photonic advantage: the classical controls still lead.

**Comparability.** The MerLin runs were not lr-tuned. They are directly comparable to the lr 0.01 gate and classical results, and only partly comparable to the tuned ones.

![MerLin vs gate model](results/fig_merlin_vs_gate.png)

## Hardware-Aware Settings

These settings apply to every `merlin_e1` run.

| Field | Value |
|---|---|
| Computation space | `ComputationSpace.FOCK` (330 states) |
| Detector model | photon-number-resolving, ideal, lossless |
| Photon number / modes | 4 / 8 |
| Input state | \|1,0,1,0,1,0,1,0⟩ |
| Encoding | 16 pixel phases π·x, pair-local, 2 stages |
| Measurement strategy | `MeasurementStrategy.amplitudes(FOCK)`; logits w(⟨n_2q⟩ − ⟨n_2q+1⟩) after `BS.Ry(θ_q)` |
| Postselection | none |
| Simulator / QPU | MerLin analytic CPU simulator: `merlinquantum` 0.4.2 (the module reports 0.4.1), Perceval 1.3.1, torch 2.12.1, float32 |
| Shot count | n/a (exact probabilities) |
| Wall-clock time | 87 s per run on average (41-199 s); 27 min for 60 runs with 4 workers |
| Seeds | 0-4, paired with the gate model |
| Gradients | exact autograd through the simulator |

**Detector assumptions.** With threshold detectors, about 59 % of events would have to be discarded (the measured collision-free probability is 0.41). The Fock space grows as C(m+n−1, n).

## Limitations

- **Unstated settings drive the results.** The paper does not state the thresholds, the aggregation rule (Algorithm 2 and Eq. 18 conflict), the encoder scale, the initialisation, the role of w, or the Classical FL architecture.
  - We varied the material ones.
  - Different values move both the accuracy levels and the C1 verdict.
- **Paper values are approximate.**
  - They are digitised by eye (±3 pp).
  - The paper shows one curve per method, with no error bars.
  - Fig. 7's panels disagree with each other and with Fig. 6(c).
- **Our primary encoder is transposed relative to torchquantum's, and that explains the accuracy-level gap.**
  - Our encoder gives qubit q image **row** q. torchquantum's `4x4_ryzxy`, the library the authors used, gives wire q image **column** q. We described ours as torchquantum's until 2026-12-08. Every result in this README except the check below uses the row layout.
  - Predeclared check `e1_column_layout` (2026-12-08; −40 dB, lr 0.01, seeds 0-4, paired): with the column layout, SlimQFL rises from 60.3 % to **71.3 ± 0.8 %** (+10.9 pp [+8.5, +13.4], 5/5 seeds) and Vanilla QFL from 59.7 % to **69.5 ± 1.4 %** (+9.8 pp [+7.2, +12.4], 5/5). This matches the independent reproduction `papers/slim_qfl` (69.1 / 68.4 %, column layout) and comes within about 4-6 pp of the paper's ~75 %. Summary: [`results/sweeps/e1_column_layout_summary.md`](results/sweeps/e1_column_layout_summary.md).
  - Verdict check (2026-12-08, predeclared): the channel sweep, severe-outage cell, ideal-channel controls and the tuned comparison were rerun with the column layout (132 runs, 7 sweeps), and the same rules were applied with `python utils/compare_column_layout.py --sweeps-dir outdir/sweeps --out results`. Result: [`results/column_layout_verdicts.md`](results/column_layout_verdicts.md). C2-C5 unchanged; C1 moves from unresolved to unsupported. Tuned (validation-selected lr: SlimQFL 0.03, Vanilla QFL 0.1), Vanilla QFL reaches 73.1 % and SlimQFL 71.9 % at −40 dB; the tuned logistic regression stays 14-16 pp ahead in every seed.
  - The MerLin runs, Fig. 7 sweeps and Medical MNIST still use the row layout only.
- **Our tuning grid was SGD only.** `papers/slim_qfl` also tuned over Adam: SlimQFL rose to 0.733 ± 0.023 at −40 dB, and a 68-parameter linear softmax to 0.891 ± 0.003. The quantum-vs-classical conclusion is the same, with a 16 pp gap there against our 25 pp.
- **The MLP baseline is fragile.** Seed 1 loses its ReLU units: it collapses to 27 % at lr 0.01 and stays weak (58 %) when tuned. The logistic regression is stable.
- **The classical tuning stopped at the grid edge (0.3).** The classical models may be slightly under-tuned, which can only understate them.
- **Parameter budgets differ:** 40 for the QSNN vs 67-68 for the classical models. No classical model below 68 parameters uses all 16 inputs linearly.
- **The tuned comparison did not cover the severe-outage cell (u_whole 9).** With the row layout, that cell keeps C1 unresolved; with the column layout it is inconclusive at lr 0.01.
- **Medical MNIST at 4×4 is trivially separable.** It cannot discriminate between methods.
- **The MerLin adaptation is simulated, ideal and untuned.**
  - It covers E1 and the severe-outage cell only.
  - It omits A1, S1, Fig. 7, Medical MNIST and the standardised encoding, which would take about 150 more runs.
- **Five seeds limit the statistics.** The smallest possible two-sided Wilcoxon p is 0.0625.

## Tests

```bash
cd papers/slimqfl_pole_angle
pytest -q          # 26 tests
```

The tests cover:
- the simulator against dense matrices;
- the Eq. 14 observable;
- parameter counts;
- device independence;
- the outage formula against Monte Carlo;
- the aggregation rules;
- config and CLI wiring;
- a tiny end-to-end run;
- 8 MerLin tests: Fock space, BS.Ry observable, gradients against finite differences, config wiring and a 1-round run;
- the tuning plans and their selection rule.

Lint with `ruff format . && ruff check .`.

## Citation and License

```bibtex
@article{park2025slimqfl,
  title   = {Quantum federated learning with pole-angle quantum local training and trainable measurement},
  author  = {Park, Soohyun and Lee, Hyunsoo and Son, Seok Bin and Jung, Soyi and Kim, Joongheon},
  journal = {Neural Networks},
  volume  = {187},
  pages   = {107301},
  year    = {2025},
  doi     = {10.1016/j.neunet.2025.107301}
}
```

This code follows the repository license. The data is not redistributed.
- MNIST: cite LeCun et al. (1998).
- Medical MNIST: from apolanco3225/Medical-MNIST-Classification, which has no license; research use only.
