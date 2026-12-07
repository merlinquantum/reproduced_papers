# Efficient Mutation Testing of Quantum Machine Learning Models — photonic (MerLin) adaptation

> **Status: complete photonic adaptation, partial support for the paper's
> central claim.** All seven mutation operations, the prior-operator baseline,
> a null control and fair classical baselines run end to end over three seeds,
> scored the way the paper's tables count (per mutant and suite-sample pair).
> The directed operators beat the prior ones in every seed (+0.130 per-pair
> score, against +0.357 in the paper) with 3.3x fewer mutants (9.1x in the
> paper). See [Results](#results-obtained-and-comparison-with-the-paper) and
> `notebook.ipynb`.

## Reference and Attribution

- Paper: *Efficient Mutation Testing of Quantum Machine Learning Models*
- Authors: Emma Andrews, Prabhat Mishra (University of Florida)
- arXiv: 2605.00107v1 (30 April 2026), quant-ph
- Original repository: **none found** — the paper references no artifact,
  repository, or data-availability statement.
- This directory contains an independent re-implementation. All credit for the
  method belongs to the original authors.

## Original Paper

Mutation testing injects faults into a program to check that a test suite can
detect them. The paper carries the idea over to quantum machine learning. It
argues that the five classical quantum-circuit mutation operators (add gate,
delete gate, change gate, add measurement, delete measurement, as used by
Muskit and QMutPy) are too generic for QNNs, because a QNN has a specific
structure: a feature map that loads data into parameterized gates, and a
layered ansatz whose parameters are the learned weights.

It therefore defines **seven QML-specific mutation operations**:

| Op | Name | Target | What it does |
|---|---|---|---|
| APC | Ansatz Parameter Change | learned weights | Mutates a whole layer's rotation angles at once: zeroing, sign flip, addition of a perturbation, scaling. Perturbations are *directed* — fixed radians such as pi/2 and pi rather than Gaussian draws, because theta enters the unitary through cos(theta/2), sin(theta/2). theta = 2*pi is skipped as redundant with 0. |
| DFC | Data-sample Feature Change | input features | Mutates a *pair* of features feeding the feature map: add a fixed value, multiply by a fixed value, sign flip, one-minus. Goal: break the entanglement and symmetry of the feature map. For images: crop, rotate, flip. |
| APGC | Ansatz Parameterized Gate Change | gate type | Replaces a parameterized gate by another one *keeping the parameter value*, directed so that the replacement has a different effect (RX/RY change amplitude, RZ changes phase). |
| LS | Layer Shuffling | layer order | Swaps two ansatz layers. May produce *incompetent* mutants, which are counted separately and excluded from the mutation score. |
| ILS | In-Layer Shuffling | block order inside a layer | Swaps the blocks within one layer, e.g. entangling gates before rotations. |
| ALA | Ansatz Layer Addition | architecture | Inserts an extra layer at any position after the existing ones; new parameters are either random or copied from another layer, so that the mutant stays competent. |
| ALD | Ansatz Layer Deletion | architecture | Deletes a layer — the whole layer, the rotations only, or the entanglers only — together with its learned weights. |

The test suite is the set of the 20 evaluated test samples that the *original*
model classifies correctly; a mutant is *killed* when it changes one of those
predictions. Every model is evaluated with 1,000 shots and the most frequent
outcome is taken as the label.

**How the paper's tables count.** Equation (1) defines the mutation score as
killed mutants over generated mutants, but Tables I and II count something
else. In every QNN row the totals of all operators share one common factor;
for the Iris rows it is 12, and dividing it out leaves exactly the 132 mutants
the text quotes for the Iris RA models (Sec. V-B). So each `killed/total`
cell counts **(mutant, suite sample) pairs**, and the printed mutation score
is the fraction of pairs whose prediction changed.
`utils/check_paper_tables.py` reproduces this for all twelve rows.

Headline numbers for the configuration targeted here (Iris, ZFeatureMap,
RealAmplitudes, suite of 12): a per-pair mutation score of **71.59%** for the
seven new operators against **35.92%** for the prior operators, from
**132 mutants instead of 1,204** (a 9.12x reduction).

## Reproduction Scope (including Updates and Deviations)

### What this is

A **photonic adaptation**, not a Qiskit reproduction. The reproduction was
directed to use `merlinquantum` exclusively; Qiskit, Qiskit Machine Learning
and Qiskit-Aer (the paper's stack) are not installed and not used. The paper's
gate-model constructs are mapped onto linear optics as follows.

| Paper construct | Photonic / MerLin counterpart |
|---|---|
| n features -> n qubits | n features -> n **modes** |
| `H` column opening the ZFeatureMap | fixed 50:50 beam-splitter column |
| `P(2*x_i)` encoding gate | phase shifter of angle `encoding_scale * x_i` |
| `RY(theta_i)` column of RealAmplitudes | trainable phase-shifter column |
| CNOT entangler of RealAmplitudes | **non-trainable** beam-splitter mesh |
| computational-basis readout | photon-counting probabilities, unbunched space |
| label from bitstring counts | `LexGrouping(6, 3)` then argmax |
| 1,000 shots, most frequent result | `layer(x, shots=1000)` then argmax |

The entangler is deliberately parameter-free so that the trainable budget stays
`n_modes * n_layers`, exactly the parameter count of
`RealAmplitudes(n_qubits, reps = n_layers - 1)`. This is asserted by
`tests/test_smoke.py::test_iso_parameter_with_real_amplitudes`.

### Deviations

| ID | Deviation | Reason |
|---|---|---|
| D1 | Every trainable phase column is followed by a mixing column, whereas `RealAmplitudes` ends on rotations | A trailing phase column is invisible to photon counting: mode phases do not change photon-number statistics |
| D2 | Entanglers are fixed rather than trainable | Preserves the iso-parameter budget |
| D3 | 2 photons in 4 modes (6-outcome space) instead of 4 qubits (16-dimensional space) | The photonic policy requires at least 2 photons; the outcome space is consequently smaller and less expressive |
| D4 | No Qiskit and no QASM3 export | Directed scope |
| D5 | Python 3.12.3, not the paper's 3.13.5 | Container image |
| D6 | MerLin 0.4.2 with Perceval 1.3.1 | The original pin (MerLin 0.4.1 with an unpinned Perceval) no longer installs a working environment: MerLin 0.4.1 imports a Perceval module removed in 1.3 |

### Corrections to the first submitted version

The results below replace those first submitted with this reproduction. Three
changes affect the numbers:

- **Input state.** The submitted runner ignored `model.params.input_state` and
  always packed the photons into the first modes (`[1, 1, 0, 0]`). The
  configured `[1, 0, 1, 0]` now reaches the circuit; a test asserts it.
- **Independent seeds.** The submitted runner passed each seed's trained model
  into the next seed, so seeds 43 and 44 continued training seed 42's model.
  Every seed now builds its own model after seeding; a test asserts that a seed
  gives the same result alone and inside a multi-seed run.
- **Scoring and APC granularity.** Mutation scores are now also computed per
  (mutant, suite sample) pair, which is how the paper's tables count, and APC
  defaults to layer granularity, which matches the paper's prose and its
  Table I mutant counts. Shots moved from 1,024 to the paper's 1,000.

### What this means for the paper's numbers

Mutation counts and mutation scores are a function of the available gate set
and the circuit's structure. Under a photonic mapping the mutant inventory of
each operator is necessarily different, so **Table I's absolute values are not
reproducible here by construction**. What remains testable is the structural
and comparative content: whether the seven operators have meaningful photonic
counterparts, how their mutation scores rank, and how many mutants they
generate relative to component-level baseline operators.

## Install and How to Run

```bash
pip install -r requirements.txt
```

`requirements.txt` pins `merlinquantum` 0.4.2 and `perceval-quandela` 1.3.1.
MNIST, used only by the untested `configs/mnist.json`, downloads on first use
into the shared data root, `data/QML_mutation_testing/`.

```bash
# From the repository root — full reproduction: train + 213 directed mutants
# + 12 control mutants + 697 prior-operator mutants, 3 seeds (~6 min on CPU)
python implementation.py --paper QML_mutation_testing --config configs/mutation_testing.json

# Original (unmutated) model only, 3 seeds (seconds)
python implementation.py --paper QML_mutation_testing

# APC at gate granularity (ablation against the layer default), 3 seeds (~2 min)
python implementation.py --paper QML_mutation_testing --config configs/apc_gate_ablation.json

# Check the arithmetic of the paper's Tables I and II
python papers/QML_mutation_testing/utils/check_paper_tables.py

# Rebuild every table and figure in results/ from a run directory
python papers/QML_mutation_testing/utils/make_report.py --run-dir papers/QML_mutation_testing/outdir/<run>

# From inside this folder
python ../../implementation.py --config configs/defaults.json

# Quick smoke run
python ../../implementation.py --epochs 5 --shots 128

# Hyperparameter grid (36 runs, ~2 min)
python utils/select_hyperparameters.py

# Tests (inside a container, point TMPDIR at a container-local folder)
pytest tests -q
```

## Configuration

`cli.json` is the authoritative CLI schema: `--epochs`, `--lr`, `--layers`,
`--photons`, `--shots`, plus the global runtime flags (`--config`, `--outdir`,
`--seed`, `--log-level`, ...).

Key entries of `configs/defaults.json`:

| Key | Value | Note |
|---|---|---|
| `model.params.n_modes` | 4 | one mode per Iris feature |
| `model.params.n_photons` | 2 | minimum for a non-trivial photonic model |
| `model.params.n_layers` | 6 | selected on validation accuracy |
| `model.params.input_state` | `[1, 0, 1, 0]` | photons spread across the trainable modes |
| `model.params.encoding_scale` | pi | phases land in [0, pi]; avoids 2-pi aliasing |
| `training.epochs` / `lr` | 200 / 0.05 | full batch, Adam |
| `evaluation.shots` | 1000 | the paper's shot budget (Sec. V-C) |
| `experiment.seeds` | `[42, 43, 44]` | model-init replicates |
| `dataset.n_suite_samples` | 20 | the paper's suite size |
| `mutation_testing.apc_granularity` | `layer` | the paper's prose ("a layer at once") and its Table I mutant counts; `gate` is the ablation in `configs/apc_gate_ablation.json` |

## Data

Iris, loaded from `sklearn.datasets.load_iris` (bundled with scikit-learn, no
download). Stratified 60/20/20 split into 96 train / 24 validation / 30 test,
then a class-balanced 20-sample subset of the test split feeds the mutation
suite. Features are min-max scaled to [0, 1] with a scaler fitted on train only.

## Results Obtained and Comparison with the Paper

All results come from `configs/mutation_testing.json`: run
`outdir/run_20261207-151647/` (`results/source_run.txt`), MerLin 0.4.2 CPU
simulation, executed on a cloud machine's CPU. `results/` holds every table
and figure below; `utils/make_report.py` rebuilds them from the run directory.

### Original model

Photonic QNN, Iris, 4 modes / 2 photons / 6 layers (24 trainable phases), mean
+/- std over model-initialisation seeds 42/43/44 with the data split fixed.

| Metric | Value | Per seed (42 / 43 / 44) |
|---|---|---|
| Train accuracy (analytic) | 0.823 +/- 0.028 | 0.812 / 0.802 / 0.854 |
| Validation accuracy (analytic) | 0.764 +/- 0.024 | 0.750 / 0.750 / 0.792 |
| **Test accuracy (analytic)** | **0.856 +/- 0.019** | 0.867 / 0.867 / 0.833 |
| Test accuracy (1,000 shots) | 0.867 +/- 0.000 | 0.867 / 0.867 / 0.867 |
| Mutation test-suite size (of 20) | 16.67 +/- 0.58 | 17 / 17 / 16 |
| Training wall-clock per seed | 0.9 s | |

The paper never reports the accuracy of its original models, so this table has
no counterpart in it. Fair classical baselines on the same split
(`results/accuracy.csv`):

| Model | Parameters | Test accuracy |
|---|---:|---|
| Photonic QNN (this adaptation) | 24 | 0.856 +/- 0.019 |
| Linear softmax | 15 | 0.922 |
| MLP, 3 hidden units | 27 | 0.967 |
| Majority class | 0 | 0.333 |

The photonic QNN is well above chance and below an iso-parameter classical
classifier. This is context only: the paper makes no accuracy claim.

### Mutation testing — the paper's central claim

Three seeds, one data split, suite of 16.67 +/- 0.58 samples, analytic
protocol unless stated. Sources: `results/comparison.csv`,
`results/mutation_scores.csv`, `results/mutation_scores.png`.

The **per-pair score** is the fraction of (mutant, suite sample) pairs whose
prediction the mutant changes, pooled over a family's mutants; it is what the
paper's Tables I and II report (see [Original Paper](#original-paper)).

| Quantity | Here | Paper (Iris / ZFM / RA) |
|---|---|---|
| Per-pair score, seven directed operators | 0.549 +/- 0.008 | 0.716 |
| Per-pair score, prior operators | 0.419 +/- 0.014 | 0.359 |
| **Separation (directed - prior)** | **+0.130 +/- 0.008** (+0.137 / +0.132 / +0.122) | **+0.357** |
| Mutants, directed / prior | 213 / 697 | 132 / 1,204 |
| **Mutant reduction factor** | **3.27x** | **9.12x** |
| Generation time per mutant, directed / prior | 0.17 ms / 0.38 ms | 0.25 ms / 0.32 ms |

Per operator, per-pair score (mean over seeds) against the paper's Table I / II
row:

| Family | Operator | Mutants here | Mutants, paper | Per-pair here | Per-pair, paper |
|---|---|---:|---:|---|---|
| directed | APC | 30 | 20 | 0.351 +/- 0.016 | 0.579 |
| directed | DFC | 96 | 20 | 0.628 +/- 0.016 | 0.675 |
| directed | APGC | 36 | 80 | 0.432 +/- 0.042 | 0.759 |
| directed | LS | 15 | 3 | 0.605 +/- 0.057 | 0.667 |
| directed | ILS | 6 | 3 | 0.658 +/- 0.098 | 0.861 |
| directed | ALA | 12 | 3 | 0.649 +/- 0.093 | 0.806 |
| directed | ALD | 18 | 3 | 0.542 +/- 0.035 | 0.556 |
| prior | ADD | 550 | 1,125 | 0.438 +/- 0.011 | 0.356 |
| prior | DELETE | 49 | 25 | 0.388 +/- 0.025 | 0.327 |
| prior | CHANGE | 98 | 54 | 0.325 +/- 0.027 | 0.437 |

**What this means.** The paper's direction holds in every seed: directed
operators flip more suite predictions per mutant than the prior operators,
from about a third as many mutants. Both effects are smaller than in the
paper. ALD, DFC and LS land within 0.07 of the paper's per-operator rates, and
the prior family as a whole scores slightly *higher* than the paper's, so most
of the gap comes from the directed family, mainly APC (next section) and APGC.
The mutant inventory of each operator depends on the component set (one
phase-shifter type here, three rotation gates in the paper), so per-operator
values are context; the pooled per-pair score is the comparable measure.

**The binary verdict per mutant does not separate the families.** Counting a
mutant as killed when it flips at least one suite prediction, the directed
operators kill 0.912 +/- 0.012 of their mutants and the prior operators
0.934 +/- 0.004 (analytic; 0.922 and 0.944 at 1,000 shots). On a 17-sample
suite almost any change to a 4-mode interferometer flips at least one
prediction, so this statistic saturates. It is not what the paper tabulates.

**Behavioural redundancy.** Within each operator, 58.3% +/- 0.4 of
prior-operator mutants reproduce another mutant's predictions on the suite,
against 13.3% +/- 2.4 of directed mutants. This supports the paper's
efficiency argument independently of the mutant count.

**Null control.** Twelve identity mutants per seed go through the same
evaluation path. Under the paper's 1,000-shot criterion, sampling noise alone
kills 0.056 +/- 0.048 of them (one of twelve for seeds 42 and 43, none for
44); under the analytic protocol the rate is 0 by construction. The paper
reports no such control, so a small part of any shot-based kill count is
sampling noise rather than fault detection.

### Equivalent mutants under layer-granularity APC

In every seed exactly the same 12 of the 30 APC mutants survive: the additive
operations (`+pi/2`, `+pi`) applied to a whole phase column. A phase added
uniformly to every mode is a **global phase**, which photon counting cannot
detect, so these are *equivalent mutants*, not missed faults. Excluding them,
APC's per-pair score is **0.584**, against the paper's 0.579. The paper
performs no equivalent-mutant detection; on any photonic backend, its
layer-level APC operator would inject 40% undetectable mutants. The notebook
recomputes this live.

### APC granularity ablation

The paper's prose mutates "a layer at once", and its Table I counts agree
(20 APC mutants: 5 operations on each of RealAmplitudes' 4 rotation layers).
Layer granularity is therefore the default. One gate at a time is the ablation
(`configs/apc_gate_ablation.json`, run `outdir/run_20261207-152247/`, same
seeds, no prior family):

| APC granularity | APC mutants | APC per-pair | APC binary kill fraction | Directed per-pair score |
|---|---:|---|---|---|
| layer (default) | 30 | 0.351 | 0.600 | 0.549 |
| gate (ablation) | 120 | 0.419 | 0.897 +/- 0.034 | 0.517 |

Gate granularity removes the global-phase equivalents but quadruples APC's
share of the directed inventory and lowers the directed family's pooled score.

### Hardware-aware report

| Field | Value |
|---|---|
| Computation space | UNBUNCHED |
| Detector model | threshold |
| Photon number | 2 |
| Number of modes | 4 |
| Input state | `[1, 0, 1, 0]` |
| Encoding | angle encoding on modes 0-3, scale = pi rad, preceded by a fixed 50:50 beam-splitter column |
| Measurement strategy | `MeasurementStrategy.probs(computation_space=UNBUNCHED)` + `LexGrouping(6, 3)` |
| Postselection | none |
| Simulator / QPU | MerLin 0.4.2 CPU simulator (Perceval 1.3.1 backend); no QPU |
| Shot count | 1,000 for shot-based suite predictions; analytic during training and for the analytic protocol |
| Gradients | exact, by automatic differentiation through the simulator |
| Wall-clock time | training 0.9 s per seed; full mutation run 352 s for 3 seeds x 922 mutants; APC gate ablation 124 s |
| Seeds | 42, 43, 44 (model init); 42 (data split) |

### Hyperparameter selection

The paper specifies no optimizer, learning rate, epoch count or ansatz depth.
`utils/select_hyperparameters.py` runs a pre-declared grid over `n_layers` in
{2, 3, 4, 6} and `lr` in {0.02, 0.05, 0.10}, three seeds per candidate,
selected on mean validation accuracy with ties broken towards fewer layers,
then a smaller learning rate. It selected 6 layers and `lr` = 0.05 (tied with
`lr` = 0.10). That grid ran on the first submitted version of the code
(MerLin 0.4.1, input state `[1, 1, 0, 0]`, warm-started seeds) and has not
been rerun; the selected values are kept as fixed settings. With 24 validation
samples, differences below roughly 0.04 are within sampling noise.

## Verdict

| Claim | Metric agreement | Trend agreement | Support |
|---|---|---|---|
| C1 — seven operators definable on a layered QNN | n/a | n/a | supported |
| C2 — directed operators score much higher than prior ones | no (+0.130 vs +0.357 per-pair) | yes, in every seed | **partially supported** |
| C3 — far fewer mutants (9.12x for this row) | no (3.27x) | yes | **partially supported** |
| C4 — generation below 1 s per mutant | yes (0.17 / 0.38 ms) | yes | supported |
| C5 — suite = correctly classified subset of 20 samples | n/a | n/a | supported |

Overall: **partially supported** as a cross-modality adaptation. The paper's
qualitative position survives the move to linear optics; its quantitative
separation and mutant reduction are smaller. Three findings concern the paper
itself:
- its tables count (mutant, sample) pairs although Eq. (1) defines a
  per-mutant score;
- 7 of its 12 Table I rows are internally inconsistent;
- its layer-level APC operator produces equivalent mutants on a photonic
  backend.

- Reproducibility confidence: **MEDIUM**
- Implementation confidence: **HIGH**
- Validity tier: **V3** (substitute-architecture reproduction on the paper's
  own dataset, task and protocol)
- Photonic status: **`PARTIAL_MERLIN_TRANSLATION`**

## Limitations

- **Trend agreement without metric agreement.** The per-pair separation is
  reproduced in direction but is about a third of the paper's. Absolute
  agreement with Table I is out of reach under a photonic mapping, because each
  operator's mutant inventory depends on the component set.
- Only the Iris / ZFeatureMap / RealAmplitudes row is targeted. Wine, Breast
  Cancer, MNIST, FashionMNIST and KMNIST, the ZZFeatureMap and EfficientSU2
  models and the QCNN are not reproduced. `configs/mnist.json` is untested.
- Three model-initialisation seeds and a single data split: enough to show the
  per-pair separation is stable across seeds, not enough for a formal
  significance test.
- Table I of the paper is internally inconsistent for 7 of its 12 QNN rows:
  pooled `killed/total` differs from the printed mutation score. The row
  targeted here, Iris/ZFM/RA, is consistent (71.59%).
  `utils/check_paper_tables.py` prints the check. The text's SU2 mutant count
  (244) also disagrees with its table (224).
- The hyperparameter grid was not rerun after the corrections above.
- Simulation only; no hardware run.

## Tests

24 tests (`pytest tests -q`, run inside this folder).
- `tests/test_mutations.py` asserts the mutant-count formula of every
  operator, the suppression of provably redundant LS variants, and that mutated
  circuits remain executable.
- `tests/test_paper_reference.py` checks the transcribed Tables I and II: the
  Iris pairs, the common suite factor, the 132 / 252 RA mutant counts and the
  7 inconsistent rows.
- `tests/test_cli.py` checks the CLI schema and that the defaults describe a
  valid photonic model (>= 2 photons, 20-sample suite, >= 3 seeds).
- `tests/test_smoke.py` checks:
  - the iso-parameter property against `RealAmplitudes`;
  - normalised class outputs;
  - rejection of single-photon circuits;
  - a short end-to-end training run;
  - the runner's contract artifacts and configured input state;
  - that each seed trains from its own initialisation.

## Citation and License

Cite the original paper for the method. This reproduction inherits the
repository licence (see `/reproduced_papers/LICENSE`).
