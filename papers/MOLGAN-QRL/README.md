# MOLGAN-QRL — Reproduction

Status: native reproduction, photonic MerLin adaptation and mechanism
baselines complete. `notebook.ipynb` walks through the evidence from the run
artifacts committed under `results/runs/`.

## Reference and Attribution

- Paper: *MolGAN-QRL: a hybrid framework for molecule generation using
  quantum-enhanced reinforcement learning* (Journal of Cheminformatics,
  2026, 18:31)
- Authors: Mohamed Iheb Hergli, Emna Harigua-Souiai
- DOI: https://doi.org/10.1186/s13321-025-01148-4
- Open-access full text: https://jcheminf.biomedcentral.com/articles/10.1186/s13321-025-01148-4
  (also on PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC12952149/)
- Original repository: https://github.com/Ihebhergli22/MolGAN-QRL
  (found via the paper's data-availability statement; the QM9 files below
  are taken from its commit a0cc3c00)
- License and attribution notes: open-access article; attribution to the
  authors and journal required.

## Original Paper

MolGAN-QRL augments the MolGAN architecture (WGAN-GP molecular graph
generator on QM9) with a variational quantum circuit inside the
reinforcement-learning reward module: the quantum reward network imitates a
non-differentiable RDKit chemical reward, and its prediction is mixed into
the generator objective. The paper claims improved validity, uniqueness and
drug-likeness of generated molecules and reduced mode collapse, with up to a
16-fold increase in unique valid compounds under certain conditions compared
to classical MolGAN.

## Reproduction Scope (including Updates and Deviations)

Completed scope: faithful native port of both released solvers (classical
MolGAN and MolGAN-QRL) on the real QM9 data (Phase 2, 21 tests), the
paper's key experiments at 5k scale with paper-accurate single runs plus
3-seed reduced statistics (Phase 3), a photonic MerLin adaptation of the
quantum reward module (Phase 4), and pre-declared mechanism baselines
including a parameter-matched classical random-projection control (Phase 5).
An earlier prototype from PR #111 jumped directly to a photonic reward
module; the workflow restart recorded that code as a starting point for
Phase 2, not as completed evidence, and its PCA-based mapping was rejected
in favor of a faithful 9-feature mirror.
Key deviations and omissions are listed under Limitations.

## Project Layout

Standard repository layout (see the repository `AGENTS.md`): `configs/`,
`lib/`, `tests/`, `utils/`, `models/`, `results/` (figures, tables and, under
`results/runs/`, the run artifacts the notebook reads) and `outdir/`
(generated runs).

## Install and How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Every run needs the QM9 files (see Data). Quick smoke run, 1 epoch, a few
seconds on CPU:

```bash
# From the repo root
python implementation.py --paper MOLGAN-QRL
python implementation.py --paper MOLGAN-QRL --config configs/smoke_merlin.json

# From inside papers/MOLGAN-QRL
python ../../implementation.py
```

Paper-accurate runs (200 epochs; on the H100 machine's CPU about 17 min for
MolGAN and about 5 h for MolGAN-QRL with the PennyLane reward; the SDF configs
need the preprocessed SDF subset, see Data):

```bash
python implementation.py --paper MOLGAN-QRL --config configs/molgan_smiles_5k_original.json
python implementation.py --paper MOLGAN-QRL --config configs/qrl_smiles_5k_original.json
python implementation.py --paper MOLGAN-QRL --config configs/qrl_sdf_5k_original.json
```

See `cli.json` for the authoritative list of paper-specific flags.

## Configuration

`configs/defaults.json` holds the paper's hyperparameters with an
intentionally lightweight 1-epoch default. Named variants cover the
executed experiments: `molgan_smiles_5k_{original,reduced,extended}.json`,
`qrl_smiles_5k_{original,reduced,extended}.json`, the SDF 5k originals, the
MerLin adaptations (`*_merlin.json`, `*_merlin_trainable.json`), the
trained-VQC baseline (`*_vqctrained.json`), the classical control
(`*_randomproj.json`), and smoke variants. `reward_backend` selects the
reward substrate (`pennylane` | `merlin` | `classical_random`); see
`cli.json` for the authoritative flag list.

## Data

QM9 (133,885 molecules), both SMILES and SDF (gdb9) formats, plus the
paper's 5k subsets and the SA/NP scoring models, read from
`data/MOLGAN-QRL/qm9/` under the repository root (`--data-root` or `DATA_DIR`
to change it). None of it is committed. Download it from the repo root:

```bash
D=data/MOLGAN-QRL/qm9; mkdir -p "$D" && cd "$D"
# QM9 SMILES files and the authors' 5k sparse dataset (official repository, commit a0cc3c00)
B=https://raw.githubusercontent.com/Ihebhergli22/MolGAN-QRL/a0cc3c006cb275c51a0d12c1d61e0da3f5e92dae/data
for f in qm9.smi qm9_5k.smi qm9_id.smi qm9_sample.smi qm9_sample.sparsedataset; do curl -sSfLO "$B/$f"; done
# SA and NP scoring models (ORGAN repository), used by the reward
for f in NP_score.pkl.gz SA_score.pkl.gz; do curl -sSfLO "https://github.com/gablg1/ORGAN/raw/master/organ/$f"; done
# QM9 in SDF form (DeepChem), only for the SDF configs
curl -sSfL https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/gdb9.tar.gz | tar xz
cd -
```

The SMILES configs, the defaults, the tests and the notebook need only the
first two downloads (about 39 MB). The SDF configs (`*_sdf_5k_original.json`)
also need the 5k SDF subset, built from `gdb9.sdf` with the official
id-based matching (4,913 molecules after the 9-heavy-atom filter):

```bash
python papers/MOLGAN-QRL/utils/preprocess.py sdf-subset data/MOLGAN-QRL/qm9/gdb9.sdf \
    data/MOLGAN-QRL/qm9/qm9_sample.smi --ids data/MOLGAN-QRL/qm9/qm9_id.smi \
    --outdir data/MOLGAN-QRL/qm9/sdf_subset
mv data/MOLGAN-QRL/qm9/sdf_subset/qm9_sample.sparsedataset data/MOLGAN-QRL/qm9/gdb9_sample.sparsedataset
```

The script names its output after the `.smi` list, so keep `--outdir` away
from `data/MOLGAN-QRL/qm9/` itself: there it would overwrite the authors'
`qm9_sample.sparsedataset`.

The official repository carries no license file; QM9/gdb9 is distributed by
DeepChem for research use and the SA/NP models come from ORGAN (Guimaraes
et al.). Cite them when using the data.

## Results Obtained and Comparison with the Paper

Status: native reproduction complete at 5k scale (Phase 3); 12 runs on one
remote H100, all validated under the run-artifact contract. NVU here counts
distinct valid molecules (the definition consistent with the paper's reported
numbers).

Paper-accurate originals (200 epochs, single seed 42 — preliminary evidence):

| Experiment | ours: validity / uniqueness / NVU | paper: validity / uniqueness / NVU |
|---|---|---|
| E1 MolGAN, SDF 5k | 50.51% / 4.44% / 22 | 100.00% / 0.20% / 1 |
| E2 MolGAN-QRL, SDF 5k | 67.62% / 6.93% / 34 | 67.61% / 4.76% / 16 |
| E3 MolGAN, SMILES 5k | 0.00% / 0.00% / 0 | 53.80% / 6.32% / 17 |
| E4 MolGAN-QRL, SMILES 5k | 100.00% / 0.60% / 3 | 78.20% / 6.91% / 27 |
| E9a MolGAN, extended reward | 0.00% / 0.00% / 0 | 39.76% / 7.58% / 15 |
| E9b MolGAN-QRL, extended reward | 47.00% / 6.38% / 32 | 69.68% / 8.36% / 29 |

Reduced 3-seed pairs (50 epochs, partial / V2 evidence, mean ± std):

| System | validity % | uniqueness % | NVU |
|---|---|---|---|
| MolGAN | 51.6 ± 50.1 | 1.35 ± 2.00 | 6.7 ± 9.9 |
| MolGAN-QRL | 64.4 ± 55.9 | 1.21 ± 1.93 | 6.0 ± 9.5 |

Interpretation (figure in `results/figure_results_comparison.png`):

- Training is seed-unstable for **both** frameworks (validity swings 0-100%
  across seeds); the paper's single-run fold-factors (up to 16x) are not
  meaningful as stated — our per-seed NVU ratios span 0 to infinity.
- The QRL advantage direction occasionally reproduces (E2 vs E1 uniqueness,
  QRL validity in the SDF and extended pairs, including a striking E2
  validity match of 67.62% vs the paper's 67.61%), but no effect separates
  from the seed variance at 3 seeds.
- E5-E8 (130k), the stabilized variants of Table 3, and QGAN-HG were not
  reproduced (scope decision; see Limitations).

Per-item agreement table (val% / uniq% / NVU; originals single seed 42,
preliminary; delta = ours − paper on validity):

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---|---|---|---|---|---|---|---|
| E1 (Table 1/2, SDF 5k MolGAN) | C2 baseline point | 100.00 / 0.20 / 1 | 50.51 / 4.44 / 22 | -49.5 | no | partial (validity-uniq trade-off direction holds) | n/a (baseline) | 1 | collapse signature both sides; paper row itself looks collapsed-to-valid |
| E2 (Table 1/2, SDF 5k QRL) | C1/C2 | 67.61 / 4.76 / 16 | 67.62 / 6.93 / 34 | +0.0 | near-exact validity; uniq/NVU above paper | yes (QRL > MolGAN uniqueness here) | partial | 1 | closest quantitative match of the reproduction |
| E3 (Table 1/2, SMILES 5k MolGAN) | C2 baseline point | 53.80 / 6.32 / 17 | 0.00 / 0.00 / 0 | -53.8 | no | no | n/a (baseline) | 1 | collapsed run; seed instability |
| E4 (Table 1/2, SMILES 5k QRL) | C1/C2 | 78.20 / 6.91 / 27 | 100.00 / 0.60 / 3 | +21.8 | no | no (collapsed-to-valid) | not supported at 3 seeds | 1 (preliminary) + 3 (reduced) | reduced pair: QRL NVU not above MolGAN beyond seed noise |
| E9a (Table 3, extended MolGAN) | C4 | 39.76 / 7.58 / 15 | 0.00 / 0.00 / 0 | -39.8 | no | no | n/a (baseline) | 1 | collapsed run |
| E9b (Table 3, extended QRL) | C4 | 69.68 / 8.36 / 29 | 47.00 / 6.38 / 32 | -22.7 | no | yes (NVU above E9a; uniq direction) | partial | 1 | direction reproduces, magnitudes below paper |
| Reduced 3-seed pairs (Table 1 core) | C1 fold-factor stability | n/a (paper reports single runs) | QRL 64.4±55.9 val, NVU 6.1±9.6 vs MolGAN 51.6±50.1, 6.7±10.0 | n/a | n/a | fold-factors not stable (per-seed ratios 0 to inf) | C1 not supported as stated | 3 | validity swings 0-100% in both systems |
| Mechanism controls (Phase 5) | quantum-reward attribution | n/a (paper has no such baseline) | trained VQC == frozen VQC; random projection at least as good | n/a | n/a | quantum substrate indistinguishable from random projection | mechanism unsupported at this scale | 3 | see Mechanism Baselines section |

## Photonic MerLin Adaptation (Phase 4)

Status: **MERLIN_IMPLEMENTATION** — the quantum reward network R^psi (the
only quantum component of MolGAN-QRL) maps meaningfully onto a photonic
MerLin circuit: it is a compact function approximator on the 9 truncated
node-feature values, and the photonic version preserves that role with the
same input contract, same 9 measurement outputs, same `Linear(9,1)` readout,
and the same RL training loop. Implemented in `lib/vqc_merlin.py`
(angle encoding on 9 modes, scale 1.0; trainable MZI entangling mesh before
and after the encoding; `mode_expectations` measurement, UNBUNCHED space /
threshold detection; 4 photons in 9 modes, input state
`[0,1,0,1,0,1,0,1,0]`; analytic simulation, no postselection, no noise;
selected via `reward_backend: "merlin"`, honouring `vqc_trainable`).
Assessment confidence: high (API probe on merlinquantum 0.4.2 +
cookbook patterns + 8 new tests, 29/29 passing on the remote machine).

Results (reduced-scope validation: seeds 1/2/3, 50 epochs, same data and
protocol as the native reduced runs; only the reward substrate differs):

| Seed | native QRL val / uniq / NVU | MerLin val / uniq / NVU |
|---|---|---|
| 1 | 93.20% / 3.43% / 17.2 | 73.20% / 5.46% / 20 |
| 2 | 0.00% / 0.00% / 0 | 0.00% / 0.00% / 0 |
| 3 | 100.00% / 0.20% / 1 | 100.00% / 0.20% / 1 |
| mean ± std | 64.4 ± 55.9 / 1.21 ± 1.93 / 6.1 ± 9.6 | 57.7 ± 51.8 / 1.89 ± 3.10 / 7.0 ± 11.3 |

Interpretation: the photonic adaptation **preserves the original behavior
within the native seed-spread band** — seed-matched collapse patterns are
identical (seed 2 collapses to zero in both, seed 3 lands on the same
100%/0.20%/NVU-1 point in both), and no MerLin value falls outside the band.
As in the native reproduction, 3-seed statistics cannot separate the
substrates; the shared seed instability dominates. Wall-clock: the batched
photonic simulation is ~3x faster than the PennyLane per-sample VQC loop
(~24-25 min vs ~74 min per seed on the same H100 machine). Hardware details
are under Hardware-Aware Settings; the per-seed runs are in `results/runs/`.
The trained mesh (`vqc_trainable: true`) was run as one of the Phase 5
mechanism baselines below.

## Mechanism Baselines and Fair Comparison (Phase 5)

The paper's own baseline (classical MolGAN, matched architecture/data/seeds)
is fair and was reproduced in Phase 3, so it is reused. What the paper never
tests is whether its quantum reward is distinguishable from a classical
random projection — the released code even detaches the VQC weights, so the
"quantum" reward is a frozen random feature map plus a trained linear
readout. Phase 5 ran the pre-declared mechanism controls (seeds 1/2/3, 50
epochs, identical protocol; comparison protocol fixed before any run):

| Reward system | validity % | uniqueness % | NVU (recomputed) | QED | Wall-clock/run |
|---|---|---|---|---|---|
| Classical MolGAN (paper baseline) | 51.6 ± 50.1 | 1.35 ± 2.00 | 6.7 ± 10.0 | 0.282 | 4.4 min |
| Frozen VQC (as released) | 64.4 ± 55.9 | 1.21 ± 1.93 | 6.1 ± 9.6 | 0.362 | 73.6 min |
| Trained VQC (as described) | 64.4 ± 55.9 | 1.21 ± 1.93 | 6.1 ± 9.6 | 0.362 | 143.3 min |
| Classical random projection (control) | 90.7 ± 16.1 | 0.50 ± 0.52 | 2.5 ± 2.6 | 0.502 | 4.1 min |
| Frozen MerLin mesh (adaptation) | 57.7 ± 51.8 | 1.89 ± 3.10 | 9.4 ± 15.5 | 0.271 | 24.5 min |
| Trained MerLin mesh (adaptation) | 33.3 ± 57.7 | 0.07 ± 0.12 | 0.3 ± 0.6 | 0.144 | 8.4 min |

Verdict — **the claimed quantum-reward mechanism is unsupported at this
scale**:

- Training the VQC changes nothing measurable: the trained runs reproduce
  the frozen runs' generated molecules essentially exactly (identical
  validity/uniqueness/QED per seed; identical generator trajectories). The
  released `alpha = |L_G/L_RL|` normalization makes the RL contribution to
  the generator update largely scale-invariant in the reward values.
- A parameter-matched classical random projection (frozen 9x9 random matrix +
  cos + trained `Linear(9,1)`) performs at least as well as any quantum
  substrate — it is the only system with no collapsed seed and has the
  highest mean QED.
- The trained MerLin mesh genuinely alters the dynamics (its generator
  trajectories diverge) but lands worse (2/3 collapsed seeds).
- No quantum or photonic advantage claim is supported; MerLin rows remain
  labelled adaptations. Wall-clock cost is an implementation property
  (per-sample PennyLane loop vs batched photonic simulation), not an
  intrinsic quantum cost.

Table and figure generated programmatically from the run artifacts:
`results/comparison_phase5.md` (via `utils/build_comparison.py`) and
`results/figure_phase5_mechanism_comparison.png` (via
`utils/plot_mechanism_comparison.py`); the per-seed runs behind them are in
`results/runs/`.

## Fair Baselines

The paper's own baseline (classical MolGAN, identical G/D/data/hyper-
parameters, only the reward network differs) is fair and was reproduced in
Phase 3 — reused, not rerun. The additional mechanism baselines (trained
VQC, parameter-matched classical random projection, trained MerLin mesh)
were pre-declared in the Phase 1 Fair Baseline Plan and executed in Phase 5
under a protocol frozen before any run (matching criterion, seeds 1/2/3,
zero tuning budget, tie tolerance = the observed seed-spread band). Full
table and verdicts: see "Mechanism Baselines and Fair Comparison (Phase 5)"
above.

## Hardware-Aware Settings (MerLin)

All MerLin runs (Phase 4 frozen mesh; Phase 5 trained mesh) share one
photonic configuration, executed on the MerLin analytic simulator (Perceval
backend, CPU) — simulated only, no hardware or noise model, no QPU claim:

| Field | Value |
|---|---|
| Computation space | UNBUNCHED |
| Detector model | threshold detection |
| Photon number | 4 |
| Number of modes | 9 |
| Input state | [0, 1, 0, 1, 0, 1, 0, 1, 0] |
| Encoding | angle encoding on all 9 modes, scale 1.0 (raw feature radians) |
| Measurement strategy | MeasurementStrategy.mode_expectations(UNBUNCHED) — 9 per-mode expectations |
| Postselection | none |
| Simulator / QPU | MerLin analytic simulator (simulated, not hardware-executed) |
| Shot count | n/a (analytic, shots=0) |
| Seeds | 1, 2, 3 |
| Wall-clock | 24.5 min/run (frozen mesh), 8.4 min/run (trained mesh, less machine contention) |

Gradients are exact autograd through the analytic simulation; with
`vqc_trainable=false` the 144 photonic mesh parameters are frozen (mirroring
the released detached-VQC code), with `true` they train.

## Limitations

- Training is seed-unstable for every reward substrate (validity 0-100%
  across seeds); 3-seed statistics cannot separate any pair of systems, so
  all claim verdicts carry that uncertainty.
- E5-E8 (130k datasets), the stabilized variants of Table 3/4, and QGAN-HG
  were not reproduced: 130k dropped by user scope decision; the stabilized
  variants have no released implementation (reimplementing them would be
  new code, not a reproduction); QGAN-HG is third-party code. C5 therefore
  remains UNRESOLVED.
- Paper-vs-code discrepancies documented in Phase 1 persist in the
  reproduction by design (faithful port): the released code detaches the
  VQC weights (never trains them), feeds the reward only the first 9
  flattened node-feature values (adjacency ignored), hardcodes the training
  reward to `validity,qed` (not the paper's eq. 4/8), and normalizes the
  RL term by `alpha = |L_G/L_RL|`. The trained-VQC variant (Phase 5) tests
  the paper's description against these.
- The MerLin adaptation is a photonic mirror of the reward role, not a
  gate-level translation of the paper's VQC; results are simulator-only
  and labelled adaptations. Its 200-epoch original-protocol run was not
  executed (user scope decision).
- Wall-clock comparisons across substrates are implementation- and
  contention-dependent (per-sample PennyLane loop vs batched photonic
  simulation; shared GPU machine); C6 is reported with that caveat.
- The paper's NVU definition had to be inferred ("distinct valid
  molecules"); run-time counting rules changed mid-reproduction, so
  cross-phase NVU comparisons use one recomputed convention (uniqueness x
  generated samples, see `utils/build_comparison.py`).

## Tests

`tests/` holds 35 tests (data, models, CLI, reward metrics, native VQC
frozen/trained semantics, MerLin module, classical random projection).
Run from the repo root:

```bash
python -m pytest papers/MOLGAN-QRL/tests -q
```

All 35 pass with the pinned `requirements.txt` on Python 3.11 and 3.12.
Tests that read QM9 skip when it is not downloaded.

## Citation and License

Cite the original paper (DOI above) and this repository.
