# Quantum Federated Learning with Entanglement Controlled Circuits and Superposition Coding — Reproduction

**Status:** preliminary multi-seed reproduction (5 seeds, simulation only). Phases 1–7 have passed their audits. Each paper claim is partially supported, unsupported or unresolved; none is fully reproduced (see [Results](#results-obtained-and-comparison-with-the-paper)). A MerLin photonic adaptation and a classical control were also run. **Start with [`notebook.ipynb`](notebook.ipynb)**: a claim-by-claim walkthrough that re-runs key experiments live (~3 min on a laptop CPU) and loads the rest from `results/`.

## Reference and Attribution

- Paper: *Quantum Federated Learning with Entanglement Controlled Circuits and Superposition Coding*.
- Authors: Won Joon Yun, Jae Pyoung Kim, Hankyul Baek, Soyi Jung, Jihong Park, Mehdi Bennis, Joongheon Kim (Korea Univ., Ajou Univ., Deakin Univ., Univ. of Oulu).
- Venue / year: arXiv preprint arXiv:2212.01732v1 [quant-ph], 4 Dec 2022, the only version found. Parts were presented at IEEE INFOCOM 2022. No journal version or DOI could be confirmed.
- Link: https://arxiv.org/abs/2212.01732
- Original repository: none found. The paper, Hugging Face paper page and GitHub searches were checked on 2026-12-03 (see `LOG.md`, Available Resources). All code here is an independent implementation.
- License and attribution: the paper is distributed under arXiv's license; cite it as below. MNIST: LeCun et al. 1998, distributed without a formal license (CC BY-SA 3.0 per torchvision/TFDS metadata). The code in this folder follows the repository license.

## Original Paper

**Problem.** In quantum federated learning (QFL), devices train parameterised quantum circuits (PQCs) locally and upload their classical gate parameters over a wireless channel. Channel quality varies. A fixed-depth model ("Vanilla QFL") either gets through in full or is lost.

**Method.**
1. **eSQNN**, a 4-qubit *slimmable* PQC. It has L = 3 layers of controlled-universal (CU) gates and 36 parameters. Sub-model l reuses the first l layers and is read out after layer l. Because CU gates can act as the identity, entanglement between depths is controllable.
2. **IPFD**, in-place fidelity distillation. Each shallower sub-model is pulled towards the full-depth state with the loss 1 − |⟨ψ_L|ψ_l⟩|², mixed with cross-entropy through λ.
3. **eSQFL.** Devices send the per-depth parameter updates with superposition coding (SC). The server decodes them successively (SD) and averages each depth over the devices that decoded it. Shallow depths survive bad channels.
4. **Theory.** A convergence bound (Theorem 1) and an optimal SC power allocation (Proposition 1, Corollary 1).

**Data and metrics.** MNIST downsampled to 4×4, classes 0–3. Ten devices with 128 samples each, Dirichlet non-IID split α ∈ {0.1, 1, 10}, average SNR 11–19 dB. The paper reports top-1 accuracy per depth, fidelity to the full-depth state and entanglement entropy. Every number comes from a single run.

**Main claims.**
- C1: accuracy rises with SNR (Fig. 4).
- C2: eSQFL beats Vanilla QFL and is robust to non-IID data (Fig. 5; 52 % at α = 1, 41 % at α = 0.1, 17 dB).
- C3: CU gates beat an entanglement-fixed Vanilla SQNN in accuracy ("20 %"), fidelity and entropy (Fig. 6).
- C4: IPFD is more stable than IPKD, with fidelity 0.955 at L1 and 0.987 at L2 (Fig. 7).
- C5: the optimal power allocation adds +10.1 % at L3 (Table II, 55.8 vs 50.7).
- C6: λ = 0.01 is best (Fig. 8).
- C7–C9: theory (bound, Corollary 1) and a barren-plateau conjecture.

## Reproduction Scope, Claims, and Deviations

**Reproduced.** Experiments E1–E6 (Figs. 4–8, Table II) with eSQFL, Vanilla QFL and Vanilla SQNN; per-depth accuracy, fidelity, entanglement entropy and the KL distance. Seeds 0–4 throughout (the paper has single runs); exact statevector simulation in float32 on CPU with autograd gradients.

**Added beyond the paper.**
- A numerical check of Corollary 1 (E7).
- An ideal-channel control.
- Random and uniform power-allocation controls.
- Diagnosis, learning-rate and initialisation sweeps.
- An encoder, readout and observable-scale probe.
- A MerLin photonic adaptation (Phase 4).
- A classical 36-parameter control (Phase 5).

**Not reproduced.** Theorem 1 itself (C7): its strong-convexity assumption does not hold for PQC losses, so only the closed-form power allocation is checked. The barren-plateau conjecture (C8): no entropy thresholds are given.

**Deviations and assumptions.** The paper does not specify the items below; each choice is logged in `LOG.md`:

| Item | Paper | This reproduction |
|---|---|---|
| Encoder | "Rx, Ry, Rz rotations" | qubit q = image row q, `Rx(πp3) Rz(πp2) Ry(πp1) Rx(πp0)` (`rows`; `quadrants` also studied) |
| CU-layer arrangement | 36 parameters | ring CU(i → i+1 mod 4), RZ·RY·RX target unitary, 12 per layer (inferred) |
| Readout V_c | not stated | Z on qubit c (`two_qubit_projectors` also studied) |
| λ placement | Eq. 12 vs Sec. VI-B disagree | λ on the IPFD term (Sec. VI-B), chosen by sweep S1 |
| Aggregation (Alg. 2 vs prose) | contradictory | prose rule `all_depths_nonempty`; bit-identical to `per_depth` here |
| Channel constants, SNR→rate map | not given | rate threshold u' = 2.0; u' ∈ {1, 3} checked: no effect |
| Initialisation | not given | uniform [0, 2π) (default); near-identity N(0, 0.1²) also run |
| Learning rate | 0.01 | 0.01 under-trains here; lr 0.2 chosen on validation (sweep D2), both reported |
| lr schedule | "decaying rate 0.001" | η_t = η / (1 + 0.001 t) |
| Splits | not given | validation 1,000 from the train pool; test = MNIST test classes 0–3 (4,157) |
| Distillation teacher | not given | full-depth output detached (slimmable-network convention) |
| Entropy (Eq. 4) | non-standard partial trace | half-cut {0,1}\|{2,3} von Neumann entropy |

**Scope label.** Everything below is *preliminary* (5 seeds, simulation). Settings run with the tuned lr 0.2 are labelled as a deviation. MerLin results are labelled *adaptation* (reduced scope).

## Project Layout

```text
papers/qfl_entangled_superposition/
├── README.md, LOG.md, INSIGHTS.md, FEEDBACK.md, CONFLUENCE.md, ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md
├── requirements.txt, cli.json, notebook.ipynb
├── configs/
│   ├── defaults.json                  # eSQFL, Table I settings (alpha 0.1, 17 dB)
│   ├── esqfl_reduced.json, esqfl_ideal_channel_original.json, esqfl_ipkd_original.json
│   ├── vanilla_qfl_original.json, vanilla_sqnn_original.json      # paper baselines
│   ├── esqfl_merlin.json, vanilla_qfl_merlin.json, vanilla_sqnn_merlin.json  # Phase 4
│   ├── esqfl_classical.json           # Phase 5 classical control
│   └── sweeps/*.json, *_PLAN.md       # generated sweep plans (read-only plan files)
├── lib/
│   ├── runner.py          # train_and_evaluate(cfg, run_dir), build_model
│   ├── data.py            # MNIST 4x4, Dirichlet device split, validation/test
│   ├── simulator.py       # 4-qubit statevector, encoder, fidelity, entropy
│   ├── model.py           # SlimmableQNN (cu / rotation_cnot), local loss, evaluation
│   ├── model_merlin.py    # PhotonicSlimmableQNN (MerLin adaptation)
│   ├── model_classical.py # ClassicalSlimmableNet (classical control)
│   ├── channel.py         # Rayleigh fading, SC power allocation, SD decoding
│   ├── federated.py       # local SGD, depth-wise aggregation, training loop
│   └── experiment_logging.py
├── utils/                 # sweep plans/coordinator/aggregation, comparisons, plots, per-seed export
├── tests/                 # 70 tests
├── results/               # curated figures, sweep summaries, comparison tables
├── models/                # empty (no trained models kept)
└── outdir/                # raw runs and sweeps (git-ignored, disposable)
```

## Install and How to Run

```bash
# From the repository root
python -m venv .venv && source .venv/bin/activate
pip install -r papers/qfl_entangled_superposition/requirements.txt
```

Tested with Python 3.11.16, torch 2.12.1, MerLin (`merlinquantum`) 0.4.1 and Perceval 1.3.1, on a laptop CPU.

**Quick smoke runs** (seconds):

```bash
# From the repository root
python implementation.py --paper qfl_entangled_superposition --config configs/esqfl_reduced.json
# From inside papers/qfl_entangled_superposition
python ../../implementation.py --config configs/esqfl_reduced.json
python ../../implementation.py --config configs/esqfl_classical.json --rounds 2 --local-iterations 2
python ../../implementation.py --config configs/esqfl_merlin.json --rounds 2 --local-iterations 2
```

**Single paper-scale runs** (100 rounds; about 25 s for the gate model, 70 s for MerLin, 8 s for the classical control):

```bash
python ../../implementation.py --config configs/defaults.json --seed 0            # eSQFL, alpha 0.1, 17 dB
python ../../implementation.py --config configs/vanilla_qfl_original.json --seed 0
python ../../implementation.py --config configs/vanilla_sqnn_original.json --seed 0
python ../../implementation.py --config configs/defaults.json --alpha 10 --snr-db 19 --lr 0.2
```

**Full reproduction** (multi-seed sweeps, 2–15 min each on 5 CPU workers). Sweep plans are generated, then run by the coordinator:

```bash
python utils/make_sweep_plans.py ambiguity
python utils/run_sweep.py configs/sweeps/ambiguity_lambda_aggregation.json
python utils/make_sweep_plans.py main --lambda-on distillation --aggregation-rule all_depths_nonempty
python utils/run_sweep.py configs/sweeps/main_comparison.json                    # S2, paper lr
python utils/run_sweep.py configs/sweeps/main_comparison_lr0.2.json              # S2b, tuned lr
python utils/make_sweep_plans.py main --lambda-on distillation --aggregation-rule all_depths_nonempty --init-normal-scale 0.1
python utils/run_sweep.py configs/sweeps/main_comparison_init_normal0.1.json     # S2c
python utils/aggregate_sweep.py outdir/sweep_<id>_<stamp>                        # summary.json/.md/.csv
python utils/plot_sweeps.py --main <S2 dir> --regularizer <S3 dir> --power <S4 dir> --label "..." --tag ...
```

The other plans are in `configs/sweeps/`, run the same way. The commands for each phase's sweeps are listed in the [Fair Baselines](#fair-baselines) and [Photonic Assessment](#photonic-assessment-and-merlin-extension) sections and in `LOG.md`.

**Outputs.** Every run writes `outdir/run_YYYYMMDD-HHMMSS/` with `config_snapshot.json`, `run.log`, `run_status.json`, `metrics.json` (final and per-round test and validation metrics per depth) and `final_parameters.pt`. A sweep writes `outdir/sweep_<id>_<stamp>/` with `plan.json`, `sweep_status.json`, `sweep.log`, `runs/<candidate>_s<seed>/run_*` and `summary.{json,md,csv}`. Curated copies live in `results/sweeps/`.

## Configuration

`configs/defaults.json` is the runnable eSQFL configuration with the paper's Table I values. The other configs overlay it. `cli.json` is the authoritative CLI schema. The shared runtime adds `--config`, `--seed`, `--outdir`, `--dtype`, `--device` and `--log-level`.

| Flag | Config key | Meaning |
|---|---|---|
| `--rounds`, `--local-iterations` | `training.rounds`, `training.local_iterations` | T = 100, E = 10 |
| `--lr`, `--balance-lambda`, `--lambda-on` | `training.*` | η, λ, which term λ multiplies |
| `--distillation` | `training.distillation` | `fidelity` (IPFD), `kl` (IPKD), `none` |
| `--backend` | `model.backend` | `statevector` (paper model), `merlin` (adaptation), `classical` (control) |
| `--architecture` | `model.architecture` | `cu`, `rotation_cnot`, `mzi_mesh`, `phase_fixed_mixing`, `ring_residual` |
| `--scheme` | `federated.scheme` | `superposition_coding`, `single_message` (Vanilla QFL), `ideal` |
| `--alpha`, `--snr-db`, `--rate-threshold`, `--num-devices` | dataset / channel keys | Dirichlet α, average SNR, u', N |

Config-only keys:
- `model.init` and `model.init_scale`: weight initialisation.
- `model.pixel_mapping`, `model.readout` and `model.observable_scale`: encoder grouping, class observables and a.
- `model.encoding_scale`: MerLin only.
- `federated.power_allocation`: power split across depths.
- `federated.aggregation_rule`: server aggregation rule.

The runner refuses options that do not exist for the chosen backend.

## Data

- **Dataset:** MNIST, the original dataset; no substitute.
  - Location: `data/qfl_entangled_superposition/mnist/raw/` (the four IDX `.gz` files; the folder is git-ignored).
  - MD5 sums equal torchvision's.
- **Acquisition:** copied from the repository's existing MNIST copy:

  ```bash
  mkdir -p data/qfl_entangled_superposition/mnist/raw && cp -n data/qfl_decentralized_data/mnist/raw/*.gz data/qfl_entangled_superposition/mnist/raw/
  ```

  Alternative: `torchvision.datasets.MNIST(root='data/qfl_entangled_superposition/mnist', download=True)`.
- **Transformations** (in `lib/data.py`, at load time):
  - Keep classes 0–3: 24,754 training and 4,157 test images.
  - Downsample 28×28 → 4×4 by 7×7 block means. This equals OpenCV INTER_AREA, the paper's inter-area interpolation.
  - Scale pixels to [0, 1].
- **Splits:**
  - Per seed, a Dirichlet(α) split gives each of the 10 devices 128 training samples.
  - Validation: 1,000 samples held out from the training pool.
  - Test: the full MNIST test split for classes 0–3.
- **Root override:** `DATA_DIR=/abs/path` or `--data-root`.

## Results Obtained and Comparison with the Paper

**Scope: preliminary.**
- **Measurement:** every reproduced value is the mean over seeds 0–4 of final-round test top-1 accuracy, or another per-depth metric, on the 4,157-image test split.
- **Paper values:** single runs read from the paper.
- **Evidence:** sweep plans, run validation and paired tests are in `LOG.md`; summaries are in `results/sweeps/`.
- **Three gate-model configurations** are reported:
  - **S2:** paper lr 0.01, uniform init.
  - **S2b:** lr 0.2, uniform init. A deviation, but selected on validation in D2.
  - **S2c:** paper lr 0.01, near-identity init N(0, 0.1²). Chosen after the fidelity sweep F1.
- **Table II settings** (α, SNR) are not stated in the paper; we use α 10 and 17 dB.

### Claim-level results table

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 4, L2 accuracy 11 → 19 dB, α 0.1 | C1 | 28 % → 39 % (+11) | S2b 40.2 → 51.1 (+10.9); S2 37.6 → 39.2; S2c L3 gain +2.7 (p 0.09) | gain −0.1 (S2b) | No (levels +12) | Yes (rising) | Partially supported | 5 | The classical control has the same SNR slope (Phase 5): the effect is not specific to the quantum model |
| Fig. 5, eSQFL L3 at α 1 / α 0.1, 17 dB | C2 non-IID | 52 % / 41 % | S2 45.4 / 44.7; S2b 61.2 / 54.8; S2c 39.4 / 39.3 | S2b +9.2 / +13.8 | No | Ordering α 0.1 < α 1 reproduced at lr 0.2 only | Partially supported | 5 | Seed std 0.03–0.14; the paper does not say which depth is plotted |
| Fig. 5, eSQFL vs Vanilla QFL | C2 | eSQFL better | L1: eSQFL +0.08 to +0.15 (all configs); L3 α 10: 69.0 vs 74.9 (S2b, p 0.03), 40.4 vs 57.2 (S2c, p 0.003) | L3 −5.9 (S2b) | n/a (no paper numbers) | Only at shallow depths | Partially supported | 5 | Vanilla QFL wins at full depth for α ≥ 1 |
| Fig. 6, CU vs Vanilla SQNN L3 accuracy | C3 | CU ≈ 20 % higher | S2b 69.0 vs 70.1; S2 45.5 vs 58.6; S2c 40.4 vs 52.3 (α 10) | −1.1 (S2b) | No | No | Not reproduced (accuracy part) | 5 | — |
| Fig. 6, entanglement entropy | C3, C8 | CU lower (no values) | CU 0.66–0.72 vs SQNN 0.92–0.94 (S2b); 0.06–0.26 vs 0.86–1.08 (S2c) | n/a | n/a | Yes | Supported in direction | 5 | Half-cut entropy replaces the paper's non-standard Eq. 4 |
| Fig. 7, fidelity to full depth L1 / L2 | C4 | 0.955 / 0.987 | S2c 0.927 / 0.985 (α 10); S2/S2b 0.34–0.42 at L1 | −0.028 / −0.002 (S2c) | Yes with near-identity init only | Yes | Partially supported | 5 | Paper fidelity and the paper's L3 accuracy are never reached together (Spearman −0.87 over 24 settings) |
| Fig. 7, IPFD vs IPKD stability | C4 | IPFD more stable | No difference (\|Δ\| ≤ 0.0015, p ≥ 0.07) | ≈ 0 | n/a | No | Unsupported | 5 | Sweep S3 |
| Fig. 8, λ sweep | C6 | λ 0.01 best; 0 and 1 fail | λ 0, 0.001, 0.01 tie (L3 0.446–0.455); λ 1 drops to ≈ 0.35 | n/a | No | Partly (λ 1 worse) | Unsupported | 5 | Ties under the declared 0.01 tolerance |
| Table II, L = 3, L1 / L2 / L3, optimal ν | C5 | 29.6 / 40.1 / 55.8 | 37.3 / 40.7 / 45.5 | +7.7 / +0.6 / −10.3 | L2 only | — | — | 5 | Our solver's ν* = [0.713, 0.222, 0.065] |
| Table II, L = 3, comparison ν | C5 | 29.5 / 39.3 / 50.7 | 36.9 / 32.1 / 35.3 | L3 −15.4 | No | — | — | 5 | ν3 = 0.001 makes the last message undecodable here |
| Table II, optimal vs comparison gain at L3 | C5 | +5.1 (text: +10.1 %) | +10.2 (p = 0.14, 4/5 seeds) | +5.1 | No | Yes (direction) | Unresolved | 5 | Random feasible ν reach 0.447–0.455, the same as ν* |
| Table II, L = 2 gain | C5 | 50.7 vs 48.1 | 38.7 vs 38.7 | gain −2.6 | No | No | Unsupported | 5 | No effect of ν at L = 2 |
| Corollary 1, closed-form ν | C9 | closed form | infeasible allocations in the tested regime | n/a | No | n/a | Unsupported | n/a (deterministic) | `results/power_allocation_check.json` |
| Theorem 1 | C7 | bound | not run | n/a | n/a | n/a | Unresolved (not testable) | n/a | Strong-convexity assumption invalid for PQCs |

**Reading.** The qualitative mechanics are reproduced:
- shallow sub-models survive bad channels;
- accuracy rises with SNR;
- CU gates give lower entropy;
- near-identity CU layers give the paper's inter-depth fidelity.

The paper's accuracy claims are not reproduced:
- eSQFL never beats Vanilla QFL at full depth for α ≥ 1;
- the CU accuracy gain, the IPFD stability gain and the λ optimum are absent;
- the power-allocation gain is not distinguishable from random allocations.

**Implementation confidence: MEDIUM.** The encoder, ansatz arrangement, readout and channel constants are unspecified, and the fidelity–accuracy trade-off may depend on them. **Reproducibility confidence: MEDIUM–LOW.** The qualitative behaviour is reproduced; the quantitative claims are not. **Highest validity level: V1** for the gate model (full data, 5 seeds, the paper's stated settings; unspecified items are documented assumptions; results labelled preliminary). The MerLin adaptation is a reduced-scope validation (tuning at α 10 only).

### Sweep inventory

Every sweep:
- used a plan generated before launch by `utils/make_sweep_plans.py`, with seeds 0–4;
- evaluated final-round parameters;
- is aggregated as the mean over seeds with sample std, paired by seed;
- reached COMPLETE status with every run validated by `validate_logging.py`.

The full candidate tables, with every candidate, run counts, mean ± std and paired comparisons, are in `results/sweeps/sweep_<id>.md` (and `.json`), or `<sweep dir>/summary.*`.

| Sweep | Purpose | Runs (ok / planned) | Selection metric and rule | Result | Full table |
|---|---|---:|---|---|---|
| S1 `ambiguity_lambda_aggregation` | λ placement × aggregation rule | 20 / 20 | max mean validation L3, tie 0.01 | Tie between the two λ-on-IPFD candidates (bit-identical). Tie rule → λ on IPFD, `all_depths_nonempty`. λ on IPFD beats λ on CE by +0.094 test (p 0.05) | `results/sweeps/sweep_ambiguity_lambda_aggregation.md` |
| S2 `main_comparison` | Figs. 4–6, lr 0.01, uniform init | 140 / 140 | none (comparisons only) | See claim table | `results/sweeps/sweep_main_comparison.md` |
| D1 `diagnosis_depth_training` | gap diagnosis (diagnostic) | 30 / 30 | none | Under-training at lr 0.01 is the main cause (+0.152 at lr 0.05) | `results/sweeps/sweep_diagnosis_depth_training.md` |
| D2 `lr_calibration` | lr for eSQFL and Vanilla QFL | 50 / 50 | max mean validation L3, tie 0.01 → smaller lr | Both select lr 0.2 (no tie; upper grid edge) | `results/sweeps/sweep_lr_calibration.md` |
| S2b `main_comparison_lr0.2` | Figs. 4–6 at lr 0.2 | 140 / 140 | none | See claim table | `results/sweeps/sweep_main_comparison_lr0.2.md` |
| S3 `regularizer_lambda` | Fig. 7–8: λ and IPFD vs IPKD | 50 / 50 | max mean validation L3 per α, tie 0.01 | Tie: λ 0, 0.001, 0.01 at both α; no winner | `results/sweeps/sweep_regularizer_lambda.md` |
| S4 `power_allocation` | Table II, random ν controls | 55 / 55 | none | Optimal − comparison L3 +0.102 (p 0.14); ν* ≈ random | `results/sweeps/sweep_power_allocation.md` |
| F1 `fidelity_init_lr_lambda` | init × λ/teacher × lr vs fidelity | 90 / 90 | **declared:** constrained (`select_constrained.py --min-fidelity 0.90 0.95`), max validation L3, tie 0.01 | Constrained: `normal0.1_lam0.5tg_lr0.05` selected, tied with `identity_lam0.5tg_lr0.05`. `summary.json`'s unconstrained top (`uniform2pi_lam0.01_lr0.2`) is not the declared rule | `results/sweeps/sweep_fidelity_init_lr_lambda.md` |
| S2c `main_comparison_init_normal0.1` | Figs. 4–6 with near-identity init | 140 / 140 | none | See claim table | `results/sweeps/sweep_main_comparison_init_normal0.1.md` |
| E `encoder_readout_scale` | encoder × readout × a × lr | 120 / 120 | **declared:** constrained as F1 | Constrained: reference `rows_z_a2_lr0.01` (2 of 24 feasible, no tie). Unconstrained ranking ties `quadrants_z_a10_lr0.05` / `quadrants_z_a5_lr0.05` (reported, not selected) | `results/sweeps/sweep_encoder_readout_scale.md` |
| `merlin_main_comparison` | Phase 4 (superseded, bit-identical to the re-run) | 60 / 60 | none | Superseded | `results/sweeps/sweep_merlin_main_comparison.md` |
| `merlin_main_comparison_rerun` | Phase 4 evidence | 60 / 60 | none | See photonic section | `results/sweeps/sweep_merlin_main_comparison_rerun.md` |
| `merlin_tuning` | Phase 4 equal tuning | 180 / 180 | max validation L3 per scheme, tie 0.01 → fewest changed knobs, smaller a, smaller lr | eSQFL a5/lr0.05/encπ (tied with a10/lr0.05/encπ); Vanilla QFL a10/lr0.05/encπ/2; Vanilla SQNN a2/lr0.05/encπ | `results/sweeps/sweep_merlin_tuning.md`, `results/sweeps/merlin_tuning_analysis.json` |
| P5-T `classical_lr_calibration` | Phase 5 classical lr | 25 / 25 | as D2 | lr 0.2 (no tie; grid edge) | `results/sweeps/sweep_classical_lr_calibration.md` |
| P5-M `classical_main_comparison` | Phase 5 classical control | 30 / 30 | none | See Fair Baselines | `results/sweeps/sweep_classical_main_comparison.md` |

Two single-seed probes (`probe_fidelity*.json`) and a coordinator smoke sweep are exploratory and are not used as evidence.

### Figures

- `results/fig_snr_vs_accuracy_{lr0.01,lr0.2,init_normal0.1}.png` — accuracy vs SNR per depth and α (Fig. 4).
- `results/fig_baselines_{lr0.01,lr0.2,init_normal0.1}.png` — eSQFL vs Vanilla SQNN vs Vanilla QFL (Figs. 5–6).
- `results/fig_entropy_fidelity_{lr0.01,lr0.2,init_normal0.1}.png` — entropy and fidelity per depth (Fig. 6).
- `results/fig_regularizer.png` — λ sweep and IPFD vs IPKD (Figs. 7–8).
- `results/fig_power_allocation.png` — Table II conditions.
- `results/fig_fidelity_tradeoff.png`, `results/fig_encoder_readout_tradeoff.png` — the fidelity–accuracy trade-off.
- `results/fig_merlin_vs_gate.png`, `results/fig_merlin_tuning.png` — photonic adaptation.
- `results/fig_phase5_comparison.png` — gate, MerLin and classical models at 36 parameters.

![Phase 5 comparison](results/fig_phase5_comparison.png)

## Fair Baselines

**Paper baselines (reproduced in Phase 3).** Vanilla QFL (fixed-depth rotation + CNOT PQC, single-message uplink), Vanilla SQNN (same slimmable training with rotation + CNOT layers), IPKD and λ = 0 (regulariser controls), the paper's comparison ν plus uniform and 20 random feasible ν (power allocation), and an ideal-channel eSQFL control. All have 36 parameters and identical data, channel draws, rounds and optimiser, so they are fair for the paper's quantum-vs-quantum claims.

**Advantage axes.** The paper only compares quantum designs: eSQFL vs Vanilla QFL (accuracy under channel and non-IID conditions, C1/C2), CU gates vs entanglement-fixed Vanilla SQNN (C3), IPFD vs IPKD (C4/C6) and optimal vs hand-picked power allocation (C5). Its own baselines are fair for these quantum-vs-quantum questions (same 36 parameters, data, channel, rounds, optimiser) and were reproduced above. It has no classical baseline, so the classical control planned in Phase 1 was added: baseline state `MISSING_OR_UNFAIR` -> implemented and run. Plan frozen before any code or run: `LOG.md`, "Phase 5 Comparison Plan" (read-only copy `configs/sweeps/phase5_comparison_PLAN.md`).

**Classical control** (`lib/model_classical.py`, `configs/esqfl_classical.json`, backend `classical`, architecture `ring_residual`): 36 trainable weights (3 blocks x 12), the same data access as the quantum model (a fixed encoder that outputs the Bloch vectors of the gate model's encoded qubits, i.e. the complete encoded product state), blocks coupled in the same ring as the CU gates (`b_{q+1} += tanh(w_{l,q} . b_q) b_q`, identity at zero), readout `a tanh(b_{c,z})` as the counterpart of a⟨Z_c⟩, in-place KL distillation (IPFD needs a quantum state), init N(0, 0.1^2). It runs through the same runner, federated loop, superposition-coded channel and metrics. Fidelity and entanglement entropy are written as `null` for it.

**Matching and tuning.** 36 parameters for every model; same data partition, channel fading and seeds (0-4, paired); 100 rounds, E = 10, batch 32. lr is selected on validation accuracy with the same grid and rule the gate models got (D2: {0.01, 0.02, 0.05, 0.1, 0.2}, alpha 10, tie 0.01 -> smaller lr). Classical selection (sweep `classical_lr_calibration`, 25 runs): lr 0.2, no tie, at the grid edge like the gate models. Comparison sweep `classical_main_comparison` (30 runs): alpha 0.1/1/10 at 17 dB, alpha 0.1 at 11 and 19 dB, ideal channel.

```bash
python utils/make_sweep_plans.py classical_lr_calibration --lambda-on distillation --aggregation-rule all_depths_nonempty
python utils/run_sweep.py configs/sweeps/classical_lr_calibration.json
python utils/make_sweep_plans.py classical_main --lambda-on distillation --aggregation-rule all_depths_nonempty --classical-lr 0.2
python utils/run_sweep.py configs/sweeps/classical_main_comparison.json
python utils/compare_classical.py --classical <classical_main_comparison dir> --gate-equal-tuning <main_comparison_lr0.2 dir> \
    --gate-paper-lr <main_comparison_init_normal0.1 dir> --merlin-tuning <merlin_tuning dir> \
    --merlin-analysis results/sweeps/merlin_tuning_analysis.json --out results/phase5_comparison
python utils/plot_phase5_comparison.py results/phase5_comparison.json results/fig_phase5_comparison.png
```

**Results** (test accuracy, mean +- std over 5 seeds, 17 dB; preliminary). Full generated table with every system, run counts and wall-clock: `results/phase5_comparison.md`. Figure: `results/fig_phase5_comparison.png`.

| System (36 parameters) | Provenance | alpha 0.1 L3 | alpha 1 L3 | alpha 10 L1 | alpha 10 L3 | Wall-clock / run |
|---|---|---:|---:|---:|---:|---:|
| eSQFL (gate, lr 0.2) | local, S2b | 0.548 +- 0.136 | 0.612 +- 0.075 | 0.363 +- 0.023 | 0.690 +- 0.023 | ~30 s |
| Vanilla QFL (gate, lr 0.2) | local, S2b | 0.531 +- 0.074 | 0.680 +- 0.057 | 0.221 +- 0.057 | 0.749 +- 0.026 | ~30 s |
| Vanilla SQNN (gate, lr 0.2) | local, S2b | 0.458 +- 0.144 | 0.599 +- 0.056 | 0.378 +- 0.061 | 0.701 +- 0.055 | ~34 s |
| Classical control (lr 0.2) | local, P5-M | 0.374 +- 0.089 | 0.519 +- 0.052 | 0.304 +- 0.037 | 0.588 +- 0.068 | ~8 s |
| MerLin eSQFL (adaptation, tuned) | local, merlin_tuning | - | - | 0.407 +- 0.039 | 0.641 +- 0.009 | ~80 s |
| MerLin Vanilla QFL (adaptation, tuned) | local, merlin_tuning | - | - | 0.259 +- 0.032 | 0.683 +- 0.025 | ~62 s |
| eSQFL (paper, single run) | paper-reported | 0.41 | 0.52 | - | - | - |

Paired by seed against the classical control (rule frozen in the plan: supported iff |diff| > 0.01, p < 0.05 and |diff| above the larger seed std):

- eSQFL L3: +0.17 (alpha 0.1, p = 0.026), +0.09 (alpha 1, p = 0.053, no clear separation), +0.10 (alpha 10, p = 0.011). Vanilla QFL L3: +0.16 at every alpha (p <= 0.015). Vanilla SQNN L3: supported only at alpha 10 (+0.11).
- C1 channel robustness: the L3 gain from 11 to 19 dB at alpha 0.1 is +0.121 for eSQFL and +0.120 for the classical control (tie, p = 0.99).
- With the paper's untuned lr 0.01 (near-identity init, sweep S2c) eSQFL loses to the tuned classical control at alpha 1 and 10 (-0.13, -0.18): partially commensurable, unequal tuning.
- MerLin (alpha 10, partially commensurable: different tuning grid): photonic eSQFL beats the classical control at L1 (+0.10, p < 0.001) and has no clear separation at L3 (+0.05); photonic Vanilla QFL beats it at L3 (+0.10, p = 0.03).
- Wall-clock (this laptop CPU, 5 concurrent workers per sweep) reflects implementation overhead (custom statevector, MerLin Fock simulation, a few tanh operations), not algorithmic cost.

**Claim outcomes.**

| Claim | Outcome | Why |
|---|---|---|
| C1 accuracy rises with SNR | Partially supported | Trend reproduced, but the classical control has the same slope under the same channel: the effect comes from superposition coding and depth-wise aggregation, not from the quantum model. |
| C2 eSQFL beats Vanilla QFL | Partially supported | Only at L1; Vanilla QFL is better at L3 for alpha >= 1. Both beat the classical control at L3 in most settings. |
| C3 CU beats Vanilla SQNN | Partially supported | Entropy and fidelity directions reproduced; the 20% accuracy gain is not. |
| C4/C6 IPFD and lambda | Unsupported | IPFD, IPKD and lambda 0 tie. |
| C5 optimal power allocation | Unresolved | +0.10 at L3, p = 0.14. |

**No quantum advantage is claimed.** At 36 parameters and equal lr tuning the tested QNNs reach higher full-depth accuracy than the tested classical control in 6 of 9 model x alpha pairs, with no clear separation in the other 3. The control is one hand-designed architecture tuned only in lr (optimum at the grid edge), parameter count is not a capacity measure across model families, the 4-qubit model is itself a small classical simulation, and 5-seed paired tests are underpowered. No extensions were run. For calibration only, the notebook (§8.4) also fits a centralised logistic regression (0.88–0.90) and a small MLP (0.91–0.93) on the raw pixels of the same device data. That reference is not matched (centralised, more parameters, no channel) and shows that the task is far from saturated by any 36-parameter federated model.

## Photonic Assessment and MerLin Extension

**Status: `MERLIN_IMPLEMENTATION`, reduced-scope validation. This is an adaptation, not the paper's model.** Full assessment, plan, amendment and results are in `LOG.md` (Phase 4 sections). The evidence sweep `merlin_main_comparison_rerun` was run under the read-only plan `configs/sweeps/merlin_main_comparison_rerun_PLAN.md`, written before launch. An earlier identical sweep could not be shown to follow its plan; it is superseded, and its results were bit-identical to the re-run.

**Mapping.** The 4-qubit slimmable PQC is mapped to a linear-optical interferometer with 3 photons in 6 modes (input |1,0,1,0,1,0⟩), simulated with MerLin in the full Fock space with photon-number-resolving detection (`lib/model_merlin.py`). The 16 pixels enter as phase shifts between fixed beam-splitter columns. Each of the L = 3 trainable blocks has 12 phases (36 in total, as in Table I) and sub-model l is read out after block l. The eSQFL counterpart (`mzi_mesh`) uses MZI blocks that are exactly the identity at zero phases, the role of the paper's controlled gates; the Vanilla SQNN / Vanilla QFL counterpart (`phase_fixed_mixing`) uses trainable phases followed by fixed beam-splitter mixing that cannot be switched off, like the fixed CNOT ring. Class logits are a(1 − 2⟨n_c⟩) for modes c = 0..3, the photonic counterpart of a⟨Z_c⟩. Superposition coding, aggregation, data, splits, seeds and metrics are unchanged. A direct emulation of the qubits (dual-rail with post-selected CZ gates) was rejected as unrealistic. Collision-free (UNBUNCHED) simulation was rejected because it would post-select away about 60% of events.

```bash
python ../../implementation.py --config configs/esqfl_merlin.json            # one run
python utils/make_sweep_plans.py merlin --lambda-on distillation --aggregation-rule all_depths_nonempty --sweep-suffix _rerun
python utils/run_sweep.py configs/sweeps/merlin_main_comparison_rerun.json  # 60 runs, ~15 min on 5 CPU workers
python utils/compare_merlin_gate.py <merlin sweep dir> <main_comparison_init_normal0.1 sweep dir> results/sweeps/merlin_vs_gate_comparison_rerun.json
```

**Results** (test, 17 dB, near-identity init N(0, 0.1^2), lr 0.01, mean over seeds 0-4; preliminary; `results/fig_merlin_vs_gate.png`):

| | MerLin eSQFL acc L1/L2/L3 | MerLin eSQFL fidelity L1/L2 | Gate eSQFL acc L3, fidelity L1 | MerLin Vanilla QFL L3 | MerLin Vanilla SQNN L3 |
|---|---|---|---|---|---|
| alpha 0.1 | 0.349 / 0.457 / 0.469 | 0.31 / 0.84 | 0.393, 0.90 | 0.511 | 0.459 |
| alpha 1 | 0.360 / 0.417 / 0.444 | 0.51 / 0.89 | 0.394, 0.92 | 0.502 | 0.446 |
| alpha 10 | 0.363 / 0.497 / 0.522 | 0.34 / 0.85 | 0.404, 0.93 | 0.466 | 0.460 |

- Photonic eSQFL beats photonic Vanilla QFL at L1 for every alpha (+0.11 to +0.14). At alpha 10 and these untuned settings it is also best at L3 (+0.057 vs Vanilla QFL, p = 0.11; +0.063 vs Vanilla SQNN, p = 0.04). This L3 lead over Vanilla QFL does not survive equal tuning (see below).
- The fidelity to the full-depth state drops to 0.31-0.51 at L1: the photonic blocks move far from the identity during training. This is the fidelity-accuracy trade-off found in Phase 3, reached here at the paper's learning rate.
- Entropy across modes {0,1,2}|{3,4,5} is lower for the identity-controllable MZI blocks than for fixed mixing (by 0.24-0.28 nats), the direction of the paper's Fig. 6.
- Against the plan's criteria (same sign for every comparison, |MerLin - gate| <= 0.05 for eSQFL L3 accuracy and L1 fidelity), the adaptation does not reproduce the gate-model behaviour; differences are reported as photonic effects, not as an advantage (different Hilbert space, encoder and readout; 5 seeds).

**Equal-tuning evidence** (part of the Phase 4 evidence; sweep `merlin_tuning`, 180 runs, plan in read-only `configs/sweeps/merlin_tuning_PLAN.md`, analysis `utils/analyze_merlin_tuning.py` -> `results/sweeps/merlin_tuning_analysis.json`). The same grid was applied to every photonic model: observable scale a {2, 5, 10} x lr {0.01, 0.05} x encoding scale {pi, pi/2}, at alpha 10 and 17 dB, selected per model on validation L3 accuracy.

| Selected setting (test, 5 seeds) | acc L1 / L2 / L3 | fidelity L1 / L2 | L3 vs untuned |
|---|---|---|---|
| eSQFL: a 5, lr 0.05, enc pi | 0.407 / 0.627 / 0.641 | 0.15 / 0.89 | +0.118 (p = 0.002) |
| Vanilla QFL: a 10, lr 0.05, enc pi/2 | 0.259 / 0.280 / 0.683 | - | +0.217 (p = 0.0003) |
| Vanilla SQNN: a 2, lr 0.05, enc pi | 0.242 / 0.422 / 0.523 | - | +0.063 (p = 0.08) |

Tuning raises photonic eSQFL to 0.64 at full depth, but it helps Vanilla QFL even more. After equal tuning, Vanilla QFL beats eSQFL at L3 by 0.042 (p = 0.008, 5/5 seeds), so the untuned "eSQFL best at L3" result above is withdrawn as a conclusion. Figure: `results/fig_merlin_tuning.png`. eSQFL keeps a large L1 advantage (+0.15), beats the fixed-mixing slimmable ansatz at L3 (+0.12) and has lower entanglement entropy. Its L1 fidelity falls to 0.15: the accuracy gain again costs fidelity. lr 0.05 is at the edge of the grid.

Not run in the photonic adaptation (reduced scope): 13/15 dB points and the alpha 0.1/1 SNR curves, the lambda/IPKD sweep, power allocation and u' sensitivity.

## Hardware-Aware Settings

Applies to every MerLin run (`merlin_main_comparison_rerun`, `merlin_tuning`). All results are simulated; nothing ran on photonic hardware.

| Hardware-aware field | Value |
|---|---|
| Computation space / detector | FOCK / ideal photon-number-resolving |
| Photons / modes / input state | 3 / 6 / \|1,0,1,0,1,0⟩ |
| Encoding | phases pi*x in 3 stages between fixed 50:50 BS columns |
| Measurement | `MeasurementStrategy.amplitudes(FOCK)`; logits from ⟨n_c⟩ |
| Postselection | none |
| Simulator / QPU | MerLin 0.4.1 analytic CPU simulation, float32; no hardware |
| Shots | n/a (exact) |
| Wall clock | 73 s per run (56-85 s), evidence re-run |
| Seeds | 0-4 |
| Gradients | exact autograd through the simulator |
| Encoding scale | π (default) or π/2 (tuning sweep) |
| Loss / detector noise | none (ideal photons, perfect indistinguishability, no loss) |

Scaling: the Fock space has C(m+n−1, n) states (56 here), and one MerLin layer is built per depth. A threshold-detector realisation would discard about 60 % of events (collision rate measured in the Phase 4 amendment) or need photon-number-resolving detectors.

## Limitations

- **Single implementation of unspecified pieces.** The paper does not specify:
  - the encoder;
  - the CU arrangement within a layer;
  - the readout;
  - the channel constants;
  - the initialisation;
  - the learning-rate schedule.

  Our choices may explain part of the gaps. The CU arrangement was not varied.
- **Learning rate.** The paper's lr 0.01 under-trains our implementation. The validation-selected lr 0.2 is at the edge of the D2 grid, for every model.
- **Fidelity vs accuracy.** No tested setting (42 in F1 and E) reaches the paper's fidelity (0.955) together with its L3 accuracy (0.558).
- **Statistics.** 5 seeds; the paired t-tests are underpowered, so treat p near 0.05 as suggestive. The paper has single runs, so its own uncertainty is unknown.
- **Theory not tested.** Theorem 1 (strong convexity) and the barren-plateau conjecture (no thresholds given) were not tested.
- **MerLin adaptation scope.** Reduced: α 10 only for tuning; no λ, IPKD, power-allocation or u' sweeps. Simulation only, with ideal components.
- **Classical control.** One hand-designed architecture, tuned only in lr. Parameter count is not a capacity measure across model families. No quantum advantage is claimed.
- **Run times.** Wall-clock times come from a laptop CPU with 5 concurrent workers and reflect implementation overhead.
- **Notebook.** `notebook.ipynb` re-runs four gate/classical runs and one MerLin run live and checks them against the stored results. Every other result comes from `results/per_seed_final_metrics.csv` and `results/per_round_test_accuracy_s2b.csv`, exported from the git-ignored run directories by `python utils/export_per_seed.py` (needs `outdir/`).

## Tests

```bash
cd papers/qfl_entangled_superposition
pytest -q          # 70 tests, about 3 s
ruff check . && ruff format --check .
```

The tests cover:
- the simulator: gates, encoder, entropy and fidelity;
- the data split: block-mean downsampling and Dirichlet partition;
- the channel and the power-allocation solver;
- federated aggregation;
- the model: gradients against finite differences, and sub-model prefixes;
- the MerLin model: FOCK space, MZI identity at zero phase, entropy bounds and finite differences;
- the classical control: 36 parameters, data access equal to the encoded state, identity at zero, null quantum metrics;
- CLI wiring;
- tiny end-to-end runs for every backend.

## Citation and License

```bibtex
@misc{yun2022quantum,
  title         = {Quantum Federated Learning with Entanglement Controlled Circuits and Superposition Coding},
  author        = {Yun, Won Joon and Kim, Jae Pyoung and Baek, Hankyul and Jung, Soyi and Park, Jihong and Bennis, Mehdi and Kim, Joongheon},
  year          = {2022},
  eprint        = {2212.01732},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```

MNIST: Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition", Proc. IEEE 86(11), 1998. This reproduction's code follows the repository license. The paper's text and figures remain under the authors' arXiv license.
