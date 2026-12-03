# Expressibility and Entangling Capability of Parameterized Quantum Circuits — Reproduction

Status: all paper experiments have been run at paper settings, and the fair comparison and a
photonic-native MerLin adaptation are complete.

- **Reproduces:** expressibility values, circuit orderings, the CRX-over-CRZ direction,
  topology ordering, saturation and sample-size convergence.
- **Does not reproduce:** absolute entangling-capability values under the paper's stated
  Meyer-Wallach definition (Eq. 19). The diagnosis points to a different quantity in the
  paper's figures; see [Results](#results-obtained-and-comparison-with-the-paper).
- **Photonic adaptation:** status PARTIAL_MERLIN_TRANSLATION. It applies the descriptors to
  linear interferometers acting on single photons.

## Reference and Attribution

- Paper: Expressibility and entangling capability of parameterized quantum circuits
  for hybrid quantum-classical algorithms
- Authors: Sukin Sim, Peter D. Johnson, Alán Aspuru-Guzik
- Venue: Advanced Quantum Technologies 2, 1900070 (2019), DOI
  [10.1002/qute.201900070](https://doi.org/10.1002/qute.201900070)
- arXiv: [1905.10876](https://arxiv.org/abs/1905.10876) (v1, 26 May 2019)
- Original repository: none was released with the paper. The simulations used Rigetti Forest.
- License and attribution: cite the paper (see [Citation and License](#citation-and-license)).
  The code in this folder is an independent reimplementation.

## Original Paper

The paper asks how to compare parameterized quantum circuits (PQCs) before running a
variational algorithm on them. It proposes two descriptors that do not depend on the
algorithm:

- **Expressibility:** the KL divergence between two distributions. The first is the
  histogram of fidelities `F = |<psi_theta|psi_phi>|^2` for pairs of states sampled with
  uniformly random parameters. The second is the Haar fidelity distribution
  `P_Haar(F) = (N-1)(1-F)^(N-2)`. Lower values mean a more expressible circuit.
- **Entangling capability:** the sample mean of the Meyer-Wallach measure `Q` (Eq. 19) over
  states produced by the circuit.

Both descriptors are computed for 19 circuit templates (Fig. 2) at `n = 4` qubits and
`L = 1..5` layers, with 5000 sample pairs and 75 histogram bins. The main claims are:

- Fig. 1 shows that the descriptor ranks single-qubit circuits.
- Templates differ strongly, and adding layers helps at template-dependent rates (Figs. 3-4,
  Table II).
- CRX entanglers beat CRZ entanglers (Table II).
- All-to-all and circuit-block connectivity beat nearest-neighbour (Fig. 5, Table III).
- Orderings persist at `n = 6, 8` (Fig. 7).
- 5000 pairs are enough (Fig. 8).
- Expressibility saturates with depth above a finite-sample Haar floor of 0.0039 (Fig. 9).

The paper makes no claim of quantum advantage over a classical model.

## Reproduction Scope, Claims, and Deviations

**Reproduced items:**

| Paper item | Claim | Paper settings |
|---|---|---|
| Fig. 1 | C1 | single qubit, 1000 and 5000 pairs, 75 bins |
| Figs. 3-4, Table II | C2, C3, C4, C11 | 19 templates, n = 4, L = 1..5 |
| Fig. 5, Table III | C5 | NN / CB / AA topologies |
| Fig. 6 | C6 | landscape re-plot |
| Table I | C7 | cost formulas, as unit tests |
| Fig. 7 | C8 | n = 6, 8, L = 1, 2 |
| Fig. 8 | C9 | sample-size study |
| Fig. 9 | C10 | L = 1..10 saturation and the Haar floor |
| Sec. IV | C12 | the commutation argument, tested in the fair comparison |

All runs use 5 seeds (seeds 0-4), 5000 pairs and 75 bins, the paper-accurate scope. The
per-claim outcome is listed in
[Results](#results-obtained-and-comparison-with-the-paper) and
[Fair Baselines](#fair-baselines).

**Updates and deviations:**

- A self-contained batched torch statevector simulator (complex128) replaces Rigetti Forest.
- Every table and figure uses 5 seeds. The paper reports single unseeded estimates, with 3-5
  repeats in Figs. 7-8. Our results are mean ± sample std.
- Details the paper does not state were fixed by control runs:
  - parameters are uniform on `[0, 2pi)`;
  - the Haar reference per bin is the exact bin integral;
  - the Fig. 1 KL values are reported at both 1000 pairs (the caption) and 5000 pairs.
- The Fig. 2 and Fig. 5 circuits are transcribed from the figures. The generalisation to
  `n > 4` follows the Table I cost formulas.
- E8, E9 and E10 ran on a remote NVIDIA L4. On the smoke config, GPU results equal the CPU
  results to 1e-16.
- An extra entanglement measure (`entanglement_power_variant`) is used only to diagnose the
  entangling-capability gap. The primary metric stays the paper's Eq. 19.
- The fair comparison adds a cost-matched analysis and a test of the paper's interpretive
  C12 argument (rank of the quantum geometric tensor).
- **MerLin adaptation (not part of the reproduction).** The descriptors are applied to
  parameterised linear interferometers. It is photonic native: no qubit encoding and no
  postselection. The gate-specific claims (CRX vs CRZ, Fig. 5 topologies, Table I,
  3 ≡ 16) are not translated.

## Project Layout

```text
papers/expressibility_entangling_capability/
|-- cli.json                      # paper CLI schema (authoritative)
|-- configs/                      # defaults, e*_original (paper), controls, p*_merlin (adaptation)
|-- lib/
|   |-- runner.py                 # train_and_evaluate: statevector or merlin_photonic backend
|   |-- circuits.py, statevector.py   # 19 Fig. 2 templates, Fig. 5 topologies, batched simulator
|   |-- descriptors.py            # KL expressibility, Meyer-Wallach Q, frame potentials, <Q>_Haar
|   |-- data.py                   # parameter-sample "data loader"
|   |-- photonic_merlin.py        # MerLin interferometer templates, Fock-space descriptors
|   |-- analysis.py, photonic_analysis.py, fair_comparison.py, paper_values.py, plotting.py
|   `-- experiment_logging.py
|-- utils/                        # compare_with_paper, plot_fig*, diagnose_entanglement_gap,
|                                 # analyze_photonic, fair_comparison
|-- tests/                        # 249 tests
|-- results/                      # curated tables (JSON) and figures used in this README
|-- outdir/                       # raw timestamped runs (not committed)
`-- notebook.ipynb
```

## Install and How to Run

```bash
pip install -r papers/expressibility_entangling_capability/requirements.txt
```

Guided walkthrough: `notebook.ipynb`. It recomputes the headline results at paper settings on
CPU in about 2.5 minutes and loads the larger runs from `results/`.

Quick smoke run (all 19 circuits, n = 4, L = 1, 500 pairs, 1 seed; seconds):

```bash
# From the repo root
python implementation.py --paper expressibility_entangling_capability
python implementation.py --paper expressibility_entangling_capability --config configs/p0_photonic_smoke_merlin.json

# From inside the paper folder
python ../../implementation.py --config configs/defaults.json
```

Full paper reproduction. Run each command from the repo root; each one takes 0.5-2.5 minutes
on CPU. E8-E10 and the MerLin runs used `--device cuda:0`.

```bash
python implementation.py --paper expressibility_entangling_capability --config configs/e1_fig1_single_qubit_original.json --seed 42
python implementation.py --paper expressibility_entangling_capability --config configs/e2_e4_fig3_fig4_table2_original.json --seed 42
python implementation.py --paper expressibility_entangling_capability --config configs/e5_fig5_table3_topologies_original.json --seed 42
python implementation.py --paper expressibility_entangling_capability --config configs/e8_fig7_widths_original.json --seed 42
python implementation.py --paper expressibility_entangling_capability --config configs/e9_fig8_sample_size_original.json --seed 42
python implementation.py --paper expressibility_entangling_capability --config configs/e10_fig9_saturation_original.json --seed 42
python implementation.py --paper expressibility_entangling_capability --config configs/p1_photonic_descriptors_merlin.json --seed 42 --device cuda:0
python implementation.py --paper expressibility_entangling_capability --config configs/p2_photonic_sample_size_merlin.json --seed 42 --device cuda:0
```

The global `--seed` does not enter the samples. Each grid point draws from a seed derived
from (circuit, n, L, pairs, seed index) with SHA-256, so every run is deterministic.

Analysis (from the paper folder; reads run directories and writes `results/`):

```bash
python utils/compare_with_paper.py --fig1 outdir/<E1> --table2 outdir/<E2> --table3 outdir/<E5> --widths outdir/<E8>
python utils/plot_fig3.py outdir/<E2>          # likewise plot_fig1, 4, 6, 7, 8, 9
python utils/diagnose_entanglement_gap.py
python utils/fair_comparison.py --e2 outdir/<E2> --e5 outdir/<E5> --e8 outdir/<E8> --e10 outdir/<E10> --p1 outdir/<P1>
python utils/analyze_photonic.py --p1 outdir/<P1> --p2 outdir/<P2>
```

The runs behind the published results are:

| Experiment | Run directory |
|---|---|
| E1 | `run_20261203-121225` |
| E2-E4 | `run_20261203-121541` |
| E5 | `run_20261203-121336` |
| E8 | `run_20261203-111458` |
| E9 | `run_20261203-111723` |
| E10 | `run_20261203-111808` |
| P1 | `run_20261203-130502` |
| P2 | `run_20261203-130605` |

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` containing:

- `run.log`, `run_status.json` and `config_snapshot.json`;
- `metrics.json`: one record per circuit, width, layer count, pair count and seed, plus a seed
  summary;
- `histograms.npz`.

The curated tables and figures are in `results/`.

## Configuration

- `configs/defaults.json`: lightweight smoke default (`"backend": "statevector"`). It is not a
  paper-accurate result.
- `configs/*_original.json`: paper settings (5000 pairs, 75 bins, 5 seeds) for each experiment:
  - `e1_fig1_single_qubit`
  - `e2_e4_fig3_fig4_table2`
  - `e5_fig5_table3_topologies`
  - `e8_fig7_widths`
  - `e9_fig8_sample_size`
  - `e10_fig9_saturation`
- Controls for details the paper does not state:
  - `e1_fig1_single_qubit_half_range_control`: parameters on `[0, pi)`;
  - `e2_haar_reference_bin_center_control`: Haar pdf at the bin centre.
- Reduced smoke run: `e2_fig3_fig4_reduced`.
- MerLin adaptation configs (`"backend": "merlin_photonic"`):
  - `p0_photonic_smoke_merlin`
  - `p1_photonic_descriptors_merlin`
  - `p2_photonic_sample_size_merlin`

  Their `photonic` section sets `templates`, `geometries` (`[modes, photons]`) and `layers`
  (mesh columns).
- `cli.json` is the authoritative CLI schema. Paper flags: `--circuit-ids`, `--n-qubits`,
  `--layers`, `--n-sample-pairs`, `--n-bins`, `--seeds`, `--haar-reference`. The shared
  runtime adds the global flags (`--config`, `--outdir`, `--seed`, `--device`, ...).

## Data

No dataset is needed, and none is downloaded. The paper has no dataset, pretrained weights
or data supplement.

Every descriptor is computed from simulated states of circuits with uniformly sampled
parameters. These states are compared with analytic Haar references or with Haar-random
states generated numerically. The runner regenerates all samples from the configured seeds.

The paper PDF is cached under `data/expressibility_entangling_capability/sources/`.

## Results Obtained and Comparison with the Paper

Reproduced values are mean ± sample std over 5 seeds, at 5000 pairs and 75 bins unless stated.

**Agreement rule.** Metric agreement means `|Delta| ≤ 2·std + half the paper's last digit`.
This is the rule used by `utils/compare_with_paper.py`; full precision is in
`results/comparison.json`.

**Labels.**

- Expr = expressibility (lower is more expressible).
- Ent = entangling capability, computed with the Eq. 19 Meyer-Wallach Q.

### Results by paper item

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 1 idle circuit | C1 | 4.30 | 4.3175 | +0.018 | no under the rule (std 0); a rounding difference only | yes | SUPPORTED | 5 | equals ln 75 exactly (deterministic) |
| Fig. 1 circuit A (H-RZ) | C1 | 0.22 | 0.193 ± 0.005 (5000 pairs); 0.245 ± 0.020 (1000) | −0.027 / +0.025 | 1000 pairs only | yes | SUPPORTED | 5 | analytic value 0.196 |
| Fig. 1 circuit B (H-RZ-RX) | C1 | 0.02 | 0.0182 ± 0.0014 | −0.002 | yes (5000 pairs) | yes | SUPPORTED | 5 | 1000 pairs gives 0.046 |
| Fig. 1 Haar U(2) | C1 | 0.007 | 0.0078 ± 0.0017 | +0.001 | yes (5000 pairs) | yes | SUPPORTED | 5 | 1000 pairs gives 0.039 |
| Table II Expr (12 rows) | C2, C4 | 0.004-0.26 | 0.0043-0.261 | −0.012 to +0.021 | yes, 12/12 | yes | SUPPORTED | 5 | row-by-row table below |
| Table II Ent (12 rows) | C3, C4 | 0.33-0.78 | 0.171-0.685 | −0.22 to −0.10 | no, 0/12 | yes (CRX > CRZ in 6/6 pairs) | PARTIALLY_SUPPORTED | 5 | metric-definition gap; see diagnosis |
| Fig. 3 Expr ordering | C2 | ordering | Spearman ρ = 0.989 | – | – | yes | SUPPORTED | 5 | circuit 9 is least expressible (0.698 vs ~0.68) |
| Fig. 4 Ent ordering | C3 | ordering | Spearman ρ = 0.982 | – | levels offset | yes | PARTIALLY_SUPPORTED | 5 | anchors match: circuit 1 Q = 0, circuit 9 Q = 1, Haar 0.8235 |
| Table III NN | C5 | 0.087 / 0.67 | 0.084 ± 0.007 / 0.474 ± 0.002 | −0.003 / −0.196 | Expr yes, Ent no | yes | SUPPORTED | 5 | |
| Table III CB | C5 | 0.015 / 0.80 | 0.0102 ± 0.0004 / 0.655 ± 0.002 | −0.005 / −0.145 | no / no | yes | SUPPORTED | 5 | Expr misses by 0.004 near the floor |
| Table III AA | C5 | 0.011 / 0.80 | 0.011 ± 0.003 / 0.686 ± 0.002 | +0.000 / −0.114 | Expr yes, Ent no | yes (AA ≳ CB > NN) | SUPPORTED | 5 | |
| Fig. 6 landscape | C6 | qualitative | circuit 6 best; circuit 14 cheaper alternative | – | – | yes | SUPPORTED | 5 | `results/fig6_landscape.png` |
| Table I costs | C7 | formulas | exact for n = 4, 6, 8 and L = 1..3 | 0 | yes | – | SUPPORTED | – | unit tests |
| Footnote 3 (3 ≡ 16) | C11 | equivalent | unitaries equal | 0 | yes | – | SUPPORTED | – | unit test |
| Fig. 7 n = 6 ordering | C8 | ordering | ρ = 0.975 (Expr) / 0.970 (Ent) | – | – | yes | SUPPORTED | 5 | paper used 3 repeats |
| Fig. 7 n = 8 ordering | C8 | ordering | ρ = 0.953 (Expr) / 0.991 (Ent) | – | – | yes | SUPPORTED | 5 | |
| Fig. 8 circuit 6, n = 4 | C9 | Expr ~0.003, Ent 0.780 | Expr 0.0027 (10^4 pairs), Ent 0.685 | ~0 / −0.095 | Expr yes, Ent no | yes (Expr converges; Ent flat in N) | SUPPORTED | 5 | same Ent offset as Table II |
| Fig. 8 circuit 6, n = 8 | C9 | Expr ~1e-4, Ent 0.9627 | Expr 0.00017, Ent 0.938 | ~0 / −0.025 | Expr yes, Ent no | yes | SUPPORTED | 5 | |
| Fig. 9 Haar floor (n = 4) | C10 | 0.0039 | 0.0033 ± 0.0005 | −0.0006 | yes | – | SUPPORTED | 5 | bin-centre control gives 0.0048 |
| Fig. 9 saturation | C10 | plateaus by template | 1, 10, 15 plateau above the floor; 3/16 still falling at L = 10 | – | – | yes | SUPPORTED | 5 | `results/fig9_saturation.png` |

No hyperparameter or selection sweeps were run. Every grid (L, n, pair count) is a
fixed-design descriptor study in which nothing is selected, so no sweep tables apply.

### Table II row by row (n = 4, L = 1)

**Expressibility: 12/12 circuits agree.**

| Circuit | 3 | 4 | 5 | 6 | 7 | 8 | 13 | 14 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours | 0.261 ± 0.018 | 0.139 ± 0.004 | 0.059 ± 0.007 | 0.0043 ± 0.0014 | 0.110 ± 0.004 | 0.078 ± 0.011 | 0.064 ± 0.010 | 0.016 ± 0.002 | 0.258 ± 0.010 | 0.131 ± 0.010 | 0.242 ± 0.009 | 0.076 ± 0.010 |
| Paper | 0.24 | 0.13 | 0.06 | 0.004 | 0.10 | 0.09 | 0.05 | 0.01 | 0.26 | 0.14 | 0.24 | 0.08 |

**Entangling capability (Eq. 19 Q): 0/12 agree; ours is lower by 0.10-0.22 (seed std
0.001-0.004).**

| Circuit | 3 | 4 | 5 | 6 | 7 | 8 | 13 | 14 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours (Eq. 19) | 0.171 | 0.312 | 0.290 | 0.685 | 0.212 | 0.287 | 0.407 | 0.544 | 0.171 | 0.295 | 0.219 | 0.387 |
| Paper | 0.34 | 0.47 | 0.41 | 0.78 | 0.33 | 0.39 | 0.61 | 0.66 | 0.35 | 0.45 | 0.44 | 0.59 |

### Entangling-capability gap diagnosis

Eq. 19's Q is quadratic in the state, so deep circuits must converge to `<Q>_Haar` = 0.8235.
Ours do: 0.822-0.824 at L = 10. The paper's Fig. 4 instead shows deep circuits at 0.87-0.89,
above its own dashed `<Q>_Haar` line.

The paper's values are matched by `mean_k (2(1 - tr rho_k^2))^p` with p ≈ 0.5-0.6:

| Check | Eq. 19 | p ≈ 0.5-0.6 variant | Paper |
|---|---|---|---|
| Fig. 4, RMSE over 95 digitized points | 0.115 | 0.03 | – |
| Table II/III, RMSE (p = 0.5) | – | 0.035 | – |
| Fig. 8 circuit 6, n = 4 / n = 8 (p = 0.6) | 0.685 / 0.938 | 0.785 / 0.961 | 0.780 / 0.963 |

One exponent explains both widths in Fig. 8. A constant offset or a transcription error would
not. We keep Eq. 19 as the primary metric. The exact quantity behind the paper's figures cannot
be confirmed without the authors' code.

![Entangling-capability gap diagnosis](results/entanglement_gap_diagnosis.png)

Figures: [Fig. 1](results/fig1_single_qubit.png), [Fig. 3](results/fig3_expressibility.png),
[Fig. 4](results/fig4_entangling_capability.png), [Fig. 6](results/fig6_landscape.png),
[Fig. 7](results/fig7_widths.png), [Fig. 8](results/fig8_sample_size.png),
[Fig. 9](results/fig9_saturation.png).

## Fair Baselines

The paper compares circuit templates with each other and never with a classical model, so a
classical ML baseline does not apply. Its own controls are already matched and were reproduced:

- the CRZ twin of each CRX template;
- the nearest-neighbour topology at an equal gate count;
- the Haar references.

The baseline state is therefore FAIR_AND_REPRODUCED. The protocol was frozen in `LOG.md`
before the analysis. Tie rule: two means differ only if the gap exceeds
`2·sqrt(std_a² + std_b²)` over 5 seeds. Output: `results/fair_comparison.json` and
`results/fair_comparison.png`.

| Claim | Matched control | Result | Outcome |
|---|---|---|---|
| C2/C10: template ranking | equal two-qubit gate count / equal parameter count (E10, L = 1..10) | Equal-cost comparisons agree with the L = 1 ordering in 220/278 decided cases (79%) at equal two-qubit count and 131/185 (71%) at equal parameter count. Beyond ~10-12 two-qubit gates, most templates tie with the Haar floor | PARTIALLY_SUPPORTED: part of the ranking is a cost effect |
| C3: Ent differs, approaches `<Q>_Haar` | analytic `<Q>_Haar` | trends reproduce; levels offset (metric gap) | PARTIALLY_SUPPORTED |
| C4: CRX > CRZ | CRZ twin template | CRX more expressible at L = 1 in 6/6 pairs and never worse at L = 1..5; more entangling in 30/30 pair × L cases | SUPPORTED |
| C5: AA ≈ CB > NN | 12 CRX each, same single-qubit layer | AA and CB beat NN on Expr and Ent; AA and CB tie on Expr; AA is slightly more entangling (0.686 vs 0.655) | SUPPORTED |
| C8: ordering at n = 6, 8 | same estimator | Spearman ρ 0.95-0.99 | SUPPORTED |
| C12: CRZ commutation shrinks the manifold | twin template, rank of the quantum geometric tensor | equal rank in 5/6 pairs at L = 1 despite large Expr gaps; correlation of rank deficit with Expr gap −0.006 | UNSUPPORTED: CRX covers the same manifold more uniformly, rather than reaching a larger one |
| M1 (adaptation): butterfly > brick mesh | equal MZI count | lower Expr in 13/15 cases, 2 ties (L = 2, far from saturation), never worse | PARTIALLY_SUPPORTED |

No quantum or photonic advantage is claimed. The photonic and gate-model results agree only
at trend level, because their state spaces and Haar references differ.

![Fair comparison](results/fair_comparison.png)

## Photonic Assessment and MerLin Extension

**Status: PARTIAL_MERLIN_TRANSLATION.** This is an adaptation, not part of the reproduction.

The question: do the paper's descriptors still rank circuits and show saturation when the
circuit is a linear-optical interferometer acting on single photons? A qubit encoding
(dual-rail plus postselection) would only re-run the gate circuits, so the adaptation is
photonic native.

**Setup.**

- States: n photons in m modes, with single photons at modes `floor(k m / n)`.
- Phases are i.i.d. uniform on `[0, 2pi)`. They are MerLin `input_parameters`; nothing is
  trained.
- Amplitudes are exact over the full Fock space (dimension `N_F = C(m+n-1, n)`).
- Templates:
  - `brick_mzi`: rectangular MZI mesh with L columns; L = m gives a Clements mesh.
  - `brick_bsps`: the same connectivity, with a fixed 50:50 splitter and one phase per
    element.
  - `butterfly_mzi`: MZIs at strides 1, 2, 4, ..., giving long-range coupling with the same
    MZI count per column.
  - `phase`: an output phase screen only.
- References:
  - Haar states on the Fock space, the paper's floor;
  - a Haar-random U(m), the best any interferometer can reach, computed with exact Ryser
    permanents.
- Descriptors:
  - Expr: the paper's KL estimator at dimension `N_F`.
  - `Q_mode`: the generalised Meyer-Wallach measure over modes,
    `d/(d-1) (1 - mean_k tr rho_k^2)` with `d = n + 1`.

**Not translated:** CRX vs CRZ (C4), the Fig. 5 topologies (C5), Table I (C7) and 3 ≡ 16
(C11). They are gate-specific.

**Results** (5000 pairs, 75 bins, 5 seeds; run P1):

| (m, n), N_F | Haar U(m) Expr | Fock Haar Expr | Columns to reach Haar U(m): brick MZI / brick BS-PS / butterfly | Q_mode: Haar U(m) / Fock Haar |
|---|---|---|---|---|
| (4, 2), 10 | 0.0096 ± 0.0016 | 0.0051 ± 0.0005 | 6 / 4 / 4 | 0.729 / 0.737 |
| (8, 2), 36 | 0.0084 ± 0.0025 | 0.0016 ± 0.0004 | 16 / 12 / 6 | 0.498 / 0.520 |
| (8, 3), 120 | 0.0064 ± 0.0022 | 0.00055 ± 0.00017 | 16 / 12 / 6 | 0.578 / 0.598 |
| (8, 4), 330 | 0.0027 ± 0.0004 | 0.00018 ± 0.00014 | 12 / 12 / 6 | 0.637 / 0.651 |

- **Saturation (C10 analogue):** every mesh falls by 3-4 orders of magnitude and plateaus at
  the linear-optics ceiling. The ceiling sits above the Fock-space Haar floor at every size
  (at 10^4 pairs, (8, 4): 0.0024 vs 0.00005). Linear optics behaves like the paper's
  plateauing circuits.
- **Entanglement (C3 analogue):** `Q_mode` is 0 for the phase screen and rises with depth to
  the linear-optics ceiling, which is below the Fock-Haar value. Fixed 50:50 meshes are
  highly mode-entangled already at L = 1-2 while poorly expressible, like the paper's
  circuit 9.
- **Connectivity (C5 analogue):** at equal MZI count, the butterfly mesh reaches the ceiling
  in 6 columns and the nearest-neighbour brick mesh in 12-16.
- **Parameterisation:** from L = 3 on, the BS-PS mesh, with half the phases, is *more*
  expressible than the MZI mesh. Uniform MZI phases often give near-identity elements.
- **Ranking (C8 analogue):** Spearman ρ between (8, 3) and (8, 4) is 0.995 for Expr and
  0.954 for `Q_mode`.
- **One-body purity** is 1/n to within 4e-15 for every interferometer. Linear optics changes
  mode entanglement but never particle correlations.

Figures: [Expr vs depth](results/photonic_expressibility.png),
[Q_mode vs depth](results/photonic_mode_entanglement.png),
[sample size](results/photonic_sample_size.png). Evidence: `results/photonic_hypotheses.json`.

![Photonic expressibility versus mesh depth](results/photonic_expressibility.png)

## Hardware-Aware Settings

These settings apply to every executed MerLin configuration (P0, P1, P2):

| Field | Value |
|---|---|
| Computation space | `ComputationSpace.FOCK` (full Fock space, needed for exact Haar comparison and bunching) |
| Detector model | ideal photon-number-resolving; exact amplitudes, no detector noise |
| Photon number | 2, 3, 4 |
| Number of modes | 4, 8 |
| Input state | single photons at modes `floor(k m / n)`, e.g. `|1,0,0,0,1,0,0,0>` for (8, 2) |
| Encoding | every phase is a MerLin input parameter, sampled uniformly on `[0, 2pi)`; no trainable parameters |
| Measurement strategy | `MeasurementStrategy.amplitudes(computation_space=FOCK)` |
| Postselection | none |
| Simulator or QPU | MerLin simulator (exact statevector); no QPU |
| Shot count | not applicable (exact amplitudes) |
| Gradients | none (no training) |
| Loss and noise | lossless, perfectly indistinguishable photons |
| Hardware | NVIDIA L4 on `reproduced-papers-2` |
| Wall-clock | P0 9 s; P1 49 s (peak GPU memory 8798 MiB); P2 20 s (18338 MiB) |
| Seeds | 0-4 |

Scaling limitation: FOCK amplitudes for 2 × 5000 states at N_F = 330 dominate memory. Larger
(m, n) would need chunked sampling.

## Limitations

- The absolute entangling-capability values of Table II/III and Figs. 4, 7 and 8 are not
  reproduced under the stated definition. The explanation is a diagnosis, not confirmed
  against the original code.
- The Fig. 2/5 gate placement is read from the figures. It is validated only indirectly:
  Table I counts, expressibility agreement, orderings and third-party cross-checks.
- The Fig. 4 reference values are digitized by eye, to about ±0.02.
- No single pair count reproduces all four Fig. 1 values. At 1000 pairs, circuit A matches
  but circuit B and Haar do not. At 5000 pairs, it is the other way round.
- C12 is tested under our formalisation of the paper's informal commutation argument, the
  rank of the quantum geometric tensor. Other readings of "fewer degrees of freedom" are not
  tested.
- The cost-matched analysis uses exact cost matches only.
- The MerLin adaptation is simulated with ideal photons: no loss, distinguishability or
  detector noise. It covers only the descriptor framework, not the gate-specific claims. Mode
  entanglement of fixed-photon-number states is subject to the superselection debate.

## Tests

```bash
cd papers/expressibility_entangling_capability
pytest -q        # 249 tests
```

The tests cover:

- circuit construction, Table I costs and the 3 ≡ 16 equivalence;
- the statevector simulator against dense matrices;
- descriptors against analytic values (single-qubit arcsine law, `<Q>_Haar`, the
  Meyer-Wallach wedge form);
- config and CLI wiring and a smoke run;
- MerLin amplitudes against Ryser permanents (to 1e-10);
- the fair-comparison logic (tie rule, Pareto front, QGT rank of circuit 1 = 8).

## Citation and License

```bibtex
@article{sim2019expressibility,
  title   = {Expressibility and Entangling Capability of Parameterized Quantum Circuits
             for Hybrid Quantum-Classical Algorithms},
  author  = {Sim, Sukin and Johnson, Peter D. and Aspuru-Guzik, Al{\'a}n},
  journal = {Advanced Quantum Technologies},
  volume  = {2},
  pages   = {1900070},
  year    = {2019},
  doi     = {10.1002/qute.201900070}
}
```

This reimplementation follows the repository license. No code from the authors is included.
