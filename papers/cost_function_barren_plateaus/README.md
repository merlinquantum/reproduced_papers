# Cost Function Dependent Barren Plateaus in Shallow Parametrized Quantum Circuits - Reproduction

> Status:
> - Paper-scale experiments have been run and compared with the paper
>   (Phase 3, 2026-12-09).
> - A MerLin photonic adaptation has been run (Phase 4, 2026-12-09; the
>   Fig. 6 analogue P3 was added 2026-12-10):
>   `PARTIAL_MERLIN_TRANSLATION`, reduced-scope validation, simulation only.
> - The fair comparison has been completed (Phase 5, 2026-12-10): the paper's
>   own global-cost baseline is fair and reproduced; no classical model
>   baseline applies.
> - Documentation written (Phase 6, 2026-12-10).
> - Scientific walkthrough notebook: [notebook.ipynb](notebook.ipynb)
>   (Phase 7, 2026-12-10). It runs reduced experiments live (about
>   2.5 min on CPU) and loads the full results from `results/`.
> - Final handoff audit (Phase 8, 2026-12-10): READY FOR HANDOFF.
> - Durable lessons: [INSIGHTS.md](INSIGHTS.md). Feedback for the MerLin team:
>   [ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md](ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md).
> - The working log (`LOG.md`), workflow feedback (`FEEDBACK.md`), the
>   Confluence draft (`CONFLUENCE.md`) and the source list (`VISITED_URLS.md`)
>   are local working notes. As for the other papers in this
>   repository, they are excluded by `.gitignore`. References to `LOG.md` below point to that
>   log, which is available from the author on request. Every result in
>   this README is reproducible from `configs/`, `utils/` and `results/`.

## Reference and Attribution

- Paper: Cost Function Dependent Barren Plateaus in Shallow Parametrized
  Quantum Circuits, Nature Communications 12, 1791 (2021)
- Authors: M. Cerezo, Akira Sone, Tyler Volkoff, Lukasz Cincio, Patrick J. Coles
- arXiv: https://arxiv.org/abs/2001.00550
- DOI: https://doi.org/10.1038/s41467-021-21728-w
- Original repository: none found (paper, journal page, Zenodo, Hugging Face
  and GitHub searched in Phase 1; see LOG.md).
- License and attribution notes: the paper is published open access in Nature
  Communications. This folder contains an independent re-implementation; cite
  the original paper when using these results.

## Original Paper

Variational quantum algorithms train a parametrized circuit by minimizing a
cost function. Barren plateaus are regions where cost gradients vanish
exponentially in the number of qubits, which makes training infeasible. The
paper shows that the onset of barren plateaus depends on the cost function,
not only on the circuit:

- Global costs, which compare all qubits at once (for example
  `C_G = Tr[O_G V rho V^dagger]` with `O_G = 1 - |0><0|^{⊗n}`), have
  exponentially vanishing gradients even for shallow circuits.
- Local costs, built from observables acting on few qubits (for example
  `O_L = 1 - (1/n) sum_j |0><0|_j ⊗ 1`), have gradients that vanish at worst
  polynomially when the depth is `O(log n)`.

The analysis uses an alternating layered ansatz made of local 2-design blocks.
The paper illustrates the result with a quantum autoencoder simulated up to
100 qubits, where the local cost trains and the global cost does not.

## Reproduction Scope, Claims, and Deviations

Claims tested (full inventory with confounders in
`LOG.md`; P = primary, S = secondary,
I = interpretation):

| ID | Claim | Tested by |
| --- | --- | --- |
| C1 (P) | Global cost: `Var ∂C ≤ F_n(L,l)`, exponentially small in n even at shallow depth (Thm 1) | E1, E6 |
| C2 (P) | Local cost: `Var ∂C ≥ G_n(L,l)` = Ω(1/poly n) for L = O(log n) (Thm 2) | E1, E6 |
| C3 (S) | Local gradients vanish with depth; deep circuits give barren plateaus for both costs | E6 deep, E4 |
| C4 (S) | `⟨∂C⟩ = 0` (Prop. 2) | E6 |
| C5 (S) | Warm-up closed forms and Fig. 2 landscapes | E1 |
| C6 (S) | Narrow gorge bounds (Prop. 1) | E2 |
| C7 (P) | Fig. 5: `C_L'` trains to ~1e-3 up to n_B = 100 while `C_G'` fails from n_B = 25 | E3 |
| C8 (S) | Fig. 6: shots to train `C_L'` grow roughly exponentially with depth | E4 |
| C9 (S) | Faithfulness `C_L' ≤ C_G' ≤ n_B C_L'` | E5 |
| C10 (I) | Random initialization gives `C_G' ≈ 1` | E3, E5 |
| C11 (I) | The contrast extends to the non-2-design RY–CZ ansatz | E7 |

Experiments (IDs as in `LOG.md`):

| ID | Paper | What is computed | Config |
| --- | --- | --- | --- |
| E1 | Fig. 2, warm-up | `Var ∂C_G`, `Var ∂C_L` of the product-RX ansatz vs n against `(1/8)(3/8)^{n-1}` and `1/(8n²)`; Fig. 2 landscapes (n = 4, 24) | `configs/e1_warmup_original.json` |
| E2 | Prop. 1 | Narrow-gorge probabilities `Pr{C ≤ δ}` against the bounds | `configs/e2_narrow_gorge_original.json` |
| E3 | Fig. 5 | Autoencoder training, L = 2, n_A = 1, n_B = 10…100, global vs local cost | `configs/sweeps/e3_tuning.json`, then `configs/sweeps/e3_fig5_original.json` |
| E4 | Fig. 6 | Local-cost training at n_B = 10 for L = 2…20, 9 seeds; shots to reach 0.05 / 0.02 | `configs/sweeps/e4_fig6_original.json` |
| E5 | Supp. Note 9 | Faithfulness `C_L' ≤ C_G' ≤ n_B C_L'` at random parameters | `configs/e5_faithfulness_original.json` |
| E6 (extension) | Thms 1–2, Prop. 2, Supp. Note 5 | Sampled gradient mean and variance on the alternating layered ansatz with Haar 2-qubit blocks (m = 2) vs n and L, against `F_n(L,l)` and `G_n(L,l)` and the exact single-layer formula | `configs/e6_haar_variance_original.json` (+ `_last_layer`, `_deep`) |
| E7 (extension) | Fig. 5 mechanism | Exact gradient variance of `C_G'` and `C_L'` on the RY–CZ autoencoder ansatz vs n_B | `configs/e7_autoencoder_variance_original.json` |

Implementation choices and deviations (details and rationale in LOG.md,
"Strategy and Key Decisions" and the reproducibility table R1–R16):

- Simulation is exact. A numpy statevector is used up to 12 qubits and an
  exact matrix product state (MPS) above. The circuits have only
  nearest-neighbour gates, and the L = 2 autoencoder needs bond
  dimension ≤ 4. The MPS matches the statevector to about 1e-16.
- Gradients use the exact two-term parameter-shift rule. It gives the same
  values as autograd. Global-cost gradients are taken from the fidelity so
  they stay non-zero in float64 when `C_G` is within 1e-16 of 1. `float64`
  and CPU are enforced.
- The optimizer follows the paper's family: a random 10-dimensional subspace
  search, with shots starting at 10, multiplied by 3/2 on a plateau and
  capped at 1e5. The paper does not state the inner solver, the plateau rule
  or the stopping rule. They are filled by predeclared rules: COBYLA,
  Nelder–Mead or Powell with a fixed evaluation budget; a plateau means 11
  iterations without a new best estimate; stopping is on an exact-cost
  target, a plateau at the shot cap, or an iteration cap. Inner solver and
  step are chosen once on n_B = 10 by a cost-neutral tuning sweep. This is a
  substitution, not the authors' code (not public).
- Finite-shot costs are sampled exactly from the distribution of the number
  of trash qubits reading 0, without sampling full bitstrings.
- Parameters are initialised as θ ~ U[0, 2π). Fig. 5 uses ≥ 5 seeds per
  (n_B, cost). Fig. 6's "9 instances" are read as 9 seeds.
- E6 and E7 are extensions. They test the theorems numerically, which the
  paper proves but does not simulate.
- The closest prior reproduction, `papers/BP_QNN` (McClean et al. 2018), was
  consulted. Its TorchQuantum sampler does not fit the Haar-block or MPS
  setting, so no code was reused.
- A MerLin photonic adaptation (P1–P3) was added as an adaptation, not as
  part of the reproduction. See
  [Photonic Assessment and MerLin Extension](#photonic-assessment-and-merlin-extension).

## Project Layout

```text
papers/cost_function_barren_plateaus/
|-- README.md, INSIGHTS.md   (LOG.md, FEEDBACK.md, CONFLUENCE.md, VISITED_URLS.md: local, git-ignored)
|-- ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md   MerLin feedback to forward
|-- requirements.txt, cli.json, notebook.ipynb
|-- implementation.py        thin wrapper around the repository runtime
|-- configs/                 defaults, *_original (qubit), *_merlin (photonic), smoke, sweeps/
|-- lib/
|   |-- runner.py            train_and_evaluate(cfg, run_dir) entry point
|   |-- experiments.py       qubit experiments E1-E7
|   |-- ansatz.py, simulators.py, warmup.py, gradient_sampling.py, bounds.py
|   |-- autoencoder.py, optimizer.py, data.py, estimator_error.py
|   |-- photonic_merlin.py, photonic_experiments.py   MerLin adaptation P1-P3
|   `-- aggregate.py, statistics.py, plotting.py, figure_output.py, experiment_logging.py
|-- utils/                   run_sweep.py, select_tuning.py, plot_*.py, build_comparison_table.py
|-- tests/                   pytest suite (88 tests)
|-- results/                 curated figures and tables (README links point here)
|-- models/                  empty: no trained models are kept
`-- outdir/                  raw runs and sweeps (disposable, not committed)
```

## Install and How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r papers/cost_function_barren_plateaus/requirements.txt
```

The entry point is the repository-level `implementation.py`; the CLI schema
is [cli.json](cli.json).

Quick smoke runs (seconds each):

```bash
# From the repository root
python implementation.py --paper cost_function_barren_plateaus --help
python implementation.py --paper cost_function_barren_plateaus                      # E1 at tiny size (defaults)
python implementation.py --paper cost_function_barren_plateaus --config configs/smoke_training.json
python implementation.py --paper cost_function_barren_plateaus --experiment haar_variance
python papers/cost_function_barren_plateaus/utils/run_sweep.py \
  --sweep papers/cost_function_barren_plateaus/configs/sweeps/smoke.json --workers 2

# From inside papers/cost_function_barren_plateaus
python ../../implementation.py --config configs/smoke_training.json
```

Paper-scale runs (single runs, from the repository root):

```bash
python implementation.py --paper cost_function_barren_plateaus --config configs/e1_warmup_original.json
python implementation.py --paper cost_function_barren_plateaus --config configs/e2_narrow_gorge_original.json
python implementation.py --paper cost_function_barren_plateaus --config configs/e5_faithfulness_original.json
python implementation.py --paper cost_function_barren_plateaus --config configs/e6_haar_variance_original.json
python implementation.py --paper cost_function_barren_plateaus --config configs/e7_autoencoder_variance_original.json
```

Training sweeps (E3, E4) go through `utils/run_sweep.py`, in this order:

```bash
S=papers/cost_function_barren_plateaus/configs/sweeps
python papers/cost_function_barren_plateaus/utils/run_sweep.py --sweep $S/e3_tuning.json --workers 4
# Apply the predeclared selection_rule of e3_tuning.json (writes tuning_table.csv and
# tuning_selection.json in the sweep dir), then copy the selected
# optimizer.inner_solver / optimizer.inner_step into configs/e3_autoencoder_fig5_original.json
# and configs/e4_autoencoder_fig6_original.json (already done: COBYLA, step 1.0).
python papers/cost_function_barren_plateaus/utils/select_tuning.py --sweep-dir <outdir/sweeps/e3_tuning_...>
python papers/cost_function_barren_plateaus/utils/run_sweep.py --sweep $S/e3_fig5_original.json --workers 4   # or e3_fig5_reduced.json
python papers/cost_function_barren_plateaus/utils/run_sweep.py --sweep $S/e4_fig6_original.json --workers 4
```

MerLin photonic adaptation (Phase 4), from inside the paper folder:

```bash
# Smoke runs (seconds)
python ../../implementation.py --config configs/smoke_merlin.json --outdir outdir/smoke_merlin/variance
python ../../implementation.py --config configs/smoke_merlin.json --experiment photonic_training --outdir outdir/smoke_merlin/training

# P1: gradient variances; one run per seed and space (FOCK ~25-45 min/seed, UNBUNCHED ~2 min)
for s in 21 22 23; do
  python ../../implementation.py --config configs/p1_photonic_variance_merlin.json --seed $s --outdir outdir/merlin/p1_fock_seed$s
  python ../../implementation.py --config configs/p1_photonic_variance_unbunched_merlin.json --seed $s --outdir outdir/merlin/p1_unbunched_seed$s
done

# P2: finite-shot training, 60 runs (~45 min on 3 workers; needs ~1.5 GB RAM per worker at n = 8)
python utils/run_sweep.py --sweep configs/sweeps/p2_photonic_training_merlin.json --workers 3

# P3: Fig. 6 analogue, local cost at n = 6 vs mesh depth 2..12, 54 runs (~20 min on 3 workers)
python utils/run_sweep.py --sweep configs/sweeps/p3_photonic_depth_merlin.json --workers 3

# Figures, fits and predeclared checks -> results/p1_*, results/p2_*, results/p3_*
python utils/plot_photonic_variance.py --name p1_photonic_variance_fock \
  --run-dirs outdir/merlin/p1_fock_seed21/run_* outdir/merlin/p1_fock_seed22/run_* outdir/merlin/p1_fock_seed23/run_*
python utils/plot_photonic_training.py --sweep-dir outdir/sweeps/<p2_photonic_training_merlin_...>
python utils/plot_photonic_depth.py --sweep-dir outdir/sweeps/<p3_photonic_depth_merlin_...>
```

Set `OMP_NUM_THREADS=1` when running several processes in parallel.

Notebook walkthrough. Run it from the repository root or from the paper
folder; it executes in about 2.5 min on CPU:

```bash
jupyter nbconvert --to notebook --execute --inplace papers/cost_function_barren_plateaus/notebook.ipynb
```

Outputs:

- A single run writes `outdir/run_YYYYMMDD-HHMMSS/` with `config_snapshot.json`,
  `run.log`, `run_status.json`, `metrics.json`, an experiment table
  (`*.csv`) and, with `plot: true`, figures (`*.png`). Training runs also
  write `iterations.csv` and `final_parameters.npy`.
- A sweep writes `outdir/sweeps/<sweep_name>_<timestamp>/` with
  `sweep.log`, `sweep_status.json`, `summary.json`, `sweep_spec.json`, the
  merged per-candidate `configs/` and `runs/<run_key>/run_*/`.
- `outdir/` is disposable. Curated figures and tables are in `results/`.
  Each figure script reads run or sweep directories given on the command
  line and writes `<name>.png` and `<name>.csv` to the first directory and
  to `results/`:

```bash
P=papers/cost_function_barren_plateaus
python $P/utils/plot_fig2_warmup.py --run-dirs <E1 run dirs>                 # results/e1_*
python $P/utils/plot_prop1_narrow_gorge.py --run-dirs <E2 run dirs>          # results/e2_*
python $P/utils/plot_fig5_training.py --sweep-dir <e3_fig5_original sweep>   # results/e3_fig5_*
python $P/utils/plot_fig6_depth.py --sweep-dir <e4_fig6_original sweep>      # results/e4_fig6_*
python $P/utils/plot_faithfulness.py --run-dirs <E5 run dirs>                # results/e5_*
python $P/utils/plot_theorems_haar_variance.py --name e6_haar_variance_first_layer --run-dirs <E6 run dirs>
python $P/utils/plot_autoencoder_variance.py --run-dirs <E7 run dirs>        # results/e7_*
python $P/utils/seed_fit_statistics.py --name <e6_...|e7_...> --run-dirs <run dirs>   # *_seed_fits.csv
python $P/utils/build_comparison_table.py --e6-first ... --p3 <sweep>   # results/phase5_* (full command in LOG.md)
```

  Several seeds of one single-run experiment must be launched with distinct
  `--outdir` values (run-directory names have 1 s resolution). `--outdir` is
  resolved relative to the paper folder. The exact run directories behind
  each curated file are listed in `LOG.md` ("Curated artifacts").

## Configuration

- `configs/defaults.json`: runnable, lightweight defaults (a small E1 run).
  It lists every section (`warmup`, `narrow_gorge`, `haar_variance`,
  `autoencoder`, `autoencoder_variance`, `faithfulness`, `optimizer`,
  `training_report`, `logging`) with small values. Named configs overlay it.
- `configs/<experiment>_original.json`: paper-scale settings per experiment
  (see the table above). `configs/smoke_training.json` is a 5-iteration
  training run.
- `configs/sweeps/*.json`: sweep specs, given as `base_config`, `grid`
  (dotted config keys), `seeds` and `fixed`, with an optional predeclared
  `selection_rule`.
- Optimizer keys (`optimizer.*`): `subspace_dim` (10), `inner_solver`,
  `inner_max_evals`, `inner_step`, `initial_shots` (10), `shot_growth` (1.5),
  `max_shots` (1e5), `patience` (11), `max_iterations`,
  `target_exact_cost`.
- Simulator: `autoencoder.backend` / `haar_variance.backend` take `auto`,
  `statevector` or `mps`. `auto` switches to MPS above
  `statevector_max_qubits`.
- Paper flags (see `cli.json`): `--experiment`, `--n-b`, `--layers`,
  `--cost {global,local}`, `--max-iterations`,
  `--inner-solver {cobyla,nelder-mead,powell}`, `--plot`. The shared runtime
  adds `--config`, `--seed`, `--dtype`, `--device`, `--outdir`,
  `--log-level` and `--data-root`. Only `--dtype float64` and `--device cpu`
  are accepted; anything else fails with a clear error.
- MerLin adaptation (Phase 4):
  - `--experiment photonic_variance` reads the section
    `photonic_variance.{n_photons, depths (int or "m"), computation_space
    (fock|unbunched), samples, batch_size, bootstrap}`.
  - `--experiment photonic_training` reads
    `photonic_training.{n_photons, depth, cost, computation_space (fock only)}`,
    together with `optimizer.*`.
  - Flags: `--n-photons`, `--photonic-cost {global,local}`.
  - `batch_size` only groups circuits for memory. It does not change the
    sampled phases.

## Data

No external dataset and no pretrained weights. All inputs are defined in
closed form by the paper and generated in code: random circuit parameters,
Haar-random 2-qubit blocks, and the autoencoder ensemble of Eqs. 21–22
(`|0>_A|0…0>_B` with probability 2/3, `|1>_A|110…0>_B` with probability 1/3).
These are the paper's own inputs, not a substitute.

The authors did not publish their raw figure data or code (journal Data
availability: "available from the corresponding author upon reasonable
request"; no Source Data file, no Zenodo, Hugging Face or GitHub release).
Paper values used for comparison are therefore read from the figures, so
curve comparisons are approximate.

Reference material (paper source, journal Supplementary Information and Peer
Review File) is cached, git-ignored, under
`data/cost_function_barren_plateaus/sources/`. To re-fetch the journal
supplement from the repository root:

```bash
mkdir -p data/cost_function_barren_plateaus/sources/journal_supplement
for f in MOESM1_ESM MOESM2_ESM; do
  curl -sSL -o data/cost_function_barren_plateaus/sources/journal_supplement/41467_2021_21728_${f}.pdf \
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-021-21728-w/MediaObjects/41467_2021_21728_${f}.pdf"
done
```

## Results Obtained and Comparison with the Paper

All results use exact simulation, float64 and at least 3 seeds. Scope labels
follow the repository policy: **paper-accurate** means the paper's settings
with several seeds. For E3 and E4 the optimizer's unstated details (inner
solver, plateau rule, stopping rule) are predeclared substitutes, so their
absolute iteration and shot counts are not the authors'. Paper values are
read from the figures (no source data is published). Full per-point tables,
commands and run directories are in `LOG.md` (Phase 3 sections).

### Summary against the paper

Paper values are the paper's closed forms or bounds, or values read from its
figures. "Delta" is the reproduced value relative to the paper value, where
a point value exists. Seeds are per data point.

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Warm-up `Var ∂C_L` (Eq. 7) | C5 | 1/(8n²) | ratio 0.997–1.001, n = 2–40 | ≤ 0.3 % | yes | yes | SUPPORTED | 3 | E1 |
| Warm-up `Var ∂C_G` (Eq. 6) | C5 | (1/8)(3/8)^(n−1) | ratio 0.999–1.066, n ≤ 12 | ≤ 6.6 % | yes (n ≤ 12) | yes | SUPPORTED | 3 | n ≥ 16 not testable by sampling (estimator kurtosis) |
| Fig. 2 landscapes | C5, C6 | n = 4, 24 | regenerated | N/A | N/A (qualitative figure) | yes | SUPPORTED | 1 | E1 |
| Thm 1 | C1 | bound F_n, log10 slope −0.389/qubit | 176/176 points ≤ F_n; slope −0.53 to −0.56 | N/A (bound) | consistent with bound | yes | SUPPORTED | 3 | E6, L = 1–4, n = 4–40 |
| Thm 2 | C2 | bound G_n, Ω(1/poly n) | 176/176 points ≥ G_n; n^−2.00 to n^−2.31 | N/A (bound) | consistent with bound | yes | SUPPORTED | 3 | E6 |
| Deep circuits | C3 | BP for both costs | slopes −0.594 (global), −0.265 (local), both exponential | N/A | N/A (no paper number) | yes | SUPPORTED | 3 | E6, L = n |
| Prop. 2 | C4 | ⟨∂C⟩ = 0 | \|z\| > 2 at 12/88 and 8/88 points (chance 11.5) | N/A | yes | N/A | SUPPORTED | 3 | E6 |
| Prop. 1 | C6 | bounds on Pr{C ≤ δ} | 324/324 points consistent | N/A (bound) | yes | yes | SUPPORTED | 3 | E2 |
| Fig. 5, global | C7, C10 | trains n_B ≤ 20; stays ≈ 1 at n_B ≥ 25 | trains 7/15 at n_B ≤ 20; 0/45 trained at n_B ≥ 25 | qualitative match | yes | yes | SUPPORTED | 5 | paper shows one run per panel |
| Fig. 5, local | C7 | ~1e-3 at every n_B ≤ 100 | median final 9.9e-4 (n_B = 10) … 1.9e-2 (n_B = 100) | ×1 at n_B ≤ 35; ×19 at n_B = 100 | no at n_B ≥ 70 | yes (beats global, 17/45 vs 0/45) | PARTIALLY_SUPPORTED | 5 | gap diagnosed: substituted optimizer |
| Fig. 6, shots to 0.05 | C8 | ~2e6 (L = 2), ~7e8 (L = 20); ×1.38/layer | 1.06e6, 6.35e8; ×1.45/layer | ×0.53, ×0.91; +5 % growth | yes (within ×2) | yes | SUPPORTED | 9 | E4 |
| Fig. 6, shots to 0.02 | C8 | ~7e6 (L = 2), ~3e9 (L = 20) | 9.6e5 (L = 2, 4/9 seeds); censored at L ≥ 16 | ×0.14 at L = 2 | no | yes (L = 2–14) | PARTIALLY_SUPPORTED | 9 | run budget censors deep L; trapped seeds at L = 2 |
| Supp. Note 9 | C9 | C_L' ≤ C_G' ≤ n_B C_L' | 0/9000 violations; holds on 120/120 trained states | N/A | yes | N/A | SUPPORTED | 3 | E5 |
| Fig. 5 mechanism (extension) | C11 | not computed in the paper | global −0.62 to −0.64/qubit; local n_B^−1.8 to n_B^−2.0 | N/A | N/A | yes | SUPPORTED | 3 | E7 |

### Sweeps: complete candidate tables

| Sweep | Purpose | Runs | Completeness | Full table |
| --- | --- | --- | --- | --- |
| S1 `e3_tuning` | Choose the unstated inner solver and step (R3) | 54/54 | COMPLETE | [results/e3_tuning_table.csv](results/e3_tuning_table.csv), [selection](results/e3_tuning_selection.json) |
| S2 `e3_fig5_original` | Fig. 5 grid (no selection) | 120/120 | COMPLETE | [results/e3_fig5_summary.csv](results/e3_fig5_summary.csv) |
| S3 `e4_fig6_original` | Fig. 6 grid (no selection) | 90/90 | COMPLETE | [results/e4_fig6_depth.csv](results/e4_fig6_depth.csv) |
| P2 `p2_photonic_training_merlin` | MerLin Fig. 5 analogue (no selection) | 60/60 | COMPLETE | [results/p2_photonic_training_summary.csv](results/p2_photonic_training_summary.csv) |
| P3 `p3_photonic_depth_merlin` | MerLin Fig. 6 analogue (no selection) | 54/54 | COMPLETE | [results/p3_photonic_depth.csv](results/p3_photonic_depth.csv), [per run](results/p3_photonic_depth_runs.csv) |

S1 is the only sweep that selects a candidate. Its rule was declared before
launch (LOG.md, "Sweep plan S1"):
- **Metric:** exact final cost of each run's own training cost, at the final
  iterate, on the only split (`train`). Lower is better.
- **Aggregation:** mean over 3 seeds (101–103), then mean over the two
  costs.
- **Ties:** within 10 % of the lowest aggregate; ties broken by fewer
  cumulative shots.
- **Setting:** n_B = 10, 400 iterations; every run hit the iteration cap.

| Inner solver | Step | Mean final C_G' | Mean final C_L' | Aggregate | Mean cumulative shots | Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cobyla | 0.1 | 0.302 | 0.115 | 0.208 | 3.27e7 | 6/6 |
| cobyla | 0.3 | 0.139 | 0.0214 | 0.0804 | 2.23e7 | 6/6 |
| **cobyla** | **1.0** | **0.0114** | **0.00643** | **0.00893** | **1.23e7** | 6/6 |
| nelder-mead | 0.1 | 0.553 | 0.171 | 0.362 | 2.26e7 | 6/6 |
| nelder-mead | 0.3 | 0.130 | 0.0258 | 0.0781 | 6.91e6 | 6/6 |
| nelder-mead | 1.0 | 0.0449 | 0.0179 | 0.0314 | 1.75e7 | 6/6 |
| powell | 0.1 | 0.514 | 0.0469 | 0.280 | 1.15e7 | 6/6 |
| powell | 0.3 | 0.0419 | 0.0148 | 0.0283 | 1.04e7 | 6/6 |
| powell | 1.0 | 0.216 | 0.0193 | 0.118 | 9.17e6 | 6/6 |

- **Selected: COBYLA with step 1.0.** No candidate is tied with it; the
  runner-up, Powell 0.3, is 3.2× worse.
- **Uncertainty:** the lead exceeds seed variability. The selected
  candidate's worst run (1.43e-2) is below the runner-up's mean.
- **Caveat:** the selection holds at n_B = 10 only. The fixed step is the
  suspected cause of the Fig. 5 local-cost gap at large n_B (LOG.md, "Gap
  diagnosis").

### Gradient variance: the theorems (E1, E6, E7)

| Quantity | Paper / theory | Reproduced (mean ± sd over 3 seeds) | Verdict |
| --- | --- | --- | --- |
| Warm-up `Var ∂C_L`, n = 2…40 | `1/(8n²)` | ratio to closed form 0.997–1.001 at every n | quantitatively reproduced |
| Warm-up `Var ∂C_G`, n ≤ 12 | `(1/8)(3/8)^{n−1}` | ratio 0.999–1.066 | quantitatively reproduced |
| Warm-up `Var ∂C_G`, n ≥ 16 | same | Monte-Carlo estimator unreliable: exact relative SE 0.40 (n = 16) to 1.2e3 (n = 40) | not testable by sampling (diagnosed in LOG.md) |
| Thm 1: `Var ∂C_G ≤ F_n(L,l)`, Haar-block ALA, n = 4…40, L = 1…4 | bound, decays as 6^{−n/2} (log10 slope −0.389) | 176/176 points below the bound; log10 slope −0.539 ± 0.019 to −0.562 ± 0.007 per qubit | supported |
| Thm 2: `Var ∂C_L ≥ G_n(L,l)` | bound, Ω(1/poly n) at L = O(log n) | 176/176 points above the bound; power law n^(−2.00 ± 0.02) at L = 1 to n^(−2.31 ± 0.01) at L = 4 | supported |
| Deep circuits (L = n) | barren plateau for both costs | log10 slope −0.594 (global), −0.265 (local) per qubit; both exponential | supported |
| Prop. 2: `⟨∂C⟩ = 0` | 0 | |z| > 2 at 12/88 and 8/88 points (chance level ≈ 11.5) | supported |
| Autoencoder ansatz (Fig. 4), `Var ∂C_G'` vs n_B = 4…100 (extension) | exponential (claimed mechanism of Fig. 5) | log10 slope −0.629 ± 0.014 to −0.641 ± 0.009 per trash qubit | supported |
| same, `Var ∂C_L'` | polynomial | n_B^(−2.00 ± 0.02), n_B^(−1.84 ± 0.01), n_B^(−1.97 ± 0.00) (first / middle / last parameter) | supported |

Figures: [e1_warmup_variance](results/e1_warmup_variance.png),
[e1_fig2_landscape](results/e1_fig2_landscape.png),
[e6 first layer](results/e6_haar_variance_first_layer.png),
[e6 last layer](results/e6_haar_variance_last_layer.png),
[e6 deep](results/e6_haar_variance_deep.png),
[e7](results/e7_autoencoder_variance.png).

### Narrow gorge and faithfulness (E2, E5)

| Quantity | Paper | Reproduced (3 seeds) | Verdict |
| --- | --- | --- | --- |
| Prop. 1 bounds on `Pr{C ≤ δ}` | `Pr{C_G ≤ δ} ≤ 2^{−n}/(1−δ)`, local lower bound | 324/324 (seed, cost, δ, n) points consistent; `Pr{C_G ≤ 0.9} = 0` in 2e6 draws from n = 20 | supported |
| `C_L' ≤ C_G' ≤ n_B C_L'` | always | 0 violations in 9000 random draws and on all 120 trained final states | supported |
| Random initialization gives `C_G' ≈ 1` | Fig. 5 starting points | initial `C_G'` 0.999–1.000 at every n_B; initial `C_L'` ≈ 0.5 | supported |

Figures: [e2](results/e2_narrow_gorge.png), [e5](results/e5_faithfulness.png).

### Fig. 5: training the autoencoder, global vs local cost (E3)

Complete sweep, 120/120 runs: 12 n_B values × 2 costs × 5 seeds, L = 2,
at most 1000 iterations. "Trained" means a final exact cost ≤ 1e-2.

| n_B | C_G' trained | C_G' median final | C_L' trained | C_L' median final [min, max] |
| --- | --- | --- | --- | --- |
| 10 | 3/5 | 2.0e-3 | 4/5 | 9.9e-4 [9.4e-4, 0.035] |
| 15 | 3/5 | 6.7e-3 | 3/5 | 9.8e-4 [9.2e-4, 0.024] |
| 20 | 1/5 | 0.35 | 2/5 | 1.8e-2 [9.5e-4, 0.018] |
| 25 | 0/5 | 1.0 | 2/5 | 1.4e-2 [9.4e-4, 0.016] |
| 30 | 0/5 | 1.0 | 3/5 | 1.6e-3 [9.4e-4, 0.013] |
| 35 | 0/5 | 1.0 | 3/5 | 1.7e-3 [1.1e-3, 0.012] |
| 50 | 0/5 | 1.0 | 4/5 | 6.7e-3 [1.3e-3, 0.010] |
| 60 | 0/5 | 1.0 | 4/5 | 7.8e-3 [2.9e-3, 0.011] |
| 70 | 0/5 | 1.0 | 1/5 | 1.2e-2 [4.4e-3, 0.014] |
| 80 | 0/5 | 1.0 | 0/5 | 1.4e-2 [1.1e-2, 0.015] |
| 90 | 0/5 | 1.0 | 0/5 | 1.7e-2 [1.4e-2, 0.025] |
| 100 | 0/5 | 1.0 | 0/5 | 1.9e-2 [1.2e-2, 0.024] |

Comparison with the paper (one representative run per panel):

- **Global cost: reproduced.**
  - The paper's C_G' trains at n_B = 10, 15 and, after a plateau, at 20.
    Here it trains in 7/15 runs at n_B ≤ 20 (Wilson 95 % CI 0.25–0.70),
    after a plateau at C_G' = 1 lasting about 120–300 iterations.
  - From n_B = 25 the paper's C_G' stays at about 1. Here all 45 runs stay at
    C_G' ≥ 1 − 1.7e-8 (CI on the trained fraction 0–0.079).
- **Local cost: trend reproduced, endpoint gap at large n_B.**
  - C_L' decreases from about 0.5 in all 60 runs and never plateaus at its
    starting value.
  - At n_B ≥ 25 it beats the global cost: trained in 17/45 runs vs 0/45
    (Fisher exact p = 2.4e-6).
  - The paper reaches about 1e-3 at every n_B up to 100. Here 1e-3 is reached
    only up to n_B = 35, and at n_B ≥ 70 the runs end at the 1000-iteration
    cap at 4e-3 – 2.5e-2, still decreasing.
  - The gap was diagnosed: the substituted inner solver takes a fixed step
    in parameter space, so the iterations needed grow as about √P. With a
    3000-iteration cap at n_B = 100 (3 seeds), all runs pass 1e-2 by
    iteration about 1060–1200. They then stop at 3–7e-3 under the
    substituted plateau rule at the 1e5-shot cap. Details are in LOG.md
    ("Gap diagnosis").
- Some runs at small n_B, for both costs, stall in one structural local
  minimum: C_G' ≈ 0.34 and C_L' ≈ 1/(3 n_B), where the weight-1/3 input
  state is left uncompressed. These count as not trained.

Figures: [e3_fig5_curves](results/e3_fig5_curves.png),
[e3_fig5_summary](results/e3_fig5_summary.png).

### Fig. 6: local cost vs depth at n_B = 10 (E4)

Complete sweep, 90/90 runs: L = 2, 4, …, 20 × 9 seeds. The table gives
cumulative shots until the exact C_L' first reaches the threshold, as the
median over the seeds that reach it.

| L | seeds reaching 0.05 | median shots to 0.05 | seeds reaching 0.02 | median shots to 0.02 |
| --- | --- | --- | --- | --- |
| 2 | 9/9 | 1.06e6 (paper ~2e6) | 4/9 | 9.6e5 (paper ~7e6) |
| 6 | 9/9 | 6.90e6 | 9/9 | 1.79e7 |
| 10 | 9/9 | 4.81e7 | 9/9 | 1.50e8 |
| 14 | 9/9 | 1.35e8 | 7/9 | 3.73e8 |
| 18 | 6/9 | 5.34e8 | 0/9 | — |
| 20 | 4/9 | 6.35e8 (paper ~7e8) | 0/9 | — (paper ~3e9) |

- **Trend reproduced.** Shots to reach 0.05 grow by a factor of 1.45 per
  layer (log-linear fit, R² 0.975). The paper's inset gives about 1.38 per
  layer. Both endpoints agree with the paper within a factor of 2.
- At L ≥ 16 the 0.02 threshold falls outside the run budget (1000 iterations,
  1e5 shots) for most seeds; the paper needs about 3e9 shots at L = 20.
  Medians over the crossing seeds are biased low there.
- At L = 2, 5/9 seeds stop in the same local minimum as above (C_L' ≈ 0.0345).

Figure: [e4_fig6_depth](results/e4_fig6_depth.png) (all 10 depths in
`results/e4_fig6_depth.csv`).

### Verdict per claim (qubit reproduction)

| Claim | Verdict |
| --- | --- |
| Global costs have exponentially vanishing gradients even at shallow depth (Thm 1) | supported |
| Local costs have at worst polynomially vanishing gradients at L = O(log n) (Thm 2) | supported |
| Local-cost gradients vanish with depth; deep circuits have barren plateaus for both costs | supported (trend) |
| Narrow gorge, zero mean, faithfulness, warm-up closed forms | supported |
| Fig. 5: C_G' fails from n_B = 25, C_L' trains to n_B = 100 | partially supported: the global/local contrast is reproduced; the ~1e-3 C_L' endpoint at n_B ≥ 70 is not reached with the substituted optimizer (gap diagnosed) |
| Fig. 6: training cost grows roughly exponentially with depth | trend reproduced |

## Fair Baselines

The paper's comparisons are all **global cost vs local cost on the same
circuit**, on the *trainability* axis (gradient-variance scaling, and the
ability to minimise the cost at a fixed shot schedule). No claim is about
quantum vs classical advantage.

- **Baseline:** the paper's own global cost, reproduced under strict matching:
  the same sampled circuits and parameters (E6, E7, P1), or paired seeds
  with an identical optimizer, shot schedule and caps (E3, E4, P2). The
  baseline state is `FAIR_AND_REPRODUCED`.
- **No classical baseline:** the measured quantities are properties of
  quantum circuits and have no classical-model counterpart.
- **Optimizer control not run:** the optional optimizer-independence
  control from the Phase 1 plan (Adam on shot-estimated gradients) was not
  run, by decision.
- **How the table is built:** it is generated by
  `utils/build_comparison_table.py` from the 342 validated run artifacts
  (command in `LOG.md`, "Phase 5 comparison results"). Full table:
  [results/phase5_comparison.md](results/phase5_comparison.md).

| Claim | Experiment | Global cost | Local cost | Decision |
| --- | --- | --- | --- | --- |
| Thms 1–2 | E6, L = 1…4 (qubits) | Var ∝ 10^(−0.53…−0.56 n) | Var ∝ n^−2.0…−2.3 | contrast supported (8/8) |
| C11 | E7, RY–CZ autoencoder | 10^(−0.62…−0.63 n_B) | n_B^−1.8…−2.0 | contrast supported (3/3) |
| C3, deep control | E6, L = n | 10^(−0.59 n) | 10^(−0.27 n) | supported: both exponential |
| Fig. 5 | E3, n_B ≥ 25 | 0/45 trained | 17/45 trained | contrast supported (Fisher p = 1.2e-6) |
| Fig. 6 | E4 | — | shots to 0.05 ×1.45 per layer (paper ×1.38) | trend supported |
| Thms 1–2 (MerLin) | P1, d = 1, 2, 4 | 10^(−0.43…−1.07 n) | n^−2.0…−2.6 | contrast supported (6/6) |
| C3 (MerLin) | P1, d = 2n | 10^(−1.46 n) | n^−3.85 (polynomial) | not reproduced photonically |
| Fig. 5 (MerLin) | P2, n ≥ 6 | 6/15 trained | 4/15 trained | contrast not detected (p = 0.88) |
| Fig. 5 (MerLin) | P2, shots to C ≤ 0.1 | +0.87 decades per photon | +0.26 | contrast supported |
| Fig. 6 (MerLin) | P3 | — | ×1.55 per column | trend supported |

Commensurability:
- **Global vs local within an experiment:** fully commensurable (paired).
- **Our E3/E4 vs the paper's Figs. 5–6:** trend-level only; the optimizer
  details are substituted and the paper values are read from the figures.
- **MerLin vs qubit:** trend-level only; different physical system and
  sizes.

Wall-clock times are in `results/phase5_timing.csv`. Medians per run:
| Experiment | Median per run |
| --- | --- |
| E6 | 850–950 s |
| E7 | 818 s |
| E3 | 244 s |
| E4 | 336 s |
| P1 FOCK | 44 min |
| P2 | 13 s |
| P3 | 58 s |

All runs used a 10-core macOS CPU with one thread per process. The E3 and
E4 totals include an overnight machine sleep.

**Claim outcomes after the fair comparison:**

| Claim | Outcome |
| --- | --- |
| C1 + C2 | SUPPORTED |
| C3 | SUPPORTED on qubits; photonic deviation in the deep-mesh variance |
| C11 | SUPPORTED |
| C7 (Fig. 5) | PARTIALLY SUPPORTED: matched contrast significant; ~1e-3 local endpoint at n_B ≥ 70 not reached; optimizer independence untested |
| C8 (Fig. 6) | SUPPORTED at trend level |

None of this is a quantum or photonic advantage claim.

## Photonic Assessment and MerLin Extension

### Assessment and mapping

Status: **`PARTIAL_MERLIN_TRANSLATION`**. The scope is a reduced-scope
validation in simulation only, and it is labelled as an adaptation, not part
of the original reproduction. The reasoning, the mappings considered and the
predeclared criteria are in `LOG.md`, under "Phase 4 photonic
assessment" and "Phase 4 Adaptation Plan".

The scientific role preserved is the paper's central contrast. A cost built
from a global observable has exponentially vanishing gradients, even on a
shallow, locally connected circuit. A cost built from local observables
vanishes only polynomially. The local cost trains where the global one fails.

The photonic mapping:

| Item | Mapping |
| --- | --- |
| System | n photons in m = 2n optical modes, input and target `[1,0]*n` |
| Circuit | Rectangular Mach–Zehnder mesh of depth d: Perceval `GenericInterferometer(RECTANGLE, depth=d)`, cell `BS(θ)//PS(φ)`, inside a MerLin `QuantumLayer`. Its light cone is ±d modes, playing the role of the alternating layered ansatz. |
| Global cost | C_G = 1 − P(every photon back in its input mode), the analogue of 1 − \|⟨0\|V\|0⟩\|² |
| Local cost | C_L = 1 − (1/n) Σ_j P(click in target mode j), with threshold detectors |
| Kept exactly | The faithfulness inequality C_L ≤ C_G ≤ n·C_L. At depth 1 the photonic costs are exactly the paper's warm-up costs for V = ⊗RX(θ_j). |
| Not translated | The F_n/G_n bounds (BS+PS cells are not Haar 2-designs); the autoencoder task itself (Fig. 5; its global/local training contrast is tested on the mesh by P2); sizes above 8 photons (simulation cost). Fig. 6's depth scaling is translated as P3 (amendment, 2026-12-10). |

Computation space and detector:
- **Primary: `FOCK`** with exact threshold-detector marginals. MerLin's
  default `UNBUNCHED` space is the distribution postselected on n clicks. It
  would hide the success probability, which is part of the narrow-gorge
  mechanism, so it is run only as a declared variant (A′).
- Lossless, indistinguishable photons and ideal detectors.

Code and configs:
- Code: `lib/photonic_merlin.py`, `lib/photonic_experiments.py`.
- Configs: `configs/*_merlin.json`,
  `configs/sweeps/p2_photonic_training_merlin.json` and
  `configs/sweeps/p3_photonic_depth_merlin.json`.
- The P2 optimizer is the Phase 3 one, unchanged.

### Results (P1, P2, P3): reduced-scope validation, simulation only

These results are not paper reproductions. They test whether the paper's
claims carry over to a linear-optical mesh (see the scope above).

Run settings:
- **P1** computes exact gradient variances: 3 seeds × 2000 random circuits per
  point, n = 2–8 photons.
- **P2** is finite-shot training on the d = 2 mesh: 5 seeds per (n, cost),
  60/60 runs.

All runs completed and passed log validation. There were 0 faithfulness
violations over 336 000 circuits.

![P1 photonic gradient variances, FOCK](results/p1_photonic_variance_fock.png)

P1 log10 slope per photon of Var ∂C/∂θ (seed mean, first-column centre cell;
the other recorded parameters agree within 0.07). Fits and checks:
`results/p1_photonic_variance_{fock,unbunched}_{fits.csv,checks.json}`.

| Mesh depth | Global, FOCK | Local, FOCK (power-law exponent) | Global, UNBUNCHED | Local, UNBUNCHED |
| --- | --- | --- | --- | --- |
| d = 1 | −0.43 (exponential) | −0.19 (n^−2.0, polynomial) | −0.43 | −0.19 |
| d = 2 | −0.91 (exponential) | −0.22 (n^−2.3, polynomial) | −0.82 | −0.22 |
| d = 4 | −1.07 (exponential) | −0.25 (n^−2.6, polynomial) | −0.84 | −0.24 |
| d = m = 2n | −1.46 (exponential) | −0.37 (n^−3.8, **polynomial**) | −1.03 | −0.37 |

- **Shallow contrast.** At every shallow depth the global variance decays
  exponentially and the local variance polynomially, as in Theorems 1–2 and
  E6. This holds in 12/12 (depth, parameter) cases, in both computation
  spaces.
- **Depth 1.** The photonic costs equal the paper's warm-up costs. The
  sampled variances match (1/8)(3/8)^(n−1) at 41/42 points and 1/(8n²) at
  42/42 points, each judged inside the 95 % CI.
- **Deep control: a photonic deviation.** At d = m the global variance
  falls 1.5 decades per photon, but the local variance is still better
  fitted by a power law (n^−3.8, R² 0.998 against 0.945 for the exponential
  fit). On qubits (E6 deep), both costs decay exponentially. The
  observation is limited to n ≤ 8. It is consistent with the mesh acting on
  the modes only through U(m), so a one-mode click probability need not
  concentrate exponentially. That interpretation is not tested here.
- **Zero mean and postselection.**
  - The gradient means are consistent with zero: |z| > 2 at 4.6 % of points
    (chance 4.55 %).
  - In FOCK, the probability of a collision-free outcome falls to 0.34 at
    d = 2 and to 0.04 at d = m, both at n = 8. The UNBUNCHED variant
    renormalises this away, which softens the global decay at depth.

![P2 photonic training summary](results/p2_photonic_training_summary.png)
![P2 photonic training curves](results/p2_photonic_training_curves.png)

| n photons | Global trained (C ≤ 1e-2) | Local trained | Median shots to C ≤ 0.1, global (runs that crossed) | Median shots, local |
| --- | --- | --- | --- | --- |
| 3 | 5/5 | 3/5 | 8.0e3 (5) | 3.6e3 (3) |
| 4 | 5/5 | 2/5 | 3.8e4 (5) | 8.8e3 (2) |
| 5 | 5/5 | 2/5 | 9.1e5 (5) | 8.8e3 (2) |
| 6 | 4/5 | 3/5 | 7.5e6 (4) | 1.2e4 (3) |
| 7 | 2/5 | 0/5 | 1.3e7 (2) | — (0) |
| 8 | 0/5 | 1/5 | — (0) | 9.7e4 (1) |

- **Shot cost: the contrast is reproduced.** The shots needed to reach
  C ≤ 0.1 grow 0.87 decades per photon for the global cost and 0.26 for the
  local cost. Every global failure sits at C_G = 1 − O(1e-8) for the whole
  run: the finite-shot estimates never see the narrow gorge.
- **Trained fraction: the contrast is not reproduced.** Pooled over n ≥ 6,
  the global cost trained 6/15 runs and the local cost 4/15 (Fisher
  p = 0.70). Every local failure, at every n including n = 3, ends at
  exactly C_L = 1/n with one target mode empty. The exact Hessian there has
  eigenvalues from about −1e-4 to +0.3. It is a degenerate critical point
  whose escape direction is flatter than the shot noise at the 1e5-shot cap.
  So the failures come from a trap of this cost and mesh, not from a barren
  plateau. This is the photonic counterpart of the structural local minimum
  seen for C_L' in Fig. 5 (E3).

**P3: the Fig. 6 analogue, local cost vs mesh depth** (added 2026-12-10 as a
predeclared amendment). The setup is 6 photons in 12 modes, mesh depth
d = 2…12 (d = 12 is the universal mesh), 9 seeds per depth, and the E4
optimizer settings. 54/54 runs completed.

![P3 photonic depth scaling](results/p3_photonic_depth.png)

| d (columns) | Seeds reaching C_L ≤ 0.05 | Trapped at C_L = k/6 | Median shots to 0.05 | Median shots to 0.02 |
| --- | --- | --- | --- | --- |
| 2 | 5/9 | 4 | 1.8e4 | 3.6e4 |
| 4 | 3/9 | 6 | 1.2e5 | 4.8e5 |
| 6 | 8/9 | 1 | 3.4e5 | 1.2e6 |
| 8 | 8/9 | 1 | 8.0e5 | 2.1e6 |
| 10 | 8/9 | 1 | 1.0e6 | 3.1e6 |
| 12 | 8/9 | 1 | 1.8e6 | 8.4e6 |

- **The depth trend is reproduced.** The shots to reach 0.05 grow ×1.55 per
  column (R² 0.91), i.e. ×2.4 per two columns (about one ALA layer).
  Spearman ρ = 0.75 over 40 seeds, one-sided p = 1e-8. The 0.02 threshold
  gives the same verdict.
- The qubit references are ×1.45 per layer (E4) and ×1.38 (paper). The
  photonic growth is steeper, over a shorter range.
- The C_L = 1/n trap from P2 is mostly a shallow-mesh effect: it catches
  4/9 and 6/9 seeds at d = 2 and 4, and 1/9 at every d ≥ 6. The shallow
  medians therefore rest on the seeds that escaped.
- Training cost rises about ×100 from d = 2 to 12, while the local gradient
  variance falls only about ×6 (P1). Depth hurts optimisation more than the
  variance alone predicts.
- Hardware-aware fields (space, detector, photons, modes, input state,
  shots, wall clock, seeds) are tabulated in `LOG.md`, under
  "Phase 4 hardware-aware report"; P3 shares P2's settings.

### MerLin summary against the paper and the qubit reproduction

Hardware-aware fields for each row are in [Hardware-Aware Settings](#hardware-aware-settings).

| Paper item | Claim tested | Paper / qubit value | MerLin value | Trend agreement | Claim support (photonic) | Space, detector | Photons / modes | Shots | Seeds | Comment |
|---|---|---|---|---|---|---|---|---|---:|---|
| Thms 1–2, shallow | C1, C2 | global exponential, local polynomial (E6) | global −0.43 to −1.07 log10/photon; local n^−2.0 to n^−2.6 (d = 1, 2, 4) | yes | carries over | FOCK (and UNBUNCHED), threshold | 2–8 / 2n | exact | 3 | P1, 12/12 cases |
| Warm-up closed forms | C5 | (1/8)(3/8)^(n−1), 1/(8n²) | 41/42 and 42/42 points inside 95 % CI (d = 1) | yes | carries over (exact) | FOCK, threshold | 2–8 / 2n | exact | 3 | P1 |
| Deep circuits | C3 | both exponential (E6 deep) | global −1.46/photon; local n^−3.85, polynomial | no | does not carry over up to n = 8 | FOCK, threshold | 2–8 / 2n | exact | 3 | P1, d = 2n |
| Fig. 5 contrast, trained fraction | C7 | 0/45 vs 17/45 (E3) | global 6/15 vs local 4/15 (n ≥ 6) | no | not detected | FOCK, threshold | 3–8 / 2n | 10 → 1e5 per evaluation | 5 | P2; local runs trapped at C_L = 1/n |
| Fig. 5 contrast, shot cost | C7 | global fails, local trains | +0.87 vs +0.26 log10 shots per photon | yes | carries over | FOCK, threshold | 3–8 / 2n | 10 → 1e5 | 5 | P2 |
| Fig. 6 | C8 | ×1.38 (paper), ×1.45 (E4) per layer | ×1.55 per column (×2.39 per 2 columns) | yes | carries over | FOCK, threshold | 6 / 12 | 10 → 1e5 | 9 | P3 |

Photonic verdicts (reduced scope, n ≤ 8 photons, simulation):

| Claim | Photonic verdict |
| --- | --- |
| Global cost: exponentially vanishing gradients at shallow depth | carries over (d = 1, 2, 4) |
| Local cost: polynomial vanishing at shallow depth | carries over (d = 1, 2, 4) |
| Deep circuits: barren plateau for the local cost too | does not carry over up to n = 8 (local stays polynomial at d = 2n) |
| Zero mean, faithfulness, warm-up closed forms | carry over (exact at depth 1) |
| Local cost trains where global fails | partial: the shot-cost contrast holds, but the trained-fraction contrast is masked by a C_L = 1/n trap |
| Fig. 6: local-cost training gets harder with depth | carries over (P3: ×1.55 shots per mesh column, n = 6) |

## Hardware-Aware Settings

All MerLin results are **simulated** with MerLin 0.4.2 (Perceval 1.3.1, torch
2.4.1) on CPU in float64. None was run on hardware.

| Field | P1 | P1 variant A′ | P2 | P3 |
| --- | --- | --- | --- | --- |
| Computation space | `FOCK` | `UNBUNCHED` | `FOCK` | `FOCK` |
| Detector model | ideal threshold, exact marginals | threshold, collision-free only | ideal threshold, per sampled outcome | same as P2 |
| Photons / modes | n = 2–8 / m = 2n | same | n = 3–8 / m = 2n | n = 6 / m = 12 |
| Input state | `[1,0]*n` | same | same | `[1,0]*6` |
| Encoding | none: all mesh phases are parameters, U[0, 2π) | same | same, seed-paired across costs | same |
| Circuit | rectangular MZI mesh, d ∈ {1, 2, 4, 2n} | same | d = 2 | d ∈ {2, 4, …, 12} (18–132 phases) |
| Measurement | `probs(FOCK)` | `probs(UNBUNCHED)` | `probs(FOCK)` + multinomial sampling | same as P2 |
| Postselection | none (collision-free probability reported) | n clicks, renormalised | none | none |
| Shots | none (exact) | none | 10 → ×1.5 → 1e5 per evaluation; 1.4e5–3.5e8 per run (median 2.8e7) | same schedule; 6.9e4–7.8e8 per run (median 1.1e7) |
| Gradients | exact (autograd) | exact | none: COBYLA in random 10-d subspaces on shot estimates | same as P2 |
| Wall clock | 44 / 44 / 23 min per seed | 2.3 min per seed | 44 min, 60 runs on 3 workers | 20 min, 54 runs on 3 workers |
| Seeds | 21, 22, 23 | 21, 22, 23 | 1–5 per (n, cost) | 1–9 per depth |

- **Physical assumptions:** lossless, perfectly indistinguishable single
  photons; ideal detectors with no dark counts. Loss would lower P(target)
  for the global cost and the click probabilities for the local cost; it
  was not modelled.
- **Scaling limit:** the FOCK space has dimension C(3n−1, n), about 4.9e5
  at n = 8. That costs 2–3.6 GB per circuit with gradients, so n = 9
  (dimension 4.4e6) was out of budget.
- **Machine:** Apple macOS, 10 CPU cores, 16 GB RAM, one thread per process.

## Limitations

- Fig. 5's C_L' endpoint at large n_B is not reproduced. With 1000
  iterations, C_L' ends at 1.2e-2 – 2.5e-2 at n_B ≥ 80; with 3000 iterations
  at n_B = 100 it ends at 3–7e-3, versus about 1e-3 in the paper. The
  diagnosis points to the substituted optimizer (a fixed step size and a
  plateau rule on noisy estimates). A step scaled with √P and a plateau rule
  that re-estimates the incumbent are untested.
- The warm-up global-cost variance cannot be checked by Monte-Carlo
  sampling for n ≥ 16. The estimator's kurtosis grows as (35/18)^n, so
  feasible sample sizes underestimate it.
- Fig. 6's 0.02 threshold is censored at L ≥ 16 by the run budget, and 5/9
  seeds at L = 2 stop in a structural local minimum.
- The theorems are tested numerically up to n = 40 and L = 4 with Haar 2-qubit
  blocks (m = 2) only.
- The authors' optimizer code is not public. Inner solver, plateau rule and
  stopping rule are predeclared substitutions. Iteration and shot counts in
  Fig. 5 and Fig. 6 can therefore differ in absolute value; the
  global-vs-local contrast is the comparison target.
- Paper values are read from figures (no source data), so curve comparisons
  are approximate.
- The optional optimizer-independence control for Fig. 5 (a gradient-based
  optimizer at a matched shot budget) was not run (Phase 5 decision).
  Whether the global/local training contrast holds for other optimizers is
  therefore untested here.
- MerLin adaptation:
  - Size range: only n = 2–8 photons; n = 9 would need a 4.4e6-dimensional
    Fock space. With so few sizes, exponential and polynomial fits are
    harder to tell apart than in E6 (n up to 40).
  - Idealised hardware model: simulation only, with lossless,
    indistinguishable photons and ideal threshold detectors.
  - Not translated: the F_n/G_n bounds and the autoencoder task (Fig. 5).
    Fig. 6 is translated at one size only (n = 6 photons, d ≤ 12).
  - Untested: the local-cost trap at C_L = 1/n was characterised but not
    removed. Restarts, a different mesh, or a cost weighted against
    bunching are untested.
  - MerLin issues found: `UNBUNCHED` silently returns 1.0 (float64) or
    0.0 (float32) when the postselection event has probability 0 (the HOM
    case), and `merlin.__version__` reports 0.4.1 for the 0.4.2
    distribution. See
    [ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md](ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md).

## Tests

```bash
cd papers/cost_function_barren_plateaus
pytest -q
```

The 88 tests cover:

- CLI parsing and that every config parses;
- end-to-end runs of every experiment through the shared runtime, including
  logging artifacts and float32 rejection;
- MPS vs statevector agreement and the bond-dimension bound;
- Fig. 4 gate and parameter counts and the ansatz layouts;
- warm-up closed forms and the single-layer exact variance;
- bound ordering, and parameter shift vs finite differences;
- unbiased shot estimates, the faithfulness inequality, and optimizer shot
  growth and stopping;
- the MerLin adaptation (`test_photonic_merlin.py`, `test_photonic_analysis.py`):
  - MerLin output vs Perceval unitary permanents, which pins the parameter
    order;
  - `UNBUNCHED` = conditional `FOCK`;
  - the mesh layout and light cone;
  - identity → 0, faithfulness, and the depth-1 warm-up closed forms;
  - batched vs single gradients and seeding;
  - unbiased shot estimates;
  - CLI flags;
  - smoke runs of both photonic experiments in both spaces;
  - the predeclared analysis rules.

## Citation and License

```bibtex
@article{cerezo2021cost,
  title   = {Cost function dependent barren plateaus in shallow parametrized quantum circuits},
  author  = {Cerezo, M. and Sone, Akira and Volkoff, Tyler and Cincio, Lukasz and Coles, Patrick J.},
  journal = {Nature Communications},
  volume  = {12},
  pages   = {1791},
  year    = {2021},
  doi     = {10.1038/s41467-021-21728-w}
}
```

Code in this folder follows the repository license.
