# Review diagnostics — index (2026-12-09)

Read-only diagnostics from the 2026-12-09 challenge review. None of them trains a forecaster or downloads anything. Findings are summarised in `../../README.md` ("Prior coupling", "Why the gap", Limitations); the full record is in the local, git-ignored working log `LOG.md`.

## How to run

From `papers/QIML_spatiotemporal_chaos/`, with the environment from `requirements.txt` (torch, numpy, scipy, merlinquantum for the photonic rank and prior builders):

```bash
python utils/review_ks_data_check.py
python utils/review_ks_physics_reference.py
python utils/review_rollout_diagnostics.py
python utils/review_prior_intervention.py
python utils/review_prior_fit.py            # add --refit for the QCBM refits (not run on 2026-12-09)
python utils/review_effective_rank.py
python utils/review_prior_coupling.py
```

Every script writes its JSON here by default (`--out` overrides). All run on CPU in float32 or float64 as stated in each script; the 2026-12-09 run took about 10 minutes in total on an Apple-silicon laptop.

**Data.** `data/QIML_spatiotemporal_chaos/ks/KS_data_traj0000-0299.npy`, resolved by the shared runtime (`DATA_DIR`, else `<repo>/data`). The historical config snapshots hold this machine's absolute `data_root`; `utils/review_common.py::load_run_config` clears it so the runtime resolves the path. Full data hashes: `results/provenance/`.

**Checkpoints.** Four scripts read stored runs under `outdir/sweeps/` (expected location: `papers/QIML_spatiotemporal_chaos/outdir/sweeps/<run directory below>/`, files `model_state.pt`, `prior.npy`, `value_bins.npy`, `config_snapshot.json`). That folder is git-ignored and **not committed**, so these four cannot be rerun from the repository alone; the hashes below identify the exact files used, and their archived outputs are the JSON files here.

| Script | Stored runs needed |
|---|---|
| `review_rollout_diagnostics.py` | S1_A0_seed0, D1_A0_e100, U1_A0_long, U2_A0_unitary, U3_A0_long_unitary |
| `review_prior_intervention.py` | S1_A1_seed0 (weights and prior), S1_A2_seed0, S3_A3_seed0, A1P_seed0 (priors) |
| `review_prior_fit.py` | S1_A1_seed0, S1_A2_seed0, S3_A3_seed0, A1P_seed0 (priors) |
| `review_prior_coupling.py` | U1_A0_long (weights, value bins), S1_A1_seed0, S1_A2_seed0 |

`review_ks_data_check.py` and `review_ks_physics_reference.py` need only the KS data; `review_effective_rank.py` needs neither (fresh initialisations).

| Name (`review_common.CHECKPOINTS`) | Run directory under `outdir/sweeps/` | `model_state.pt` SHA-256 | `prior.npy` SHA-256 |
|---|---|---|---|
| S1_A0_seed0 | `e1_main_20261105-121437/A0_none/seed0/run_20261105-121439` | `933405c5cb5523b2…` | — |
| S1_A1_seed0 | `e1_main_20261105-121437/A1_qcbm/seed0/run_20261105-123813` | `8c244e05f606e383…` | `b8c20bdd76d72e07…` |
| S1_A2_seed0 | `e1_main_20261105-121437/A2_empirical/seed0/run_20261105-144936` | `2118a5ec9d2abb71…` | `fa3aad2057e5f8b2…` |
| S3_A3_seed0 | `e1_fair_gmm_20261112-130101/A3_gmm/seed0/run_20261112-130104` | `64463b232abbedfc…` | `46d62c15132ac1ac…` |
| A1P_seed0 | `e1_merlin_20261110-155442/A1P_photonic/seed0/run_20261110-155447` | `a420e464eae3d3af…` | `e105050659d64b20…` |
| D1_A0_e100 | `e1_gap_diag_20261109-103509/D1_A0_e100/seed0/run_20261109-103515` | `094531885ac32619…` | — |
| U1_A0_long | `e1_check_stability_20261208-161202/U1_A0_long/seed0/run_20261208-161230` | `a4e75f08027bb8c0…` | — |
| U2_A0_unitary | `e1_check_stability_20261208-161202/U2_A0_unitary/seed0/run_20261208-180133` | `e61a6aa2d34ef757…` | — |
| U3_A0_long_unitary | `e1_check_stability_20261208-161202/U3_A0_long_unitary/seed0/run_20261208-183553` | `687d130ec714de83…` | — |

Full 64-character hashes are in each JSON's `checkpoints` field and in the provenance snapshot.

## Outputs

| File | Script | Checkpoints | What it holds |
|---|---|---|---|
| `ks_data_check.json` | `review_ks_data_check.py` | none | KS equation regression (R² 0.99926, L ≈ 201.0, frame dt ≈ 0.250), ETDRK4 one-frame error, candidate L values, largest Lyapunov exponent (0.108 per time unit; 37 frames per Lyapunov time), ensemble RMS by frame |
| `ks_physics_reference.json` | `review_ks_physics_reference.py` | none | Exact-solver references: field MSE 1–100 and valid prediction time from perturbed initial states (median 128 steps at the perturbation size of a U1 one-step error), another trajectory, the zero field |
| `rollout_diagnostics.json` | `review_rollout_diagnostics.py` | S1 A0, D1, U1, U2, U3 | 30 test trajectories: field MSE over 10/25/100 steps, valid prediction time, step-500 amplitude and peak value, late value-distribution and log-spectrum error; U1 spectral bands and edge amplitudes. Replaces the earlier scratch file `model_diag.json` (identical values) |
| `prior_intervention.json` | `review_prior_intervention.py` | S1 A1, A2, A3, A1P (priors and A1 weights) | Released prior term at initialisation and at the A1 checkpoint for 7 priors: loss, λ-weighted gradient share, row-permutation cosine, pairwise cosines; one Adam step; data-order check of the pairing fix; global-RNG check of every prior builder |
| `prior_fit.json` | `review_prior_fit.py` | S1 A1, A2, A3, A1P (priors) | JS divergence of the saved priors to the test histogram at 1,024 and 128 bins, L2² to test, standard deviation; train–test floor; expected L2² noise of a 5,000-sample target |
| `effective_rank.json` | `review_effective_rank.py` | none (fresh initialisations) | Jacobian rank of outcome probabilities: QCBM 205 of 240 at four initialisations; photonic 88 of 156, with 10 exactly zero-gradient phases at three initialisations |
| `prior_coupling.json` | `review_prior_coupling.py` | U1 (weights, value bins), S1 A1 | Released vs soft-histogram coupling on shaped priors (shifted, broad, bimodal, narrow, data histogram, uniform): permutation invariance, gradient shares, shape-specific gradients averaged over 16 matched row orders, aliased sums, small-step directional probe (eps 10⁻⁴, 3 × 10⁻⁴, 10⁻³; random-direction control), float64 library-equivalence check |

## Values transcribed, not regenerated

`review_prior_fit.py --refit` refits the QCBM from scratch and was **not** rerun on 2026-12-09 (about 15 min). The values below come from the review session of 2026-12-09 and are transcribed by hand; regenerate them with `--refit` before relying on them.

| QCBM refit (seed 0 target, JS to test histogram, 1,024 bins) | Value |
|---|---|
| lr 0.01, 500 steps | 0.0580 |
| lr 0.01, 5,000 steps | 0.0523 |
| lr 0.05, 2,000 steps | 0.0503 |
| Mean of 8 independent fits (single fits) | 0.0643 |
| Average distribution of the same 8 fits | 0.0308 |

## Scope

These are diagnostics on stored checkpoints, mostly on the reused test split, one seed per checkpoint. The coupling checks are gradient-level (plain gradient steps at one checkpoint), not training under Adam. Treat all of it as exploratory.
