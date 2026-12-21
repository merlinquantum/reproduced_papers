# Quantum-informed machine learning for predicting spatiotemporal chaos - Reproduction

**Status (2026-12-09): `partial` · `reduced-scope` · inconclusive.** Only the Kuramoto–Sivashinsky experiment (E1) was run, at a reduced budget, with 3 seeds. **Successful reproduction of practical quantum advantage is not established.** Whether a prior improves forecasts, and whether a quantum prior gives a forecasting advantage, are **unresolved**, for three reasons:
- At this budget the forecasters are **undertrained**: their one-step error is under 40 % below simply repeating the current frame, and forecast skill is lost after 12–24 rollout steps (an exact solver started from an equally perturbed state keeps it for about 130).
- The **released prior coupling**, which the 3-seed sweeps reproduce faithfully, does not do what the paper describes. It compares softmax mass over chunks of flattened batch-row × grid positions with the prior's value-bin probabilities, so its intended reading as value-distribution matching is unsupported (see "Prior coupling").
- The 30 test trajectories were **reused for development** decisions, so every forecast number below is exploratory.

What does hold is a prior-fit result: a classical generator of the same size, fitted to the same samples in the same way, matches the target distribution 15–34 times more closely than the quantum prior, so a quantum-specific benefit is **unsupported at the prior-fit level**. A photonic (MerLin) adaptation of the quantum prior was run in simulation; its fitted distribution resembles the qubit prior's. Two independent reviews (2026-12-08 and 2026-12-09) are summarised under Limitations. Reusable lessons are in [`INSIGHTS.md`](INSIGHTS.md). Everything needed to read the results is in this README and `results/`.

## Reference and Attribution

- Paper: "Quantum-informed machine learning for predicting spatiotemporal chaos with practical quantum advantage", Science Advances 12(16), eaec5049 (published 2026-04-17).
- Authors: Maida Wang, Xiao Xue, Mingyang Gao, Peter V. Coveney.
- DOI: [10.1126/sciadv.aec5049](https://doi.org/10.1126/sciadv.aec5049). Preprint: [arXiv:2507.19861](https://arxiv.org/abs/2507.19861). The reproduction is based on arXiv v5 (the accepted manuscript) and its supplement; the publisher PDF could not be fetched.
- Original repository: [UCL-CCS/QIML](https://github.com/UCL-CCS/QIML) (MIT), read at commit `5fa4a94`. No code from it is copied or executed here; the E1 model and loss were re-implemented from reading it.
- Original data: Zenodo record [10.5281/zenodo.16994052](https://doi.org/10.5281/zenodo.16994052) (MIT).
- The licence of the article itself was not confirmed. Cite the original article (see Citation and License).

## Original Paper

**Problem.** Neural surrogates of chaotic systems fit short-term trajectories but drift away from the system's long-run statistics when rolled out autoregressively.

**Method (QIML).** A small quantum generative model, a quantum circuit Born machine with fewer than 300 parameters, is trained once, offline, to reproduce a statistical summary of the simulation data. The paper calls this the Q-Prior. A classical Koopman-autoencoder forecaster is then trained with two extra loss terms (a KL term and an "MMD" term) that pull the distribution of its predictions toward the Q-Prior. No quantum call is needed during forecaster training or inference.

**Systems.** Kuramoto–Sivashinsky equation (KS, 1D), 2D Kolmogorov flow (KF) and the inflow plane of a 3D turbulent channel flow (TCF). The TCF prior was also trained on an IQM Garnet superconducting QPU.

**Metrics.** Field MSE over the first 100 rollout steps, energy-spectrum error, value-distribution tails, turbulent kinetic energy and autocorrelation.

**Main claims.**

| ID | Claim | Paper evidence |
|---|---|---|
| C1 | Adding the Q-Prior improves long-horizon statistics over the same forecaster without it (KS: 17.25 ± 5.25 % lower field MSE, 29.36 ± 9.01 % lower spectrum error) | Figs. 2, 4 |
| C2 | On TCF the Q-Prior is essential: without it the model collapses to a static field | Figs. 5, 6 |
| C3 | QIML outperforms the FNO and MNO neural operators on TCF | Fig. 7 |
| C4 | The benefit is specific to the *quantum* prior: a classical VAE prior needs more than 1.2 × 10⁵ parameters ("practical quantum advantage") | Figs. 7, S7 |
| C5 | Memory advantage: the Q-Prior compresses the dataset by 2.2 × 10² to 1.2 × 10³ : 1 | Tables 1, S4 |
| C6 | Q-Prior training is robust to shot count and seed | Figs. S3, S4 |

## Reproduction Scope, Claims, and Deviations

**What was run.**

| Experiment | Paper item | Status | Why |
|---|---|---|---|
| E1: KS with and without the Q-Prior | Fig. 2 | `partial`, `reduced-scope`: 5 arms + photonic arm, 3 seeds each, plus 6 single-seed diagnostic runs | The released settings need about 190 h per run on this machine |
| E5: storage arithmetic | Table 1 | KS only, parameter-count arithmetic | KF and TCF priors were not fitted |
| E2 (KF), E3 (TCF), E4 (FNO, MNO, VAE), E6 (shots, hardware) | Figs. 3–7, S3–S7 | **not run** | Compute (each is more than 4 h per run), no QPU access, and the authors' TCF training file is truncated upstream |

Claims tested: C1 and C4 on KS only, C5 by arithmetic. C2, C3 and C6 were not tested.

**Assumptions.** Apple-silicon laptop (`mps` for the forecaster, CPU for the priors), PyTorch 2.12, MerLin 0.4.1, float32 forecaster, float64 priors. Seeds 0, 1, 2 with one fixed data split.

**Deviations from the paper and from the released code.**

- **Budget (reduced scope).** 300 of 1,200 trajectories; 30 epochs instead of 500 (paper) or 100 (code); Koopman autoencoder 512 → 1,024 → 512 (4.7 M parameters) instead of 512 → 5,120 → 2,048 (87 M). The released size is kept as a reference in `configs/e1_ks_original.json` and has not been run.
- **Q-Prior circuit.** For KS the paper states 10 qubits, 4 layers and 120 parameters, and its generic circuit description uses CZ entanglers. The released code uses 8 layers, 240 parameters and a CNOT chain. This reproduction follows the code. The circuit is simulated exactly with a small statevector simulator written in PyTorch (`lib/qcbm.py`), not PennyLane.
- **Q-Prior target.** The paper describes two different targets (a map over grid points, or a histogram of field values). The code fits a 1,024-bin histogram of field values from 5,000 samples per trajectory and saves one distribution per trajectory; a separate postprocessing script averages them, but it writes a file name different from the one the training script loads, so the released code does not show which prior file was used for training. This reproduction fits one global 1,024-bin histogram of 5,000 training values. It assigns values to bins by the bin edges; the authors' code assigns them by the bin centres, a half-bin shift.
- **Q-Prior loss.** The paper says MMD with a kernel and 20,000 shots. The released emulator code minimises the squared L2 distance between exact probabilities and the histogram, with no kernel and no shots. This reproduction follows the code.
- **Prior loss in the forecaster.** Two variants are kept side by side and selected explicitly with `loss.prior_variant`; neither replaces the other.
  - `code` (V-code, **faithful port of the released script**, default): a softmax over predicted magnitudes, flattened over batch rows and grid points and cut into contiguous chunks, is compared with the value-histogram bins. The two vectors index different things (see "Prior coupling"). The 3-seed sweeps use it with the released weight λ = 1,000.
  - `fixed` (V-fixed, **an explicitly specified approximation of the paper text**, not the paper's exact loss): a Gaussian-kernel soft histogram of predicted values, KL(q̂‖p) and a squared kernel MMD on the bin centres. The paper does not specify the binning, bandwidth, kernel or which predictions form q̂, and a hard histogram has no gradient, so these choices are this reproduction's. Single-seed diagnostics use it.
- **No leakage.** The authors' KS generator fits trajectories 0–499 regardless of the random training split; if the prior file used for training came from it, test trajectories contributed to the prior (the released code does not show this either way). Here the prior is fitted on the training split only.
- **Metrics.** The code that produced the paper's percentages is not released, and the ± protocol is not stated. Metrics are redefined here (see Results) and the paper's numbers are compared for direction only.
- **Additions.** Classical-prior controls (a histogram of all training values, a 240-parameter Gaussian mixture, uniform), a prior-fit study, and a photonic Born-machine prior built with MerLin.
- **Not available.** QPU access, the hardware-trained prior, trained forecaster checkpoints, and the FNO, MNO and VAE code.

A note on the released code for KF and TCF, which matters for anyone extending this work: the training scripts detach the tensor that feeds the prior terms, so those terms pass no gradient to the forecaster. This was found by reading the code and is covered by a unit test of the option here (`--detach-prior-input`); it was not confirmed by running the authors' scripts.

## Project Layout

```text
papers/QIML_spatiotemporal_chaos/
|-- README.md, INSIGHTS.md
|-- notebook.ipynb            walkthrough: claim, sanity checks, live prior fits, stored results (about 1.5–4 min on CPU, depending on load)
|-- cli.json                  paper-specific CLI flags
|-- configs/                  defaults, one file per E1 arm, sweeps/ plans
|-- lib/
|   |-- runner.py             train_and_evaluate(cfg, run_dir)
|   |-- data.py               KS loading and trajectory-level split
|   |-- models.py             Koopman autoencoder
|   |-- qcbm.py               exact-statevector QCBM (the Q-Prior)
|   |-- prior_merlin.py       photonic Born machine (MerLin adaptation)
|   |-- priors.py             build_prior: none, qcbm, photonic, empirical, gmm, uniform
|   |-- prior_losses.py       V-code and V-fixed prior terms
|   |-- training.py, metrics.py, experiment_logging.py
|-- utils/                    sweep launcher, analysis, comparison and plot scripts
|   |-- review_*.py           read-only review diagnostics (2026-12-09), outputs in results/review/
|   `-- snapshot_provenance.py  source, data and checkpoint hashes
|-- tests/                    35 tests
|-- results/                  curated tables and figures cited below
|   |-- review/               review diagnostics (JSON) and INDEX.md
|   `-- provenance/           current-state hash snapshot
`-- outdir/                   raw runs (disposable)
```

## Install and How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r papers/QIML_spatiotemporal_chaos/requirements.txt
```

```bash
# From the repo root
python implementation.py --paper QIML_spatiotemporal_chaos --help
python implementation.py --paper QIML_spatiotemporal_chaos --config configs/defaults.json   # smoke run

# E1 arms at reduced scope (one run each; add --seed N)
python implementation.py --paper QIML_spatiotemporal_chaos --config configs/e1_ks_classical.json            # A0 no prior
python implementation.py --paper QIML_spatiotemporal_chaos --config configs/e1_ks_reduced.json              # A1 QCBM prior
python implementation.py --paper QIML_spatiotemporal_chaos --config configs/e1_ks_empirical_classical.json  # A2 histogram of all training values
python implementation.py --paper QIML_spatiotemporal_chaos --config configs/e1_ks_gmm_classical.json        # A3 Gaussian mixture, 240 parameters (fair classical control)

python implementation.py --paper QIML_spatiotemporal_chaos --config configs/e1_ks_merlin.json               # A1P photonic prior (MerLin adaptation)
python implementation.py --paper QIML_spatiotemporal_chaos --config configs/e1_ks_merlin_smoke.json --seed 42  # photonic smoke run

# Sweeps used for the results below
python papers/QIML_spatiotemporal_chaos/utils/sweep.py --plan papers/QIML_spatiotemporal_chaos/configs/sweeps/e1_main.json --max-parallel 1
python papers/QIML_spatiotemporal_chaos/utils/sweep.py --plan papers/QIML_spatiotemporal_chaos/configs/sweeps/e1_gap_diag.json --max-parallel 1
python papers/QIML_spatiotemporal_chaos/utils/sweep.py --plan papers/QIML_spatiotemporal_chaos/configs/sweeps/e1_merlin.json --max-parallel 1
python papers/QIML_spatiotemporal_chaos/utils/sweep.py --plan papers/QIML_spatiotemporal_chaos/configs/sweeps/e1_merlin_diag.json --max-parallel 1
python papers/QIML_spatiotemporal_chaos/utils/sweep.py --plan papers/QIML_spatiotemporal_chaos/configs/sweeps/e1_fair_gmm.json --max-parallel 1
python papers/QIML_spatiotemporal_chaos/utils/sweep.py --plan papers/QIML_spatiotemporal_chaos/configs/sweeps/e1_fair_gmm_diag.json --max-parallel 1
python papers/QIML_spatiotemporal_chaos/utils/sweep.py --plan papers/QIML_spatiotemporal_chaos/configs/sweeps/e1_check_stability.json --max-parallel 1   # undertraining checks U1-U3

# Fair-comparison analysis (run from papers/QIML_spatiotemporal_chaos; sweep directories as in the sweep table under Results)
python utils/prior_fit_study.py --config-snapshot outdir/sweeps/e1_main_<ts>/A1_qcbm/seed0/run_<ts>/config_snapshot.json --out results
python utils/compare_e1_fair.py --sweep-dir outdir/sweeps/e1_main_<ts> --sweep-dir outdir/sweeps/e1_merlin_<ts> --sweep-dir outdir/sweeps/e1_fair_gmm_<ts> --diag-dir outdir/sweeps/e1_gap_diag_<ts> --diag-dir outdir/sweeps/e1_merlin_diag_<ts> --diag-dir outdir/sweeps/e1_fair_gmm_diag_<ts> --out results
python utils/plot_e1_fair.py --comparison results/e1_fair_comparison.json --out results
python utils/analyze_e1_stability.py --run-dir outdir/sweeps/e1_main_<ts>/A0_none/seed0/run_<ts> --run-dir outdir/sweeps/e1_check_stability_<ts>/U1_A0_long/seed0/run_<ts> --out results   # add one --run-dir per run

# Review diagnostics (read-only, CPU; need the stored checkpoints under outdir/sweeps/, see results/review/INDEX.md)
python utils/review_ks_data_check.py            # equation, L, dt, ETDRK4 check, Lyapunov time (seconds)
python utils/review_ks_physics_reference.py     # exact-solver references for field MSE and valid prediction time
python utils/review_rollout_diagnostics.py      # no-prior checkpoints: skill time, spectra, amplitudes (about 1 min)
python utils/review_prior_intervention.py       # released term at initialisation and at the A1 checkpoint
python utils/review_prior_coupling.py           # released vs soft-histogram coupling: shaped priors, permutations, probe (about 5 min)
python utils/review_prior_fit.py                # saved prior fit quality; add --refit for QCBM refits (about 15 min)
python utils/review_effective_rank.py           # QCBM and photonic Jacobian ranks
python utils/snapshot_provenance.py --out results/provenance/snapshot_<date>.json
```

**What can be rerun from a fresh checkout.** Complete reproducibility from the checkout alone is **not** claimed.

| Category | Items | Needs |
|---|---|---|
| Runnable from the checkout | `pytest -q` (the data-loader and end-to-end tests skip when the KS file is absent), `python implementation.py --paper QIML_spatiotemporal_chaos --help`, `utils/review_effective_rank.py` | `requirements.txt` only |
| Needs the KS data | every training config, `utils/prior_fit_study.py`, `utils/review_ks_data_check.py`, `utils/review_ks_physics_reference.py`, the notebook (one printout in section 7 also reads `outdir/` and is skipped when it is absent) | `data/QIML_spatiotemporal_chaos/ks/KS_data_traj0000-0299.npy` (from Zenodo, see Data), found through `DATA_DIR` or `<repo>/data` |
| Needs stored checkpoints (not in the repository) | `utils/review_rollout_diagnostics.py`, `review_prior_intervention.py`, `review_prior_fit.py`, `review_prior_coupling.py`; the analysis and plot scripts that read `outdir/sweeps/` | the KS data and 9 stored runs under `outdir/sweeps/`, listed with their SHA-256 in [`results/review/INDEX.md`](results/review/INDEX.md); they would have to be retrained (several hours each) and would match only up to hardware nondeterminism |
| Archived numerical outputs | `results/*.json`, `results/*.md`, `results/*.png`, `results/review/*.json`, `results/provenance/snapshot_20261209.json` | nothing; these are the recorded outputs the README cites |

Historical run artifacts (`config_snapshot.json`, `metrics.json`, `run.log` under `outdir/`) record the absolute data and output paths of the machine that produced them. They are kept as historical records. Current code resolves data through the shared runtime (`data_root` from the CLI or config, else `DATA_DIR`, else `<repo>/data`), and the review scripts clear the stored absolute `data_root` before loading.

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `config_snapshot.json`, `run.log`, `run_status.json`, `metrics.json` and rollout curves. Sweeps write under `outdir/sweeps/<name>_<timestamp>/`.

## Configuration

`cli.json` is the authoritative schema for paper-specific flags. Global flags (`--config`, `--outdir`, `--seed`, `--dtype`, `--device`, `--log-level`) come from the shared runtime.

| Config | Purpose |
|---|---|
| `configs/defaults.json` | Smoke scale: 12 trajectories, 2 epochs, 6-qubit prior. Not a result. |
| `configs/e1_ks_original.json` | Released settings, kept for reference. About 190 h per run; not run. |
| `configs/e1_ks_classical.json` | A0: no prior (the paper's baseline) |
| `configs/e1_ks_reduced.json` | A1: QCBM prior, 10 qubits, 8 layers, 240 parameters |
| `configs/e1_ks_merlin.json` | A1P: photonic prior (MerLin adaptation), 13 modes, 5 photons, 156 phases (fewer are effective; see Photonic Assessment) |
| `configs/e1_ks_merlin_smoke.json` | Photonic smoke run, 9 modes, 3 photons |
| `configs/e1_ks_empirical_classical.json` | A2: histogram of all training values as the prior (not the generators' 5,000-sample fit target) |
| `configs/e1_ks_gmm_classical.json` | A3: 80-component Gaussian mixture, 240 parameters, fitted like the QCBM |
| `configs/e1_ks_uniform_classical.json` | A5: uniform prior (negative control) |
| `configs/e1_ks_check_long.json`, `e1_ks_check_unitary.json`, `e1_ks_check_long_unitary.json` | Undertraining checks U1–U3: A0 with 100 epochs and LR step 40, with `lambda_unitary` 1, or both |
| `configs/sweeps/*.json` | Sweep plans: arms, seeds and extra arguments |

`training.reachability_advances_loader` (default `false`, required for prior arms): before training, prior arms compute a gradient-reachability check on the first training batch. Up to 2026-12-09 that draw advanced the loader's shuffling generator, so prior arms saw a different minibatch order from the no-prior arm with the same seed. `false` restores the generator so all arms see the same order; `true` reproduces the historical runs. Every stored run used the historical behaviour.

Main flags:

| Flag | Meaning |
|---|---|
| `--prior-kind` | `none`, `qcbm`, `empirical`, `gmm`, `uniform` or `photonic` |
| `--prior-variant` | `code` (faithful port of the released loss, default) or `fixed` (soft-histogram approximation of the paper text) |
| `--lambda-kl`, `--lambda-mmd`, `--lambda-peak` | Weights of the prior terms |
| `--soft-hist-max-values` | Number of predicted values sampled for the paper-text histogram |
| `--detach-prior-input` | Reproduce the gradient cut of the released KF and TCF scripts |
| `--epochs`, `--batch-size`, `--lr`, `--n-trajectories`, `--prior-fit-epochs` | Budget overrides |

## Data

Original data from the authors' Zenodo record [10.5281/zenodo.16994052](https://doi.org/10.5281/zenodo.16994052) (latest open version under the paper's data DOI 10.5281/zenodo.16419085, a concept DOI whose first version, 16419086, is restricted; MIT; creator Xiao Xue). Files live under the repository data root, `data/QIML_spatiotemporal_chaos/`:

| System | Local file | Shape / dtype | Scope |
|---|---|---|---|
| KS | `ks/KS_data_traj0000-0299.npy` | (300, 2000, 512) float64 | `reduced-scope`: first 300 of 1,200 trajectories |
| KF | `kf/kf_2d_re1000_256_120seed_traj000-039.npy` | (40, 320, 256, 256) float32 | first 40 of 120 trajectories (the paper states 40) |
| TCF | `tcf/reduced_data.npy` | (595, 192, 192, 3) float64 | full file, md5-verified |

Acquisition: `reduced_data.npy` is downloaded whole; KS and KF are HTTP byte ranges of the leading trajectories with a rewritten `.npy` header. Both are done by `utils/fetch_data.py`, which also checks the full TCF file against the md5 published by Zenodo. From the repository root:

```bash
python papers/QIML_spatiotemporal_chaos/utils/fetch_data.py --only ks   # E1 needs only KS (about 2.5 GB)
python papers/QIML_spatiotemporal_chaos/utils/fetch_data.py             # KS, KF and TCF
```

SHA-256 of the files as used here: `ks/KS_data_traj0000-0299.npy` `eca21f35a15572f4c530acd898f1c17087ade2c5b62c3e0b6cfab631e5911262`, `kf/kf_2d_re1000_256_120seed_traj000-039.npy` `32d1db5a412a4e3ef1adb8e134c7bea9d7e1969f676ac16b189b330fd1cf0f75`, `tcf/reduced_data.npy` `aed887672fe6ef6a3ececa6b1b5975841a16226f646c0a15e406e851e715b3c9` (from `results/provenance/snapshot_20261209.json`).

Limitations: KS uses 25% of the trajectories. The authors' TCF training file (`TCF_train_set_vxyz_s2_1_64.npy`, 12.35 GB) was not downloaded; its header declares 64 sequences but the uploaded file is truncated at about 23.5, so the authors' TCF training set cannot be loaded as released.

## Results Obtained and Comparison with the Paper

**Status of the test split and of the forecast numbers.** The 30 test trajectories (fixed split, seed 1234) were used repeatedly for development: the gap diagnosis and sweep S2 reading rules, the undertraining-check decision rule, and the 2026-12-09 review diagnostics all read test rollouts. Every forecast number in this README is therefore **exploratory**, not a held-out estimate. In addition, every prior arm saw a different minibatch order from the no-prior arm of the same seed (see Configuration); comparisons between prior arms are paired, comparisons with the no-prior arm are not. The upstream file holds 1,200 KS trajectories; only 0–299 are local, so a sealed test set can be drawn from the other 900.

**Summary against the paper.** All reproduced values are test-split (exploratory, see above), `partial` · `reduced-scope`, mean ± sd over 3 seeds unless stated. "Gain" is relative to the no-prior model; positive is better.

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 2, field MSE over first 100 steps, QCBM prior vs no prior | C1 | +17.25 ± 5.25 % | −15.3 ± 27.0 % | −32.6 points | Same definition as far as the text allows; the paper's averaging and ± are unstated | No: sign differs, but the difference is inside seed noise | `UNRESOLVED` | 3 | Forecasters undertrained; released coupling does not transmit the prior's shape; unpaired data order; test split reused |
| Fig. 2, spectrum error, QCBM prior vs no prior | C1 | +29.36 ± 9.01 % | −8.7 ± 22.9 % | −38.1 points | Partial: MSE of log₁₀ E(k) here; the paper's exact form is unstated | No, inside seed noise | `UNRESOLVED` | 3 | Linear-spectrum MSE is dominated by diverging rollouts |
| Fig. 2B, tail error for \|u\| > 4 | C1 | about 100× lower with the prior | 0.677 ± 0.063 with, 0.663 ± 0.048 without | no reduction | Partial (absolute tail-probability error) | No | `UNRESOLVED` | 3 | No separation |
| Figs. 7, S7, classical prior of equal size | C4 | VAE needs > 1.2 × 10⁵ parameters (TCF) | 240-parameter mixture fitted to the same 5,000 samples matches the target 15–34× more closely (prior-level, no forecaster) | N/A (different system and baseline) | N/A: the paper's VAE comparison was not run | Opposite on KS | `UNSUPPORTED` at prior-fit level on KS; forecasting advantage `UNRESOLVED` | 3 | The forecast comparison is not informative at this budget. See Fair Baselines |
| Table 1, KS compression | C5 | 1.2 × 10³ : 1 | 8.2 × 10⁵ : 1 vs raw values; 4.3 : 1 vs the histogram | N/A (paper counts a checkpoint file, we count parameters) | Partial | Yes vs raw data | `PARTIALLY_SUPPORTED` | N/A | Not an advantage over classical storage |
| Figs. 3–7, S3–S7 (KF, TCF, FNO/MNO, shots, hardware) | C2, C3, C6 | various | N/A | N/A | N/A | N/A | not tested | N/A | Not run: compute, no QPU, truncated TCF file |

**Sweeps.** Every sweep is a comparison of fixed arms; none selects a candidate. Metric: test field MSE over rollout steps 1–100 (lower is better), each seed value being the mean over 30 test trajectories; checkpoint: best validation one-step MSE; aggregation: mean ± sd over seeds plus paired differences by seed. Two arms "separate" only if all 3 paired differences share a sign and |mean| > 2 sd; there is no other tie rule.

| Sweep | Arms × seeds | Runs completed / planned | Classification | Full table |
|---|---|---|---|---|
| S1 `e1_main_20261105-121437` | A0, A1, A2, A5 × 3 | 12 / 12 | COMPLETE | [`results/e1_sweep_table.md`](results/e1_sweep_table.md) |
| S2 `e1_gap_diag_20261109-103509` | D1–D4 × 1 | 4 / 4 | COMPLETE, preliminary (1 seed) | table below (from each run's `metrics.json`) |
| Photonic `e1_merlin_20261110-155442` + `e1_merlin_seed2_20261112-103614` | A1P × 3 | 3 / 3 (seed 2 on its second attempt; the first was interrupted and is excluded) | COMPLETE across the two sweeps | [`results/e1_merlin_table.md`](results/e1_merlin_table.md) |
| `e1_merlin_diag_20261112-111925` | DP3 × 1 | 1 / 1 | COMPLETE, preliminary (1 seed) | [`results/e1_merlin_table.md`](results/e1_merlin_table.md) |
| `e1_fair_gmm_20261112-130101` | A3 × 3 | 3 / 3 | COMPLETE | [`results/e1_fair_comparison.md`](results/e1_fair_comparison.md) |
| `e1_fair_gmm_diag_20261112-151414` | DG3 × 1 | 1 / 1 | COMPLETE, preliminary (1 seed) | [`results/e1_fair_comparison.md`](results/e1_fair_comparison.md) |

In the generated tables (6 metrics for the S1 and photonic arms; field MSE and log-spectrum MSE for the mixture arm, whose other metrics were not analysed), the pairs that separate are: QCBM worse than uniform on field MSE and on autocorrelation error; QCBM better than the all-data histogram on autocorrelation error; photonic worse than uniform on autocorrelation error. An all-pairs check in the notebook (15 arm pairs, 2 metrics) finds one more: the mixture is worse than uniform on log-spectrum error. (`results/e1_fair_comparison.json` holds only the 10 pairs declared in the comparison plan; the other 5 pairs are computed in the notebook.) With 3 seeds and dozens of comparisons these isolated separations are not treated as findings. No arm is named a winner.

All results are for **E1 (Kuramoto–Sivashinsky)** and are labelled **`partial` · `reduced-scope`**. The scope differs from the paper in these ways:
- 300 of 1,200 trajectories;
- 30 epochs instead of 500;
- Koopman autoencoder width 1,024 instead of 5,120;
- a 10-qubit, 8-layer QCBM prior with 240 parameters;
- the released loss and λ = 1,000, unless stated otherwise.

The paper-accurate configuration (`configs/e1_ks_original.json`) is RED, at about 190 h, and has not been run.

**Sweep S1** (`e1_main_20261105-121437`) uses 3 seeds per arm. Each seed's value is the mean over 30 test trajectories. The reduction is relative to the no-prior model A0, so positive means better than A0. Values are mean ± sd over seeds.

| Metric (test) | Paper: QCBM prior | A1 QCBM prior | A2 all-data histogram | A5 uniform |
|---|---|---|---|---|
| Field MSE, first 100 steps | **+17.25 ± 5.25 %** | −15.3 ± 27.0 % | +7.4 ± 16.0 % | −7.6 ± 26.8 % |
| Spectrum error | **+29.36 ± 9.01 %** | −8.7 ± 22.9 % (log-spectrum MSE) | −6.1 ± 27.6 % | −6.2 ± 33.4 % |

- No arm separates from A0. The predeclared rule requires all paired differences to have the same sign and |mean| > 2 sd.
- QCBM vs uniform *does* separate, in the wrong direction: the QCBM is worse.
- Our spectrum metric is the MSE of log₁₀ E(k). The linear-spectrum MSE is dominated by diverging rollouts and is not meaningful here.
- The paper does not state over what its ± is computed.
- Full tables: [`results/e1_sweep_table.md`](results/e1_sweep_table.md). Figures: [`results/e1_sweep_metrics.png`](results/e1_sweep_metrics.png), [`results/e1_sweep_statistics.png`](results/e1_sweep_statistics.png) and [`results/e1_sweep_rollouts.png`](results/e1_sweep_rollouts.png).

**Why the gap: diagnostics.**
- Every reduced model, the no-prior model included, is autoregressively unstable. The predicted-field amplitude grows about 1.3 % per step (RMS 1.33 at the start, about 5 by step 100; `results/e1_gap_diagnostics.json`).
- Over the first 100 steps, every model does worse than predicting zero (MSE 1.81) or repeating the initial state (persistence, MSE 2.76). These two references are over the first 10 test trajectories; over all 30 they are 1.78 and 2.80. The authors' released full-size model stays bounded.
- With the released loss, the gradient of the prior terms is 0.7–1.0 % of the gradient of the prediction loss, measured on one training batch at the checkpoint (`prior_pull` in `results/e1_gap_diagnostics.json`); the 2026-12-09 review measured 0.5–4 % across checkpoints, batches and priors. This is not the prior's share of the loss value, which is about 4 %. More importantly, the direction of that gradient does not carry the prior's shape (see "Prior coupling").
- **The forecasters are undertrained.** On the validation trajectories (where the checkpoint is chosen), the no-prior models' best one-step error is 0.0053–0.0054. Repeating the current frame (persistence) gives 0.0086, and extrapolating linearly from the last two frames, with no training at all, gives 0.0002. The test trajectories give the same picture (persistence 0.0083, extrapolation 0.0002). Validation error was still falling at epoch 30 (by 2.5 % in the last epoch for seed 0), and the selected checkpoint is the last epoch in every run. In optimiser steps the reduced run is about 12 times shorter than the released one, with a model about 18 times smaller.
- The learned one-step map amplifies perturbations: for the no-prior seed-0 model, the Koopman matrix has spectral radius 1.1 and the Jacobian of the full map at test states has spectral radius 1.4–1.6, with growth concentrated in the wavenumbers where KS itself is unstable (k ≈ 11–40). A plain least-squares linear map stays bounded (rollout MSE 2.3 over 100 steps). These figures come from the independent review (see Limitations).
- So S1 compares undertrained, unstable predictors under a prior term whose expected gradient, averaged over minibatch order, carries no information about the prior's shape beyond overall scale. The differences between arms measure how fast rollouts blow up, not forecast skill. It does not test the paper's claim as stated.
- **Undertraining checks (2026-12-08, no-prior model, seed 0, preliminary).** Three extra runs tested whether the instability is a budget effect or needs the paper's unitarity penalty on the Koopman matrix, with a decision rule fixed before launch (the flags in `utils/analyze_e1_stability.py`). A rollout counts as bounded if its mean amplitude at step 500 is at most twice the data's (2.65). Results ([`results/e1_stability_checks.md`](results/e1_stability_checks.md), [figure](results/e1_stability_checks.png)):

  | Run | Change from S1 no-prior | Test one-step MSE | Field MSE 1–100 (zero field 1.78) | Mean RMS at step 500 (data 1.32) |
  |---|---|---|---|---|
  | S1 no-prior | (30 epochs, LR halved every 10) | 0.0052 | 9.37 | 391 |
  | D1 | 100 epochs, released schedule | 0.0030 | 5.50 | 75 |
  | U1 | 100 epochs, LR halved every 40 | 0.0014 | 2.69 | 4.0 |
  | U2 | unitarity penalty, weight 1 | 0.0054 | 11.4 | 1,349 |
  | U3 | both | 0.0014 | 2.68 | 4.7 |

  Under the predeclared rule the budget explanation is **partly supported**: 100 epochs with slower learning-rate decay (both changed together, so neither is isolated) cut the one-step error 3.8 times and the step-500 amplitude about 100 times. The rollout is still non-physical: forecast skill is lost after a median of 24 steps (0.65 Lyapunov times), peak values at step 500 are about 22 against a data maximum of about 3.6, and low-wavenumber energy is about 29 times too high late in the rollout (`results/review/rollout_diagnostics.json`). The penalty hypothesis is **not supported** under the rule: at weight 1 (about 1–2 % of the summed loss) and one seed it did not reduce rollout growth, and its one-step error matched the unpenalised run (0.0054 vs 0.0052). That it makes stability worse is not shown: the 3.5-fold difference is between two exponentially growing rollouts. With both changes the Koopman matrix is almost norm-preserving (spectral radius 1.02) while the full one-step map still amplifies (Jacobian spectral radius 1.11–1.28), because the penalty does not constrain the encoder and decoder. None of this changes a claim outcome: the prior comparisons were run in the undertrained regime, and whether a prior helps a well-trained forecaster is still untested.
- Figure: [`results/e1_gap_error_growth.png`](results/e1_gap_error_growth.png).

**Sweep S2** (`e1_gap_diag_20261109-103509`) is **exploratory: one seed per run, undertrained forecasters, read on the reused test split, prior arms not paired in data order with the reference**. Each run changes one thing from S1. The S1 A0 seed-0 reference is 9.37. Values are `mse_first_k` from each run's `metrics.json`. "Paper-text loss" below means the soft-histogram approximation (`prior_variant = "fixed"`).

| Run | Test field MSE, first 100 steps |
|---|---|
| D1: no prior, 100 epochs | 5.50 |
| D2: QCBM prior, paper-text loss, λ = 10³ | 21.0 |
| D3: QCBM prior, paper-text loss, λ = 10⁴ | 4.7 × 10⁶ (diverges) |
| D4: all-data histogram, paper-text loss, λ = 10⁴ | **3.61** |

- A larger budget helps but does not stabilise the model.
- With the soft-histogram coupling, the outcome depends strongly on the prior: the histogram of all training values (0 trainable parameters) gave the lowest field MSE in this reproduction, and the QCBM prior made rollouts worse. One seed each; not evidence of a prior benefit.
- A possible mechanism, not tested: the QCBM's value distribution is about 20 % too wide and puts about 70× too much mass at |u| > 3, so matching it would push the predicted amplitudes outward.
- "Diverges" here means the rollout amplitude grows without bound (field MSE above 10⁶). The values stay finite, so the runs' non-finite-rollout counter is 0.
- Figure: [`results/e1_s2_error_growth.png`](results/e1_s2_error_growth.png). The companion file [`results/e1_s2_gap_diagnostics.json`](results/e1_s2_gap_diagnostics.json) holds per-step error curves recomputed by `utils/diagnose_e1_gap.py` on the first 10 test trajectories instead of all 30; its 100-step means (5.45, 19.96, 5.8 × 10⁶, 3.96; A0 9.10) differ somewhat from the table and are not the source of the table.

## Prior coupling: released code vs paper text

**Released term (V-code, `lib/prior_losses.py`, a line-by-line port of `script/train_q_KS.py:199–246`).** For a batch X of B = 400 states on N = 512 grid points, roll out û⁽ˢ⁾ for s = 1…10 and flatten to M = 204,800 positions n = b·N + x. Then

- π⁽ˢ⁾ₙ = softmax(|û⁽ˢ⁾ₙ| / T) over all M positions (T = 1; the sign of u is discarded);
- qⱼ = mean over the 10 steps of the mean of π over positions [1600 j, 1600 j + 1600), j = 0…127 (each chunk is about 3.1 batch rows; ε = 10⁻⁸ smoothing, renormalised);
- pⱼ = the prior over 1,024 bins of signed u on [min, max] of the training values, coarsened to 128 bins;
- KL = `F.kl_div(log q, p, "batchmean")` = (1/128) Σⱼ pⱼ log(pⱼ / qⱼ), i.e. KL(p‖q)/128, the reverse of the paper's D_KL(q̂‖p);
- "MMD" = ‖q − p‖₂, an unsquared Euclidean distance with no kernel; loss weight 1,000 on each.

So chunk j of batch rows and grid positions is paired with value bin j. What this does and does not imply:

- *Differs from value matching* (exact, from the code): q depends on row order and on |u| only, not on the multiset of predicted values.
- *Depends on the prior* (exact): KL is affine in p; losses and gradients change with p.
- *Carries the prior's shape* — no, in expectation. For a uniformly shuffled loader and a model that acts on each row independently (verified: permuting input rows permutes outputs exactly), the joint law of (q₀ … q₁₂₇) is invariant under j → j + 8. Hence **(exact, KL term)** the gradient averaged over minibatch order depends on p only through the 8 aliased sums P_r = Σ_{j ≡ r mod 8} pⱼ, and any component of p with zero aliased sums contributes zero expected gradient. Smooth priors have P_r ≈ 1/8 (max deviation ≤ 2.5 × 10⁻⁴ for the test priors below and the data histogram; 9 × 10⁻³ for the jagged QCBM prior). **(Approximate, distance term)** its gradient is Σⱼ (qⱼ − pⱼ) ∇qⱼ / ‖q − p‖; since Σⱼ ∇qⱼ = 0, the p-weighted part has zero expectation up to the same aliasing, leaving a p-independent direction scaled by 1/‖q − p‖. This step treats ‖q − p‖ as constant across orders; it changed by 5 % under one permutation.

Measurements (`utils/review_prior_coupling.py`, `results/review/prior_coupling.json`; float64, fixed weights and examples, one validation batch, priors on the same 1,024 training bins: Gaussians shifted to ±2, broad, bimodal, narrow, the data histogram, uniform):

| Check | Released (`code`) | Soft histogram (`fixed`) |
|---|---|---|
| Loss and gradient under a row permutation of the batch | change (gradient cosine 0.30–0.57); identical once the output permutation is undone | invariant (relative 10⁻¹⁵) |
| λ-weighted prior gradient / data gradient (U1; A1 checkpoint) | 0.022–0.037; 0.016–0.026 | 0.04–0.74; 0.05–0.48 |
| Direction of the prior gradient | shape-specific part (prior minus uniform), averaged over 16 matched row orders: cosine +0.98 between left- and right-shifted priors, ≥ 0.977 for every pair of shapes | single batch, full prior gradient: opposing targets give opposing gradients (broad vs narrow −0.88, bimodal vs narrow −0.92) |
| Small plain gradient step (norm 10⁻³), 10-step validation rollouts | mean shift ≤ 8 × 10⁻⁵, same sign for left and right targets; KL to target rises for 3 of 6 targets | mean −4.6 × 10⁻³ / +4.7 × 10⁻³ for left / right; sd up for broad, down for narrow; KL to target falls for all 6 |

The random-direction control (same step norm) moves the same statistics by at most 8.2 × 10⁻⁶. These are gradient-level checks at one checkpoint with plain gradient steps, not training under Adam.

**Soft-histogram variant (V-fixed), as specified here.** Paper text (arXiv v5 source, Methods and Algorithm 1; Appendix A4): L_KL = D_KL(q̂ ‖ p_θ), with q̂ "the empirical distribution of predicted states", L_MMD = ‖E_q̂[φ] − E_p[φ]‖²_ℋ. A hard histogram carries no gradient (`torch.histc` output has no `grad_fn`), so this reproduction specifies: signed values (the paper's Methods also say "velocity magnitudes"); all values of the 10-step rollout of the batch, pooled; softmax assignment to the 128 coarse bin centres with a Gaussian of bandwidth 1 bin (0.066); ε = 10⁻⁸ in q̂ and p; KL(q̂‖p); MMD² = (q̂ − p)ᵀ G (q̂ − p) with a Gaussian kernel of bandwidth 2 bins on the centres; in the S2 runs a random subsample of 131,072 of 2,048,000 values per batch. Bin edges span the training minimum and maximum (−4.148 to 4.318); a value outside is softly assigned to the edge bins and its gradient decays with distance (about 12 times smaller 4 bins out, 470 times smaller 8 bins out). In the 10-step rollouts the loss sees, no U1 value fell outside.

**Verdict.**
- Claim C1 (the Q-Prior improves statistical fidelity) is **unresolved**: not reproduced at reduced scope, where the forecasters are undertrained, the released coupling does not carry the prior's shape and the soft-histogram coupling was run on one seed only. The paper's full budget was not run.
- Claim C4 (the benefit is specific to the quantum prior) is **unsupported at the prior-fit level on KS**; a quantum-specific *forecasting* advantage is **unresolved**. See Fair Baselines.

## Fair Baselines

All values are **`partial` · `reduced-scope`** (E1 only, 3 seeds unless stated) and locally executed. The plan, matching rules and decision rule were fixed before the runs.

**What is compared, and why.**

| Paper claim | Advantage axis | Paper's baseline | Assessment | Control used here |
|---|---|---|---|---|
| C1: the Q-Prior improves long-horizon statistics | statistical fidelity at equal forecaster and budget | same forecaster without the prior | fair once trained under the same budget; reproduced (A0) | A0, reused |
| C4: the benefit is specific to the *quantum* prior | compactness: fidelity at equal prior parameter count | VAE priors, on channel flow only | missing for KS: no comparison with a classical generator of equal size fitted to the same target, nor with the data's own histogram | **A3 Gaussian mixture (240 parameters, same 5,000-sample target)**; A2 histogram of all training values (0 trainable parameters, about 40,000 times more values than the generators' target, heavily correlated); A5 uniform |
| C5: memory advantage | storage | the raw dataset | unfair: the prior replaces a 1,024-bin statistic, not the dataset | storage of the same statistic |

Matching: identical data, split, forecaster, 30 epochs, optimiser, loss, prior weight (released λ = 1,000, not tuned for any arm) and seeds. The mixture is fitted to the same 5,000-sample histogram with the same squared-L2 loss, Adam settings and 500 steps as the QCBM, with the same 240 trainable parameters. Not matched: the mixture's means are initialised at quantiles of the target (a data-informed start the QCBM does not get), its inductive bias suits a smooth one-dimensional distribution, and its parameters move in value units rather than radians. The exact-histogram arm A2 is **not** the generators' fit target: it uses all training values, so A2 against a generator mixes the effect of the generator with about 40,000 times more values. Those values are strongly correlated in space and time, and every forecaster already trains on them, so A2 adds no data beyond the training split.

**Prior fit quality** (no forecaster; 3 seeds; [`results/e1_prior_fit_study.md`](results/e1_prior_fit_study.md)). JS divergence to the test histogram, lower is better:

| Generator | Parameters | Fit lr 0.002 (used in forecaster runs) | Fit lr 0.01 (selected on training data) | Fit time (CPU) |
|---|---|---|---|---|
| QCBM | 240 | 0.0625 | 0.0544 | about 10 s |
| Photonic (MerLin adaptation) | 156 | 0.0777 | 0.0585 | about 5 s |
| Gaussian mixture | 240 | 0.0018 | 0.0037 | 0.3 s |
| Gaussian mixture | 156 | 0.0013 | 0.0018 | 0.3 s |
| The 5,000-sample fit target itself | — | 0.020 | 0.020 | — |

At equal parameter count the classical mixture is 15 to 34 times closer to the data than the QCBM, and 16 to 60 times closer than the photonic prior (43–60 times at the fit learning rate 0.002 used in the forecaster runs). It is even closer to the test histogram than the noisy 5,000-sample target it was fitted to, because it smooths. Caveats:
- **Data-informed start.** The mixture's means start at quantiles of the target; before any training it already scores 0.0068. Refitted from data-free starts (means drawn from N(0, 1)) it still reaches 0.0016–0.0018 (seed 0), so the gap does not depend on the start; from one poor start (means uniform over the bin range) it reaches 0.013 at learning rate 0.002 and 0.0028 at 0.01. Because of the data-informed start, the fit times are not a fair speed comparison.
- **Inductive bias.** The mixture works on the value axis, where a smooth one-dimensional distribution is easy to fit; the Born machines assign outcomes to bins in an arbitrary order. The result says nothing about high-dimensional targets.
- **Nominal parameter counts.** At initialisation the QCBM's outcome probabilities have derivative rank 205 of its 240 parameters; the photonic prior's have rank 88 of its 156 phases, and 10 of those phases have exactly zero gradient at three random initialisations (`results/review/effective_rank.json`). The 156-parameter mixture is matched to the nominal count.

**Forecast, released loss** (test field MSE over the first 100 steps, mean ± sd over seeds; [`results/e1_fair_comparison.md`](results/e1_fair_comparison.md)). Read this table with the undertraining finding above: every arm is about 5 times worse than predicting zero (1.78), so these numbers compare how fast undertrained forecasters blow up. They are reported for completeness and are **not** used as evidence for or against C4.

| System | Role | Prior parameters | Field MSE | Log-spectrum MSE | Train time per run (Apple `mps`) |
|---|---|---|---|---|---|
| A0 no prior | paper's baseline | 0 | 9.04 ± 1.37 | 81.6 ± 11.5 | 7 min |
| A1 QCBM prior | paper's method | 240 | 10.30 ± 2.26 | 87.8 ± 17.6 | 43 min |
| A1P photonic prior | MerLin adaptation (simulated) | 156 | 9.57 ± 1.58 | 108.8 ± 35.3 | 40 min (2 valid runs: 38 and 42 min) |
| A2 all-data histogram | classical control (not the generators' fit target) | 0 trainable, 1,024 stored | 8.25 ± 0.92 | 84.7 ± 12.4 | 44 min |
| A3 Gaussian mixture | classical control, equal size | 240 | 8.81 ± 1.41 | 91.5 ± 16.7 | 43 min |
| A5 uniform | negative control | 0 | 9.60 ± 2.12 | 84.7 ± 18.2 | 57 min |

- Paired by seed (identical initialisation; the no-prior arm A0 saw a different minibatch order from the prior arms, so differences against A0 are not order-paired), the QCBM minus the mixture is +1.49 ± 1.03 (all 3 seeds favour the mixture, but the 2 sd threshold is not met: **no clear separation**). QCBM minus histogram: +2.05 ± 1.35, no clear separation. QCBM minus uniform: +0.70 ± 0.23, the QCBM is separably worse.
- No prior, quantum, photonic or classical, separates from the no-prior model. No winner is named on this metric.
- The photonic prior against the 240-parameter mixture (+0.77 ± 1.41, no clear separation) is only partially commensurable: the mixture has 54 % more parameters.
- Every prior arm costs 6 to 8 times the no-prior arm (uniform 8.2, the others 6.2–6.4), because of the prior loss term, not the generator. Differences in time between prior arms are machine-load noise; no speed claim is made. The generated table's photonic mean (2,996 s) includes the invalid seed-0 time; the 40 min here excludes it.
- The photonic arm's log-spectrum mean (108.8) is driven by seed 2 (144.5), whose rollout amplitude grows much further than the others (full-horizon MSE 1.9 × 10¹⁰).

**Forecast, soft-histogram approximation of the paper-text loss at prior weight 10⁴** (seed 0 only, **exploratory**):

| Prior | Parameters | Field MSE, first 100 steps |
|---|---|---|
| QCBM | 240 | 4.7 × 10⁶ (diverges) |
| Photonic (MerLin adaptation) | 156 | 1.4 × 10¹⁰ (diverges) |
| Gaussian mixture | 240 | 2.99 |
| All-data histogram | 0 trainable | 3.61 |

**Storage** (float32). The prior is fitted on 197 million values (787 MB). QCBM and mixture: 240 numbers, 960 bytes. Histogram of all training values: 1,024 numbers, 4,096 bytes. The QCBM is 4.3 times smaller than the histogram, and so is the mixture, which fits the statistic far better.

![E1 fair comparison](results/e1_fair_comparison.png)

**Claim outcomes.**

| Claim | Outcome | Reason |
|---|---|---|
| C1 (prior improves fidelity) | `UNRESOLVED` | No separation from the no-prior model at reduced scope, where the forecasters are undertrained (one-step error under 40 % below persistence) and unstable in rollout. The 3-seed evidence uses the released coupling, which does not carry the prior's shape; the soft-histogram coupling was run on one seed. Data order was not paired with A0, and the test split was reused for development. This is a limitation of this experiment, not evidence against the paper. The paper's budget (about 190 h per run) was not run. |
| C4 (benefit is quantum-specific) | `UNSUPPORTED` at prior-fit level on KS; forecasting advantage `UNRESOLVED` | Rests on the prior-level comparison: a classical generator of equal nominal size, fitted to the same 5,000 samples with the same loss and budget, matches the target distribution 15–34 times more closely, also from data-free starts. Caveats: one-dimensional target that suits a mixture; arbitrary outcome-to-bin order for the circuits. The forecast comparisons (3 seeds, released loss; 1 seed, paper-text loss) involve undertrained forecasters and are not used as evidence. The paper's VAE comparison on channel flow was not run and stays untested. |
| C5 (memory advantage) | `PARTIALLY_SUPPORTED` | The ratio to the raw data is real arithmetic. It is not an advantage over classical storage of the same statistic. |

No quantum or photonic advantage is claimed by this reproduction, and **successful reproduction of practical quantum advantage is not established**.

## Photonic Assessment and MerLin Extension

**Status: `MERLIN_IMPLEMENTATION`, reduced-scope validation (E1 only), simulation only.** This is an adaptation, not part of the paper's method.

- **Role preserved.** The paper's only quantum component is the offline prior generator: an input-free Born machine whose distribution over 1,024 field-value bins is a target in the classical forecaster's loss. The adaptation replaces that generator and leaves the forecaster, data, loss, seeds and metrics unchanged.
- **Mapping.** A MerLin `QuantumLayer` with no input: 5 photons in 13 modes, one trainable entangling mesh (156 phases, against the QCBM's 240; 10 of the 156 have exactly zero gradient at three random initialisations, and the derivative rank is 88). Its 1,287 collision-free detection patterns are pooled into the 1,024 bins by a fixed contiguous map. It is fitted like the QCBM: same 5,000-sample histogram, squared-L2 loss, Adam with learning rate 0.002, 500 steps. Code: `lib/prior_merlin.py`; config: `configs/e1_ks_merlin.json`.
- **Rejected alternatives.** A dual-rail 10-qubit emulation (20 modes, 10 photons, postselected) is a gate-level copy with no added value. Photon-number-resolving detection departs from the default without a reason from the paper. A photonic forecaster would test a different claim.
- **Assumptions.** Indistinguishable photons, no loss, no detector noise, exact probabilities (no shots).

Results (`partial` · `reduced-scope`; 3 seeds paired with sweep S1). The plan and its tolerances were fixed before the runs.

| Check | Photonic prior (A1P) | QCBM prior (A1) | Outcome |
|---|---|---|---|
| Prior fit: JS divergence to the test histogram, seeds 0 / 1 / 2 | 0.074 / 0.092 / 0.067 | 0.063 / 0.062 / 0.063 | within the predeclared 2× tolerance for every seed (checked against the test histogram; train and test histograms are nearly identical, so the outcome is the same against train) |
| Test field MSE, first 100 steps (mean ± sd over seeds) | 9.57 ± 1.58 | 10.30 ± 2.26 | paired difference −0.73 ± 1.40: no clear separation |
| Same metric against no prior (A0: 9.04 ± 1.37) | +0.54 ± 0.95 | +1.27 ± 2.30 | no clear separation |
| Soft-histogram loss, λ = 10⁴, seed 0 (exploratory) | 1.4 × 10¹⁰ | 4.7 × 10⁶ | both diverge; the all-data histogram gives 3.61 |

- The photonic prior's fitted distribution resembles the QCBM's: both are too wide (JS to the test histogram 0.074 vs 0.063, seed 0). Neither separates from no prior, which is expected for any prior under the released coupling, so this does not show comparable usefulness. On one seed both destabilise the forecaster when the soft-histogram term is strong.
- Both generators learn a distribution that is too wide (per-seed sd 1.59–1.63 for the QCBM and 1.60–1.77 for the photonic prior at the fit learning rate 0.002 used in these runs, against 1.32 in the data) with 6–10 % of the mass beyond |u| = 3 (0.1 % in the data).
- Of 24 paired comparisons on secondary metrics, one separates: the autocorrelation error is worse than with the uniform prior. With 3 seeds this is not treated as a finding.
- Full tables: [`results/e1_merlin_table.md`](results/e1_merlin_table.md). Data: [`results/e1_merlin_summary.json`](results/e1_merlin_summary.json).

## Hardware-Aware Settings

These settings apply to every executed MerLin run (A1P seeds 0–2 and the paper-text-loss run at seed 0). All are exact simulations; nothing ran on a QPU.

| Field | Value |
|---|---|
| Computation space | `UNBUNCHED` |
| Detector model | threshold |
| Photon number | 5 |
| Number of modes | 13 |
| Input state | [1,0,0,1,0,0,1,0,0,1,0,0,1] |
| Encoding | none (input-free generator) |
| Measurement strategy | `MeasurementStrategy.probs(computation_space=UNBUNCHED)`, outcomes pooled to 1,024 bins |
| Postselection | none beyond the collision-free (5-click) patterns on which `UNBUNCHED` probabilities are normalised |
| Simulator / QPU | MerLin 0.4.1 exact simulation (CPU); no QPU |
| Shot count | n/a (exact probabilities) |
| Wall-clock time | prior fit 6–12 s inside the runs (about 5 s standalone on an idle CPU); full run 38 and 42 min of training for the two valid A1P runs, 59 min for the paper-text-loss run. The seed-0 A1P wall clock is invalid: the machine was suspended mid-run. |
| Seeds | 0, 1, 2 (A1P); 0 (paper-text loss) |

## Limitations

- **Scope.** Only E1 (KS) was run, at a reduced budget: 25 % of the trajectories, 30 epochs, a forecaster 18 times smaller than the released one. At this budget every model, including the no-prior baseline, is autoregressively unstable, so the runs do not test the paper's claim as stated. The paper-accurate setting needs about 190 h per run and was not run.
- **Statistics.** 3 seeds for the main arms and 1 seed for every paper-text-loss run. The paper reports a single unseeded run with no stated error-bar protocol, so its percentages are compared for direction only.
- **Prior coupling.** The released prior loss (V-code) does not implement value-distribution matching (see "Prior coupling"). The 3-seed evidence uses it, so it cannot test whether a prior helps. The soft-histogram variant (V-fixed) is this reproduction's approximation of the paper text; its stronger effects rest on one seed per arm.
- **Test split reused.** The 30 test trajectories informed development decisions; all forecast numbers are exploratory. A sealed test set needs new trajectories (900 upstream trajectories are not downloaded).
- **Data order not paired with the no-prior arm.** In every stored run, prior arms saw a different minibatch order from the no-prior arm of the same seed. Affected comparisons: A1, A2, A5 (S1), A3 (mixture sweep) and A1P (photonic sweeps) against A0; D2, D3, D4, DG3 and DP3 against the S1 A0 and D1 references. Comparisons between prior arms, and between no-prior runs (A0, D1, U1–U3), are paired. Fixed for future runs (`training.reachability_advances_loader = false`); stored results were not rerun or rewritten.
- **Experimental unit.** Uncertainty across trained models (seeds) is what matters for "training with this prior helps"; the 30 test initial conditions are repeated measurements of each model.
- **Prior weight.** λ was not tuned for any arm.
- **Fair comparison.** KS only. The paper's VAE prior was not run. The Gaussian mixture has an inductive bias suited to a one-dimensional value distribution, which the Born machines lack; the result says nothing about high-dimensional targets.
- **Photonic adaptation.** E1 only, exact noiseless simulation. Finite shots, loss, hardware execution and other mode or photon counts were not studied. Its outcome-to-bin pooling order is arbitrary.
- **Not run.** E2 (Kolmogorov flow), E3 (channel flow), E4 (neural operators and VAE), the KF and TCF parts of E5, and E6 (Q-Prior training studies). The hardware parts need a QPU. The authors' TCF training file is truncated upstream.
- **Undertrained forecasters.** See "Why the gap". Checked on 2026-12-08 with one seed ("Why the gap"): a longer, slower schedule removes most of the amplitude growth but the rollouts remain non-physical, and the paper's unitarity penalty at weight 1 does not help on one seed (the penalty is stated in the paper; the released code contains only a commented-out, one-sided contractive eigenvalue loss). No prior arm was rerun at the better schedule.
- **Code state not recorded.** Every run records commit `bd09765` with a dirty tree, which belongs to other work; this paper's folder was untracked throughout. File times show that `lib/prior_losses.py` and `configs/defaults.json` changed on 2026-11-06, after sweep S1, and `lib/priors.py` and `lib/prior_merlin.py` on 2026-11-10, before the photonic and mixture sweeps. The changes are believed to affect only the paper-text loss and the photonic option, which S1's arms do not use, but this cannot be shown from recorded hashes. Rerunning the no-prior seed-0 run with the code of that time reproduced its test field MSE (9.367809440082953) and best validation loss exactly; weights were not compared and no prior arm was rerun. A current-state snapshot (`results/provenance/`) records full SHA-256 hashes of every source and config file, the data files and the stored checkpoints; it is evidence about today's files, not about the code that ran historically. Run artifacts also record the absolute local data path; they were not rewritten.
- **Independent review (2026-12-08).** Four reviewers, each without access to this README or the log, checked the port against the authors' code, the circuit and prior fits, the evaluation and all stored numbers, and 16 statements about the paper and the released code. Every stored number and verdict was reproduced from the raw run files, and the circuit matched an independent simulator to 2e-16. Their findings are the undertraining, the all-data histogram control, the mixture's data-informed start, the photonic effective parameters, the unrecorded code state and several wording corrections, all reflected in this README.
- **Challenge review (2026-12-09).** A second review re-derived the released prior coupling (above), added the shaped-prior, permutation and directional checks, found the unpaired data order and the reuse of the test split, and corrected several statements (the photonic zero-gradient count, the "40,000 times more data" wording, the description of the released unitarity code, the scope of the bit-identical rerun). Its scripts are `utils/review_*.py`; outputs and checkpoint references are in `results/review/`.
- **Timing.** The first photonic run's wall clock is invalid (the machine was suspended), and other jobs slowed some runs; no speed comparison between prior arms is made.

## Notebook

[`notebook.ipynb`](notebook.ipynb) presents the reproduction as an argument: the claim, the data and protocol, known-answer checks, live prior fits at full size for the quantum, photonic and classical generators, a small live forecaster run, the stored 3-seed results with the decision rule applied, and a claim-by-claim conclusion. It runs top to bottom on a CPU in about 1.5–4 minutes, depending on machine load, and needs the KS data file.

```bash
cd papers/QIML_spatiotemporal_chaos
jupyter notebook notebook.ipynb
```

## Tests

```bash
cd papers/QIML_spatiotemporal_chaos
pytest -q   # 35 tests, about 25 s
```

The tests cover CLI wiring and config mapping, the data split (trajectory-disjoint and seeded) and batch alignment, the QCBM simulator (statevector against a dense construction, basis ordering, fit convergence), the released architecture's parameter count, both prior-loss variants (the prior terms reach the forecaster's parameters unless the detach option is set), the photonic prior (collision-free outcome space, pooling, local seeding, gradients), the fair baseline (240-parameter match, config parity with the QCBM arm, sweep plans), the undertraining-check configs (each changes only its intended keys), data-order pairing (with all prior weights at 0, a prior arm gives bit-identical weights to the no-prior arm; the historical behaviour stays available behind a flag) and a tiny end-to-end run through the shared runtime.

## Citation and License

```bibtex
@article{wang2026qiml,
  title   = {Quantum-informed machine learning for predicting spatiotemporal chaos with practical quantum advantage},
  author  = {Wang, Maida and Xue, Xiao and Gao, Mingyang and Coveney, Peter V.},
  journal = {Science Advances},
  volume  = {12},
  number  = {16},
  pages   = {eaec5049},
  year    = {2026},
  doi     = {10.1126/sciadv.aec5049}
}
```

The reproduction code follows this repository's licence (see the root `LICENSE`). The original code and data are MIT-licensed by their authors; none of the original code is redistributed here.
