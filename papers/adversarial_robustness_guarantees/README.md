# Adversarial Robustness Guarantees for Quantum Classifiers - Reproduction

Status: Phase 03 (experiments) audited; Phase 04 (MerLin photonic
adaptation) complete pending audit. All experiments E1-E10 ran at paper
settings (E7-E10 on a remote NVIDIA L4). Fig. 2a-2c and the analytic claims
are reproduced; Fig. 2d is reproduced only partially, under stated
assumptions (Haar-random classifier start, success read as flip
probability). The MerLin adaptation (E11-E13, status
PARTIAL_MERLIN_TRANSLATION) finds that the robustness mechanism does not
carry over to passive linear optics. Planning and progress are tracked in
[`LOG.md`](LOG.md).

## Reference and Attribution

- Paper: Adversarial robustness guarantees for quantum classifiers
- Authors: Neil Dowling, Maxwell T. West, Angus Southwell, Azar C. Nakhl,
  Martin Sevior, Muhammad Usman, Kavan Modi
- Venue: npj Quantum Information 12, 16 (2026)
- DOI: [10.1038/s41534-025-01129-3](https://doi.org/10.1038/s41534-025-01129-3)
  (open access: <https://www.nature.com/articles/s41534-025-01129-3>)
- arXiv preprint: [arXiv:2405.10360](https://arxiv.org/abs/2405.10360)
- Original repository: none public; code and data are available from the
  authors on request.
- License and attribution notes: the article is open access; check the
  article's license statement in Phase 01. All code in this folder is written
  for this reproduction and cites the paper above.

## Original Paper

The paper asks whether quantum classifiers come with *provable* protection
against adversaries who can only tamper with the classical input vector `x`
before it is encoded. A classifier encodes `x` (amplitude, angle or dense
angle encoding), applies a trained circuit `U` and predicts the sign of
`y(x) = <psi(x)| U^dag Z U |psi(x)>`. The main results (Table 1):

- **Weak attacks (Thm. 1):** every state within 1-norm distance `|y(x)|` of
  `psi(x)` gets the same label, also for noisy (CPTP) classifiers. Angle and
  dense encodings amplify a per-feature change `eps` to about `sqrt(N) eps`;
  amplitude encoding does not (Eqs. 8-10).
- **Local attacks (Thm. 2):** for 2-design inputs, the chance that a local
  attack changes `y` by `delta` is bounded by an OTOC; non-scrambling circuits
  resist local attacks.
- **Universal attacks (Thm. 3, Cor. 4):** a single product of local unitaries
  can only approximate the perfect universal attack `W_univ` when the circuit's
  local-operator entanglement (LOE) is low. Clifford circuits (zero LOE) always
  admit one; chaotic circuits (linearly growing LOE) do not.
- **Numerics (Fig. 2):** LOE growth of a hardware-efficient ansatz, success
  of approximate universal attacks vs distance, and optimised product-unitary
  adversaries losing power with depth on random circuits and on an MNIST 0/1
  classifier, n = 6-12 qubits.

The paper is mostly analytic; Fig. 2 is its only numerical evidence. Code and
data are "available on request" and were not used.

## Reproduction Scope (including Updates and Deviations)

Planned experiments (full inventory and claim mapping in `LOG.md`):

| ID | Paper item | Config |
|---|---|---|
| E1 | Thm. 1 bound check (new numerical evidence) | `configs/e1_theorem1.json` |
| E2 | Encoding sensitivity, Eqs. 8-10, 64 | `configs/e2_encodings.json` |
| E3 | Margins of a trained classifier vs Haar states | part of E10 metrics |
| E4 | Thm. 2 OTOC bound check | `configs/e4_theorem2.json` |
| E5 | Thm. 3 LOE bounds on the product-unitary distance | `configs/e5_theorem3.json` |
| E6 | Cor. 4 Clifford universal spoof search | `configs/e6_clifford.json` |
| E7 | Fig. 2a LOE vs depth (plus Clifford control) | `configs/e7_loe_original.json`, `configs/e7_loe_clifford.json` |
| E8 | Fig. 2b approximate universal attack, Eq. 22 | `configs/e8_approx_attack_original.json` |
| E9 | Fig. 2c product adversary vs random brickwork | `configs/e9_adversary_original.json` |
| E10 | Fig. 2d MNIST 0/1 classifier attack and classical baseline | `configs/e10_mnist_original.json`, `configs/e10_mnist_classical.json` |
| E11 | MerLin adaptation of Fig. 2c: product adversaries vs random passive meshes | `configs/e11_photonic_random_mesh_merlin.json` |
| E12 | MerLin adaptation of Fig. 2d: trained passive-mesh MNIST 0/1 classifier | `configs/e12_photonic_mnist_merlin.json` |
| E13 | Photonic analogue of Fig. 2a: LOE of the photonic universal attack | `configs/e13_photonic_loe_merlin.json` |

E11-E13 are a photonic *adaptation* (Phase 04), not part of the
reproduction; see "Photonic adaptation (MerLin)" under Results.

Deviations and interpretation choices (details in `LOG.md`):

- Exact statevector simulation in PyTorch at n <= 12 instead of the paper's
  quimb MPS simulator (same model, no truncation).
- Gradients by autograd. The product adversary uses a custom backward pass
  through the fixed classifier circuit (no per-gate activations stored),
  tested against plain autograd.
- Unstated details filled by documented assumptions: HEA rotations `Rz Rx Rz`
  with uniform angles; `k = 1` measured qubit; Haar SU(4) brickwork gates;
  flip target is the model's own clean label; Fig. 2b uses HEA at 2n layers
  and Haar states; Fig. 2d classifier is a trainable brickwork of general
  two-qubit unitaries trained with the Eq. 6 loss; PCA features scaled to
  `[0, pi]`.
- Added controls not in the paper: Clifford circuits (zero LOE) and a
  parameter-matched classical classifier attacked under the same budget.
- The adversary learning rate is not stated in the paper; 0.05 was selected
  by a predeclared grid {1e-3, 1e-2, 5e-2} at n = 8 (sweep `e9_lr_grid`).
- Fig. 2b: each of the 5 attacks per circuit draws one random Pauli string
  and is evaluated at every distance (the paper does not say whether strings
  are redrawn per distance); this makes the scan cheap (five circuit passes
  per attack) and is exact.
- Precision: complex128 everywhere. The E7 code accepts `--dtype float32`
  (complex64, checked to change the LOE by at most 3e-4 bits) but the
  reported E7 runs are complex128.
- Hardware: E7-E10 ran on one remote NVIDIA L4 (`--device cuda:0`); circuits
  and data are sampled on the CPU from the seeded generators and then moved,
  so a seed gives the same circuits on CPU and GPU (CPU/GPU parity tested to
  1e-10; E7 CPU and GPU runs agree to 1e-12 bits).

Related work in this repository: `papers/quantum_adversarial_ml` reproduces
Lu, Duan and Deng (2020, arXiv:2001.00030), which demonstrates the
*vulnerability* of quantum classifiers to gradient attacks. This paper is
about robustness *guarantees*; no code was reused, only the MNIST context.

## Install and How to Run

```bash
python -m venv .smoke_envs/adversarial_robustness_guarantees
.smoke_envs/adversarial_robustness_guarantees/bin/pip install -r papers/adversarial_robustness_guarantees/requirements.txt
```

Smoke commands (seconds each):

```bash
# From the repository root
python implementation.py --paper adversarial_robustness_guarantees --help
python implementation.py --paper adversarial_robustness_guarantees --config configs/defaults.json
python implementation.py --paper adversarial_robustness_guarantees --config configs/e10_mnist_reduced.json

# From inside papers/adversarial_robustness_guarantees
python ../../implementation.py --config configs/defaults.json
```

Paper-setting single runs (one per qubit count):

```bash
python implementation.py --paper adversarial_robustness_guarantees --config configs/e7_loe_original.json --n-qubits 8
python implementation.py --paper adversarial_robustness_guarantees --config configs/e8_approx_attack_original.json --n-qubits 8 --depth 16
python implementation.py --paper adversarial_robustness_guarantees --config configs/e9_adversary_original.json --n-qubits 8
python implementation.py --paper adversarial_robustness_guarantees --config configs/e10_mnist_original.json --n-qubits 8
```

The reported results come from sweeps run by the coordinator
`utils/run_sweep.py`, one spec per sweep in `configs/sweeps/` (append
`--device cuda:0` per run on a GPU, as the `*_gpu` specs do):

```bash
cd papers/adversarial_robustness_guarantees
python utils/run_sweep.py configs/sweeps/green_theorem_checks.json   # E1-E6, minutes
python utils/run_sweep.py configs/sweeps/e6_spoof_failure_rate.json  # E6 rate, minutes
python utils/run_sweep.py configs/sweeps/e7_loe_hea_gpu.json         # Fig. 2a, 35 min on an L4
python utils/run_sweep.py configs/sweeps/e8_approx_attack.json       # Fig. 2b, 3.4 h on an L4
python utils/run_sweep.py configs/sweeps/e9_lr_grid.json             # adversary lr grid, 30 min CPU
python utils/run_sweep.py configs/sweeps/e9_adversary_gpu.json       # Fig. 2c, about 1-2 days on an L4
python utils/run_sweep.py configs/sweeps/e10_mnist_gpu.json          # Fig. 2d, about 1 day on an L4
# Fig. 2d gap diagnosis (one change at a time, pre-registered in LOG.md)
python utils/run_sweep.py configs/sweeps/e10_haar_init_n6.json        # Haar-random start, n = 6, minutes on CPU
python utils/run_sweep.py configs/sweeps/e10_haar_init_gpu.json       # Haar-random start, n = 8-12, 5 h on an L4
python utils/run_sweep.py configs/sweeps/e10_feature_mapping_n6.json  # PCA scaling / qubit placement, n = 6, minutes on CPU
python utils/run_sweep.py configs/sweeps/e10_adversary_budget_n6.json # adversary budget and success readings, n = 6, minutes on CPU
# Phase 04 MerLin adaptation (E11-E13), 2.6 h on an L4
python utils/run_sweep.py configs/sweeps/photonic_merlin_gpu.json
```

MerLin adaptation smoke runs (seconds each, from the repository root):

```bash
python implementation.py --paper adversarial_robustness_guarantees --config configs/e11_photonic_random_mesh_reduced_merlin.json
python implementation.py --paper adversarial_robustness_guarantees --config configs/e12_photonic_mnist_reduced_merlin.json
python implementation.py --paper adversarial_robustness_guarantees --config configs/e13_photonic_loe_reduced_merlin.json
```

Sweeps write `outdir/sweeps/<sweep_id>_<stamp>/` with `sweep.log`,
`sweep_status.json`, `summary.json` and one run directory per planned run.
Figures are regenerated from a sweep directory with `utils/plot_fig2a_loe.py`,
`utils/plot_fig2b_approximate_attack.py`, `utils/plot_fig2c_product_adversary.py`,
`utils/plot_fig2d_mnist.py` and `utils/plot_theorem_checks.py`
(`--sweep-dir <dir> --scope <label>`), and the MerLin figure with
`utils/plot_photonic_merlin.py --sweep-dir <photonic sweep>
--qubit-e9-sweep-dir <E9 sweep> --scope <label>`; they write to the sweep
folder and to `results/`.

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `run.log`,
`run_status.json`, `config_snapshot.json`, `metrics.json` and, for curve
experiments, a `.npz` of per-circuit arrays.

## Configuration

- `configs/defaults.json`: lightweight default (a tiny E9 run); also sets
  `data_root` to the repository-level `data/`.
- `configs/e*_original.json`: paper settings; `configs/e*_reduced.json`:
  smoke or profiling settings; `configs/e7_loe_clifford.json` and
  `configs/e10_mnist_classical.json`: controls and the fair classical baseline.
- `cli.json` is the authoritative paper-specific CLI schema: `--n-qubits`,
  `--depth`, `--epochs`, `--lr`, `--adversary-lr`. Global flags (`--config`,
  `--outdir`, `--seed`, `--dtype`, `--device`, `--log-level`, `--data-root`)
  are injected by the shared runtime. `--device cuda[:k]` is accepted by E7-E12
only; every other experiment, and `mps`, are rejected by the runner.
- `configs/e1[1-3]_*_merlin.json`: the MerLin adaptation (E11-E13), with
  `*_reduced_merlin.json` smoke versions. For these, `n_qubits` is the number
  of photons (dual-rail logical qubits) and the circuit has `2 n_qubits`
  modes; the adversary block supports `parametrisation u3`, `max_rotation
  null` and `init identity` only.

## Data

The only real dataset is MNIST (digits 0 and 1, used for Fig. 2d). All other
experiments use generated data (random circuits, Haar-random and product
states). The paper's own data are "available on request" and were not used.

- Source: torchvision's MNIST mirror
  `https://ossci-datasets.s3.amazonaws.com/mnist/` (original, full dataset;
  MD5 checksums match torchvision's).
- Local path (gitignored): `data/adversarial_robustness_guarantees/mnist/`,
  in torchvision layout (`MNIST/raw/*.gz`), so it can be passed as `root` to
  `torchvision.datasets.MNIST`.
- Subset used: 0 vs 1, 12 665 train and 2 115 test images.
- Acquire from the repository root:

```bash
mkdir -p data/adversarial_robustness_guarantees/mnist/MNIST/raw
cd data/adversarial_robustness_guarantees/mnist/MNIST/raw
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
         t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -sSfL --retry 3 -o "$f" "https://ossci-datasets.s3.amazonaws.com/mnist/$f"
done
```

Limitation: the paper does not specify how PCA features are scaled to rotation
angles or assigned to qubits, so the Fig. 2d preprocessing is our own choice
(see `LOG.md`). It is set by the required keys `data.feature_scaling`
(`per_component_minmax`, the main setting; `global_minmax`; `standardise`) and
`data.feature_placement` (`pc1_on_measured`, PC k on qubit k, the main
setting; `reversed`). The classifier start is set by `training.init`
(`gaussian`, near identity, the main setting; `haar`, the Fig. 2c random
circuit).

## Results Obtained and Comparison with the Paper

Scope labels follow the repository policy. Paper values for Fig. 2 are read
by eye from the published plots. Full tables, sweep paths and validation
records are in `LOG.md` (Phase 03 sections).

**Analytic checks (E1-E6, paper-accurate, 3 seeds)** -
[`results/theorem_checks.png`](results/theorem_checks.png)

| Claim | Result | Verdict |
|---|---|---|
| Thm. 1 (n = 6, 8) | 0 bound violations, 0 flips inside the `|y|` ball over 48 910 flips | supported |
| Eqs. 8-10 | log-log slopes vs N: angle 0.5000, dense 0.5004, amplitude 0.013 (expected 0.5, 0.5, 0) | quantitatively reproduced |
| Thm. 2 (n = 8) | bound holds at every depth; empirical 0.20 vs bound 0.62 at depth 16 | supported |
| Thm. 3 (n = 4, 6) | best product attack D always between the LOE bounds | supported |
| Cor. 4 | Clifford circuits: exact `{I,Y}^n` spoof in 1-6 tries (mean about 2); HEA: none, best 0.57 | supported |
| Cor. 4 appendix probability | no-spoof rate 0.080, 0.017, 0.0033 for n = 4, 6, 8 follows `2^-n`, not the stated `< 2^(-2^n)` (independence assumption broken by the commuting `{I,Y}^n` group) | discrepancy in a secondary bound |

**Fig. 2a, LOE vs depth (E7, paper settings, 10 circuits per n)** -
[`results/fig2a_loe_W_univ_S1.png`](results/fig2a_loe_W_univ_S1.png)

| n | S1 at depth 16 (bits) | Page value | paper (plot) |
|---|---|---|---|
| 6 | 5.291 +- 0.005 | 5.279 | about 5.2 |
| 8 | 7.280 +- 0.003 | 7.279 | about 7.2 |
| 10 | 9.272 +- 0.006 | 9.279 | about 9.2 |
| 12 | 10.91 +- 0.20 (still rising) | 11.279 | about 11.2 |

Trend reproduced: light-cone delay, linear growth of about 1.3 bits per
layer, saturation at the Page value. Our n = 12 HEA has not saturated by
depth 16 (unstated rotation set; within plot-reading error).

**Fig. 2b, approximate universal attacks (E8, 10 circuits x 5 attacks, 2000 Haar states)** -
[`results/fig2b_approximate_attack.png`](results/fig2b_approximate_attack.png)

Success 1.000 at eps = 0 and 0.50 at eps = 1.4 for every n (paper: 1 and
about 0.5). Every point lies above Eq. 22, which the appendix derives as a
lower bound `>= 1 - 2 eps / pi` (the main text writes "approximately"); the
first-order prediction for the Eq. 21 construction, `1 - arctan(sqrt 2 eps) / pi`,
matches the small-eps slope (0.955 at eps = 0.1). Curves are size-independent
within 0.003.

**Fig. 2c, product adversaries vs random circuits (E9, paper settings, complete)** -
[`results/fig2c_product_adversary.png`](results/fig2c_product_adversary.png)

| n | depth 2 | depth 34 | paper at depth 34 |
|---|---|---|---|
| 6 | 0.962 +- 0.015 | 0.559 +- 0.014 | about 0.57 |
| 8 | 0.966 +- 0.015 | 0.510 +- 0.007 | about 0.5 |
| 10 | 0.945 +- 0.064 | 0.504 +- 0.004 | about 0.5 |
| 12 | 0.962 +- 0.019 | 0.504 +- 0.007 | about 0.5 |

**Fig. 2d, trained MNIST 0/1 classifiers (E10, our assumed classifier; 3 classifier seeds)** -
[`results/fig2d_mnist_attack.png`](results/fig2d_mnist_attack.png)

| n | success depth 1 | depth 10 | depth 50 | test accuracy | paper at large depth |
|---|---|---|---|---|---|
| 6 | 0.999 | 0.992 | 0.982 | 0.970-0.994 | about 0.9 |
| 8 | 0.997 | 0.986 | 0.982 | 0.969-0.992 | about 0.8 |
| 10 | 0.996 | 0.992 | 0.989 | 0.970-0.993 | about 0.75 |
| 12 | 0.998 | 0.990 | 0.988 | 0.967-0.993 | about 0.7 |

**Not reproduced.** The paper reports a transition near 2n layers and
large-depth success falling with n; our trained classifiers stay 0.98-1.00
attackable at every depth. Diagnosis (details in `LOG.md`): the attack code
reproduces Fig. 2c, the trained circuits do reach the Page LOE, and neither
the initialisation scale (0.1-2.0) nor the angle range (pi/4-pi) changes the
outcome. Mechanism: with angle encoding a Y rotation on one qubit shifts its
feature by pi/2 and negates every Fourier term depending on it; an accurate
MNIST 0/1 classifier depends mainly on the first PCA component, so one local
rotation flips most predictions whatever the depth. Pre-registered
follow-up tests, one change at a time:

| Follow-up | Result |
|---|---|
| Classifier starts as the Fig. 2c Haar random circuit (`training.init = haar`), n = 6-12 | depth-50 success 0.975 / 0.909 / 0.953 / 0.890 for n = 6 / 8 / 10 / 12, accuracy >= 0.97, W_univ at the Page value; a 0.03-0.10 drop vs the near-identity start, not monotone in n, far from the paper's 0.8-0.7; verdict **mixed** |
| PCA feature scaling (standardise, global min-max) or PC1 moved to the qubit farthest from Z_0, n = 6 | no effect on accurate classifiers (depth-50 success 0.957-0.971); with PC1 moved, the best single-qubit attack moves with it (Y5 = 0.99 at depth 12) |
| Independent adversaries (fixes the identical-adversary defect), n = 6 | means move by <= 0.003; earlier E10 numbers stand |
| Per-qubit rotation budget pi/2, pi/4, pi/8 (Haar start), n = 6 | uniform weakening (0.58-0.73, then about 0), no depth-driven drop |
| Success read as the mean probability of measuring the flipped label (Haar start), n = 6-12 | n = 6: 0.923 / 0.914 / 0.749 / 0.821 at depths 2 / 12 / 18 / 50. n = 8-12 (L4): depth-2 0.92 for every n, depth-50 **0.686 / 0.594 / 0.524** for n = 8 / 10 / 12; meets the pre-registered rule (decrease with depth and with n, accuracy >= 0.97). Values first fall below 0.90 at 2n for n = 8 and 10 (marginally) and at n for n = 12; the large drop is between 3n and 50 |

The only reading with a Fig. 2d-like drop is the flip *probability*: the
sign still flips for 0.87-1.00 of the inputs at every depth, but deep trained
circuits have smaller outputs |y| (median at depth 50: 0.74 / 0.42 / 0.19 for
n = 8 / 10 / 12), so the flipped label is measured less often. Under this
reading, with a Haar-random start, the large-depth decrease with n is
reproduced (pre-registered rule met), but the values are 0.11-0.18 below the
paper's (about 0.8 / 0.75 / 0.7 read from the plot) and the drop happens
between 3n and 50 rather than cleanly at 2n. This is an output-margin effect,
not a weaker universal adversary. The attack follows the one discriminative feature, wherever it is encoded, and
the theorem's scrambling of W_univ does not prevent it on the low-dimensional
MNIST data manifold. The paper's classifier, training, preprocessing and
adversary budget are unstated, so the gap is **unresolved**
(underspecification), not a refutation. The matched classical models face a
universal *additive* attack, which cannot exchange both classes; their success
stays mostly below 0.55 (a different attack set, revisited in Phase 05).
Known defect in the original E10 sweep: the 20 adversaries per classifier are
identical (same start and batch order), so it reports effectively one
adversary per classifier. The follow-ups use independent batch orders
(`batch_order per_adversary`); means moved by <= 0.003.

**Claim-level summary**

| Claim | Verdict |
|---|---|
| Thm. 1-3, Cor. 4, Eqs. 8-10 (analytic) | supported numerically (0 violations) |
| Cor. 4 appendix probability `< 2^(-2^n)` | contradicted: measured about `2^-n` |
| Fig. 2a LOE growth and saturation | trend reproduced (n = 12 not saturated by depth 16) |
| Fig. 2b approximate attacks | trend and end points reproduced; Eq. 22 holds as a lower bound |
| Fig. 2c product adversaries vs random circuits | reproduced within plot-reading precision |
| Fig. 2d trained classifier robustness with depth | partially reproduced under stated assumptions: large-depth decrease with n reproduced as flip probability (Haar start), magnitudes 0.1-0.2 low, 2n transition not clean; sign-flip success stays 0.87-1.00 (classifier and metric unstated) |

### Photonic adaptation (MerLin, Phase 04)

Status **PARTIAL_MERLIN_TRANSLATION**, reduced-scope validation, simulation
only. Pre-registered plan, amendment and full tables are in `LOG.md`
(Phase 4 Adaptation Plan and Phase 4 Results).

Mapping: each logical qubit is one photon in a pair of modes (dual rail).
The paper's inputs `cos x|0> + e^{i phi} sin x|1>` (the E9 Haar product
states and the E10 MNIST angles) and its product adversary (one arbitrary
U(2) per pair) are reproduced exactly. Only the classifier changes: a
passive interferometer (brickwork of general two-mode blocks) replaces the
qubit brickwork, and the label is `P(click on mode 0) - P(click on mode 1)`
with threshold detectors.

![Photonic adaptation](results/photonic_merlin_adaptation.png)

| Experiment | Result | Pre-registered rule |
|---|---|---|
| E11, random meshes, 2-6 photons, depth 1-24 | sign-flip success 0.85-0.99 at every depth; depth 24: 0.941 / 0.909 / 0.913 / 0.908 / 0.928 for 2-6 photons (qubit Fig. 2c: about 0.5-0.56) | H_P2c not met |
| E11 flip probability | 0.75 -> 0.55-0.60 with depth, as clean outputs concentrate (median \|y\| 0.50 -> 0.09-0.18) | descriptive |
| E12, trained MNIST 0/1 classifiers, 2 / 4 / 6 photons | test accuracy 0.87-0.97; sign flip 0.958-0.999 at every depth; margins stay large (median \|y\| 0.90-0.95 except depth 2) | H_P2d not met |
| E13, LOE of W_univ, 2-4 photons | saturates by 2n-4n layers at 1.5-1.9 bits above the local-operator baseline; the Haar-on-sector excess grows 2.0 -> 4.2 bits | descriptive |

Hardware-aware fields: MerLin `ComputationSpace.FOCK` marginalised to
threshold clicks; threshold detectors; 2-6 photons in 4-12 modes; input
`|1,0,1,0,...>` then dual-rail preparation; no postselection; MerLin
analytic simulator on an NVIDIA L4 (E13: exact permanents on CPU); no shots;
indistinguishable, lossless photons; seeds 42 (E12 classifier seed 0);
wall-clock 0.2-1.2 h per run (table in `LOG.md`).

Conclusion: with the paper's inputs and adversaries unchanged, passive
linear optics does not give the depth-driven robustness of Fig. 2c/2d. The
photonic universal attack `U^dag SWAP_01 U` is itself a passive reflection
whose operator entanglement stops growing at 1.5-1.9 bits above the local
baseline, so product adversaries keep succeeding. Not tested: non-passive
resources (measurement-induced nonlinearity, feed-forward, postselected
entangling gates), labels from multi-photon coincidences, more than 6
photons, hardware or noise.

## Limitations

- Fig. 2 is reported as curves only, so the realistic target is trend
  agreement, not metric agreement.
- The Fig. 2d classifier, the Fig. 2a operator and the Fig. 2b ensemble are
  not specified in the paper; our choices are documented assumptions.
- At n <= 12 every model is classically simulable, so the paper's
  quantum-advantage framing is not testable here.
- The MerLin adaptation (E11-E13) is simulation only, lossless, at 2-6
  photons (2-4 for the LOE), with one E12 classifier seed; it is an
  adaptation with a passive-optics classifier, not a test of the paper's
  qubit model.
- Single circuit-sampling seed (42) per sweep; the 10-20 random circuits per
  point are the repetitions. Seed variation of the curves themselves is not
  measured.

## Tests

```bash
cd papers/adversarial_robustness_guarantees
pytest -q
```

## Citation and License

```bibtex
@article{dowling2026adversarial,
  title   = {Adversarial robustness guarantees for quantum classifiers},
  author  = {Dowling, Neil and West, Maxwell T. and Southwell, Angus and
             Nakhl, Azar C. and Sevior, Martin and Usman, Muhammad and
             Modi, Kavan},
  journal = {npj Quantum Information},
  volume  = {12},
  pages   = {16},
  year    = {2026},
  doi     = {10.1038/s41534-025-01129-3}
}
```
