# Insights: Adversarial robustness guarantees for quantum classifiers

Durable lessons from this reproduction. Evidence and numbers are in
`README.md` and `LOG.md`.

## Scientific findings

- **The theorems are not the hard part.** Thm. 1-3, Cor. 4 and Eqs. 8-10
  check out numerically with 0 violations. The numerical claims about trained
  classifiers (Fig. 2d) are where the reproduction gap lives.
- **Scrambling the circuit does not protect a classifier that relies on one
  feature.** An accurate MNIST 0/1 classifier depends mainly on PCA
  component 1. With angle encoding, a Y rotation on that qubit shifts the
  feature by pi/2 and negates every Fourier term that depends on it. One local
  rotation therefore flips most labels at every depth, even when `W_univ`
  reaches the Page LOE. Random circuits (Fig. 2c) have no such dominant
  feature, which is why Fig. 2c reproduces and Fig. 2d does not.
- **Sign-flip success and flip probability tell different stories.** Deep
  trained circuits have small output margins `|y|`. So the measured
  flip probability falls with depth and n even though the sign still flips
  for 0.87-1.00 of inputs. When a paper plots "attack success", pin down which
  of the two it means.
- **Periodic encodings are a liability under input tampering.** A single
  universal shift can exchange both classes of an angle-encoded classifier.
  On a classifier monotone in its features, the same shift flips only one
  class, so attack success is capped at the larger class share (0.537 on
  MNIST 0/1 test). Robustness comparisons between quantum and classical
  models must use the same input-space threat model. Here the quantum models
  came out *less* robust (0.91-1.00 vs 0.53-0.54).
- **The Cor. 4 appendix probability is wrong by a large margin.** The
  independence assumption fails because `{I,Y}^n` is a commuting group. The
  no-spoof rate scales as `2^-n`, not `< 2^(-2^n)`. The corollary itself still
  holds.
- **Eq. 22 is a lower bound** (appendix), not an approximation (main text).
  The first-order estimate `1 - arctan(sqrt 2 eps) / pi` fits the
  small-eps slope.

## Photonic translation

- **Dual rail maps the paper's inputs and product adversaries exactly**, but
  a passive interferometer does not reproduce the mechanism. The photonic
  universal attack `U^dag SWAP_01 U` is a passive reflection. Its LOE
  saturates 1.5-1.9 bits above the local baseline instead of growing with
  photon number, so product adversaries keep succeeding (sign flip >= 0.85 at
  every depth).
- **LOE on a fixed photon-number sector needs a baseline.** A purely local
  operator such as SWAP of modes 0 and 1 already has non-zero operator
  entanglement across a mode cut, because the sector projector is not a
  product (1.556 / 1.708 / 2.109 bits for 2 / 3 / 4 photons). Report the
  excess over this baseline.
- **Perceval `BS.Ry(theta)` uses half angles.** Use `BS.Ry(2x)` for
  `cos x |1,0> + sin x |0,1>`. Test it: an identity mesh must reproduce the
  qubit `<Z_0>`.
- **A threshold readout needs the FOCK space.** `UNBUNCHED` drops bunched
  outcomes, which threshold detectors still count. At 6 photons in 12 modes
  (12 376 outcomes), this made photonic training the slowest arm.
- **The MerLin pattern that worked:** put every angle (input, adversary,
  mesh) in `input_parameters` with no trainable parameters inside the layer.
  Random meshes and adversaries batch naturally, and autograd reaches every
  angle.

## Baseline fairness

- **Match the perturbation set, not just the budget.** The first classical
  baseline faced additive shifts while the quantum model faced arbitrary
  product rotations, which no change of the input can produce. Under the
  paper's input-tampering threat model, the fair attack is `x -> x + w` for
  every family. For angle encoding, this is exactly a product of Y rotations.
- **Check that every baseline trained.** With the Eq. 6 loss (tanh output),
  a logistic model can saturate on the wrong side and stay a constant
  predictor (15 of 264 in the first run). A constant predictor counts as 100 %
  attack success. Use a validation-accuracy floor with restarts for every
  family.
- **Gradient adversaries can stall on simple models.** The flip
  cross-entropy adversary stalled near `w = 0` on a linear model (0.17
  success vs a true ceiling of 0.54). Always include a non-gradient candidate
  (an exhaustive single-feature grid) and a second objective (mean flip
  probability). Pick the strongest attack on validation.
- **Give every adversary its own seed and batch order.** Identical
  adversaries (shared start and batch order) hid in two sweeps and reported
  a zero spread.

## Implementation and performance

- **Exact statevector is enough at n <= 12.** It replaces the paper's MPS
  with no truncation error. It needed batched `matmul` gate application,
  index-permutation CNOT layers in Heisenberg evolution, and a five-pass
  closed form for Fig. 2b attacks at all distances to run on an L4.
- **Write a custom backward pass for adversary training through a fixed
  circuit.** It avoids storing per-gate activations; test it against plain
  autograd.
- **Sample on CPU, then move to the GPU.** Sampling circuits and states on
  the CPU from seeded generators, then moving them, gives identical seeds on
  CPU and GPU (parity tested to 1e-10). Apple MPS lacks complex128 and
  `eigvalsh`.
- **Watch for a paper-local `implementation.py`.** It is treated as the
  repository root by the shared runtime. Set `data_root` explicitly in
  `defaults.json`.

## Open questions worth pursuing

- Does Fig. 2d's transition appear with the authors' classifier and metric?
  Their code is available on request.
- Does a restricted input budget (`|w_j| < pi`) or a dataset whose label
  depends on many features change the E14 verdict?
- Do non-passive photonic resources (measurement-induced nonlinearity,
  feed-forward, postselected entangling gates) give growing LOE and
  product-attack robustness?
