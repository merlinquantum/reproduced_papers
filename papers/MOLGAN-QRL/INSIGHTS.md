# INSIGHTS — MolGAN-QRL reproduction

Durable observations reusable beyond this reproduction. Provenance:
`LOG.md` (Phases 1–5); run artifacts under `outdir/`.

## Hybrid-QML mechanism findings

- **The released MolGAN-QRL solver decouples the generator from the reward
  values.** The G-update mixes the RL term as
  `(1-λ) · alpha · L_RL` with `alpha = |L_G / L_RL|`, which cancels the
  reward scale: training the VQC (paper description) vs freezing it
  (released code) produced identical generator trajectories (loss_G/loss_D
  identical to 6 decimals) and identical generated molecule sets per seed,
  while loss_V/loss_RL differed. Any paper built on this solver family
  (kfzyqin/Implementation-MolGAN-PyTorch derivatives) that claims its
  reward network matters should be checked against this normalization
  first.
- **A frozen quantum feature map is indistinguishable from a classical
  random projection at this scale.** The decisive control is cheap:
  `cos(W x)` with a frozen, angle-scaled random W (n_features x n_features,
  parameter-matched to the ansatz's weight count) + the same trained
  linear readout reproduces the quantum module's bounded-output contract
  ([-1, 1], matching PauliZ expectation range). It matched or beat every
  quantum substrate (validity, QED, collapse frequency). Design pattern
  for any "quantum reward/feature" claim: run this control before
  interpreting quantum results.
- **3 seeds cannot separate systems whose validity swings 0–100% across
  seeds.** Fold-factor claims ("16x more unique valid molecules") from
  single runs of unstable GAN training are meaningless; per-seed ratios
  here spanned 0 to infinity. Report per-seed values and treat only
  gross, cross-seed-consistent failures as separations.

## MerLin / photonic patterns

- `MeasurementStrategy.mode_expectations(computation_space=UNBUNCHED)` is
  the direct photonic analogue of a per-qubit expectation readout: it
  yields exactly `n_modes` outputs (one per mode), so a gate-model
  `Linear(n_qubits, 1)` head carries over unchanged. This avoided the
  arbitrary outcome folding that `probs()` + `LexGrouping` would need
  (C(9,4)=126 outcomes for 9 modes / 4 photons).
- `QuantumLayer` trainable parameters are initialized from torch's global
  RNG: seed-dependent and reproducible under `torch.manual_seed`, so
  experiment seeds give independent photonic circuits with no extra
  plumbing (verified by unit test on merlinquantum 0.4.2).
- The batched MerLin analytic simulation is 10–30x faster than a
  per-sample PennyLane qnode loop for the same reward-module role
  (0.011 s per batch-32 forward; ~24 min vs ~74 min per 50-epoch seed).
  "Quantum cost" wall-clock claims are implementation-path properties,
  not substrate properties — attribute them before quoting a paper's
  cost ratio.

## Metric and data gotchas

- NVU ("number of unique valid molecules") had to be inferred as
  *distinct valid molecules* from the paper's own numbers (uniqueness x
  valid-count matched reported NVU). Pin every reported metric's
  definition before the first run; counting-rule changes mid-reproduction
  force post-hoc recomputation conventions.
- QM9 SDF subsets cannot be rebuilt by SMILES matching: RDKit perceives
  3D stereochemistry and charges from gdb9.sdf coordinates, so SDF-derived
  canonical SMILES differ from the .smi lists. Use gdb9 id matching
  (`qm9_id.smi`-style maps) instead.
- The shipped author subsets are pickles containing RDKit Mol objects —
  any verification needs an rdkit-capable environment; raw file counts and
  SMILES lists are all a bare laptop can check.
- `n_valid_molecules` in this repo's metrics schema counts QED-scored
  entries (= n_generated), not the valid count; do not use it as a
  validity denominator.

## Operational

- Shared remote GPU machines make wall-clock a noisy quantity (our
  trained-mesh runs finished 3x *faster* than the frozen ones purely from
  queue-time contention). Never compare wall-clock across runs without
  noting contention; prefer per-step or per-epoch timings from the run
  log.
