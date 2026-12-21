# Insights - identity-block initialization (Grant et al. 2019)

Durable notes from the reproduction of arXiv:1903.05076. Numbers are from
`results/`; all runs are noiseless simulations with exact gradients.

## What the method does

- Identity blocks reduce the effective depth seen by a gradient at the first
  update. The gate reported in the paper's Fig. 1 sits next to the
  measurement, where the effective depth is 0 to 1, so the size-independent
  variance (0.022) follows almost by construction.
- An all-zero initialization is the extreme case (effective depth 0) but all
  trials share symmetric gradients; identity blocks keep random directions.
- The guarantee covers the first update only. Whether training stays out of
  a plateau is an empirical question.

## Reproduction pitfalls

- Conventions that change the level by factors of 4 and are not stated in the
  paper: rotations are `exp(-i theta V / 2)`, the product input is the
  principal square root of the Hadamard gate, the reported gradient is the
  last-layer gate on qubit 0, and the block is forward half then adjoint.
  They were fixed by matching the analytic level to the plotted one.
- Plotted values can be read exactly from the SVG figures of the ar5iv
  rendering of an arXiv paper.
- Gradient variance with image inputs depends strongly on how images are
  shrunk (up to a factor 8 across five resize methods at 2 to 4 qubits).
- Per-trial sharding by `--arms` and `--seed base + 1000 r` reproduces a
  single multi-repetition run (relative difference at most 1e-7 across
  machines).

## Trainability and baselines

- The paper compares identity blocks with zeros only. The control that tests
  the motivation is random initialization of the same circuit. At the
  paper's sizes (7 and 10 qubits) that control is slightly ahead of identity
  blocks in final energy and accuracy.
- Small gradients do not imply slow training under Adam, which normalizes
  the step: a parameter moves about `lr` per update whatever the gradient
  size. Under a fixed budget this also caps the reachable distance (about
  0.3 rad in 300 updates at learning rate 0.001).
- At 10 and 12 qubits random initialization is far behind after 300 updates
  (0.68 and 0.32 of the ground energy). This is a speed difference under a
  fixed budget; 10 to 12 qubits are too small to call it a barren plateau.
- Zeros beats identity blocks in the VQE at 10 and 12 qubits; unexplained.
- State scaling laws only after a fit. Consecutive ratios of a 7-point decay
  (2.36 down to 1.52) separate a power law from an exponential clearly.

## Photonic translation

- A mirrored MZI mesh (forward mesh, then its mirror with independent phases
  set to undo it) is the photonic analogue of an identity block; the
  boundary-gate gradient is exactly 1/2 in magnitude at every size.
- Use the MZI cell (coupler, internal phase, coupler, external phase). A
  cell of a variable beam splitter and one phase has only real generators:
  with real input amplitudes its first-order gradient at the identity is
  zero.
- Passive linear optics is fixed by one m x m unitary (m^2 parameters) while
  the Fock space grows exponentially. No barren plateau was found: the
  gradient variance of random phases follows modes^-4.06 (8 to 20 modes,
  photons = modes / 2, sum of pair observables) or levels off (4-mode
  observable). Random phases train as well as identity blocks.
- A Heisenberg Hamiltonian cannot be measured on a passive mesh with
  photon-number detection. A sum of products of photon-number differences is
  a usable data-free energy; its ground state is one Fock state, and rings
  with an odd number of pairs are frustrated (ground energies -4, -3, -6,
  -5, ... for 8, 10, 12, 14, ... modes).
- Dual-rail with heralded CZ reproduces the qubit circuit exactly, gradients
  included; success probability is (2/27) per CZ and each CZ adds 2 modes
  and 2 photons, so exact simulation stops at about 4 CZ gates.

## MerLin patterns

- Batched phases as layer input: build `QuantumLayer` with
  `input_parameters` covering all phases; one forward pass then evaluates
  all trials.
- Per-sample input amplitudes together with per-sample phases need the
  Fock-space isometry built from the layer's unitary converter and
  simulation graph; cost about 4 s and 3.7 GB per trial and update at 12
  modes, not feasible at 14.
- Chunk trials per backward pass to bound memory; the result is unchanged.
- Heralding: simulate in the FOCK space and condition `output_keys` by hand.

## Open directions

- Gradient scaling on the mesh for other observables, for a fixed photon
  number with growing modes, and against a Lie-algebraic prediction.
- Whether random initialization converges at 10 to 12 qubits with a larger
  budget.
- The unexplained early-training gap of the paper's Fig. 2(a).
