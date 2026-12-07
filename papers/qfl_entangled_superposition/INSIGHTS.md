# Insights — eSQFL (arXiv:2212.01732)

Durable lessons from reproducing a slimmable, entanglement-controlled QFL scheme. These notes are meant for future reproductions of federated, slimmable or early-exit QML papers. Evidence: `LOG.md` and `results/sweeps/`.

## Scientific findings

- **Fidelity versus accuracy is a trade-off, not a free regulariser.**
  - High fidelity between sub-depth and full-depth states (≥ 0.9) only appears when the trainable layers stay near the identity.
  - Layers that stay near the identity add little to the classifier, so accuracy stays near the encoder-only level (≈ 0.40 on 4×4 MNIST, 4 classes).
  - L1 fidelity and L3 accuracy have Spearman −0.87 across the 24 encoder × readout × scale × lr settings of sweep E, and −0.74 across all 42 settings of F1 and E (init, lr, λ, teacher gradient, encoder, readout, observable scale).
  - A paper that reports both high fidelity and high accuracy should be checked for whether the two numbers come from the same runs.
- **Channel robustness came from the communication scheme.** Superposition coding plus depth-wise aggregation gave the same SNR slope to a 36-parameter classical model (+0.120) as to the quantum eSQFL (+0.121). Test communication-layer claims with a non-quantum model run through the same pipeline.
- **The multi-depth loss helps shallow depths, not the full model.**
  - eSQFL beats fixed-depth Vanilla QFL by about +0.1 to +0.15 at depth 1.
  - It loses 0.06–0.17 at full depth for α ≥ 1.
  - Report every depth: a single "eSQFL accuracy" hides this.
- **Regularisers at small weight do nothing measurable.** IPFD, IPKD and λ = 0 tie at λ = 0.01: the distillation term is about 1 % of the loss.
- **Optimised power allocation ≈ any feasible allocation.**
  - The solver's ν* matched random feasible allocations within 0.01.
  - The paper's comparison allocation fails only because its last fraction (0.001) makes the deepest message undecodable.
  - When an "optimal" configuration is claimed, run random feasible controls.

## Implementation pitfalls

- **Learning-rate scaling.** With "transmitted gradient = sum of E local gradients; server step = η · mean", the paper's lr 0.01 under-trains in 100 rounds (+0.15 at lr 0.05). Check the gradient/aggregation scaling before blaming the model; calibrate lr on validation over the same grid for every model.
- **Initialisation decides inter-depth fidelity.** Uniform [0, 2π) angles give L1 fidelity of about 0.35; N(0, 0.1²) gives about 0.93. The paper states no initialisation, and this one choice moved the reproduction from "fidelity not reproduced" to "fidelity reproduced".
- **Encoder/readout coupling.** Putting image row q on qubit q and reading Z_c on qubit c means class c mostly sees row c when the layers are near the identity. This caps accuracy. Quadrant encoding with a larger observable scale reaches 0.70, but only by giving up fidelity.
- **Aggregation edge cases are rarely reached.** The `all_depths_nonempty` and `per_depth` rules were bit-identical: with 10 devices at 17 dB, no depth set was ever empty. Check whether a contradictory rule (Algorithm 2 vs prose) ever triggers before treating the contradiction as material.
- **Teacher detachment and finite differences.** With a detached teacher, autograd omits the teacher path while a finite-difference check includes it. Gradient tests must use a non-detached teacher.
- **Eq. 31 sign.** As printed, the power objective rewards undecodable messages; the bound and Corollary 1's proof use the opposite sign. Corollary 1's closed form gives infeasible allocations in the tested regime.

## Photonic translation

- **Identity-controllable blocks map to MZIs.** In Perceval's convention, `BS · PS(π+φ) · BS · PS(π+φ')` is exactly the identity at φ = 0. This gives a photonic counterpart of "controlled gates that can be switched off". Fixed beam-splitter mixing (the CNOT-ring counterpart) cannot be switched off.
- **Do not use UNBUNCHED for state-comparison methods.** UNBUNCHED amplitudes are renormalised to the collision-free subspace; at 3 photons in 6 modes that discards about 60 % of the probability. For fidelity or entropy-based losses, use FOCK with photon-number-resolving detection, or report the post-selection rate.
- **Sharing parameters across depth layers.** Declare trainable phases as MerLin input parameters and pass one explicit (L, 12) tensor; `torch.func.functional_call` does not reach MerLin's internal parameters.
- **Photonic models drift further from the identity.** With the same near-identity init and lr, photonic L1 fidelity fell to 0.31–0.51 (0.15 after tuning), against 0.93 for the gate model.
- **Equal tuning changes conclusions.** Untuned, photonic eSQFL led at full depth. After the same a × lr × encoding grid was applied to every model, photonic Vanilla QFL won by 0.042 (p 0.008). Tune every compared model identically before ranking.

## Baseline fairness

- **Paper baselines can be fair for the paper's own claims.** Here they fit the quantum-vs-quantum design claims, but say nothing about whether a quantum model is needed. Add a classical control that uses the same data access (here, the Bloch vectors of the encoded state), the same pipeline and the same tuning budget.
- **Equal parameter count is not equal capacity across families.** Report the comparison as "this QNN vs this control at 36 parameters", never as quantum advantage.
- **Pair seeds.** Fix the data partition and channel fading per seed and test differences paired by seed. With 5 seeds this resolved effects of about 0.05 that unpaired means could not.

## Process heuristics

- **Diagnose large gaps with targeted hypotheses.** Test under-training, ansatz and loss composition each with one small sweep before changing code.
- **Make timing verifiable.** Write a read-only plan file and use `date -u` stamps before every evidence sweep, so plan-before-result ordering can be checked from the repository alone.
- **Declare constrained selections explicitly.** When the selection rule is constrained (for example "max accuracy subject to fidelity ≥ 0.9"), the generic sweep summary still reports the unconstrained top. Documentation must quote the declared rule's choice.

## Open directions

- **CU arrangement within a layer.** This is the remaining unspecified item that was never varied. It could change the fidelity–accuracy frontier.
- **Learning-rate grid.** The lr optimum sat at the grid edge (0.2) for all models; extend the grid.
- **Power allocation.** The C5 effect (+0.10, p 0.14) needs more seeds to resolve: about a dozen for 80 % power (normal approximation from the observed paired spread, notebook §10.3).
- **Reuse beyond QML.** Superposition coding with depth-slimmable models is model-agnostic. It is a candidate for any early-exit network over unreliable links, quantum or not.
