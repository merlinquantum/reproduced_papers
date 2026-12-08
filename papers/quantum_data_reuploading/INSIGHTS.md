# Insights: re-uploading quantum data (arXiv:2509.18530)

Reusable notes for future reproductions of re-uploading, multi-copy and small-register models. Numbers are from five paired seeds in exact simulation.

## Implementation pitfalls

- **Basis ordering decides correctness.** Keep one convention (here: signal first, input second; qubit `k` on rails `2k, 2k+1`) and test it against a hand-derived channel. The paper's Eq. (17) for the weak upload `exp(-i delta S (x) W)` is a one-line test that catches a swapped Kronecker order or a transposed unitary.
- **A restricted circuit must be tested for its degree.** The paper's restricted model outputs a polynomial of degree at most L in the input parameter; fitting the output on a grid and checking the residual (below 1e-9 in float64) confirms both the code and the claim.
- **Mixed versus pure inputs change what a model can accept.** One photon or one qubit register carries a pure state only; a mixed input needs purification registers.
- **Hermitian generators.** A Hermitian matrix has exactly `d^2` real parameters (diagonal, then real and imaginary parts of the upper triangle); `exp(iH)` from iid N(0, 1) parameters is the paper's parameterization and the order of the parameters does not matter at initialization.
- **Store three epoch-selection results for every run** (final, best validation, best test). They agree where training converged and diverge near chance, which makes leakage visible.

## Optimizer and trainability behavior

- **Loss floors are informative.** Full-batch Adam with MSE reaches a flat loss in a few hundred epochs for these models; a flat loss at a value above the least-squares optimum signals a bad seed or local minimum, a falling loss signals under-training. Check the loss slope over the last 100-500 epochs before judging accuracy.
- **Seeds stall.** One of five seeds at purity L = 3 stalled at 0.71 while the others reached 0.91-0.97; report the spread, do not average it away, and look at per-seed loss.
- **MSE against 0/1 labels caps accuracy for bounded-degree outputs.** The best degree-2 output for `abs(r_z) >= 0.5` has accuracy 0.922 at threshold 0.5; the best degree-3 output for the three-interval rule has 0.906 at any threshold, although exactly classifying functions exist in the model class. Binary cross-entropy removes the cap (0.977 and 0.946 at 1000 epochs, still improving).
- **Matched parameters overfit when features are irrelevant.** A one-hidden-layer classical net on 15 exact features, 12 of them irrelevant to the label, reached train 0.978 and test 0.800 with 256 parameters and 1000 samples.

## Photonic translation considerations

- **Dual-rail qubits map to one photon in two modes; a layer with a fresh copy is a 4-mode interferometer** on the signal rails and the copy rails. Relabel the signal onto the next rail pair after each layer so every block acts on a contiguous mode range.
- **Do not use a renormalizing dual-rail computation space when the function class matters.** Postselection followed by renormalization turns a degree-L polynomial of the input into a ratio of polynomials. Run in the Fock space, select the dual-rail outcomes yourself and keep the success probability in the signal.
- **Postselection success decays fast** (mean 0.07 at random initialization for four photons, 0.27-0.54 after training); it is part of the model, not a detail.
- **What does not carry over:** trace preservation (so the collision-model picture and any universality argument), single-register reuse (photons and modes grow with L).
- **Cost scaling:** two-qubit inputs need two photons per copy; at L = 3 that is seven photons in 14 modes (about 77,000 Fock states), too heavy for 1000-epoch training on a laptop. Mixed inputs add purification photons.

## Baseline fairness concerns

- **Oracle features are not an advantage test.** A classical model given the exact state description sees what a quantum-input model does not; use it as a context ceiling and say so.
- **Equalize tuning budgets.** If the quantum models run at one learning rate, the classical baseline gets the same; a grid for one side only is unfair.
- **Parameter matching is one capacity match among several.** Report the matched counts; a smaller or regularized classical model would likely do better on tasks with many irrelevant features.
- **Matched-copy controls are cleaner than matched-parameter ones for expressivity claims:** the exact two-copy swap test computes purity with unexplained variance 5e-12, while re-uploading at L = 2 leaves 0.74 at best and at L = 3 leaves 0.0035.

## Negative results

- Observation 1 holds numerically: the L = 2 model cannot fit the purity function (74% of the variance unexplained at best over six restarts).
- The paper's Bloch-sphere accuracy of 0.99 is not reproduced under its stated MSE protocol.
- The MerLin dual-rail adaptation does not reproduce the jump at L = 3 for the three-interval rule within 1000 epochs (0.607 against 0.885); with 5000 epochs it reaches 0.827 with one of five seeds still improving, so expressivity versus optimization is unresolved.
- The initial signal state (|0> versus |+>) has no effect on final-epoch accuracy.

## Useful MerLin patterns

- Amplitude input to a Fock-space layer through `StateVector.from_tensor` with a dual-rail encoding; a space-matched complex tensor for a dual-rail-space layer.
- `CircuitBuilder.add_entangling_layer(modes=[a, b])` for local blocks on a contiguous range.
- Read output keys through `layer.output_keys` to locate postselected outcomes; sum over unmeasured registers for a partial trace.

## Debugging heuristics

- **Compute the population ceiling first.** For bounded-degree models and fixed losses, a least-squares fit of the target on the available features (with no quantum code) gives the best accuracy the protocol allows; compare the trained loss with it before suspecting a bug.
- **Pair the seeds across systems.** The same seed gives the same data and initial draw, so differences are not sampling noise; use a tie rule (mean difference below the larger standard deviation).
- **Re-run one finished candidate after every code change** and compare curves bit for bit; it proves additive changes left earlier results untouched.
- **Look at train versus test and at the loss slope** before attributing a gap to expressivity.

## Metric ambiguities to settle early

Decision threshold on the raw output, which checkpoint the reported accuracy comes from, the base of an entropy, the initial state of a register, the number of seeds, and whether labels are 0/1 or ±1 (the least-squares ceiling is the same for both).

## Directions worth investigating

- Tomography-plus-post-processing with a finite copy budget as the fair classical comparator for quantum-input tasks (the paper defers it); match on copies per prediction.
- A longer budget or a better optimizer for the photonic model at the three-interval rule, with more seeds.
- Purification-photon circuits to test mixed inputs (purity) photonically.
- A regularized or smaller classical control on the entanglement-entropy task.
- Noise and loss in the dual-rail simulation to see whether low postselection success changes the learning behavior.
