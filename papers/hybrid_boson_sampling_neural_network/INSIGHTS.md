# Insights — Hybrid boson sampling-neural network kernel (arXiv:2510.13332)

Durable lessons from this reproduction, for future work on trained photonic kernels,
boson-sampling feature maps and hybrid NN + quantum-kernel models.

## Scientific findings

- **The trained embedding carries the accuracy, not the boson sampler.**
  - A Gaussian kernel exp(−γ‖x̃_i − x̃_j‖²) on the same Linear + sigmoid embedding, trained
    with the same loss and steps, ties or beats the photonic kernel in all 8 tests (4
    datasets × C = 1 / tuned C).
  - For any "NN → quantum kernel" model, the decisive control is the same NN with a
    classical kernel. Plan it before any result.
- **A photon-number trend is not evidence of interference.**
  - Distinguishable photons in the same circuit, K = Per(|M_SS|²), rise with n by the same
    amount: 7 of 8 gain-difference tests tie.
  - Any claim that attributes a trend to interference or indistinguishability needs this
    classical-limit ablation. It is cheap: real-matrix permanents, about half the cost.
- **The paper's baselines were weak in disclosed but easy-to-miss ways.**
  - The SVMs use untuned C = 1 and there is no RBF kernel.
  - The "equal complexity" NN gets 50 full-batch steps and a sigmoid before the
    cross-entropy. Properly trained, the same architecture gains 13-32 pp.
  - A tuned RBF SVM on the raw features ties on Ionosphere and Spambase and wins on MNIST
    (+2.8 pp) and Fashion-MNIST (+1.6 pp).
- **Tuning C matters for the quantum SVM too.** At C = 1, Spambase loses to every tuned
  control; with C tuned by CV, most of those become ties. Report both, and give quantum
  and classical models equal CV access.
- **Exact reproduction of the baselines validates the split code.** All three paper
  baselines reproduced to two decimals, which confirmed the splits and seeds before any
  quantum result was trusted. Use the authors' own data loader sources when available.

## Implementation pitfalls

- **Kernel = one permanent per pair.** ⟨1ⁿ0|U_i†U_j|1ⁿ0⟩ = Per((U_i[:,S])† U_j[:,S]).
  - Propagate only the n occupied columns through the mesh.
  - A batched Ryser permanent in PyTorch, with autograd, trains MNIST m = 12, n = 5 in
    about 2.5 min per run on an L4.
  - Full Fock-space simulation (C(16, 5) = 4368 states per pair) is unnecessary.
- **Gram-matrix losses at N = 4286.** Accumulate dL/dU blockwise, then backpropagate once
  through the network. Memory then scales with the block size, not N².
- **complex64 is enough.** A complex128 control gave identical accuracies (MNIST n = 3 and
  n = 5), so float64 is not needed for these kernels.
- **Sanity identity.** At n = 1, the indistinguishable and distinguishable kernels are the
  same model.
  - Expect exact agreement at C = 1.
  - With tuned C, CV can pick a different C from float-level kernel differences (one test
    sample here). Do not mistake this for a bug.
- **Sigmoid SVM gamma.** The paper's printed formula differs from its code. `gamma='scale'`
  reproduces the printed numbers.

## Photonic translation and MerLin

- **FidelityKernel can express an arbitrary trained mesh.**
  - Pass a raw Perceval circuit; inputs with `numel == px_len` are used directly as
    phases.
  - MerLin composes V(x1)V†(x2). To match a paper's U†(x1)U(x2), feed the inverse mesh:
    reverse the layers and negate the angles (`BS.Ry(−2θ)`, `PS(−φ)`).
  - A wrong ordering gives a plausible but different kernel, so test against an
    independent permanent to 1e-10.
- **Batch the unitaries.** `FidelityKernel` builds unitaries per sample (about 11 ms each).
  One batched `CircuitConverter.to_tensor(phases, batch_size=...)` call is 64-300x faster
  per block (MNIST 87 s → 1.37 s; Ionosphere 21 s → 0.07-0.26 s)
  (`lib/kernels_merlin.py::_use_batched_unitaries`).
- **It is still about 130x slower than the permanent at m = 12** (2.95 h vs 82 s per MNIST
  run), and backward dominates. Budget MerLin kernel training accordingly, or keep the
  permanent as the training path and use MerLin for validation and noise.
- **MerLin's lossy kernel is not ηⁿK.**
  - With transmittance noise, K = Σ_k p(k|x1, x2) w(k), with K(x, x) < 1.
  - Report it as "MerLin's loss model", not as a hardware loss budget.
  - The physical coincidence estimator ηⁿK is a uniform rescaling, equivalent to an SVM
    with C·ηⁿ, so its real cost is shots.
- **Detectors.** `FOCK` with threshold detectors on an input of n singly occupied modes is
  exact for this kernel: no bunched state reaches the input click pattern. UNBUNCHED would
  renormalise, which amounts to silent postselection.

## Evaluation and statistics

- **A paired-by-seed 2-SE rule on 5 seeds is coarse.** With t at 4 degrees of freedom,
  about 12 % of tests where there is no real difference still cross 2 SE. When many per-n
  tests are counted, report the false-positive expectation; here 5 of 40 crossings is
  chance level.
- **Check seed equality per pair in code.** Do not assume repetition indices align.
- **Figure-read paper values** carry about ±1 point of reading uncertainty. Do not over-read
  sub-point deltas.

## Open questions worth investigating

- The paper's hardware cost estimate assumes Nyström with 20 landmarks *and* 100 shots
  together. Each was tested alone (90.2 % and 91.8 % on MNIST), never combined.
- Is there a task where the indistinguishable kernel beats both B3 and B4? It would need
  an interference-dependent structure, not a learned embedding a classical kernel can
  reuse.
- Shot-budget comparison: at a matched number of circuit evaluations, does the photonic
  kernel lose further to classical controls that need no sampling?
