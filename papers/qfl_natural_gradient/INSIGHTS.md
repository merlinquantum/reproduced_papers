# Insights — Federated Quantum Natural Gradient Descent (arXiv:2209.00564)

Durable lessons for future reproductions of optimizer, natural-gradient and quantum-federated-learning papers.

## Scientific findings

- **Untuned baselines manufacture optimizer advantages.** The paper's FQNGD margins (0.4–1.3 points over single, untuned runs) disappear once every optimizer gets its own validation-tuned learning rate on an equal grid. Differences then shrink to within ±0.5 points, with p ≥ 0.14 over 5 paired seeds. For any optimizer-comparison claim, tune every optimizer before comparing anything.
- **Natural gradient beats plain SGD, not Adam.** FQNGD consistently needs fewer rounds than SGD to reach a cost target, but tuned Adam is as fast or faster. Adagrad sits in between. This pattern held on the gate circuit and, more weakly, on the photonic mesh.
- **Communication claims reduce to rounds.** When every optimizer uploads one gradient-sized vector per round, bytes per round are identical. Any saving must come from fewer rounds, and FQNGD also pays extra metric measurements per round (+6 % circuits on the gate model). Report bytes per round, rounds to target and circuits per round together.
- **Federated averaging of natural gradients is not centralized natural gradient.** With full local batches on IID clients, the federated aggregate of raw gradients equals the centralized gradient exactly, so SGD, Adagrad and Adam are unaffected by federation. FQNGD is affected, because the average of per-client g_k⁻¹∇L_k differs from g⁻¹∇L. Here centralized FQNGD reached the cost target in 28 rounds against 59 federated.
- **Adaptive optimizers at large learning rates amplify float32 rounding.** Centralized and federated Adam and Adagrad start equal to about 1e-7 and drift to differences of about 1e-1 in cost over 200 updates. That produces up to 1 point of per-seed test-accuracy difference with no algorithmic cause. Treat per-seed differences of that size as noise, not as effects.
- **A matched classical control is cheap and decisive.** A 101-parameter MLP on the same 8 features matched every quantum system (96.8 % with Adam), converged fastest, and trained in 0.4 s. It also sits 2 points below the paper's numbers, which localizes the paper gap to the shared, inferred protocol rather than to the quantum model.
- **Check whether the circuit is near-linear.** A softmax regression on the circuit's input features matched the 8-qubit, 4-layer VQC (96.1 %), while an MLP-64 reached 99.1 %. When train and test accuracy are equal and a linear model matches the circuit, the circuit's readout and depth are the bottleneck, not the data.

## Implementation pitfalls

- **g⁺ notation.** The paper writes g⁺ for both the metric and its pseudo-inverse. The update applies it to the gradient, so it must be the (damped) inverse. Verify any block-diagonal metric against the exact Fubini-Study metric from the full state Jacobian; here they agree to 10⁻¹⁰ inside each rotation family.
- **The metric's factor 1/4** (generator σ/2) is often dropped in papers. It only rescales the learning rate, so tuning absorbs it, but say which convention is used.
- **Where the baseline optimizer state lives** (server or client) is rarely stated and matters for Adam and Adagrad. The server-side (FedOpt) choice is the one consistent with gradient-only uploads.
- **PCA on full MNIST pixels can exhaust memory.** Use `eigh` of the covariance with float32 pixels, and fix component signs deterministically (largest loading positive) so features are reproducible.
- **float32 is adequate for the gate simulator.** Cost curves matched float64 to 4·10⁻⁷ at half the runtime. Use float64 for the MerLin QGT solve, which is conditioned only by the 10⁻³ damping.

## Photonic translation (MerLin)

- **What to map.** For an optimizer paper the role to preserve is the optimizer geometry, not the gate layout. Map the circuit to an interferometer and keep the exact quantum geometric tensor over its phases. A dual-rail CNOT emulation is probabilistic and postselected, so it is a poor stand-in.
- **The exact QGT is computable** as g_ij = Re[⟨∂_iψ|∂_jψ⟩ − ⟨∂_iψ|ψ⟩⟨ψ|∂_jψ⟩] from `jacfwd` of `torch.view_as_real(amplitudes)`, batch-averaged. Validate it against the finite-difference fidelity Hessian. The mesh metric is rank-deficient (94 of 112 here), because of gauge phases that the damping regularizes.
- **`functional_call` does not work on `QuantumLayer`.** It silently returns a zero Jacobian, because the layer reads its phases from the plain list `layer.thetas`. Assign `layer.thetas[0] = theta` instead, and test that the Jacobian is nonzero.
- **The cost is the Jacobian.** A seeded 128-row subsample per client batch kept FQNGD at about 4× the cost of first-order optimizers (592 s vs 148 s per run).
- **UNBUNCHED output sizes C(m, n) constrain readouts.** For 8 modes none of 28, 56 or 70 is divisible by 3. Check divisibility before planning a fixed-group readout, or budget for a trainable readout head and its re-tuning.
- **Photonic optimizer behavior differs from the gate model.** On the mesh, SGD at its tuned learning rate never reached cost 0.2, while FQNGD did in 25 rounds. Optimizer rankings do not transfer automatically between circuit families, so state a preservation criterion before running the adaptation.

## Process heuristics

- Declare the comparator-selection rule and the edge cases (unreached targets, unavailable resource counts, N/A axes) in the comparison plan, not at analysis time.
- Generate every reported table from structured artifacts. Hand-typed numbers were wrong twice in this reproduction and were caught only by cross-checking against the JSON.
- Keep the host awake during long sweeps. A suspended host resumes runs correctly but corrupts their wall-clock times; exclude overlapping runs from timing only.

## Promising directions

- A trainable photonic readout head, to test the ternary task and whether readout capacity, not optimizer choice, limits accuracy.
- Re-tuning deeper circuits: depth 8 gained about 0.7 point with Adam on the binary task at an untuned learning rate.
- A structured, built-in QGT for MerLin interferometers, which would make natural-gradient and trainability studies cheap.
