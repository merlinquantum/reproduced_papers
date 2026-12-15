# Insights — ML on Quantum Experimental Data (Cho & Kim 2024)

Durable notes for later reproductions of "classical ML on quantum data" papers: kernel methods on shadows, correlation-matrix regression, and phase classification. Evidence and run IDs are in `LOG.md`; results are in `README.md`.

## Scientific findings worth carrying forward

- **Always run a simple local baseline on the same shadows.** A linear or RBF SVM on one- and two-qubit Pauli expectation estimates (3n + 9·bonds features), using the same snapshots, splits and C grid, matched the shadow kernel on ℤ2⊗ℤ2 and TRS SPT phases, and on a no-symmetry ensemble of exp(iθP) gates. It beat the kernel on a Haar-random no-symmetry ensemble (0.005 vs 0.465 error), and was about 34× faster throughout. A claim that an elaborate quantum-data kernel is *needed* is untested until this control is run.
- **The no-symmetry case is weak evidence of method failure.** With Haar-random two-qubit gates, the trivial and SPT circuits have different local reduced states, which a local RBF model separates easily. A shadow kernel averaged over all qubits washes this out. The gate ensemble decides the outcome: with exp(iθP) gates over all 16 two-qubit Paulis, a weaker scrambler, the shadow kernel succeeds (0.015 error) where it fails with Haar gates (0.465). A reported "failure without symmetry" therefore says as much about the gate ensemble as about the method.
- **The test labels limit regression accuracy, not the learner.** KRR on mitigated noisy labels reached within 3% of KRR trained on exact labels (0.0223 vs 0.0216 at N = 200). The mean predictor scores 0.063. The noise-to-learning link is therefore weak once mitigation works, and kernel choice dominates (Gaussian/NTK ≈ 0.021 vs Dirichlet 0.059).
- **Purification is not the same as correctness.** McWeeny purification removes incoherent errors well (raw 0.024 → 0.006 training RMSE) but barely helps against coherent errors (0.0215 → 0.0172 on a photonic chip with miscalibrated beam splitters). A miscalibrated circuit still prepares a valid Slater determinant, just the wrong one.
- **Cleaner labels move the ridge optimum.** With simulated labels cleaner than hardware labels, RMSE rises monotonically with λ (no interior minimum). "Robust across λ" claims depend on the label noise level.
- **Equal-noise ablations are cheap and decisive.** Hardware SPT and trivial circuits differ in depth, so noise is phase-dependent and could itself be the classifier's signal. Rerunning with both phases at equal noise (`data.spt.noise_mode = "equal"`) rules this confound in or out in minutes.

## Metric and protocol ambiguities to resolve early

- **RMSE of a correlation matrix.** All 144 entries or off-diagonal only, per point or pooled, raw or purified predictions? The paper's text value (0.0168) is reproduced only with purified predictions. Log several definitions in the first run.
- **Shadow-kernel normalization and kernel-PCA projection.** The raw shadow kernel is dominated by state-dependent self-overlap under phase-dependent noise. Normalize K(ρ,σ)/√(K(ρ,ρ)K(σ,σ)), and fit the PCA on training states only (inductive).
- **Random-circuit layer order.** In-layer gate order (single-qubit gates before or after the CX gates) can flip results. Printed classifier weights from the paper are a good discriminator: they work only on the matching state ensemble (0.042 vs 0.404 error).
- **Unspecified control states.** For "the control does not separate" claims, an entangled control separates trivially from product states at depth 0. Record the construction and treat depth-0 control results as construction-dependent.
- **Small-n verdicts.** With 5 seeds, a 2× change in mean error (MEM 0.044 → 0.018) can still be within the 95% CI. Apply the tie rule before calling a direction "supported".

## Implementation pitfalls and debugging heuristics

- **String-order cost explodes without symmetry.** The no-symmetry SPT states have MPS bond dimension 64, against ≤ 4 with symmetry. A full-chain contraction costs O(χ⁴) per string, about 40 h in total. Cache left environments and use χ³ transfer matrices: this gives the same values in minutes. Estimate compute on the worst variant.
- **Surface-code shadows.** Sampling from an MPS (quimb CircuitMPS, |0_L⟩ from the statevector SVD) takes about 0.01 s per 300 snapshots, against 0.4 s per snapshot for statevector sampling, and gives the same distribution.
- **Seeded named RNG streams** (`rng_for(seed, stream)` with a fixed registry) make caches reusable across experiments. Append new streams; never renumber, or old caches become invalid.
- **Confirm cache equivalence after code changes** by regenerating one cached input and comparing it bit-for-bit (`utils/check_spt_cache_equivalence.py`), instead of rerunning everything.
- **Test new evidence utilities end to end at tiny size before launch.** Two of three benchmark attempts here failed on trivial bugs that a ten-second test catches.

## Photonic translation (MerLin)

- **Free-fermion one-body observables are native to linear optics.** For single photons in distinct input modes, ⟨a_i†a_j⟩ equals the fermionic correlation matrix C = QQᵀ, whatever the bosonic statistics or the photons' distinguishability. Givens rotations map to beam splitters. Use this as a physics test: noiseless output must equal ED to 1e-10 and stay unchanged when indistinguishability changes.
- **Stabilizer-state experiments do not translate meaningfully.** SPT, surface-code and Rényi experiments on qubit stabilizer states need post-selected entangling gates in linear optics, which keeps no photonic role. 44 qubits would need 88 modes and 44 photons.
- **MerLin patterns that worked:**
  - one frozen `QuantumLayer` per measurement setting;
  - Givens angles fed as batched input parameters;
  - `ComputationSpace.FOCK` with `MeasurementStrategy.probs`;
  - numpy multinomial sampling on the exact probabilities.

  This is about 2× cheaper per data point than the qubit Pauli-trajectory simulator.
- **MerLin gotchas:**
  - `input_parameters` bind in circuit-appearance order, not by name, and a wrong order fails silently.
  - `BS.Ry(φ)` rotates by φ/2, so a Givens angle θ needs `BS.Ry(2θ)`.
  - Source noise (indistinguishability) needs FOCK.
  - The installed package and `merlin.__version__` can disagree; record both.
- **Scaling:** the FOCK space for 6 photons in 12 modes has C(17, 6) = 12,376 outcomes. Larger systems need sampling backends, or the analytic one-body formula when only C is required.

## Scaling limitations and negative results

- **44 qubits is simulable here** because the states are near-Clifford, low-bond-dimension MPS. Scaling "to 44 qubits" therefore does not demonstrate classical hardness.
- **Unavailable hardware data cap the evidence level.** A calibrated depolarizing-plus-readout model matches one statistic per task. It cannot test claims about coherent errors, crosstalk or drift, nor "works on experimental data" claims.
- **Not reproduced:** the Dirichlet kernel gap (×1.5) and the E3 interior λ minimum. Both are plausibly label-noise or kernel-detail effects; neither was tuned.

## Promising follow-ups

- Two no-symmetry ensembles have now been compared (Haar: the SVM wins; exp(iθP): tie). Still open: harder phases where the local reduced states match, to find where the shadow kernel is genuinely needed.
- Run more seeds for E10 to resolve the MEM effect (C13).
- If the ibm_sherbrooke data become available, rerun the same pipelines on them: the code takes hardware data through the same dataset interface.
- Add coherent-error models to the qubit simulator, to test whether McWeeny's weakness against coherent errors also affects the paper's hardware result.
