# Paper Analysis — Cho et al. 2023, arXiv:2310.19416

**Title:** Machine learning on quantum experimental data toward solving quantum many-body problems.
**Authors:** Gyungmin Cho, Dohun Kim (Seoul National University).
**Version analysed:** arXiv v1 (30 Oct 2023; the only arXiv version). Published later as Nat. Commun. 15, 7552 (2024); the journal version was **not** read and may differ.

Sources read:

- `data/ml_on_quantum_experimental_data/sources/arxiv_2310.19416v1.pdf` (60 pages: main text pp. 1–25, Supplementary Information pp. 26–60). The arXiv "source" download is the same PDF (no LaTeX available).
- Text extracted with PyMuPDF (scratch only). Covered in full: abstract, introduction, Classical shadow, Case 1, Case 2 (2-1, 2-2), Discussion, Conclusion, Methods, Data availability, Figs. 1–5 captions; SI Notes 1–5, Supplementary Table 1, Supplementary Figs. S1–S17 captions.
- Pages rendered as images to read equations and figure values (PDF page numbers): 4 (Eq. 1), 7 (Eq. 3), 20 (Fig. 2, zoomed crops of panels d, f, g), 22 (Fig. 3), 24 (Fig. 4), 25 (Fig. 5), 27 (Supp. Table 1, Fig. S1), 31 (Eqs. SE6, SE7), 45 (Eqs. SE18–SE19), 46 (Fig. S7, S8), 48 (Fig. S10), 56 (Eq. SE20, Fig. S17), 57 (classifier weights). Values read off figures are marked "(read from figure, ≈)".
- Companion papers relied on by the method (Huang et al., Science 377, eabk3333 (2022) [ref. 18] for the shadow kernel and Dirichlet kernel; Liu et al. PRL 130, 220603 (2023) [ref. 37] for symmetric random unitaries; Lu et al. PRX Quantum 3, 040337 (2022) [ref. 29] for measurement-assisted preparation) were **not** downloaded; details below come only from this paper.

Legend: `[S]` explicitly stated, `[I]` reasonably inferred, `[U]` unavailable. Locations: "M" = main text, "SI" = Supplementary Information.

---

## 1. Scientific contribution

### 1.1 Research problem and motivation
- Problem [S, M p.2–3]: use classical ML on data measured on a noisy (NISQ) quantum computer to solve two many-body tasks: (i) predicting ground-state properties of a parameterised Hamiltonian (regression); (ii) classifying quantum phases (classification).
- Motivation [S, M p.2–3]: theory (Huang et al. 2022, ref. 18; ref. 22) shows that classical ML on quantum data (e.g. classical shadows) can be provably efficient and, under complexity conjectures, strictly more powerful than classical-only computation; but noise in hardware data limits applicability and scalability, so quantum error mitigation (QEM) is needed during and after data acquisition.

### 1.2 Primary contributions / claimed novelty
- [S, M p.3] First experimental verification (on 127-qubit IBM `ibm_sherbrooke`) of the "classical ML on quantum data" approach of ref. 18 for:
  - regression of ground-state correlation matrices of a 12-site 1D random-hopping model, with a tailored error-reduction pipeline (DD, Pauli twirling, post-selection, McWeeny purification, parity measurement via circuit recompiling);
  - SPT vs trivial phase classification on 44 qubits without translational invariance (extending refs. 26, 27), using classical shadows and a shadow kernel;
  - topologically ordered (d=5 surface code, 25 data qubits) vs trivial phase classification using measurement-assisted state preparation (ref. 29) at O(1) depth, plus "virtual gates" applied by post-processing classical shadows.
- [S, M p.10–11] An interpretable ML classifier (linear SVM on subsystem Rényi-2 entropies) extracted from data that outperforms the Rényi-2 topological entanglement entropy (TEE) classifier.
- Technical novelties [S, SI Note 3]: parity measurement by absorbing the basis-change layer into the Givens network (no extra two-qubit gates, SE15); virtual (adaptive and data-generating) gates on classical shadows (Corollary 1, SE4–SE5).

### 1.3 Hypotheses (explicit or implicit)
- H1 [I]: With sufficient error reduction, hardware data are accurate enough for KRR to reach low RMSE on noiseless (ED) test targets.
- H2 [S, M p.7–8]: Nonlinear information in classical shadows (shadow kernel) lets ML classify SPT phases where linear observables / string order parameters (SOPs) fail without translational invariance.
- H3 [S, M p.10]: Topological order is robust: the topological/trivial boundary persists for trivial-phase circuit depth d_LU below ≈ (d_code−1)/2.

### 1.4 Assumptions
- [S, SI 5.1 / 5.4] The theoretical guarantee of ref. 18 assumes training and test data in the same phase; the paper's hopping task spans multiple phases (assumption knowingly violated).
- [S, M p.6–7] States obtained by applying (symmetric) local random unitaries to a fixed-point state remain in the same phase (model-independent data generation, refs. 36, 37).
- [S, SI 3.4] The hopping-model ground state is a Slater determinant, so the correlation matrix is idempotent (justifies McWeeny purification).
- [S, SI 2.1] Haar(2)^⊗n random measurements satisfy 2- and 3-design conditions for the shadow estimators.
- [S, SI 5.4] A modified shadow kernel (SE7) is used "for numerical stability" instead of Eq. 3, slightly deviating from the theory.

### 1.5 Primary claims (summary; full inventory in §5)
- C1: KRR trained on 200 error-mitigated hardware data points predicts 12-site hopping-model correlation matrices with average test RMSE 0.0168 (10,000 ED test points), decreasing with N_data.
- C2: Error reduction is necessary/beneficial for regression (training-data RMSE improves vs raw 0.0244; noisy simulations confirm).
- C3: The trained model transfers to the SSH Hamiltonian (correlation matrix and edge correlation across the topological transition) without new experiments.
- C4: Shadow-kernel PCA + Gaussian SVM classifies SPT (ℤ2⊗ℤ2 or TRS-protected) vs trivial on 44 qubits with near-zero error, where SOPs fail; without symmetry constraints classification fails.
- C5: The SPT classifier trained on fixed-point-derived data generalises to DMRG ground states of the cluster-Ising Hamiltonian (39/40 correct; mean success 0.945 over 10 repeats).
- C6: Topologically ordered (d=5 surface code) vs trivial states separate by unsupervised kernel PCA at d_LU=0; separation fades beyond d_LU ≈ 2; no separation for a non-topological control.
- C7: Overall, classical ML on quantum experimental data is scalable and effective for systems up to 44 qubits.

### 1.6 Secondary claims / observations
See §5, C8–C16 (scaling log N ~ O(1/RMSE); kernel ranking; λ robustness; TRS dispersion; ML-extracted classifier beats Rényi-2 TEE; MEM improves classification; virtual gate unbiasedness; parity recompiling reduces error; depolarizing noise disperses data).

### 1.7 Stated limitations
- [S, M p.4] Classical shadows can be inferior to direct measurement because randomized measurements restrict available QEMs; hence direct measurement for regression, shadows for classification.
- [S, M p.10] Measuring topological string operators needs only O(1/ε²) shots but degrades away from the fixed point; TEE avoids this but needs more measurements than used here.
- [S, M p.10] Black-box nature of ML (addressed by the Fig. 5 experiment).
- [S, SI 5.4] Deviations from theoretical assumptions (multi-phase training data; modified shadow kernel).
- [S, M p.14] Data available only on request (no public dataset/code).

---

## 2. Method

### 2.1 Classical shadows (M Eq. 1; SI Eqs. SE1–SE5)
- [S, M Eq. 1] For each of T repetitions: apply U^(t) = ⊗_{i=1}^n U_i^(t), each U_i^(t) Haar-random on U(2); measure in computational basis to get b^(t) ∈ {0,1}^n. Shadow S_T(ρ) = {(b^(t), U^(t))}_{t=1}^T.
- Estimator [S, Eq. 1 / SE1]: σ̂_T(ρ) = (1/T) Σ_t ⊗_i (3 U_i^(t)† |b_i^(t)⟩⟨b_i^(t)| U_i^(t) − I_2); E[σ̂_T] = ρ.
- Variance bound [S, SE3]: Var(ô) ≤ 2^{2·locality(O)} ... ‖O‖²_∞ ("2^{2 locality} or 4^{locality}" form; text garbled; see ref. 15) [I].
- Virtual gate (Corollary 1) [S, SE4–SE5]: for product unitary V = ⊗V_i, Tr(O V ρ V†) is estimated without bias from the original shadows by post-processing (equivalently replacing each U_i by U_i V_i†) [I for the explicit implementation], with the same variance bound.
- Pauli twirling applied to every one of the T randomized-measurement circuits when acquiring shadows [S, SI 3.2].

### 2.2 Regression: kernel ridge regression (M Eq. 2; Methods; SI SE17–SE19)
- Target [S, M p.4–5]: f(x) = Tr(O ρ(x)) with O ranging over the site correlations ⟨a_i† a_j⟩; outputs assembled into a 12×12 correlation matrix C_ij = ⟨a_i† a_j⟩.
- Predictor [S, Eq. 2 / SE17]: f̂(x_new) = Σ_{i,j=1}^{N_data} k(x_new, x_i) (K + λI)^{-1}_{ij} f(x_j), K_ij = k(x_i, x_j).
- Loss [S, Methods p.12 / SE18]: w* = argmin_w Σ_i ½|wᵀφ(x_i) − f(x_i)|² + (λ/2)‖w‖²₂.
- Kernels [S, SE19, rendered p.45]; each raw kernel k̃ normalized as k(x,x') = k̃(x,x') / sqrt(k̃(x,x) k̃(x',x')):
  - (modified) Dirichlet (SE19a): k̃(x,x') = Σ_{i≠j} Σ_{k_i=−3}^{3} Σ_{k_j=−3}^{3} cos(π(k_i(x_i − x_i') + k_j(x_j − x_j'))).
  - Gaussian (SE19b): k̃(x,x') = exp(−α‖x − x'‖²₂), α = N_data² / Σ_{i=1}^{N_data} Σ_{j=1}^{N_data} ‖x_i − x_j‖²₂ (inverse mean pairwise squared distance over training inputs).
  - NTK (SE19c): k̃ = k^(NTK)(x,x') computed with the `neural-tangents` package; network architecture (depth, width, activation, parameterisation) `[U]`.
- Hyperparameter λ [S, SI 5.1.4]: grid {0.0125, 0.025, 0.05, 0.125, 0.25, 0.5, 1, 2, 4, 8}; selected by minimum RMSE on 1,000 validation points disjoint from the test set; λ = 0.05 used for Fig. 2. Whether λ was re-selected per kernel / per N_data `[U]`.
- Whether a single multi-output KRR (shared λ) or one KRR per matrix element is used: mathematically identical with a shared kernel and λ [I]; how real/imaginary or symmetric entries are handled `[U]` (states are real so C is real symmetric [I, SI 3.5]).
- Post-processing: McWeeny purification C_{k+1} = C_k²(3I − 2C_k) (SE8) applied to raw experimental C_exp and to ML predictions C_ML for the plotted matrices [S, SI 3.4]; number of iterations `[U]`; whether purification was applied before computing reported RMSE `[U]`.

### 2.3 Hamiltonians, state preparation and measurement for regression
- Random hopping [S, Fig. 2a; SI 5.1]: H_hop(x) = Σ_{i=1}^{n−1} x_i a_i† a_{i+1} + h.c., n = 12, open chain, x ∈ [0,2]^{11} sampled uniformly. Ground state half-filled (6 fermions) [S, SI 3.3]. Note positive sign convention [S, Fig. 2a].
- SSH [S, Fig. 2a; SI 5.1.5]: H_SSH = Σ_i (v a†_{2i−1} a_{2i} + w a†_{2i} a_{2i+1}) + h.c.; equivalent to H_hop with x = (v, w, v, w, …, v) for n = 12 [I]. v = 1, w ∈ {0.25, 0.50, …, 1.75}.
- Preparation [S, Fig. 2b; SI 3.5, Facts 3–5, SE9–SE13]: diagonalize the single-particle matrix, keep occupied orbitals (ε_i < 0) to form Q (M×N), Givens-decompose Q, and implement each Givens rotation 𝒢(θ) = 𝒰(G(θ)) as a 2-qubit gate (SE12) on |1…10…0⟩ (6 ones, 6 zeros per Fig. 2b). Total 36 Givens blocks, each 2 CNOTs (Fig. S7: R_Y(π/2)⊗·, CNOT, R_Y(θ)⊗R_Y(θ), CNOT, R_Y(−π/2)) [S, SI 5.1.3]; CNOT = ECR(π/2) + single-qubit gates (Fig. S1).
- Observables [S, M p.5; SI 3.5]: Jordan–Wigner; ⟨a_i†a_i⟩ = ½(1 − Z_i) measured in Z basis; for j = i+1, ¼(X_iX_{i+1} + Y_iY_{i+1}) measured by a basis rotation U_p† = 𝒰(G(π/4)) (SE14) absorbed into the last Givens layer (SE15, "parity measurement via circuit recompiling"); general i≠j via fermionic swaps by adjusting Givens angles [S, SI 3.5 end; details in ref. 14 `[U]`]. Number of distinct measurement circuits per data point `[U]`.
- Shots [S, M p.5]: 20,000 measurements to obtain each ⟨a_i†a_j⟩. Whether 20,000 is per circuit, per observable, or split across the 5 Pauli-twirl instances `[U]`.
- Error reduction [S, Methods p.13; SI 3.1–3.5]: DD sequence [X(+π), Y(+π), X(−π), Y(−π)] (or [X(+π), X(−π)] if too short) on idle qubits; Pauli twirling with 5 twirled instances per circuit, P uniform over 2-qubit Paulis before each ECR and P' = ECR·P·ECR† after; post-selection on particle number (= 6); McWeeny purification; parity measurement via recompiling.
- Qubits [S, SI 5.1.2]: ibm_sherbrooke [87, 88, 89, 74, 70, 69, 68, 67, 66, 73, 85, 84].
- Test targets: exact diagonalization (free-fermion correlation matrix) [S, M p.6].

### 2.4 Classification: shadow kernel, kernel PCA, SVM (M Eq. 3; Methods; SI 2.2, 5)
- Shadow kernel, main text [S, Eq. 3]: k_shadow(S_T(ρ), S_T(ρ̃)) = exp{ (τ/T²) Σ_{t,t'=1}^{T} exp[ (γ/n) Σ_{i=1}^{n} Tr(σ_i^(t) σ̃_i^(t')) ] }, σ_i^(t) = 3U_i^(t)†|b_i^(t)⟩⟨b_i^(t)|U_i^(t) − I_2; τ, γ > 0; cost O(nT²).
- Modified shadow kernel actually used [S, SI SE7, rendered p.31]: same with prefactor τ/(T(T−1)) and sum over t ≠ t'. (Note: t ≠ t' only makes sense within the same state; across two distinct states the exclusion is ambiguous, see §6.)
- Hyperparameters [S, SI 5.2.4, 5.3.4]: τ = γ = 1 in both classification experiments.
- Kernel PCA [S, Methods p.12; SI 5]: diagonalize the kernel matrix K_ij = k_shadow(S_i, S_j); keep the first 2 principal components (2D projection). Whether K is centred (standard kernel PCA) `[U]`; whether test points are projected using training-set eigenvectors or PCA is fit on train+test `[U]`.
- SVM [S, SI 5; 5.2.4]: scikit-learn kernel SVM with Gaussian (RBF) kernel in the 2D PCA space; α = 1/(n_feature Σ_ij |X_ij − E(X)|²), n_feature = 2, E(X) = (1/(n_feature N_data)) Σ_ij X_ij [S]; this matches sklearn's `gamma='scale'` = 1/(n_features·Var(X)) only if the sum is normalized by N_data·n_feature [I]. Reported values: α = 7.87 (ℤ2⊗ℤ2, Fig. 3e), α = 18.8 (TRS, Fig. 3f) [S, SI p.51]. SVM C parameter `[U]` (likely sklearn default 1.0 [I]).
- Fig. 4 (topological) uses kernel PCA only, 1st principal component (unsupervised) [S, M p.10, Fig. 4c caption]; "ML model trained by following the same procedure as in Case 2-1" [S].

### 2.5 Data generation for SPT vs trivial (Case 2-1; SI 5.2)
- Fixed points [S, M p.7; SI 5.2.2]: ground state of H_ZXZ = −Σ_i Z_{i−1}X_iZ_{i+1} (1D cluster state, SPT) and H_X = −Σ_i X_i (|+⟩^{⊗n}, trivial), n = 44, periodic boundary conditions.
- Symmetric local random unitaries, two layers [S, SI 5.2.3; Fig. 3b]:
  - ℤ2⊗ℤ2 (generated by X_even, X_odd): sample P ∈ {I, X1, X2, X1X2} uniformly and θ ∈ [0, 2π] uniformly, apply e^{iθP} on "the corresponding qubits" (two-qubit gates).
  - TRS 𝒯 = (Π_i X_i)K: same with P ∈ {I, Z1, Z2, Z1Y2, Z2Y1, Z1X2, X1Z2}.
  - Gate layout (brick-wall pairing, which pairs, offset between the two layers) `[U]` (Fig. 3b shows boxes of 1–2 qubits) — see ref. 37.
  - "No symmetry constraints" random unitary set `[U]`.
- Not translationally invariant: each gate gets independent random P, θ [S, M p.7].
- Shadows: T = 100 per data point [S, M p.8].
- Qubits [S, SI 5.2.1]: 44-qubit ring on ibm_sherbrooke [126, 112, 108, 107, 106, 105, 104, 103, 102, 101, 100, 99, 98, 91, 79, 80, 81, 72, 62, 61, 60, 59, 58, 71, 77, 76, 75, 90, 94, 95, 96, 109, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125].
- Cluster-state preparation circuit (H + CZ ring, depth) `[U]` [I: standard H layer + CZ ring].
- Error reduction: DD and Pauli twirling (all T circuits) [S, Methods; SI 3.2].
- SOP baseline [S, Fig. 3c]: S_ab = Z_a X_{a+1} X_{a+3} … X_{b−3} X_{b−1} Z_b, lengths |a−b| ∈ {3, 5?, …, 43} (axis ticks 3, 11, 19, 27, 35, 43), measured directly on hardware; error bars = std over 300 SOPs. Which states / how many SOP instances `[U]`.

### 2.6 Cluster-Ising test data (Fig. 3g; Methods; SI Note 4)
- H_CI = −J Σ_i Z_i X_{i+1} Z_{i+2} − h1 Σ_i X_i − h2 Σ_i X_i X_{i+1}, J = 1 [S, M p.8; Methods p.13 (signs lost in extraction; M p.8 and SI p.43 show negative signs)].
- Ground states by DMRG/MPS, bond dimension χ = 100, 44 qubits; classical shadows via perfect sampling (Ferris & Vidal, ref. 42) [S, Methods p.13]. Boundary conditions (open vs periodic) for DMRG `[U]`.
- Sampling region [S, SI p.43]: h1 ∈ [0.0, 1.6], h2 ∈ [−0.8, 1.6]; 40 test points, 20 per phase; ground-truth phase from SOP expectation of the DMRG ground state (Fig. 3g background) [S]. T for these shadows `[U]` [I: T = 100 to match training].
- Model: trained on the hardware ℤ2⊗ℤ2 data [S, M p.8].

### 2.7 Topological vs trivial (Case 2-2; SI 3.6–3.7, 5.3)
- Fixed point [S, M Eq. 4; SI SE16]: |0_L⟩ = Π_{p=1}^{N_p} (1/√2)(I + B_p)|0⟩^{⊗n}, B_p = Π_{i∈p} X_i (X-plaquettes); d_code = 5 surface code, 25 data qubits + 36 ancillas (61 qubits total) [S, SI 5.3.1]; ground state of H = −Σ_s A_s − Σ_p B_p, A_s = Π Z, B_p = Π X [S, SI 5.3.2].
- Measurement-assisted preparation [S, M p.9; SI 3.6, Figs. S4, S5; Fig. 4a]: Hadamard on plaquette ancilla, CNOTs ancilla→data (8 CNOTs per plaquette including 4 extra due to heavy-hex bridging via 2 extra ancillas initialised to |0⟩), measure ancilla; outcome m_p yields (I + (−1)^{m_p} B_p)/√2; fix with adaptive Pauli Z on grouped data qubits (Fig. S4). O(1) depth.
- Data generation, topological [S, SI 3.7, 5.3.3]: apply a tensor product of Haar-random single-qubit gates to |0L⟩. Both the data-generating product unitary and the adaptive Z gates are applied **virtually** by post-processing the classical shadows; only the shadow random unitaries run on hardware [S, SI p.41].
- Data generation, trivial [S, M p.9; SI 5.3.3; Fig. 4b]: random product state, then local random unitary of depth d_LU ∈ {0,…,5}, each layer = CX gates + random single-qubit gates. Layout of CX gates `[U]`; single-qubit distribution (Haar?) `[U]`.
- Non-topological control [S, M p.10, Fig. 4d]: "randomly sampled state with the same gate complexity for preparing |0L⟩ but without any topological order" — construction `[U]`.
- Shadows: T = 300 [S, M p.10]; 20 data points per phase [S, M p.10]; SI 5.3.3 says 10 training data per phase. Fig. 4c shows ~20 points per class per d_LU [read from figure].
- Hyperparameters τ = γ = 1 [S, SI 5.3.4].
- Qubits [S, SI 5.3.1]: [77, 76, 101, 102, 103, 105, 106, 107, 78, 92, 93, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 72, 73, 74, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 53, 54, 55, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 34, 35, 36, 23, 24, 25, 29, 28, 27, 31, 32] (25 data qubits highlighted in Fig. S14; which ones `[U]` from text).

### 2.8 Interpretable classifier (Fig. 5; SI 5.4)
- 9 qubits [117–125] (3×3 grid, Fig. S17); only subsystem [1, 2, 5, 6] (2×2 block) measured; MLE-QST (ref. SI-31, Smolin et al.) to reconstruct RDMs [S, SI 5.4.1, 5.4.3].
- Phases: topologically ordered vs trivial, 10 data points each, generated by 2 layers of CX + arbitrary single-qubit gates on each fixed-point state [S, M p.10; SI 5.4.2]. The 9-qubit topological fixed-point state and the trivial fixed point `[U]`.
- Feature map [S, SE20]: φ(ρ) ∈ ℝ¹⁵ = Rényi-2 entropies S^(2)(ρ_A) = −log₂ Tr(ρ_A²) for all 15 non-empty subsets A of {1,2,5,6} in the order: [1],[2],[5],[6],[1,2],[1,5],[1,6],[2,5],[2,6],[5,6],[1,2,5],[1,2,6],[1,5,6],[2,5,6],[1,2,5,6].
- Classifier [S, M p.10; SI 5.4.5]: linear SVM on φ: f_ML(ρ) = w_MLᵀφ(ρ) + w_0,ML with w_ML = [0.0780, 0.0736, 0.0232, 0.0342, 0.230, 0.103, 0.113, 0.0786, 0.0977, 0.091, 0.235, 0.254, 0.172, 0.0152, 0.171]ᵀ, w_0,ML = −2.23.
- Baseline [S, SI 5.4.5]: Rényi-2 TEE classifier f_TEE = w_TEEᵀφ + w_0,TEE, w_TEE = [1,0,0,1,0,0,−1,1,0,0,−1,0,0,−1,1]ᵀ, w_0,TEE = 0.1 ("set to minimize classification error").
- Measurement error mitigation [S, SI 3.8]: 4-qubit response matrix R from all 16 basis strings × 50,000 shots; p_MEM = R⁻¹ p_exp.
- Test sets [S, M p.11; SI 5.4.5]: 100 datasets × 6,000 simulated states (3,000 per phase); additive noise ε ∈ [−0.1, 0.1] on each S^(2)(ρ_A) (distribution `[U]`, uniform [I]).

### 2.9 Theoretical guarantees
- [S, M p.6; SI 5.1] For a single phase, ref. 18 proves optimal scaling N_data ~ log-type in 1/ε; paper observes log(N_data) ~ O(1/RMSE) empirically even in the multi-phase case.
- [S, SI 2.2, SE6] If a phase-classifying function of the form f(ρ) = Σ_{d=0}^{d_p} (1/d!) Σ_{A_1..A_d ⊆ {1..n}, |A_i| ≤ r} Tr(O_{A_1…A_d} Tr_{¬A_1}(ρ) ⊗ … ⊗ Tr_{¬A_d}(ρ)) exists, the shadow kernel can learn it with polynomial samples/time when correlation length is size-independent (ref. 18).
- [S, SI Note 2] Virtual gate estimator unbiased with unchanged variance bound (Corollary 1).
- No new theorems are proven beyond Corollary 1.

---

## 3. Resources

### 3.1 Datasets
| Dataset | Origin | Size | Location | Availability |
|---|---|---|---|---|
| D1 Hopping training data | ibm_sherbrooke, 12 qubits, mitigated ⟨a_i†a_j⟩ | 200 points, x ∈ [0,2]^11, 20,000 shots per ⟨a†a⟩ | M p.5–6; SI 5.1 | On request only [S, M p.14] |
| D2 Hopping validation | 1,000 points disjoint from test | 1,000 | SI 5.1.4 | Source (ED or hardware) `[U]`, [I] ED |
| D3 Hopping test | Exact diagonalization | 10,000 | M p.6 | Regenerable classically |
| D4 SSH test | ED, v=1, w ∈ {0.25..1.75} step 0.25 | 7 | Fig. 2f,g | Regenerable |
| D5 SPT/trivial shadows | ibm_sherbrooke, 44 qubits, T=100 | 20/phase per symmetry case (ℤ2⊗ℤ2, TRS, none) | M p.8 | On request |
| D6 SOP measurements | ibm_sherbrooke, 44 qubits | 300 SOPs (per length?) | Fig. 3c | On request |
| D7 H_CI shadows | DMRG χ=100 + perfect sampling, 44 qubits | 40 (20/phase) ×10 repeats | Methods; SI Note 4 | Regenerable |
| D8 Topological/trivial shadows | ibm_sherbrooke, 25 data + 36 ancilla, T=300 | 20/phase, trivial at d_LU=0..5 | M p.10 | On request |
| D9 Non-topological control | ibm_sherbrooke, T=300 | as D8 | Fig. 4d | On request |
| D10 9-qubit RDM tomography | ibm_sherbrooke, MLE-QST of 4-qubit subsystem | 10/phase | M p.10; SI 5.4 | On request |
| D11 Fig. 5 test | Classical simulation | 100 × 6,000 | SI 5.4.5 | Regenerable |
| D12 MEM calibration | 16 strings × 50,000 shots | — | SI 3.8 | On request |

- Preprocessing: §2.3 (post-selection, McWeeny), §2.1 (shadow estimators), §2.8 (MEM, MLE-QST).
- Splits: Case 1 200 train / 1,000 val / 10,000 test [S]; Case 2-1 10 train + 10 test per phase [S]; Case 2-2 10 train per phase [S, SI] (test split for Fig. 4 `[U]`).
- Data augmentation: random-unitary data generation is described as data augmentation for Fig. 5 [S, M p.11]; noise ε added to Fig. 5 test features [S].
- Pretrained models: none.

### 3.2 Software
- Qiskit, mapomatic (layout selection) [S, SI Note 1]; scikit-learn (SVM) [S, SI 5]; neural-tangents (NTK) [S, SI 5.1.1]; DMRG/MPS library `[U]`; MLE-QST implementation (Smolin et al.) `[U]` library. Versions `[U]`. No code released [S, M p.14 (data only on request)].

### 3.3 Hardware
- ibm_sherbrooke, 127 fixed-frequency transmons, heavy-hex; native gates RZ(θ), SX, X, ECR(π/2) [S, SI Note 1].
- Supplementary Table 1 [S, p.27]: median T1 = 277.91 µs, T2 = 166.15 µs, SX error 2.262×10⁻⁴, X error 2.262×10⁻⁴, ECR(π/2) error 7.476×10⁻³, readout error 1.090×10⁻².
- Layout selection: minimum-estimated-error layout at run time via mapomatic [S].

### 3.4 Compute
- Classical ML compute not reported `[U]`; trivially small (N ≤ 200 KRR; 20–40-point kernel matrices with O(nT²) shadow kernels, n=44, T≤300) [I].
- DMRG at 44 sites, χ = 100 [S]; runtime `[U]`.
- QPU shots: Case 1 ≈ 200 points × (#circuits) × 20,000 shots [I]; others T = 100 or 300 per data point.

### 3.5 Reproduction-relevant resource note [I]
Hardware data are not public. Everything except the hardware data can be regenerated classically: free-fermion ED (n=12), stabilizer/MPS simulation of 44-qubit cluster states with depth-2 local unitaries, 25-qubit statevector simulation of the surface code + product unitaries and of trivial states with d_LU ≤ 5, and 9-qubit RDMs. A noise model (depolarizing as in SI Figs. S3, S10, S13, S16, plus hardware-like parameters from Supp. Table 1) would be needed to emulate the "experimental" aspect.

---

## 4. Experiment inventory

Complexity / difficulty ratings are this analysis' judgment [I] for a classical-simulation reproduction.

### E1 — KRR regression of hopping-model correlation matrices (Fig. 2c, 2d, inset)
- Objective: show ML on mitigated hardware data predicts ground-state correlation matrices; learning curve and scaling. Claims: C1, C2, C8, C9.
- Dataset: D1 (train, N_data ∈ {20, 40, …, 200}), D2 (val), D3 (test 10,000 ED).
- Model: KRR (Eq. 2) with modified Dirichlet, NTK, Gaussian kernels (SE19), λ = 0.05 (grid-selected).
- Baselines: none external; three kernels compared; training-data error (red line) as reference.
- Metric: RMSE vs ED on test set; error bars = std of RMSE over the 10,000 test points [S, Fig. 2d caption].
- Reported values:
  - Average test RMSE 0.0168 (model, N=200; kernel presumably Gaussian [I]) [S, M p.6].
  - RMSE of raw (unmitigated) training data 0.0244 [S, M p.6]; mitigated training-data RMSE (red dotted line) ≈ 0.011 (read from figure) — not stated numerically.
  - Fig. 2d (read from figure, ≈): Gaussian/NTK RMSE ≈ 0.033 at N=20 → ≈ 0.022–0.023 at N=200; modified Dirichlet ≈ 0.16 (N=20), 0.15 (40), 0.115 (60), 0.077 (80), 0.060 (100), 0.048 (120), 0.043 (140), 0.041 (160), 0.040 (180), 0.040 (200), large error bars (up to ±0.17 at N=20).
  - Inset (≈): 1/RMSE vs log10(N_data) ∈ [1.3, 2.3] approximately linear; NTK/Gaussian ≈ 35 → ≈ 57; Dirichlet ≈ 7 → ≈ 30.
  - Fig. 2c: predicted (Gaussian) vs ED correlation matrix for a specific x (shown in Fig. 2a), visually near-identical, colour range [−0.4, 0.4].
- Hyperparameters: λ grid {0.0125, …, 8}; λ = 0.05; Gaussian α = N²/ΣΣ‖x_i−x_j‖². Optimizer: closed form. Seeds: `[U]`. Hardware: ibm_sherbrooke 12 qubits. Compute: `[U]`.
- Implementation complexity: low (classical); data generation medium (Givens circuits + noise model). Reproduction difficulty: medium (hardware data unavailable; RMSE definition ambiguous).

### E2 — Transfer to SSH (Fig. 2e, 2f, 2g; Fig. S9)
- Objective: show the hopping-trained model predicts SSH properties including edge correlations. Claim: C3, C9.
- Dataset: D4; model from E1 (N=200).
- Metric: RMSE of correlation matrix vs ED (Fig. 2f); edge correlation ⟨a_1†a_n⟩ vs w (Fig. 2g), ED curve and phase boundary w = 1.
- Reported (≈, read from figure): Fig. 2f RMSE at w = 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75:
  - Gaussian ≈ 0.014, 0.009, 0.007, 0.010, 0.011, 0.009, 0.0095
  - NTK ≈ 0.013, 0.010, 0.0065, 0.0075, 0.009, 0.009, 0.009
  - Dirichlet ≈ 0.043, 0.038, 0.012, 0.024, 0.027, 0.053, 0.048
  - Fig. 2g: ED edge correlation ≈ −0.01 (w=0.25) to ≈ 0.32 (w=1.75), rising through ≈ 0.08 at w=1; Gaussian/NTK track ED (≈0.32–0.33 at 1.75); Dirichlet deviates (≈0.08 at 1.25–1.5, ≈0.16 at 1.75).
  - Fig. 2e: v = w = 1 correlation matrix, prediction ≈ ED.
  - Fig. S9: ED edge correlation for n=100 and n=12 shows sharp change near w=1.
- Complexity: low. Difficulty: low–medium (depends on E1).

### E3 — λ sensitivity (Fig. S8)
- Objective: KRR robust across λ. Claim: C10.
- Reported (≈): validation/test RMSE ≈ 0.0190 (λ=0.0125), minimum ≈ 0.0183 near λ = 0.05–0.125, rising to ≈ 0.0225 (λ=1), ≈ 0.026 (2), ≈ 0.031 (4), ≈ 0.0378 (8). Kernel used `[U]` [I: Gaussian].
- Complexity: low. Difficulty: low.

### E4 — Noisy simulation of the regression task (Fig. S10)
- Objective: show error mitigation improves ML performance and how error scales with noise. Claim: C2.
- Setup: noisy simulation "in addition to existing hardware errors" with depolarizing p_single, p_two and measurement error p_m = (0.001, 0.01, 0.01) × multiplicative factor ∈ {0, …, 6}; 100 instances; mitigation pipeline applied [S].
- Metric: RMSE of training data (blue) and of ML predictions on 10,000 test points (orange).
- Reported (≈): training-data RMSE ≈ 0.004 (factor 0), 0.006 (1), 0.010 (2), 0.014 (3), 0.019 (4), 0.025 (5), 0.032 (6); ML RMSE ≈ 0.017 (0), 0.018 (1), 0.019 (2), 0.022 (3), 0.025 (4), 0.029 (5), 0.034 (6). Asterisks (hardware experiment): training ≈ 0.0095, ML ≈ 0.018.
- Complexity: medium. Difficulty: medium (base hardware noise model unspecified).

### E5 — String order parameter on hardware (Fig. 3c)
- Objective: show SOP fails to distinguish SPT vs trivial without translational invariance. Claim: C4.
- Dataset: D6; S_ab lengths 3…43.
- Reported (≈): ⟨S_ab⟩ ≈ 0 for both SPT (blue) and trivial (orange) at all lengths, small error bars except at length 3 (≈ −0.1 ± 0.1). Error bars = std over 300 SOPs.
- Complexity: low. Difficulty: low in simulation (expected ≈0 due to random symmetric unitaries).

### E6 — SPT vs trivial classification on 44 qubits (Fig. 3d, 3e, 3f; Fig. S12)
- Objective: shadow-kernel PCA + Gaussian SVM classifies SPT vs trivial under ℤ2⊗ℤ2 and TRS; fails without symmetry. Claims: C4, C7, C11.
- Dataset: D5; 20 points/phase, T = 100; 10 train + 10 test per phase.
- Model: modified shadow kernel (SE7, τ=γ=1) → kernel PCA (2 comps) → RBF SVM (α=7.87 ℤ2⊗ℤ2; 18.8 TRS).
- Baseline: SOP (E5); "no symmetry" control.
- Metric: classification error on test data; error bars = std over 10 instances.
- Reported (≈, Fig. 3d): ℤ2⊗ℤ2 ≈ 0.00; TRS ≈ 0.01; no symmetry constraints ≈ 0.37 ± 0.16 (dashed line at 0.5 = chance). Fig. 3e/f: 2D PCA projections; SPT tight cluster at PC1 ≈ +0.35 (ℤ2⊗ℤ2) / ≈ +0.2 (TRS); trivial spread along PC2 at PC1 ≈ −0.25 / ≈ −0.1, TRS more dispersed. Fig. S12: decision boundary for α ∈ {0.05, 1, 20}.
- Seeds: `[U]`; meaning of "10 instances" `[U]`.
- Complexity: medium (44-qubit MPS/stabilizer simulation of shadows). Difficulty: medium.

### E7 — Generalisation to cluster-Ising ground states (Fig. 3g; Fig. S6; SI Note 4)
- Objective: model trained on fixed-point-derived hardware data classifies H_CI ground states. Claim: C5.
- Dataset: D7, 40 test points (20/phase), h1 ∈ [0, 1.6], h2 ∈ [−0.8, 1.6], J=1, DMRG χ=100, 44 sites.
- Model: E6 ℤ2⊗ℤ2 model.
- Metric: number correct / success probability.
- Reported: 39/40 correct in Fig. 3g [S, M p.8]; average success probability 0.945 over 10 repeats [S, SI p.43].
- Complexity: medium–high (DMRG + perfect sampling; projection of new shadows into PCA space). Difficulty: medium.

### E8 — Topological vs trivial, d_LU sweep (Fig. 4c)
- Objective: unsupervised separation of d=5 surface-code states from trivial states as trivial-state complexity grows. Claims: C6, C7.
- Dataset: D8; T=300; 20 points/phase; d_LU ∈ {0,…,5}.
- Model: modified shadow kernel (τ=γ=1) + kernel PCA, 1st PC.
- Metric: qualitative separation along PC1 (no numeric error reported).
- Reported (≈): d_LU = 0: trivial PC1 ≈ 0.0–0.12, topological ≈ −0.40 (clean gap); d_LU = 1–3: topological ≈ −0.25 to −0.40, trivial spreads ≈ −0.1 to +0.3 (partial overlap); d_LU = 4–5: substantial overlap (trivial ≈ −0.4 to +0.4). Paper: boundary fades beyond d_LU ≈ (d_code−1)/2 = 2 [S].
- Complexity: medium–high (25-qubit statevector or stabilizer+local simulation, virtual gates). Difficulty: medium–high (circuit details unspecified; qualitative claim).

### E9 — Non-topological control (Fig. 4d)
- Objective: show separation arises from topological order. Claim: C6.
- Reported (≈): no separation at any d_LU, both classes spread over ≈ −0.4 to +0.45.
- Difficulty: high (control state construction `[U]`).

### E10 — Interpretable Rényi-2 classifier vs TEE; MEM effect (Fig. 5b; SI 5.4)
- Objective: extract an interpretable linear classifier; compare with Rényi-2 TEE; assess MEM. Claims: C12, C13.
- Dataset: D10 (10/phase training, hardware, MLE-QST on 4-qubit subsystem), D11 (100 × 6,000 test).
- Model: linear SVM on φ(ρ) ∈ ℝ¹⁵ (SE20); weights in §2.8.
- Baseline: Rényi-2 TEE classifier (w_TEE, w_0,TEE = 0.1).
- Metric: classification error on test sets; error bars = std over 100 test sets.
- Reported: success rate 0.942 (raw) → 0.959 (MEM) [S, SI 5.4.4], i.e. error ≈ 0.058 → 0.041; Fig. 5b (≈): ML ≈ 0.04–0.06, Rényi-2 TEE ≈ 0.32; chance line 0.5.
- Complexity: medium. Difficulty: medium (9-qubit fixed points and random circuits unspecified; but released weights allow direct evaluation).

### E11 — Virtual-gate numerical check (Fig. S2)
- Objective: virtual gate on shadows is unbiased with same variance scaling. Claim: C14.
- Setup: 5-qubit GHZ with random product unitary; estimate {Z_iZ_{i+1}}; T = 1600; 100 repetitions; Qiskit.
- Reported: exact, physical-gate, and virtual-gate estimates agree (Fig. S2a); std vs T scales identically (Fig. S2b). Numeric values not read.
- Complexity: low. Difficulty: low.

### E12 — Parity measurement via recompiling (Fig. S3)
- Objective: recompiling reduces errors relative to an explicit 𝒰_p layer. Claim: C15.
- Setup: 6-qubit random hopping, depolarizing (p_single, p_two) = (0.001, 0.01) × factor.
- Metric: RMSE; reported qualitatively "total error decreased in all depolarizing strength". Numeric values not read.
- Complexity: low–medium. Difficulty: low.

### E13 — Depolarizing noise effect on classification data (Figs. S13, S16)
- Objective: show how depolarizing noise D_p(ρ) = (1−p)ρ + pI/d changes PCA distributions (SPT: ℤ2⊗ℤ2, TRS; topological). Claim: C16.
- Reported: qualitative 2D/1D distributions vs p (values of p not extracted from text) `[U]`.
- Difficulty: low–medium.

### E14 — State-preparation verification (Figs. S11, S15)
- Objective: verify fixed-point preparation. Supports C4, C6 (data quality).
- Reported: cluster-state stabilizers ⟨Z_{i−1}X_iZ_{i+1}⟩ average 0.876 (raw) → 0.953 (MEM) [S, SI 5.2.2]; |0L⟩ stabilizers average 0.733 (raw) → 0.784 (MEM) [S, SI 5.3.2].
- Difficulty: hardware-only; in simulation equals noise-model output.

---

## 5. Claim inventory

| ID | Claim | Importance | Supporting experiments | Dependencies |
|---|---|---|---|---|
| C1 | KRR trained on 200 error-mitigated 12-qubit hardware data points predicts hopping-model ground-state correlation matrices with average test RMSE 0.0168 vs ED (10,000 test points); RMSE decreases with N_data | Primary | E1 | D1–D3; KRR (Eq. 2); kernels SE19; λ=0.05; mitigation pipeline (SI 3) |
| C2 | Error-reducing procedures are needed and improve ML accuracy (mitigated training data more accurate than raw RMSE 0.0244; noisy simulations show better ML with mitigation and degradation with noise) | Primary | E1 (red line), E4 | Mitigation pipeline; noise model; RMSE definition |
| C3 | The model trained on random-hopping data predicts SSH correlation matrices and edge correlations across the trivial/topological transition without additional experiments | Primary | E2 | E1 model; SSH ⊂ hopping family; ED |
| C4 | Shadow-kernel PCA + SVM distinguishes SPT (ℤ2⊗ℤ2 or TRS-protected) from trivial on 44 qubits with near-zero error without translational invariance, where SOPs fail; without symmetry constraints classification fails | Primary | E5, E6, E14 | D5, D6; shadow kernel SE7 (τ=γ=1); symmetric random unitaries (SI 5.2.3); T=100 |
| C5 | The SPT classifier trained on fixed-point-derived data generalises to DMRG ground states of H_CI: 39/40 correct; mean success 0.945 over 10 repeats | Primary | E7 | E6 model; DMRG χ=100; perfect sampling; out-of-sample PCA projection |
| C6 | d=5 surface-code (topological) and trivial states are separable by unsupervised kernel PCA at d_LU=0; separation fades beyond d_LU ≈ (d_code−1)/2 = 2; a non-topological state of equal gate complexity shows no separation | Primary | E8, E9, E14 | D8, D9; measurement-assisted prep; virtual gates; T=300 |
| C7 | Classical ML on quantum experimental data is scalable and effective, demonstrated up to 44 qubits | Primary (aggregate) | E1, E6, E7, E8 | All of the above |
| C8 | Empirical scaling log(N_data) ~ O(1/RMSE) holds even with multi-phase training data (SI 5.1 states N_data ~ O(1/RMSE)) | Secondary | E1 (inset) | Learning curve at 10 N values; kernel choice |
| C9 | Gaussian and NTK kernels outperform the modified Dirichlet kernel (lower RMSE, better SSH transfer) | Secondary | E1, E2 | Kernel definitions; NTK architecture `[U]` |
| C10 | KRR performance is robust across a wide range of λ | Secondary | E3 | λ grid; validation set |
| C11 | TRS-symmetric random unitaries produce more dispersed data than ℤ2⊗ℤ2 (less restrictive gate set) | Secondary | E6 (Fig. 3e,f) | Gate sets SI 5.2.3 |
| C12 | A linear classifier on subsystem Rényi-2 entropies, learned from data, classifies topological vs trivial better than the Rényi-2 TEE (error ≈ 0.04 vs ≈ 0.32), attributed to data augmentation | Secondary | E10 | φ (SE20); MLE-QST; w_ML, w_TEE; noise ε model |
| C13 | Measurement error mitigation in training data improves classifier success from 0.942 to 0.959 | Secondary | E10 | MEM (SI 3.8) |
| C14 | Product-unitary virtual gates on classical shadows give unbiased estimates with unchanged variance bound | Secondary | E11 (and Corollary 1) | Haar(2) shadows |
| C15 | Parity measurement via circuit recompiling reduces total error at all depolarizing strengths | Secondary | E12 | Givens decomposition; noise model |
| C16 | Increasing depolarizing noise disperses the classification data distributions | Secondary | E13 | Depolarizing channel |

Counts: 7 primary (C1–C7), 9 secondary (C8–C16); 14 experiments (E1–E14).

---

## 6. Ambiguities and missing information

**Blocking or likely to block a faithful reproduction**

1. Hardware data not public [S, M p.14 "available from the corresponding author upon request"]. All "experimental data" (D1, D5, D6, D8, D9, D10, D12) must be requested or replaced by (noisy) simulation. Hardware noise during the runs is only summarised by medians in Supp. Table 1. (§3.1)
2. RMSE definition for Case 1 [U]: over which matrix entries (all 144, upper triangle, off-diagonal, purified or not), and averaged how (per test point then mean, or pooled). Error bars are "std of the RMSE over the 10,000 test points" [S, Fig. 2d], implying per-test-point RMSE averaged. (§2.2, E1)
3. Inconsistency between the reported 0.0168 average test RMSE [S, M p.6] and Fig. 2d, where Gaussian/NTK points at N=200 read ≈ 0.022; the inset 1/RMSE ≈ 57 (≈0.0175) is closer to 0.0168. Possibly inset uses a different average (e.g. mean of 1/RMSE) or best kernel/purified predictions. The kernel behind 0.0168 is not named [U]. (E1)
4. Mitigated training-data RMSE (red dotted line) not given numerically (≈ 0.011 from figure, vs ≈ 0.0095 asterisk in Fig. S10) [U]. Raw = 0.0244 [S]. (E1, E4)
5. Shot allocation: "20,000 measurements to obtain each ⟨a_i†a_j⟩" vs 5 Pauli-twirl instances per circuit; number of circuits per data point and how non-adjacent i,j are measured ("fermionic swaps by adjusting Givens angles", ref. 14) not detailed [U]. (§2.3)
6. NTK architecture (depth, width, activation, W/b std) unspecified [U]. (§2.2)
7. Modified shadow kernel (SE7): the t ≠ t' exclusion and T(T−1) normalisation are natural for a self-kernel but ambiguous between two different states (where t and t' index independent shadows) [U]. Whether K is centred in kernel PCA and how test points are projected [U]. (§2.4)
8. SVM settings: the α formula in SI 5.2.4 lacks the normalisation that would make it sklearn's `gamma='scale'`; reported α=7.87/18.8; SVM regularisation C unspecified [U]. (§2.4)
9. Symmetric random unitary layout (which qubit pairs, brick-wall offset), and the "no symmetry constraints" gate set for Fig. 3d [U]. (§2.5)
10. Meaning of "10 instances" for Fig. 3d error bars and of "repeating the above process 10 times" for H_CI (re-sampled data, splits, shadows?) [U]. Random seeds never reported [U]. (E6, E7)
11. Case 2-2: trivial-state circuits (CX layout, single-qubit distribution), the random product state distribution, the non-topological control state construction, and which 25 of the 61 qubits are data qubits [U]. Train/test split for Fig. 4 [U]; main text says 20 points/phase, SI 5.3.3 says 10 training data/phase. (§2.7, E8, E9)
12. Fig. 5: 9-qubit fixed-point states for the topological and trivial phases are not specified (likely a small surface-code patch [I]); the random circuits ("CX gates and arbitrary single-qubit gates", 2 layers) layout unspecified; distribution of ε ∈ [−0.1, 0.1] (uniform [I]); whether the SVM is linear [I from "linear combination", M p.10]. (§2.8, E10)

**Non-blocking inconsistencies and gaps**

13. SSH phase labelling: SI 5.1.5 says "trivial when v < w and topological when v > w", but Fig. 2g labels w < 1 (=v) as trivial and w > 1 as topological, and the edge correlation grows for w > v. With v intracell and w intercell (Fig. 2a), the standard convention (topological for w > v) matches Fig. 2g; the SI sentence appears inverted. (E2)
14. Scaling statement: main text "log(N_data) ~ O(1/RMSE)" [M p.6] vs SI 5.1 "N_data ~ O(1/RMSE)" [SI p.44]. The inset plots 1/RMSE vs log(N_data), consistent with the main text. (C8)
15. Number of Givens rotations: 36 blocks stated [SI 5.1.3]; for N=12, M=6 the Givens network has M(N−M) = 36 rotations [I, consistent].
16. Sign of H_hop is positive (x_i ≥ 0) [S, Fig. 2a]; ground state half filled [S, SI 3.3] — consistent with a chemical potential of 0; for SSH the positive sign is irrelevant to edge-correlation magnitude only up to sign conventions [I].
17. McWeeny purification iteration count and whether RMSE values are on purified matrices [U]. (§2.2)
18. DMRG boundary conditions for H_CI (training data used PBC on a 44-qubit ring) and T for simulated shadows [U]. (§2.6)
19. Value of the Fig. 3c SOP error bars "std of 300 SOPs" — whether 300 data instances, shots or SOP placements [U]. (E5)
20. Variance bound SE3 exact form garbled in extraction; follows ref. 15 [I]. (§2.1)
21. Depolarizing p values used in Figs. S13, S16 not extracted (figure-only) [U]. (E13)
22. Only arXiv v1 was read; the Nature Communications 2024 version (and its Source Data / code availability) may contain corrected numbers or released data — not checked [U].
23. Compute time, software versions, and DMRG library unreported [U]. (§3.4)
