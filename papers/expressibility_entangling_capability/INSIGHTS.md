# Insights — Expressibility and Entangling Capability (arXiv:1905.10876)

Durable notes for future reproductions that use the Sim et al. descriptors, the "Sim circuits
1-19", or photonic analogues.

## Metric definitions and ambiguities

- **The paper's entangling-capability numbers are not Eq. 19.** The Meyer-Wallach Q as stated
  (`2(1 - mean_k tr rho_k^2)`) is quadratic in the state, so deep circuits converge to
  `<Q>_Haar = (N-2)/(N+1)` (0.8235 at n = 4).
  - The paper's Fig. 4 puts deep circuits at 0.87-0.89, above that line.
  - Its values match `mean_k (2(1 - tr rho_k^2))^p` with p ≈ 0.5-0.6, across Fig. 4,
    Tables II/III and both widths of Fig. 8.
  - Report Eq. 19 as the primary metric. Do not use the paper's Ent table as an Eq. 19
    reference.
- **Anchors to test any Ent implementation:** circuit 1 gives Q = 0; circuit 9 gives Q = 1 at
  L ≤ 3; Haar states give `(N-2)/(N+1)`. Also check against the wedge-product form of
  Meyer-Wallach (agreement to 1e-12).
- **Expressibility estimator conventions that move results:**
  - Haar reference per bin: the exact CDF integral `1 - (1-F)^(N-1)` over the bin. Using the
    pdf at the bin centre adds about +0.0016 everywhere and raises the n = 4 floor from
    0.0033 to 0.0048.
  - Parameters are uniform on [0, 2pi). Using [0, pi) changes single-qubit values.
  - Compute the KL divergence in log space and skip empty bins of the sample histogram
    (they contribute 0).
- **The finite-sample floor dominates once circuits are expressive.** At 5000 pairs and n = 4,
  a Haar sample gives 0.0033 ± 0.0005. Any value within about 2 std of the floor is a tie,
  not a ranking.
- **Small-sample bias is upward** and shrinks roughly as 1/N in pairs. Ent is unbiased and
  flat in N. Fig. 1's caption (1000 pairs) is consistent with only some of its values.

## Baseline fairness

- **Cost confound.** "More expressible" partly means "more gates". Re-index by two-qubit
  gate count or parameter count before ranking templates. About 20% of decided L = 1
  comparisons reverse at matched cost. Beyond about 10-12 two-qubit gates (n = 4) most
  templates tie at the floor.
- **CRX > CRZ is a measure effect, not a dimension effect.** The rank of the quantum
  geometric tensor is equal for CRX and CRZ twins in 5/6 pairs at L = 1, despite large
  expressibility gaps. "Commuting gates reduce degrees of freedom" is not the mechanism.
  How uniformly the parameter map covers the manifold matters more.
- For descriptor papers there is no classical ML baseline. The fair controls are the paper's
  matched twins, the Haar references and cost-matched views.

## Photonic translation

- **Use the photonic-native formulation, not a dual-rail re-run.** Photons in modes with
  random-phase interferometers; Expr over the full Fock space
  (dimension `N_F = C(m+n-1, n)`); Ent as the mode Meyer-Wallach measure
  `Q_mode = d/(d-1)(1 - mean_k Σ_j p_k(j)²)` with d = n + 1.
- **Linear optics has a ceiling.** Even a Haar-random U(m) cannot reach Haar states on the
  Fock space, so its expressibility stays above the Fock-Haar floor. Use Haar U(m) (exact
  permanents) as the reachable reference, and the Fock-Haar value as the unreachable one.
- **One-body purity is invariant** under any interferometer (exactly 1/n for spread single
  photons). It is a free correctness check and shows that interferometers change mode
  entanglement, never particle correlations.
- **Design lessons:**
  - long-range (butterfly) meshes reach the ceiling in about half the columns of brick
    meshes;
  - fixed 50:50 splitter plus one phase per element is more expressible than full MZIs with
    uniform phases from 3 columns on, because uniform MZI phases often give near-identity
    elements;
  - fixed-splitter meshes at 1-2 columns are highly entangling but barely expressive, the
    photonic analogue of circuit 9.

## Useful MerLin patterns

- **Random-circuit ensembles:** route every phase through `input_parameters` (zero-padded
  names such as `px0000`, so the order is lexicographic) with `trainable_parameters=[]`. One
  batched forward pass then gives exact amplitudes for thousands of circuits.
- **Use `MeasurementStrategy.amplitudes(computation_space=ComputationSpace.FOCK)` for
  state-level analysis.** UNBUNCHED and DUAL_RAIL renormalise onto the subspace, which is
  silent postselection.
- **Conventions, verified against Ryser permanents:**
  - amplitudes are columns of the Perceval unitary (`U[i, j]`: input j → output i);
  - `layer.output_keys` is in descending lexicographic order of Fock states;
  - `pcvl.PERM(P)` sends input k to output P[k].

  Assert the key order when the layer is built.

## Scaling limitations

- **Statevector side:** n = 8 at 5000 pairs is trivial on a GPU (seconds). Fidelity
  concentration makes expressibility values tiny at large n, so the floor matters more there.
- **Photonic side:** FOCK amplitude batches dominate memory. 2 × 5000 states at N_F = 330
  used about 8.8 GB on an L4, and 2 × 10^4 states used about 18 GB. Chunk the sampling for
  larger (m, n).

## Debugging heuristics

- If expressibility matches but entanglement does not, suspect the metric definition, not
  the circuits. Fit candidate definitions across several figures and widths at once.
- Seed every grid point from a hash of (circuit, n, L, pairs, seed index). Results then do
  not depend on run order or grid subsets, and CPU and GPU agree to 1e-16.
- Transcribed circuits: verify gate counts against the paper's cost table and equivalences
  (3 ≡ 16) by unit test before trusting any figure.

## Open directions

- Loss and partial distinguishability in the photonic descriptors; the threshold-detection
  ensemble vs the FOCK ensemble.
- Does photonic expressibility predict trainability or accuracy in a MerLin QML model?
- Measure-based (rather than dimension-based) explanations for CRX > CRZ, e.g. the
  conditioning of the parameter map.
