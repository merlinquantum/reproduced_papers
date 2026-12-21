# Insights — flexible-stride QCNN (arXiv 2412.00645)

## Scientific

- **Algorithmic QCNNs reduce to classical models in the exact limit.**
  QCNNFS without estimation noise computes the decision of a bias-free,
  activation-free CNN (linear CPNN). Look for such an equivalence first. It
  turns accuracy reproduction into classical training, and leaves only the
  estimation noise as the quantum part to study.
- **Always evaluate at the paper's stated precision, not only the exact
  limit.**
  - Here, log(1/eps) = ceil(log M) (2-4 amplitude-estimation bits) gives
    chance accuracy.
  - Pooled features are small (median 0.02-0.10), and the estimation error
    is amplified about 8x by the conv layer and 32-72x by the pool layer.
  - About 12 bits and 1e5 shots are needed. That contradicts the eps = 1/M
    assumption behind the polylog runtime claim.
- **Check model-class ceilings when a reported value looks unreachable.** At
  stride (1,2), floor pooling leaves one dense input, whose best possible
  6/9 accuracy is 80.4 %. A reported 88.3 % therefore implies an
  undocumented geometry. It is not a training failure.
- **Stride effects can be architectural, not quantum.** A classical
  LeakyReLU CNN shows the same stride ordering as QCNNFS. Test any
  "flexible stride" benefit on the classical counterpart before attributing
  it to the quantum method.
- **Single-run stability claims (Fig. 6) rarely survive matched
  re-creation.** With 5 seeds and the same optimiser and grid, the
  conv-conv-dense network reached lower loss without overfitting, the
  opposite of the paper.

## Baseline fairness

- On 4x4 normalised MNIST pairs, logistic regression on 16 pixels reaches
  about 99 %. It is a strong, cheap ceiling that any small quantum classifier
  on this task should be compared against.
- Report parameter counts even when they are not equalised. Here: QCNNFS
  6-12, LeakyReLU CNN 9-15, photonic 16, logistic 34.
- Fix the pairwise rule before computing comparisons: paired by seed, a 95 %
  interval that excludes zero, and a minimum effect (1 point). With 128-image
  test sets, many apparent gaps are ties.
- Prefer the full test pair over 128-image subsets for decisions. Subset
  variance is 1-8 points; full-test variance is below 1 point for most
  models.

## Training pitfalls

- With unit-norm 4x4 inputs, PyTorch's default conv bias can make every ReLU
  unit dead at initialisation (4 of 5 seeds here). Use LeakyReLU or a zero
  bias for tiny normalised inputs.
- Area-weighted (antialiased) downscaling versus point sampling changes the
  achievable accuracy by several points at 4x4. Fix the choice before seeing
  results and report it.

## Photonic translation

- A QRAM, arithmetic and amplitude-estimation pipeline has no photonic
  counterpart. A photonic QCNN (two-photon amplitude encoding, shared MZI
  filters, measure-and-reinject pooling, an interferometer dense layer) can
  play the same role on the task, but it does not test the paper's actual
  contribution.
- The one-hot two-register encoding uses 2M modes, linear in the image side.
  It cannot keep logarithmic qubit-count claims.
- Photonic pooling has stride equal to its window. Pool-stride-1 settings
  have no direct counterpart.
- Photonic conv stride 2 beat stride 1 on both digit pairs (+3.8 to +3.9
  points), so the stride preference was not task-dependent photonically.
- Two-click postselection acceptance varied from 0.30 to 0.92 across trained
  models. It is a hidden sampling cost under analytic simulation; report it.

## Useful MerLin patterns

- Build custom photonic layers from Perceval `GenericInterferometer` meshes
  plus `CircuitConverter(circuit, ["phi"], dtype=torch.complex64)`. Pass
  `dtype` by keyword: the third positional argument is
  `memristive_metadata`.
- `build_slos_distribution_computegraph` with an explicit
  `ComputationSpace.UNBUNCHED` gives threshold-detector (collision-free)
  outcomes. `compute(U, state)` returns `(keys, complex amplitudes)`.
- `merlin.models.QCNNClassifier` works but is unsuitable for capacity
  studies: one conv parameter per register whatever the kernel size, and a
  classical linear readout.
- Measure-and-reinject pooling is native in MerLin: `QCNNClassifier.QPool`
  (`MeasurementStrategy.partial`) plus `QCNNClassifier.reinsert_photon`.
  `MeasurementStrategy.partial` and `FeedForwardBlock` are exported
  separately. Re-injection itself is a classifier method, not a standalone
  layer. The custom density-matrix `QPooling` used here matches the native
  pooling to 1.8e-8 for window 2. Check these primitives before writing a
  custom one. Photonic runs were about 30x slower than classical models of
  similar size on CPU.

## Operational

- Sharded sweeps with a merge step make long sweeps parallel and keep
  coverage checkable. The merge step rebuilds the plan from the config and
  requires exact coverage, no duplicates and finite metrics. Stagger
  parallel launches: run directories named by the second collide.
- Gate extension sweeps with a cheap pilot. A 966-run noise-robustness study
  (smallest model reaching 80 % under pixel noise) gave no compelling
  photonic-vs-classical signal and was dropped.

## Future directions

- Check the journal version for the precision choice and the (1,2) pooling
  geometry.
- Stress-test photonic measure-and-reinject pooling under photon loss and
  partial distinguishability.
- If an algorithmic QCNN is revisited, study the precision–runtime trade-off
  directly. The usable eps sets the real cost.
