# Insights: SlimQFL (pole-angle QFL with trainable measurement)

Durable lessons for future reproductions of slimmable, superposition-coded or channel-aware quantum federated learning: SlimQFL, SQFL, eSQFL and similar.

## Scientific findings

- **Communication-scheme robustness is not quantum-specific.** A classical MLP split into a small head and a large body, sent at the same two thresholds, gains the same robustness margin as SlimQFL: quantum minus classical slimming is +0.2 pp [−2.5, +2.8] when tuned. This matches the eSQFL finding. Always run a classical slimmable control before attributing robustness to the QNN.
- **The headline gap lives in a narrow regime.** SlimQFL beats Vanilla QFL only under two conditions together:
  - angle messages almost never arrive (u_whole ≥ 9 at −20 dB, i.e. ≤ 6 % of rounds);
  - poles are averaged even when no angle arrives (Eq. 18 per-group, not Algorithm 2).

  In that regime, SlimQFL's accuracy equals pole-only accuracy: SlimQFL per-group at u 10 scores 33.6 %, exactly SlimQFL-Pole's 33.6 %. Under milder thresholds both methods lose only about 2 pp.
- **Algorithm 2 vs Eq. 18 is a material conflict.** Under Algorithm 2 (update only if both groups arrive), the pole fallback never updates the global model alone, so SlimQFL cannot beat Vanilla QFL.
- **Pole-then-angle training gives no accuracy gain over angle-only training** with every message received: +0.7 pp [−1.8, +3.1]. The two-phase schedule also ties joint training and a Vanilla QFL with the same number of SGD steps.
- **A shared, untuned learning rate decides quantum vs classical.** At the paper's lr 0.01 the MLP looked comparable to the QNN (59 vs 60 %). With equal per-family tuning on validation:
  - the MLP reaches 81 % and logistic regression 87 %;
  - the QNNs gain only 1-2 pp (61 %).

  Tune every family, or at least the classical ones, before any quantum-vs-classical claim.
- **4-qubit QSNNs on 4×4 MNIST underfit.** Train and test accuracy are equal, and the centralised ceiling is about 61 % (Adam), or about 69 % with standardised pixels.
  - Their ceiling, not the channel, limits accuracy.
  - The paper's ~75 % was not reached by any setting tried.
- **4×4 Medical MNIST (AbdomenCT vs HeadCT) is separable by mean brightness** (99.95 % with one threshold). It is a sanity check, not a benchmark.
- **The trend claims replicate even when levels do not.** Accuracy rises with the number of devices N and the local iterations L, and batch size B has no consistent effect, even though absolute levels are 10-20 pp below the paper.

## Implementation pitfalls

- **Unstated rate thresholds decide the result.** Pick the primary value before seeing results, then report a threshold grid. Payload-proportional thresholds (u_pole = 0.1 · u_whole for 4/40 parameters) make pole outage negligible at every noise level.
- **Paired seeds matter.** The seed should fix the initialisation, the device data, the batch order and the fading draws g[round, device]. Paired differences then have much smaller CIs than the unpaired standard deviations suggest.
- **MLP 16-3-4 with ReLU can die.** Seed 1 collapses at lr 0.01 (27 %) and stays weak after tuning (58 %). Logistic regression is a stable classical floor with a similar parameter count (68).
- **No 16-input MLP has exactly the paper's "56 parameters".** Take the next larger one (67) and add a linear model, so the comparison is generous to the classical side.
- **Device batching:** to train all devices in one tensor, sum the per-device mean losses so that each device gets exactly its own gradient. Unit-test device independence.

## Photonic translation (MerLin)

- **A trainable measurement basis maps cleanly to one `BS.Ry(θ)` per mode pair** before detection. For one photon in the pair, n0 − n1 after the beam splitter equals cos θ Z − sin θ X exactly. θ = 0 is the identity, matching a pole initialised at 0.
- **Per-sample input parameters give federated devices independent weights in one call.** Pass every phase in `input_parameters` with `trainable_parameters=[]`, and expand each device's parameters over its batch.
- **Name phases in circuit order and permute the features to match.** The order of parameters within one prefix is not documented, and a mismatch fails silently.
- **Use FOCK with PNR detection for 4 photons in 8 modes.**
  - The collision-free probability is 0.41, so threshold detection would discard about 59 % of events.
  - The dual-rail subspace probability is 0.12, which rules out post-selected dual-rail qubits.
- **The photonic pole-only model is stronger than the gate one** (44 vs 34 %). The readout beam splitter acts on multi-photon pair states, a richer basis rotation than a single-qubit Bloch rotation. This is a readout property, not an advantage.

## Process heuristics

- **Predeclare the conditional extensions** (here "extend the lr grid to 0.3 if 0.1 wins"). The classical families did hit the grid edge, and the extension was then a planned step rather than an amendment.
- **One sweep per tuning family** when the sweep tool selects one candidate per sweep. Run them in parallel with 1 worker each to respect a CPU cap.
- **Reconcile the version string with `pip show`.** `merlin.__version__` reported 0.4.1 while the installed distribution was 0.4.2.

## Cross-reproduction findings (`papers/slim_qfl`, same paper, independent implementation)

- **Check the encoder layout against the library's source, not its name.** torchquantum's `4x4_ryzxy` gives wire k the pixels k, k+4, k+8, k+12 (image column k), with gate r = RY, RZ, RX, RY for image row r. Our encoder gave qubit q image row q, which is the transpose, and was labelled as torchquantum's. At a nominally identical untuned setting, `slim_qfl` (column layout) reached 0.691 at −40 dB against our 0.603. A predeclared check settled it: with the column layout, our SlimQFL rises from 60.3 % to 71.3 % (+10.9 pp, 5/5 seeds), at slim_qfl's level. A transposed encoder cost more accuracy than any unstated training setting we varied. Rerunning the full comparison with the column layout raised every QSNN by 10-11 pp but changed no comparison in the paper's favour: the one cell that hinted at a SlimQFL advantage under the row layout (u_whole 9, per-group) became inconclusive. **A level shift that lifts all variants equally is not evidence for a relative claim; re-test the relative claim under the corrected setting before reusing it.**
- **Tune the optimizer family, not only the learning rate.** With SGD and Adam both in the grid, `slim_qfl` found every family preferred Adam: SlimQFL 0.733 and linear softmax (68 parameters) 0.891 at −40 dB. Our SGD-only grid gave 0.61 and 0.87. The quantum-vs-classical verdict is the same either way.
- **Two independent reproductions agree on the threshold dependence.** Whether SlimQFL beats Vanilla QFL depends entirely on the unstated transmission threshold. Neither found a significant gap at u_whole 8.
- **Do not send 4-qubit statevector work to a GPU.** On the L4 (gpu-reproduced-papers-1), one round took 6.0 s against about 1.05 s on one local CPU thread, about 6× slower: for a 16-dimensional state, kernel-launch overhead dominates.

## Open directions

- Settle C1 by re-running the severe-outage cell (u_whole 9, per-group) with tuned learning rates.
- Ask the authors for the thresholds and the Classical FL architecture; without them the paper's Fig. 6 levels cannot be recovered.
- A slimmable photonic model could make the "small group" a physical readout element: the trainable beam splitters cost no extra modes. Worth checking on hardware-realistic detectors.
