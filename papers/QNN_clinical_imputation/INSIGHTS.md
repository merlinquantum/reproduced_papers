# Insights - QNN_clinical_imputation (arXiv:2606.03517)

Durable notes for later reproductions. Evidence is in `README.md` and
`notebook.ipynb`; numbers are simulation only with an inferred protocol.

## Hamming-weight-preserving circuits

- A global parity observable `Z^(x n)` is conserved by RBS gates, so its
  gradient with respect to every RBS angle is zero. When a paper names it as
  the readout of such a circuit, the trainable readout must be something
  else; test both before building the pipeline.
- With per-qubit `Z` readout, a Butterfly of RBS gates on a magic-state input
  with `RY` encoding can be simulated exactly in O(n log n). A claim of
  classical hardness then depends on a readout the paper has to state.
- `RY` encoding leaves the fixed-Hamming-weight subspace; arguments that rely
  on that subspace (trainability, simulability) do not apply unchanged.

## Parameter-shift rules

- RBS gates need the four-term rule; it is exact on every layer.
- A simultaneous shift of a whole layer gives each gate's gradient only when
  every output depends on exactly one gate of that layer. In a Butterfly this
  holds for the last layer; in earlier layers an output depends on 2, 4, 8
  gates and the simultaneous shift is wrong by an amount comparable with the
  gradient.
- Consequence for circuit counts: a count of "four circuits per layer" holds
  for the last layer. Counting the gates actually separable gives about
  100 circuits instead of 16 at 16 qubits and 1540 instead of 28 at 128
  qubits (scratch estimate, against 128 and 1792 for per-gate shifts).
- On the last layer the `+/- pi/2` terms of the four-term rule vanish for
  per-qubit `Z`; two circuits are enough (scratch check at 8 and 16 qubits,
  not part of the recorded experiments).

## Photonic translation

- Qubit excitation -> photon and RBS -> beam splitter is exact for one
  excitation only. With several photons, bunching makes it a different
  circuit; call it an adaptation.
- A phase shifter on a Fock input has no observable effect; data phases must
  follow at least one layer of beam splitters.
- Whether a shift rule works on a photonic circuit is decided by the readout:
  - mean photon number per mode (number-resolving detectors): two-term rule,
    simultaneous shift exact; but any input whose one-particle density matrix
    is proportional to the identity, such as `(|0,0,1,1> + |1,1,0,0>)/sqrt(2)`,
    gives a constant output;
  - click probability, all shots kept: frequencies up to the photon number
    (8 circuits at 4 photons for the last layer, 4 for earlier layers at 8
    modes), simultaneous shift exact;
  - collision-free postselected occupation: a ratio; shift numerator and
    denominator separately; the denominator depends on all gates, so no
    simultaneous shift.
- `BS.Ry(theta)` depends on `theta / 2`. For a gate through which the photon
  number is not fixed (middle layers), postselected probabilities contain
  half-integer frequencies; integer-frequency rules leave errors of a few
  percent at any order.
- Readouts with cheap gradients are the ones that are easy to compute
  classically (one-particle quantities). Treat "cheap on-hardware gradient"
  and "hard to simulate" as claims to check together.
- Photon recycling returns a normalised distribution over collision-free
  states; it does not turn the readout into a click probability.

## MerLin patterns and pitfalls

- Custom layout: build a `pcvl.Circuit` with named parameters, pass
  `circuit=`, `trainable_parameters=["theta"]`, `input_parameters=["x"]`,
  `input_state=` (list for a Fock state, `pcvl.StateVector` for a
  superposition) and `MeasurementStrategy.mode_expectations(space)`.
- Non-adjacent beam splitters: `PERM`, beam splitters on neighbours, inverse
  `PERM`.
- `ComputationSpace.UNBUNCHED` with a superposed input normalises each Fock
  component separately (MerLin 0.4.1). To simulate a postselected device,
  take `probs(FOCK)`, keep collision-free states and normalise once.
- Cross-check a new photonic layer against Perceval SLOS amplitudes for one
  random parameter set before any sweep.
- Exact simulation cost: 8 modes / 4 photons is about 0.03 s per batch of
  64 (forward and backward); 16 modes / 8 photons is about 11 s per batch.

## Experimental design

- A downstream metric that changes one imputed feature out of 14 cannot
  separate network variants: dense, parameter-matched classical, no central
  layer, qubit and photonic layers all give the same AUC within seed noise.
  Check with a "no central layer" control that the metric responds to the
  component under study before spending compute.
- Report the error on the imputed entries next to the downstream metric; here
  no network reached the tree-based imputer on that error.
- Fixed training length overfits (validation minimum near epoch 10 of 100);
  use early stopping when the paper gives no schedule.
- A reference without missing values calibrates protocol offsets: the same
  +0.014 appears with no imputation at all.
- Standard deviations in a paper may be over folds, not seeds; compare both.

## Operations

- Ten parallel seeds of this pipeline need more than 32 GB in total; set
  memory per worker before the sweep.
- When the code runs from a copy without `.git`, pass the commit through
  `ALPS_CODE_COMMIT` and `ALPS_CODE_DIRTY` (read by `lib/experiment_logging.py`).
- The shared runtime changes into the paper folder; pass `--data-root` as an
  absolute path.

## Open directions

- Click-probability gradients under loss and at larger photon numbers.
- `merlin_8m_magic` with a physically postselected readout.
- A task with several imputed features, where the central layer can matter.
