# Insights — KQRC-RM / QGP multi-output energy forecasting (arXiv:2605.24252)

Durable lessons for future reproductions of quantum reservoir, quantum-kernel and short-window
forecasting papers.

## Structural checks that decide feasibility and verdicts

- **Repeated measurement can make a "quantum" reservoir classical.**
  - A system -> ancilla CNOT followed by measuring the ancilla and averaging over outcomes is a Z-dephasing
    of the system qubit. The state between steps is then diagonal, i.e. a probability distribution over
    bitstrings.
  - The whole reservoir becomes a classical Markov chain over measured bitstrings. Inter-register CNOTs act
    as XOR on bits, and each step is a shallow circuit applied to a basis state.
  - Consequences:
    - (a) exact simulation at the paper's size (45 system qubits) via per-stream statevectors plus
      trajectory sampling, about 19 s per fit on a GPU;
    - (b) no coherence survives between timesteps, so no quantum-advantage claim can rest on the memory.
  - Check this for any "measure-and-reset" or "mid-circuit measurement" reservoir before planning compute.
- **A trainable local final layer in a projected kernel is inert.**
  Tr[(RρR†)(Rρ'R†)] = Tr[ρρ'] for any local unitary R on the measured subsystem, so dNLL/dθ = 0 exactly.
  "Training the quantum kernel" then fits only the noise. The same holds for per-mode phases in photonic
  two-mode reduced-state kernels. Log the θ-gradient at the fitted point; it confirms this cheaply.
- **Turn both findings into tests early:**
  - literal ancilla density-matrix simulation == bitstring Markov chain;
  - kernel equality and a zero gradient under θ.

## Baseline fairness

- **Check that the paper's classical baseline beats naive persistence.** Here the paper's multi-output GP
  (MAE 0.41) was worse than persistence (0.28), and the reported +62% QGP gain vanished against a GP tuned
  by marginal likelihood with restarts. One check predicted the C3 failure.
- **Short-window forecasting needs a level control.** With 15 training hours and a 5-hour horizon,
  reservoir + KRR models with bounded, shot-averaged features produce nearly flat "level" forecasts. A
  moving average with its window chosen on training data tied the quantum reservoir. Include a tuned moving
  average next to persistence in any short-window forecasting comparison.
- **Information access must match.** A per-customer ESN against a jointly driven quantum reservoir is not a
  matched comparison. Add a joint classical reservoir and a no-reservoir readout on lags (same readout,
  same grid).
- **For classically simulable quantum models,** add a generic classical stochastic reservoir with the same
  discrete state size, shots and tuning budget. Here KQRC-RM still beat it (+22%), so the circuit-derived
  transition law mattered relative to a random one, without implying a quantum advantage.
- **Post-hoc selection is optimistic.** A diagnostic "last-3-hours mean" reference looked better (MAE 0.058)
  than the same idea with its window selected on training data (0.079). Never report a reference chosen
  after looking at test errors as a baseline.

## Metric and protocol ambiguities

- **Undefined "relative error"** (Fig. 10): recompute several definitions from stored predictions. Here
  every definition was flat in qubit count, so the "no scaling" conclusion did not depend on the metric.
- **Unstated multi-step strategy:** run both direct and recursive variants when cheap. Here both gave the
  same verdict.
- **Inconsistent readouts** (per-series equations vs a stacked figure): run both. They tied.
- **Store per-unit predictions and targets in a structured `records.json`.** Every later diagnostic
  (forecast shape, metric definitions, level analysis) was then a JSON-only computation.

## Scaling and robustness observations

- KQRC-RM accuracy was flat from 2 to 15 qubits per customer, with and without inter-stream coupling, on
  both an easy and a hard customer triplet. With per-qubit marginal features and the same scalar input on
  every qubit, extra qubits add highly redundant features.
- The "high-error tier" the paper attributes to hardware noise (100-qubit run) also appears in a noiseless
  simulation and for classical models (11-15% of customers). Attributions of error tiers to device noise
  need a noiseless and a classical reference.

## Photonic translation (MerLin)

- **Measurement-feedforward reservoirs map naturally.** Feed each step's photon-number-resolving counts
  forward as phase settings for the next step (hardware-realistic). Compute every transition exactly with
  one batched MerLin forward over (time x previous Fock pattern), then sample trajectories classically.
- **A phase on a Fock basis input state is a global phase.** Put a mixing mesh or beam-splitter layer
  before every phase layer. A uniform phase on *all* modes is also global at fixed photon number, so encode
  a scalar on a subset of modes. Both mistakes run silently; only a physics test (outputs must depend on
  every input) catches them.
- **Repeated `add_angle_encoding(name="px")` calls build one concatenated input vector,** in call order:
  convenient for multi-stage encodings.
- **Projected kernels in Fock space:** take FOCK `amplitudes()`, scatter them into a (pair configuration x
  rest configuration) matrix A, and form ρ = A A†. Validate unit trace, Hermiticity and PSD.
- **Results:**
  - The photonic reservoir kept about 3/4 of the gain over ESN-KRR, but was 14% worse than the qubit
    reservoir.
  - Mode/photon scaling (4/2, 6/3, 8/4) was not monotone.
  - The photonic QGP matched QGP.
  - Exact Fock simulation limits the scale: dimension C(m + n - 1, n), so the 100-customer run is out of
    reach.

## Operational

- Remote-only execution through `remote.py`: write pytest results to JUnit XML and diagnostic output to
  files under `outdir/` (no stdout is kept).
- On driver 570 machines, the torch cu130 wheels cannot see the GPU. Use
  `--extra-index-url https://download.pytorch.org/whl/cu128` in `requirements.txt`.
- The repository runtime can mistake a paper folder that holds a template `implementation.py` for the
  repository root. Set `"data_root": "../../data"` in `defaults.json` and add a test.

## Promising directions

- A genuinely quantum reservoir needs memory that survives the measurement: partial or weak measurement,
  or measuring only some qubits. That is the only route to testing a quantum-memory hypothesis for this
  model family.
- Data access (the E.ON set) would move the verdicts from V3 to V1. A noise-model simulation from the
  paper's device medians would be a labelled substitute for the hardware claims.
