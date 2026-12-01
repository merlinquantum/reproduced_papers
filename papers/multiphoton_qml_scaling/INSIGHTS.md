# Insights — multi-photon QML scaling (arXiv 2511.21951)

Durable lessons from reproducing Wang et al. (2025), for future photonic-QML
reproductions. Evidence and numbers are in `README.md`, `LOG.md` and `results/`.

## Scientific findings worth reusing

- **Capacity formula.**
  - The maximal data-QFIM rank of linear optics with n photons in m modes,
    `R_L(n, m)` (the paper's Eq. 6), holds exactly, with equality, at all 387 tested
    (m, n, L) points.
  - It can be computed exactly without derivatives, from the rank of the real matrix
    `Q_ab = 4 Re[<H_a H_b> - <H_a><H_b>]` over the m^2 one-body generators. This is far
    cheaper than brute-force Jacobians: m = 10, n = 9 is out of reach by Jacobians but
    instant this way.
- **Critical training-set size.** The size at which capacity saturates is
  `floor((m-1)/n) + 1`, not the paper's `ceil((m-1)/n) + 1`. Check printed formulas
  against the paper's own figures.
- **Photon-number trends are confounded by embedding size.** With collision-free
  post-selection the embedding dimension is C(m, n), which is non-monotone in n (6, 15,
  20, 15, 6 for m = 6). Any "more photons is better" result must control for it.
- **Single-photon baselines are classical.** One photon in an interferometer is
  classical wave optics. If n = 1 already beats a classical network, the edge is not a
  multi-photon effect; it may come from the interferometer feature map or from a weak
  classical baseline (here a 2-3 unit bottleneck), which needs its own control. Always
  report n = 1 alongside n > 1 and against a classical baseline.
- **A frozen random interferometer is a strong control.** Training only the 24 input
  weights reproduced most of the photon-number trend and beat a matched trained MLP.
  The feature map does most of the work.
- **Distinguishability as a test of the quantum mechanism.** Sweeping Perceval's
  `indistinguishability` down to 0 (classical particles) is a cheap, decisive test of
  whether an n > 1 gain needs bosonic interference. Here the gain survived down to 0.5
  and was no longer significant at 0 with 20 seeds; budget about 100 seeds at 0 to rule
  out a small residual gain.
- **Uniform loss does not change n-photon post-selected statistics.** It only rescales
  the rate, so it need not be swept when results are post-selected on n-photon
  coincidences.

## Optimizer and trainability

- **A fixed learning rate across conditions is a confounder.** The paper's lr 0.1 was
  far from optimal for n = 1. Tuning it per model on a validation split cut the n = 1
  loss by 38 % and shrank the photon-number trend. Six of 14 tuned models chose the
  top of the grid (0.3).
- **The plateau-scheduler patience changes the headline numbers by 15-30 %.** The text
  (10), the released code (20) and the stored logs (30) all differed. Replaying a
  scheduler over stored per-epoch losses identifies the setting behind published
  figures (395 of 400 schedules matched patience 30).
- **SPSA vs Adam.** With 1500 SPSA iterations, unitary-learning success at the
  threshold number of training states was about 60 %; Adam reached 100 %. Hardware
  protocols that use SPSA understate what the model can learn.
- **Trajectories diverge between implementations after about 50 epochs** from rounding
  alone. Compare implementations per seed at epoch 0, and as distributions after
  training (KS and Welch over 100 seeds).

## Metric and protocol ambiguities to check early

- **Plotting scripts may use a different metric from the text.** Here the plotted
  closeness used the identity permutation while the text minimizes over permutations.
  This inflated a failure from 0.037 to 0.274, and kept n >= 2 runs at ~0.40 after they
  had learned the target up to a mode permutation.
- **"Single photon" hardware inputs may be superpositions.** Here it was
  `(|1> + i|6>)/sqrt(2)`. This changes n = 1 vs n = 2 comparisons.
- **Global min-max scaling** in released code often uses the test set. Keep it for
  faithfulness, but apply it identically to every baseline.

## Debugging and provenance heuristics

- **Match per-seed initial losses against the authors' stored logs** before any
  training comparison. Where they match bit-for-bit, distributions after training
  matched too. Where no seed in 0-999 matches, the logs came from code that was not
  released (here: n = 4 and n = 5).
- **When a reproduction gap appears only for some conditions,** check whether those are
  the conditions whose stored epoch-0 values the code cannot generate. This separated a
  provenance issue from an implementation bug.
- **Validate the simulator against Perceval SLOS** on a small instance with bunching
  (1e-16 here) before running anything at scale.
- **Load pickled research data through a whitelist unpickler.**

## MerLin patterns

- **Wrap an existing Perceval circuit** with `QuantumLayer(circuit=pcvl.Circuit,
  trainable_parameters=[prefixes], input_parameters=[prefix], ...)` when the paper's
  circuit layout matters. `CircuitBuilder` cannot reproduce arbitrary MZI meshes.
- **Input parameters bind in circuit-appearance order, not by name.** Reorder feature
  columns to match, and test against a reference simulator. A wrong order gives a
  silent 0.51 embedding error.
- **Zero-pad indices in parameter names.** Parameters sharing a prefix are grouped
  into one tensor ordered by name.
- **With `noise=`, the layer works in the FOCK space and outcomes include lost
  photons.** Post-select n-photon, collision-free outcomes from `layer.output_keys`. At
  indistinguishability 1.0 this reproduced the UNBUNCHED model exactly.
- **A faster layer does not mean faster runs.** MerLin's per-step time was about half
  that of our permanent simulator. Run time did not change, because process start-up
  and evaluation dominated.

## Baseline fairness

- **Match classical baselines on the paper's axis.** Use the embedding dimension and
  trainable-parameter count, not depth or width alone. At about 68 parameters, an MLP
  with a 12-dimensional input is forced into a 2-3 unit bottleneck. That handicap is
  inherent to parameter matching and should be stated.
- **Keep a parameter-free floor** (raw features) and a frozen-feature-map control. The
  first shows how much training adds; the second shows how much the feature map
  carries.
- **Write decision rules as code-checkable statements** before the runs. A prose rule
  ("no separated d dependence") was first implemented in one direction only.

## Open directions

- A classical random-feature-map baseline (random Fourier features) at the same
  trainable budget: the missing control between "interferometer feature map" and
  "small-MLP bottleneck".
- A distinguishability and loss study of unitary learning, to test the data-efficiency
  claim under realistic sources.
- Ask the authors about the unreleased model variant behind the n = 4 and n = 5 logs,
  and about the Eq. 7 ceil-vs-floor discrepancy.
