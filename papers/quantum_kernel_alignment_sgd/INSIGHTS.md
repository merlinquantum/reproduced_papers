# Insights — Quantum Kernel Alignment with Stochastic Gradient Descent

Durable observations from the reproduction of arXiv:2304.09899 (Pegasos QKA).
Numbers are mean ± sample standard deviation over seeds; sources are the tables
in `results/` and the README.

## Implementation pitfalls

- The paper's text says CNOT; the authors' code uses CZ, and the dataset only
  works with CZ (34% test accuracy with CNOT, 93% with CZ). When text and code
  disagree on a gate, a control run on the released data decides.
- The authors' loader reads headerless CSV files with the pandas default and
  loses the first row (199 and 127 rows used, not 200 and 128). Check that a
  reference loader reads every row before fixing split sizes.
- Several choices exist only in the code: training on the first 25 rows, a
  warm start by a dual SVM on 10 samples, a `+1` kernel offset. The offset
  matters (83.6 ± 15.4% without it against 92.8 ± 16.0%); the warm start hurts
  slightly (97.2 ± 4.6% without it).
- The authors' code embeds test rows with a structure value of 1.0 instead of
  `pi/2`. This lowers test accuracy to 79.2 ± 23.5% and is not the method.
- The kernel is aligned at `theta = pi/2 + k pi`. Errors on `theta` must be
  taken modulo `pi`; seeds end on different branches.

## Optimizer and trainability behaviour

- The spread over seeds is large and bimodal. Failing seeds are those whose
  `theta` stays near its start (the most misaligned point), where few margin
  violations move it. One run, as in the paper, says little.
- SPSA with one parameter: the step size is the product of the learning rate,
  `C` and a kernel difference. Settings tuned for one kernel do not transfer
  to a kernel with other values. With the authors' settings the mean step is
  0.49 rad for the qubit kernel and 0.26 rad for the photonic one. Each
  kernel does worse with the settings selected for the other.
- Alignment does not need to be exact. With the kernel frozen at `theta`, a
  dual SVM on 25 rows classifies the 149 validation rows at 100% for `theta`
  between about 1.0 and 2.1 rad (optimum `pi/2`), and at chance level near 0
  and `pi`. Pegasos QKA stops moving `theta` once it is on this plateau, which
  is why the final alignment error is 0.42 rad while accuracy is high. The
  photonic kernel has the same plateau, slightly narrower (99.3% at `pi/2`).
- `C` = 100 is clearly too small (48 to 76% test accuracy); `C` between 500
  and 1000 and learning rates 0.05 to 0.2 are within the seed spread.
- 400 iterations instead of 120 raise the mean to 95.6 ± 12.6%: the paper's
  "100% within 120 iterations" is a favourable draw, not the typical case.
- A nested dual alignment with one parameter and full batch is deterministic:
  the SPSA step does not depend on the sign drawn. Ten seeds are ten
  identical runs, and all candidates of a tuning grid can tie.

## Drift and the window

- In the authors' setting the drift is injected through the feature map, and
  each support vector keeps the `theta` and drift value of its own iteration.
  A support vector recorded while the model was aligned stays valid, so
  forgetting old iterations lowers accuracy (96.0 ± 1.3% with a window of 100
  against 99.7 ± 0.4% without, on held-out rows). A setting where the window
  helps needs data whose labels or features change, not the feature map.
- The accuracy plotted in the paper's Fig. 4 is measured on training rows
  drawn again and again (127 rows, 1700 draws). A held-out split scored under
  the current drift separates memorizing from generalizing.
- With a window, alignment matters (81.9% frozen against 96.0% aligned);
  without one, a frozen kernel already reaches 93.9%.
- Fig. 4: the caption (window 100, 1024 shots) and the authors' notebook
  (window 150, 8192 shots) disagree; the notebook settings match the figure
  better.

## Baseline fairness

- The paper's comparative claim has no experiment. The fair comparator is the
  nested dual alignment with the same kernel, tuned on validation rows, with
  cost counted in kernel evaluations to a fixed test accuracy.
- The result depends on the training-set size. Pegasos cost is flat (log-log
  slope 0.04); dual cost grows as the size to the power 1.8. At 25 rows the
  two are not distinguishable; at 175 rows the ratio is 57 (authors' settings)
  or 177 (cold start). A comparison at one size would mislead either way.
- Cost is not the only axis: the dual method reaches 100% on every seed,
  Pegasos QKA misses 95% on about one seed in ten.
- An RBF SVM reaches 99.6% from 100 training rows on. The dataset is separable
  by construction for the aligned kernel, so accuracy on it carries no
  information on quantum against classical models.
- Select settings on validation rows and confirm on fresh seeds. Here a
  15-point gap between two kernels on 10 seeds shrank to 1.2 points on 20
  fresh seeds.

## Photonic translation

- Look for the symmetry the original circuit relies on, then for a Fock state
  that has it. The covariant kernel needs a reference state invariant under a
  Pauli subgroup. With one qubit per mode pair, X is a mode swap and Z a pi
  phase on one mode; the two-photon state `|1,1>` is invariant under both up
  to a sign. No entanglement between pairs is needed.
- A single photon per pair cannot be invariant under both X and Z. Beam
  splitters along the graph edges do not replace the CZ gates: accuracy rose
  as the interference was removed.
- Dual-rail with postselected CZ gates is ruled out by resources alone: 1/9
  per gate gives 2.6e-9 for a 9-edge graph.
- The resulting kernel is a product over pairs of two-photon terms and is
  classically computable in `n` evaluations of a 2x2 permanent. A mapping
  that preserves the method need not preserve any hardness.
- A fully misaligned photonic kernel classifies at 20%, well below chance: it
  carries the class structure with the wrong sign. Below-chance accuracy is a
  sign of an inverted kernel, not of a broken one.
- One kernel entry measured on hardware is a 2n-fold coincidence (14 or 20
  photons). Its rate falls as the transmission to that power. A per-pair
  estimator would be cheaper but is a different estimator.

## Useful MerLin patterns

- For a Gram matrix, evaluate a `QuantumLayer` with
  `MeasurementStrategy.amplitudes(ComputationSpace.FOCK)` once per sample and
  form all overlaps with one matrix product. This also allows a different
  trainable value on each side of the overlap.
- On 2 modes with input `[1, 1]`, the amplitudes are ordered
  `(2,0), (1,1), (0,2)`.
- `merlin.FidelityKernel` (merlinquantum 0.4.2) returns
  `|<s| U(x1) U^dag(x2) |s>|^2`, not the documented
  `|<s| U^dag(x2) U(x1) |s>|^2`. To get the overlap of `U(x)|s>` states from
  it, pass the inverse circuit.
- `FidelityKernel` shares trainable parameters between both arguments; pass a
  trainable angle as an input feature when the two sides must differ.

## Scaling limits

- With a statevector simulator written for this feature map (10 qubits), all
  runs of this reproduction total under 30 minutes on a laptop CPU. No GPU is
  needed at this size.
- The dual baseline costs `M^2` kernel entries per SPSA evaluation; at 175
  rows one run of 100 iterations is 4.6 million evaluations.
- The photonic kernel is simulated pair by pair (2 modes, 2 photons), so its
  cost is linear in the number of pairs. A photonic kernel with interference
  between pairs would not have this property.

## Metric ambiguities

- "Kernel evaluations to reach 95% test accuracy" is defined only for seeds
  that reach it; always report how many do.
- Rolling accuracy over training draws (the paper's metric) and held-out
  accuracy differ by several points under drift.
- A decision rule over several sizes needs explicit quantifiers ("at every
  size" or "at most sizes") before the runs.

## Gradient estimators on the photonic kernel

- The photonic parameter-shift rule (arXiv:2410.02726) applies directly: a
  `BS.Ry(a)` is a phase shifter between two fixed beam splitters, and the
  photon number that sets the number of shifts is the number of photons that
  can reach that phase shifter (2 per pair here, not 14 or 20).
- A parameter shared by `k` components costs `k` times the shifts. The gain in
  gradient error over a finite difference at equal shots therefore shrinks as
  components are added (1.6 times with 7 pairs, 1.2 times with 10).
- Check the frequency content before using the general rule: for `|1,1>` the
  pair overlap has only the frequencies 0 and 2, and 2 shifts replace 4.
- The coefficients are a forward discrete Fourier transform of `i k`. With the
  inverse transform the rule has the wrong sign pattern and still returns
  plausible numbers; test it against a finite difference of exact
  probabilities.
- An exact gradient did not reduce the seed spread of the stationary task. A
  large spread over seeds is not evidence of a poor gradient estimator.
- SPSA with a half-width of 0.1 is hard to beat with one parameter: its bias is
  far below the shot noise. The shift rule helps when shots are scarce (64 per
  kernel value or fewer here), and would matter against small steps.

## Open directions

- The cost comparison with shot noise: the cited scaling of the dual method
  includes a `1 / eps^2` factor that was not tested.
- Pegasos QKA on a photonic kernel with interference between pairs and several
  trainable parameters, where SPSA is no longer one-dimensional and a
  per-parameter shift rule may compare differently.
- Loss and partial distinguishability in the photonic kernel.
- A drifting task in which the data themselves change, to test the window.
