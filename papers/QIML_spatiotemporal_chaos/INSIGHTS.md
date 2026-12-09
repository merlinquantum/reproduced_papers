# Insights — QIML_spatiotemporal_chaos

Durable lessons from reproducing Wang et al., "Quantum-informed machine learning for predicting spatiotemporal chaos" (Science Advances 2026). Scope of the evidence: Kuramoto–Sivashinsky only, reduced budget, 3 seeds unless stated. Details and numbers are in `README.md` and `results/`.

## Scientific findings

- **A "quantum prior" over a 1D histogram is a weak test of quantum advantage.** In the released code the prior's target is a 1,024-bin histogram of field values. The histogram itself is 4 KB and exact. A Gaussian mixture with the quantum circuit's nominal parameter count, fitted to the same 5,000 samples with the same loss and budget, matches it 15–34 times better (Jensen–Shannon divergence to held-out data), also from data-free starts (seed 0). Any "compactness" claim must be checked against the classical size of the *same statistic*, not against the raw dataset.
- **The 3-seed forecast comparison could not test the prior.** At reduced budget, no prior (quantum, photonic, all-data histogram, mixture or uniform) separates from the no-prior forecaster. Two reasons, independent of each other: the forecasters were undertrained, and the released prior coupling does not do value matching. It compares softmax mass over chunks of flattened batch-row × grid positions with value-bin probabilities. Averaged over minibatch order, its KL gradient depends on the prior only through 8 aliased sums of the prior (exact, for a shuffled loader and a row-wise model); its unsquared-distance term adds only the scalar ‖q − p‖ (approximate argument). A prior's left/right shift, width or modality therefore does not reach the forecaster in a consistent direction.
- **A differentiable value-histogram coupling does transmit the prior's shape, at gradient level.** Small gradient steps under the soft-histogram approximation (`prior_variant = "fixed"`) moved predicted value distributions toward six deliberately different targets; the released coupling did not. This is a plain-gradient check at one checkpoint, not a training result.
- **A badly fitted prior may hurt (exploratory, one seed).** With the soft-histogram coupling and a strong prior weight, the classical priors gave much better rollouts than the no-prior reference, and the Born-machine priors, 20–35 % too wide with heavy tails, made the rollout amplitude grow without bound. One seed per arm, undertrained forecasters, read on a test split that was used repeatedly for development.
- **The qubit and photonic Born machines failed in the same way** (too wide, too much tail mass). Both map outcomes to bins in an arbitrary order, which may be the cause; this was not tested.

## Baseline fairness

- For a "generative prior helps" claim, always include: no prior; the empirical statistic with zero trainable parameters, **built from the same samples the generators fit** (here it used all training values: about 40,000 times more values, heavily correlated in space and time, which mixed two effects); a parameter-matched classical generator trained with the same loss and budget; and an uninformative (uniform) prior. The last one distinguishes "the prior carries information" from "any extra loss term changes training".
- Match the prior-fitting protocol (target, loss, optimiser, steps, and initialisation), not only the downstream training. Here the mixture started at data quantiles; a data-free start gave the same result, but that had to be checked.
- Parameter counts can be nominal: at initialisation the QCBM's outcome probabilities have derivative rank 205 of 240 parameters, the photonic prior's 88 of 156 phases. Report effective as well as nominal counts.
- A parameter-matched classical model can have a much better inductive bias for the target. State it as a caveat; it does not make the comparison unfair, because the claim under test is about parameter count.

## Reduced-scope pitfalls

- **Check the baseline against trivial predictors first, for one step and for the rollout.** Here the one-step error (0.0053) looked small but was under 40 % below repeating the current frame (0.0086) and 25 times worse than linear extrapolation (0.0002), with validation error still falling at the last epoch. Every reduced model also did worse than predicting zero over 100 rollout steps. Percent differences between such models are not the paper's quantity. Do both checks before training the full sweep, not after. Here a follow-up (one seed) associated most of the amplitude growth with the training schedule: 100 epochs with the rate halved every 40 instead of every 10 cut the step-500 amplitude from about 300 to about 3 times the data's. Training length and learning-rate decay changed together, so this is not an isolated cause, and the rollouts stayed non-physical (forecast skill lost after about 24 steps, peak values about 6 times the data maximum). The paper's unitarity penalty at weight 1 did not help on one seed. A penalty on the linear operator does not bound the full encoder–operator–decoder map; check the Jacobian of the whole one-step map, not only the operator's spectrum.
- **Record the code state for every run.** Here the paper folder was untracked, so every run recorded a commit from other work, and code changes between sweeps could only be bounded by file times. Commit (or hash the folder) before each sweep.
- A step learning-rate schedule copied from released code can make most epochs inert (the rate is about 3e-6 by epoch 50 and keeps halving). Cutting epochs then costs less than it seems, but the smaller model width matters more.
- Linear-scale spectrum error is dominated by diverging rollouts; the error of the log spectrum is more informative.

## Paper-versus-code pitfalls seen here

- Read the released loss line by line, and test what its gradient carries, not only that it is non-zero. Here the released prior term compared a softmax over predicted magnitudes (flattened over batch rows and grid points, cut into contiguous chunks) with value-histogram bins. Its gradient was non-zero and 0.5–4 % of the prediction-loss gradient, but it changed with the row order of the batch and did not move predictions toward the prior. Useful checks: priors shifted left and right on the same support, a row permutation with the output permutation undone, and small gradient steps measured on held-out data.
- A trainable "empirical distribution of predictions" needs a surrogate: hard histograms (`torch.histc`, `bucketize`) carry no gradient. Name the surrogate as an approximation and specify its bins, bandwidth, KL direction, kernel and handling of values outside the bins.
- Look for `.detach()` on the path from predictions to an auxiliary loss. In the released Kolmogorov and channel-flow scripts the prior terms receive a detached tensor and cannot influence the model (found by reading; not executed).
- "MMD with shots" in a paper can be an exact squared-L2 distance in the emulator code.
- Check that a prior or other summary is not fitted on test data. A gradient-reachability unit test and a split-disjointness test are cheap and catch both classes of problem.
- When a paper's ± has no stated protocol and the metric code is not released, compare direction only.

## Statistics and decision rules

- Three seeds gave standard deviations of 10–25 % of the mean on the primary metric (field error over 100 steps). Arm means differed by up to 25 % on it, and by up to 33 % on the log-spectrum error, without any separation.
- A rule fixed in advance (same sign for every seed-paired difference and |mean| > 2 sd) is simple and prevented over-reading. Expect a few isolated "separations" among dozens of secondary comparisons and do not treat them as findings.
- Pair runs by seed and make the forecaster's initialisation **and minibatch order** identical across arms. That requires the prior's own random draws not to advance the global generator, and no extra draw from the training loader in some arms only. Here a one-batch diagnostic in the prior arms advanced the loader's generator, so every prior-vs-no-prior comparison was unpaired in data order (fixed 2026-12-09; prior-vs-prior comparisons were paired). Test pairing end to end: with all prior weights at 0, a prior arm must give bit-identical weights to the no-prior arm.
- The independent unit for "training with prior X helps" is the trained model (forecaster seed, crossed with prior-fit seed). Test initial conditions are repeated measurements of one model; resampling them alone understates the uncertainty.
- Keep a test split untouched until the protocol is frozen. Here the 30 test trajectories were used for development decisions (gap diagnosis, undertraining checks, review diagnostics), so every forecast number on them is exploratory.

## Photonic translation and MerLin patterns

- An input-free `QuantumLayer` is a Born machine: call `layer()` with no argument and use `MeasurementStrategy.probs(computation_space=ComputationSpace.UNBUNCHED)`.
- Size it with C(modes, photons) ≥ number of bins: 13 modes and 5 photons give 1,287 outcomes for 1,024 bins, with 156 trainable phases from one `add_entangling_layer()`.
- Pool outcomes to bins with a fixed 0/1 matrix registered as a buffer. The order of `output_keys` is arbitrary with respect to the value axis.
- Trainable phases are initialised from PyTorch's global generator; the builder's `seed` covers only non-trainable phases. Build the layer inside `torch.random.fork_rng(devices=[])` after `torch.manual_seed(seed)` to keep paired comparisons intact.
- `UNBUNCHED` probabilities are normalised over collision-free patterns. On hardware this is a postselection on n-click events; report it and its shot cost.
- Translate the role, not the gates: a dual-rail copy of the 10-qubit circuit (20 modes, 10 photons, postselected) would add nothing.

## Practical notes

- An exact statevector simulator for 10 qubits is about 200 lines of PyTorch and removes a framework dependency.
- Large `.npy` files on Zenodo can be sampled with HTTP byte ranges and a rewritten header.
- The latest version of a Zenodo concept DOI may be open when the cited version is restricted.
- Laptop wall-clock numbers are unreliable when other jobs run or the machine sleeps; record the conditions with every timing.

## Open directions

- Seal a fresh test set first: the upstream KS file holds 1,200 trajectories and only 0–299 are local.
- Check on validation data, with short fine-tunes from a stable checkpoint, that the soft-histogram coupling moves predictions toward deliberately different targets under Adam training.
- Then compare no prior against the all-data histogram under that coupling at the longer schedule, with paired initialisation and data order and seeds as the experimental unit, before adding generator arms. A null result for the histogram would not exclude benefits from other priors.
- Run the paper-accurate budget (GPU) with the no-prior, quantum, exact-histogram and mixture arms. This is the only way to resolve the central claim as stated.
- Test a Born machine with a structured or learned outcome-to-bin map, to separate the model's capacity from the arbitrary ordering.
- Try a target that is genuinely high-dimensional (joint statistics of neighbouring points), where a classical mixture is no longer trivially sufficient.
