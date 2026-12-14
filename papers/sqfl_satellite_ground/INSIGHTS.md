# Insights: SQFL over satellite-ground links (Park, Jung, Kim 2024)

Durable lessons from this reproduction, for future work on superposition-coded
federated QML, slimmable QNNs and their photonic mappings.

## Scientific findings

- **Superposition coding (SC) with successive decoding (SD) helps only when
  the important message is also the one that decodes.** Under outage, the
  power-split rule that minimises expected undecoded messages gives almost all
  power to message 1 (the pole group). The angle group then never decodes,
  and the model collapses to near chance (about 0.31), while single-message
  quantum FL stays at 0.82. The paper's message order (pole first) assumes
  the 2-parameter group alone is useful; here, message 1 alone cannot
  classify.
- **Check whether a channel model produces outage at all.** With the paper's
  stated bandwidth, rate and noise, the uplink almost never fails at
  10-20 dB, so no SNR effect can appear. Report results under a calibrated
  threshold (here, normalized u' = log2(1 + SINR)) next to the literal one.
- **The robustness claim is not quantum-specific.** A classical slimmable MLP
  through the same SC/SD pipeline degrades less than the QNN on mean in
  the outage cells (0.68 vs 0.31 at u'=2/10 dB; Holm p 0.19, so not a
  significant difference). Test SNR claims with a classical model through the same channel, as
  the eSQFL reproduction (`papers/qfl_entangled_superposition`) also found.
- **mini-MNIST (classes 0-3 at 4x4) is too easy to separate models.** A
  68-parameter linear softmax model reaches 0.89, above every 82-parameter
  quantum model. Absolute accuracies end up 10-25 points above the paper's,
  so the paper likely used different data. Use a harder task to test
  capacity claims.
- **The pixel-to-qubit layout is a hidden degree of freedom worth checking.**
  Here the row layout (qubit q reads image row q) gave 0.824 and
  torchquantum's column layout 0.756 (5/5 seeds, same settings). In the
  parent-paper reproduction the column layout was 11 points *better*. The
  direction depends on the gate sequence and the data, so neither layout is
  a safe default: when a paper leaves the assignment unstated, run both.
- **Pole-to-angle local training made no measurable difference** (vs joint:
  -0.0007, p 0.58; vs angle-only: +0.002, p 0.085) at alpha 100 and 20 dB.

## Photonic translation

- **A trainable-measurement QNN maps naturally to linear optics.** Treat each
  qubit as a mode pair (dual rail), the circuit group as MZI phases and the
  pole group as one shared readout rotation on every pair. The logit for
  class c is beta (<n_2c> - <n_2c+1>). The parameter groups, message order
  and federated behaviour are preserved, including the C1 collapse pattern
  and the non-IID trend.
- **Coupling between pairs matters more than the detector.**
  - Replacing fixed 50:50 couplers between pairs with trainable MZIs, plus
    two-mode encoding and a BS.Ry readout, raised E2 accuracy from 0.705 to
    0.791. That variant also used a higher tuned learning rate, which
    confounds the gain.
  - Photon-number-resolving detection on the original circuit changed
    accuracy by only +0.005.
- **Threshold detection with collision-free postselection discards most
  events after training.** The kept fraction fell from 0.28 at initialisation
  to 0.05-0.16 for trained models. MerLin's `UNBUNCHED` output renormalises
  silently; measure the kept fraction with a `FOCK` layer and report it,
  because it sets the shot cost on hardware.
- **With photons bunching across pairs, <n_2c> - <n_2c+1> is not exactly a
  Pauli expectation.** Describe the readout as an analogue of the gate
  model's measurement, not an equivalent.
- **Useful MerLin pattern:** declare every phase as an input parameter
  (`trainable_parameters=[]`) and pass each group's tensor at call time. The
  federated loop then owns, averages and transmits exactly the paper's
  parameter groups, with exact autograd.

## Compute and tooling

- **Small MerLin circuits (8 modes, batch 16) run faster on CPU than on a
  GPU.** One run took about 58 min on an L4 shared by 8 workers, against 3-7
  min on one CPU core. Time one run on each machine before moving a sweep.
- **A laptop sleeping mid-sweep corrupts wall-clock but not results.**
  Exclude runs that span a suspend from timing tables; check console
  timestamps for gaps.
- **Load analysis cells with an explicit candidate filter and assert one run
  per seed.** A cell keyed only by (method, alpha) silently mixed two
  threshold variants in one comparison here.

## Baseline fairness

- When the paper's classical baseline is unspecified, fix a parameter-matched
  replacement (within 10 %) and the simplest control (linear model) before
  running anything. Give every model family the same tuning budget on a
  validation split.
- Count optimizer steps when a method trains its parameter groups in
  sequence. Pole-to-angle training runs two local phases per round, so at the
  same T_Local it takes twice the Adam steps of a jointly trained baseline.
  Report the mismatch and check it with a joint-training ablation. Here E4
  joint training gave the same accuracy, so the extra steps did not matter.
- Pair seeds across all methods (same partitions, device subsets and fading
  draws). With 5 seeds, paired t-tests resolve differences that unpaired
  comparisons cannot. Exact Wilcoxon cannot reach p < 0.05 at n = 5.

## Open directions

- Test a single-message rate requirement scaled to its double payload; this
  could change the ordering behind C1.
- Re-run on a harder dataset where the linear model is not near the ceiling.
- Separate the photonic variant's circuit gain from its learning-rate gain.
- Add photon loss and finite-shot postselection to the photonic model.
