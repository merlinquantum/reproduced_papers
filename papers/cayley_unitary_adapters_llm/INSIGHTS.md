# Insights: Cayley Unitary Adapters for LLMs (arXiv:2605.05914)

Durable observations for future reproductions of quantum or photonic adapter / PEFT papers on LLMs.

## Evaluation pitfalls

- **lm-eval 0.4.9 sums log-likelihoods in the logits' dtype.** `HFLM(softmax_dtype=None)` is the default.
  - With a bfloat16 Llama, a 4,096-token WikiText window totals about -3,000 nats, where bfloat16 steps are 16 nats.
    Adapter, training and noise effects all vanish: scores were bit-identical to 16 digits.
  - Fix: pass `softmax_dtype="float32"` (here `evaluation.softmax_dtype`). It costs about 2 GB extra for 4,096 x 128k
    logits on an L4.
  - The base PPL barely moves (8.8780 bfloat16 vs 8.8767 float32), so a base-PPL match does not reveal the problem.
- **Check that the metric responds before any long run.** Perturb the trained component slightly and confirm that the
  final metric changes, not only the logits.
- **The lm-eval context window changes WikiText PPL strongly.**
  - SmolLM2-135M: 21.07 / 21.81 / 23.13 / 25.53 at windows 8,192 / 4,096 / 2,048 / 1,024.
  - A 4,096 window reproduces the paper's Llama-3.1-8B value (8.877). Always pin and report `max_length`.
- **Domain overlap inflates WikiText gains.** WikiText is Wikipedia, and 22% of this paper's training mix is
  Wikipedia. Any trained adapter can lower WikiText PPL, so comparing against the unadapted model alone shows nothing
  about the adapter's structure.

## Optimizer and trainability

- **AdamW moves each parameter by at most about lr per step.** A run can move a parameter by at most sum(lr) over its
  steps.
  - When the step budget is cut by orders of magnitude (151 steps here vs ~3,800), the paper's lr can leave the model
    optimizer-limited. Measured: largest parameter move 0.0077 = sum(lr) at lr 1e-4.
  - Matching sum(lr) to the paper's (lr 2.5e-3 here) recovered most of the gain (-1.03% vs -1.41%).
  - Compare sum(lr) with the needed parameter scale before trusting a reduced-budget negative result.
- **Use the same bound to set feasible pass criteria for known-answer tests.** A 50% recovery bar was unreachable in
  75 steps; the recovery that did happen ran at the optimizer's maximum rate.
- **Check whether a flat result is budget-bound.** It is if the largest parameter move is close to sum(lr). A 100M-token
  SmolLM2 run used only 46% of its allowance and plateaued, which points away from the budget.

## Baseline fairness

- **Under identical protocols (same site, data, steps, AdamW movement allowance), LoRA rank 1 (5,120 params) beat the
  2-qubit Cayley adapter (6,144) on Llama-3.1-8B layer-7 v_proj:** -1.47% vs -1.03% WikiText PPL, single seed. A
  diagonal input scale (4,096) reached -0.64%.
- **Equal optimizer movement allowance is a cheap, defensible matching rule** when per-method learning-rate grids are
  unaffordable. Fix it before any baseline result exists.
- **On a weak substitute backbone (SVD-compressed SmolLM2, 2.57x degradation) no adapter family improved WikiText**,
  so structure-specific claims cannot be tested there. Run at least one classical adapter before interpreting a flat
  quantum-adapter result.

## Substitute backbones and data

- **Plain truncated SVD of all projections down to ~70% of the parameters destroys a 135M model** (WikiText PPL
  about 10^9 before healing: 7.1e8 validation, 1.6e9 test), and no rank fraction reaches a target degradation. Knowledge-distillation
  healing plateaued at a 2.5x ratio after 100M tokens. A substitute for a proprietary tensor-network compression is
  unlikely to match it.
- **The ungated NousResearch Llama-3.1-8B-Instruct copy has weights hash-identical to the official repository** and
  evaluates identically (8.8767 vs 8.877).

## Engineering on a 23 GB GPU (Llama-3.1-8B, seq 4,096)

- Training a single-site adapter fits with:
  - chunked CE/KD losses over checkpointed position slices (512 positions);
  - HF gradient checkpointing (`use_reentrant=False`);
  - a frozen bfloat16 backbone and a float64 adapter.

  Peak is about 21.3 GB.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` avoids fragmentation OOMs** in the float32 log-softmax.
- **Sampling 8,192-shot histograms with `torch.multinomial` over millions of rows needs huge memory.** A binomial chain
  (conditional binomials per outcome) gives the exact multinomial cheaply.

## Photonic translation

- **The 2-qubit CUA maps exactly onto one photon in 4 modes** through the interferometer Q (probabilities |Qx|^2). It
  is classical wave optics, so it is a hardware-mapping statement only.
- **The meaningful photonic counterpart of "a circuit parameterises a big unitary with few parameters" is multi-photon
  interference.**
  - An m-mode mesh (m(m-1) phases) induces a unitary on C(m+n-1, n) Fock states.
  - Use `ComputationSpace.FOCK` with PNR detection. Threshold detection (UNBUNCHED) is not norm-preserving for n >= 2
    and needs renormalisation.
- **Results** (Llama, simulated, same protocol as Cayley):
  - 2 photons / 8 modes (36-dim blocks): -0.70%; 3 photons / 8 modes (120-dim blocks): -0.62%.
  - Unaffected by 8,192-shot counting or 0.01 rad phase noise.
  - More photons on a fixed chip kept the gain with 3.3x fewer parameters but did not improve it. Larger blocks are
    not more expressive when the number of phases is fixed by the chip.
- **Amplitude encoding of arbitrary multi-photon superpositions is an idealisation.** It is not deterministically
  preparable with linear optics. State it whenever reporting such results.
- **Choose block layouts that cover the projection exactly** to avoid norm leakage from padding. Here
  4,096 = 113 x 36 + 28 (C(8,2) for 7 modes).

## Useful MerLin patterns (0.4.2)

- **Complex amplitude input in the layer's Fock basis** (cookbook Pattern C, form 2) supports batching and exact
  gradients. Its basis order equals `layer.output_keys`.
- **All `add_entangling_layer` phases = pi give the identity.** Half the phases have a non-zero gradient there.
- **For noisy evaluation, build a twin layer** with `noise=pcvl.NoiseModel(...)` and copy the trained parameters;
  loss models add buffers, so use `strict=False` plus a key check.
- **For shot noise, draw a multinomial over MerLin's exact probabilities.** `layer(x, shots=N)` was about 6,000x
  slower.
- **One `QuantumLayer` per independent block makes per-call overhead dominate.** Training ran at 308 vs 656 tokens/s
  for the classical equivalent.

## Paper ambiguities worth knowing

- The SmolLM2 evaluation window, optimizer, seeds, Llama distillation teacher and data versions are unstated.
- Layer indexing is ambiguous, and both readings give the same result.
- Internal inconsistencies:
  - "83% recovery" is not derivable from the reported numbers;
  - 34.92 vs 45.50 noisy PPL;
  - the headline 48% recovery uses a full-dimension adapter (39.8M params), not the QPU-executable one.

## Promising directions

- Multi-seed comparison (3+ seeds) of Cayley vs LoRA vs photonic adapters at matched parameters, with per-method
  learning-rate tuning.
- Photonic blocks with more modes at fixed photon number and matched parameter count.
- Batched multi-circuit execution in MerLin, which would make photonic adapters as cheap to train as classical ones.
