# S2 statistics (single adapted layer, `model.layers.9.mlp.up_proj`)

Scope: partial RED-tier run · preliminary (1 training seed) · substitute backbone.

## Fixed controls (WikiText-2 test word PPL, bfloat16 backbone)

Untrained substitute backbone: 54.1646. Paper baseline (ED Table 2): 35.21.

| control | n | mean | s.d. | 95% CI | vs backbone | t-test p vs backbone | paper | paper vs baseline |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| identity | 1 | 54.1646 | - | - | +0.00% | - | 35.27 | +0.17% |
| signed_permutation | 1 | 54.1646 | - | - | +0.00% | - | 35.27 | +0.17% |
| random_gaussian | 3 | 59.0130 | 0.77 | [57.11, 60.92] | +8.95% | 0.008 | 38.38 | +9.00% |
| random_orthogonal | 3 | 58.8763 | 1.37 | [55.48, 62.27] | +8.70% | 0.027 | 38.93 | +10.57% |
| random_permutation | 3 | 59.7830 | 1.84 | [55.22, 64.34] | +10.37% | 0.034 | 41.59 | +18.12% |

## Learning-rate sweep (WikiText-2 validation word PPL, bfloat16, 20M tokens, 1 seed)

**Unreliable.** These runs scored WikiText with lm-eval's default bfloat16 log-likelihood sums, which round each window total to bfloat16 steps (up to 128 nats); the changes below are smaller than that rounding (LOG.md, 2026-12-02). Run C1 below (float32) answers the same question.

| method | lr | before | after | change | held-out CE first -> last |
|---|---:|---:|---:|---:|---|
| cayley | 0.0001 | 54.4229 | 54.4107 | -0.02% | 3.159722 -> 3.159498 |
| cayley | 0.0003 | 54.4229 | 54.4351 | +0.02% | 3.159929 -> 3.159417 |
| cayley | 0.001 | 54.4229 | 54.4188 | -0.01% | 3.159291 -> 3.159221 |
| cayley | 0.003 | 54.4229 | 54.4514 | +0.05% | 3.159139 -> 3.158500 |
| cayley | 0.01 | 54.4229 | 54.4229 | +0.00% | 3.158566 -> 3.158622 |
| diagonal | 0.0001 | 54.4229 | 54.4026 | -0.04% | 3.159382 -> 3.159651 |
| diagonal | 0.0003 | 54.4229 | 54.4433 | +0.04% | 3.159587 -> 3.159479 |
| diagonal | 0.001 | 54.4229 | 54.4921 | +0.13% | 3.159539 -> 3.159115 |
| diagonal | 0.003 | 54.4229 | 54.4840 | +0.11% | 3.159164 -> 3.159111 |
| diagonal | 0.01 | 54.4229 | 54.4392 | +0.03% | 3.159124 -> 3.158796 |
| lora_r1 | 0.0001 | 54.4229 | 54.4433 | +0.04% | 3.159707 -> 3.159765 |
| lora_r1 | 0.0003 | 54.4229 | 54.4433 | +0.04% | 3.159785 -> 3.158948 |
| lora_r1 | 0.001 | 54.4229 | 54.4636 | +0.07% | 3.159291 -> 3.157443 |
| lora_r1 | 0.003 | 54.4229 | 54.4819 | +0.11% | 3.158005 -> 3.155775 |
| lora_r1 | 0.01 | 54.4229 | 54.5308 | +0.20% | 3.156365 -> 3.154495 |
| unconstrained | 0.0001 | 54.4229 | 54.4270 | +0.01% | 3.159566 -> 3.159459 |
| unconstrained | 0.0003 | 54.4229 | 54.4514 | +0.05% | 3.159542 -> 3.159164 |
| unconstrained | 0.001 | 54.4229 | 54.4555 | +0.06% | 3.159286 -> 3.158241 |
| unconstrained | 0.003 | 54.4229 | 54.4473 | +0.04% | 3.158587 -> 3.157857 |
| unconstrained | 0.01 | 54.4229 | 54.4412 | +0.03% | 3.157812 -> 3.157702 |

All 20 changes lie in [-0.04%, +0.20%]; s.d. of the 20 post-training values 0.0302 PPL. No method separates from the untrained backbone or from another method.

## Learning curve, run C1 (float32, Cayley 2Q, lr 0.003, WikiText-2 validation)

Tokens seen 99,876,864 over 762 optimizer steps (5662 tokens/s).

| step | 0 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 | 650 | 700 | 750 | final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PPL | 54.3149 | 54.3256 | 54.3376 | 54.3305 | 54.3364 | 54.3311 | 54.3343 | 54.3362 | 54.3344 | 54.3358 | 54.3353 | 54.3390 | 54.3329 | 54.3353 | 54.3378 | 54.3377 | 54.3377 |

- Final vs untrained: +0.04% (pre-registered threshold for a gain: below -0.5%).
- Least-squares slope over checkpoints: +0.00086 PPL per 100 steps, 95% CI [+0.00009, +0.00164].
- Held-out training-mix CE drop: 0.00074 nats.
- Paper (ED Table 2): trained Cayley on the same site 35.21 -> 34.89 (-0.91%).
