# Phase 5 comparison

Scope (Llama): preliminary (1 training seed) · partial (10M of 2B tokens) · lr 2.5e-3 for every system (matched AdamW movement allowance) · photonic rows simulated (MerLin adaptation).

## Llama-3.1-8B layer-7 v_proj (WikiText-2 test word PPL, float32 sums, window 4,096)

| system | role | provenance | runs (ok / expected) | params | untrained | after | change | noisy rows | lr | tokens/s | run wall (h) | status |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| cayley_2q | paper method (reproduced) | local, `outdir/run_20261203-131612` | 1 / 1 | 6,144 | 8.87665 | 8.78548 | -1.027% | heron_r2_noise_8192: -0.92% | 0.0025 | 656 | 4.29 | COMPLETED |
| lora_r1 | fair classical baseline | local, `outdir/run_20261207-101354` | 1 / 1 | 5,120 | 8.87665 | 8.74664 | -1.465% | - | 0.0025 | 661 | 4.22 | COMPLETED |
| diagonal | fair classical baseline | local, `outdir/run_20261207-143905` | 1 / 1 | 4,096 | 8.87665 | 8.81991 | -0.639% | - | 0.0025 | 659 | 4.24 | COMPLETED |
| unconstrained | fair classical baseline | Phase 5 | 0 / 1 | - | - | - | - | - | - | - | - | EVIDENCE_MISSING (dropped by amendment: GPU budget, LOG.md amendment 2026-12-07) |
| photonic_n2m8 | MerLin adaptation | local, `outdir/run_20261204-103510` | 1 / 1 | 6,370 | 8.87682 | 8.81438 | -0.703% | phase_noise_0p01_shots_8192: -0.71%; shots_8192: -0.70% | 0.0025 | 308 | 9.25 | COMPLETED |
| photonic_n3m8 | MerLin adaptation | local, `outdir/run_20261204-195012` | 1 / 1 | 1,922 | 8.87682 | 8.82149 | -0.623% | phase_noise_0p01_shots_8192: -0.62%; shots_8192: -0.64% | 0.0025 | 465 | 6.16 | COMPLETED |

Paper-reported (not run here; 2B tokens, lr 1e-4): untrained 8.877, Cayley 2Q 8.752 (-1.41%), with Heron-r2 hardware noise 8.759. No classical adapter is reported in the paper.

Protocol check across completed runs (site, lr, tokens, steps, seed, untrained PPL): OK.

Pairwise against the reproduced Cayley 2Q (tie band 0.2 points; single seed, so no statistical claim):

- lora_r1: gain difference +0.44 points -> lora_r1 outperforms cayley_2q.
- diagonal: gain difference -0.39 points -> cayley_2q outperforms diagonal.
- photonic_n2m8: gain difference -0.32 points -> cayley_2q outperforms photonic_n2m8.
- photonic_n3m8: gain difference -0.40 points -> cayley_2q outperforms photonic_n3m8.

MerLin adaptation against the classical baseline lora_r1 (same rule):

- photonic_n2m8: gain difference -0.76 points -> lora_r1 outperforms photonic_n2m8.
- photonic_n3m8: gain difference -0.84 points -> lora_r1 outperforms photonic_n3m8.

MerLin adaptation against the classical baseline diagonal (same rule):

- photonic_n2m8: gain difference +0.06 points -> no clear separation.
- photonic_n3m8: gain difference -0.02 points -> no clear separation.

## SmolLM2 substitute, layer 9 up_proj: Sweep A adapters re-scored with float32 sums (WikiText-2 validation, 20M training tokens)

Coverage: 20 / 20 runs; missing none; problems none; spread of the per-run backbone value 0.0000%.

| method | params | runs | best lr | best change | range over lrs | gain (< -0.5%)? |
|---|---:|---:|---:|---:|---|---|
| cayley | 864 | 5 | 0.0003 | -0.016% | [-0.016%, +0.050%] | False |
| diagonal | 576 | 5 | 0.0003 | -0.032% | [-0.032%, +0.149%] | False |
| lora_r1 | 2,112 | 5 | 0.0001 | +0.005% | [+0.005%, +0.284%] | False |
| unconstrained | 2,304 | 5 | 0.0001 | +0.029% | [+0.029%, +0.103%] | False |

| candidate | before | after | change |
|---|---:|---:|---:|
| cayley_lr1e-4 | 54.4119 | 54.4052 | -0.012% |
| cayley_lr3e-4 | 54.4119 | 54.4034 | -0.016% |
| cayley_lr1e-3 | 54.4119 | 54.4053 | -0.012% |
| cayley_lr3e-3 | 54.4119 | 54.4394 | +0.050% |
| cayley_lr1e-2 | 54.4119 | 54.4207 | +0.016% |
| diagonal_lr1e-4 | 54.4119 | 54.4045 | -0.014% |
| diagonal_lr3e-4 | 54.4119 | 54.3947 | -0.032% |
| diagonal_lr1e-3 | 54.4119 | 54.4929 | +0.149% |
| diagonal_lr3e-3 | 54.4119 | 54.4089 | -0.006% |
| diagonal_lr1e-2 | 54.4119 | 54.4047 | -0.013% |
| lora_r1_lr1e-4 | 54.4119 | 54.4147 | +0.005% |
| lora_r1_lr3e-4 | 54.4119 | 54.4769 | +0.119% |
| lora_r1_lr1e-3 | 54.4119 | 54.5245 | +0.207% |
| lora_r1_lr3e-3 | 54.4119 | 54.5065 | +0.174% |
| lora_r1_lr1e-2 | 54.4119 | 54.5663 | +0.284% |
| unconstrained_lr1e-4 | 54.4119 | 54.4275 | +0.029% |
| unconstrained_lr3e-4 | 54.4119 | 54.4534 | +0.076% |
| unconstrained_lr1e-3 | 54.4119 | 54.4655 | +0.099% |
| unconstrained_lr3e-3 | 54.4119 | 54.4681 | +0.103% |
| unconstrained_lr1e-2 | 54.4119 | 54.4513 | +0.072% |
