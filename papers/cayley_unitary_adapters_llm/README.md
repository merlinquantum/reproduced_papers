# Quantum-enhanced Large Language Models on Quantum Hardware via Cayley Unitary Adapters - Reproduction

Status: reproduction, photonic adaptation (MerLin) and fair comparison complete at reduced scale; documentation and the executable walkthrough `notebook.ipynb` done (Phases 1-7 audited).
Verdict in one line: random-map controls reproduced; the Llama adapter gain is reproduced in direction (and about 73%
of its size with a matched optimizer allowance) but a classical LoRA of similar size gains more; the SmolLM2 results
are not reproduced on our substitute backbone. Single training seed throughout: `preliminary`.

**Workflow records kept outside the repository.** The reproduction log (`LOG.md`: plans, pre-registered decision
rules, run ledger, audits), `FEEDBACK.md`, `CONFLUENCE.md` and `VISITED_URLS.md` are local working files and are not
tracked, by repository convention (`.gitignore`). References to `LOG.md` in this README, the code comments, the configs,
the notebook and `results/` point to that local log. The evidence behind every reported number is in this README,
`results/` and `notebook.ipynb`.

## Reference and Attribution

- Paper: Quantum-enhanced Large Language Models on Quantum Hardware via Cayley
  Unitary Adapters (arXiv preprint, 2026)
- Authors: Borja Aizpurua, Sukhbinder Singh, Augustine Kshetrimayum, Saeed S.
  Jahromi, Román Orús (Multiverse Computing)
- arXiv: https://arxiv.org/abs/2605.05914 (v1, 7 May 2026)
- Original repository: none public ("code ... available upon reasonable
  request"). This is an independent re-implementation.
- License and attribution notes: the arXiv listing uses the arXiv
  non-exclusive distribution licence; the paper text and figures are not
  redistributed here. Llama-3.1-8B-Instruct is used under the Llama 3.1
  Community License; SmolLM2-135M under Apache-2.0.

## Original Paper

The paper inserts *Cayley Unitary Adapters* (CUAs) into frozen projection
layers of pre-trained LLMs. A CUA is a block-diagonal orthogonal matrix
`Q = ⊕ Q_i`, each block the Cayley transform of a skew-symmetric matrix
(`Q_i = (I - K_i/2)(I + K_i/2)^-1`), applied to the projection input with a
sign correction, `y = W (|Q x| ⊙ sgn(x))`. The blocks (4x4 = 2 qubits on
hardware) are trained classically with distillation + cross-entropy and then
executed on an IBM Heron r2 QPU by amplitude encoding. Claimed results: Llama
3.1 8B WikiText perplexity 8.877 -> 8.752 with 6,144 parameters; on a
CompactifAI-compressed SmolLM2-135M, perplexity improves monotonically with
block size, and a hardware-noise phase transition appears between 2 and 3
qubits. The authors state that the 2-qubit circuits are classically simulable; their case for quantum hardware is a
parameter-scaling argument for larger blocks. `LOG.md` (Claim Inventory C1-C14) lists every claim.

## Reproduction Scope, Claims, and Deviations

What was run (all at reduced budgets, `partial`; one training seed, `preliminary`):

| paper item | what we ran | status |
|---|---|---|
| ED Table 5 rows 1-3 (Llama-3.1-8B, 2Q CUA on layer-7 v_proj, noise row) | base-PPL check; CUA trained on 10M of the paper's 2B tokens at the paper lr 1e-4 and at a diagnostic lr 2.5e-3; Heron-r2 noise emulation | PARTIAL |
| ED Table 2 (SmolLM2 layer 9 up_proj ablation) | fixed controls (3 seeds for random kinds), trained CUA (100M tokens, float32), learning-rate sweep of 4 adapter families | PARTIAL (substitute backbone) |
| Compressed SmolLM2 (CompactifAI, private) | substitute: our SVD truncation to 94.8M params + 100M-token KD healing | PARTIAL (substitute) |
| ED Table 1 / Figs. 4-5 (block-size sweep), sign ablation, SmolLM2 noise sweep, benchmark panels, larger Llama adapters, MMLU items, entanglement analyses | not run (user decisions after the S2 result; budget) | BLOCKED |
| Real-QPU execution (Figs. 2-3) | not run (no QPU); noise emulated | BLOCKED |

Added beyond the paper:
- **Fair classical baselines** (LoRA rank 1, diagonal scale) on the Llama site, and a float32 re-scoring of the four
  SmolLM2 adapter families. The paper compares only with the unadapted model.
- **A MerLin photonic adaptation** (an adaptation, not the paper's method).

Main deviations (full list in `LOG.md`, R1-R19 and A1-A11):
- **Substitute SmolLM2 backbone.** 2.57x degradation vs the paper's 1.47x.
- **Reduced token budgets.** At most 100M tokens on SmolLM2; 10M on Llama, with an 8x smaller batch.
- **Diagnostic learning rate on Llama.** lr 2.5e-3 matches the paper's optimizer movement allowance (gap diagnosis
  G2).
- **Llama checkpoint.** Weights from a third-party copy that is hash-identical to the official weights.
- **Noise.** Global-depolarising Heron-r2 emulation instead of hardware.
- **Evaluation precision.** lm-eval log-likelihoods summed in float32. lm-eval's default bfloat16 summation hid every
  adapter effect on Llama; found and fixed in Phase 3.

## Project Layout

```text
papers/cayley_unitary_adapters_llm/
|-- README.md, INSIGHTS.md, ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md
|-- requirements.txt, cli.json, notebook.ipynb
|-- configs/            defaults.json, s0*/s2*/l1* experiment configs, *_merlin.json, sweeps/*.json
|-- lib/                adapters.py (CUA, controls, LoRA, diagonal, unconstrained, QPU emulation),
|                       photonic_adapter_merlin.py (Phase 4), backbone.py, compression.py, data.py,
|                       training.py, evaluation.py (lm-eval wrapper), qpu.py (Qiskit circuits), runner.py
|-- utils/              run_sweep.py, summarize_sweep.py, verify_sweeps.py, s2 statistics/plots,
|                       diagnose_adapter_sensitivity.py, report_photonic_results.py, report_comparison.py
|-- tests/              98 tests
|-- results/            curated tables and figures
`-- outdir/             raw runs (run_*/, sweep_*/, remote/ launch records)
```

## Install and How to Run

```bash
# From the repository root (shared .venv)
pip install -r papers/cayley_unitary_adapters_llm/requirements.txt
```

`requirements.txt` pins `torch==2.4.1` (the shared venv's version); install
the CUDA build of torch 2.4.1 first on a GPU machine.

```bash
# From the repo root
python implementation.py --paper cayley_unitary_adapters_llm --help

# Smoke run (~1.5 min on CPU): original SmolLM2-135M, one 2-qubit adapter,
# 60K training tokens, WikiText limited to 2 documents. Not a result.
python implementation.py --paper cayley_unitary_adapters_llm --config configs/defaults.json

# From inside papers/cayley_unitary_adapters_llm
python ../../implementation.py --config configs/defaults.json
```

Reproduction runs (Phase 3; GPU runs on `gpu-reproduced-papers-1` with
`--device cuda:0`):

```bash
# S0: build the substitute compressed SmolLM2 (required by every SmolLM2
# adapter config; exports to data/cayley_unitary_adapters_llm/substitute-backbone-smollm2/)
python implementation.py --paper cayley_unitary_adapters_llm --config configs/s0_compress_smollm2_original.json

# S2: single-layer 2Q CUA and its baselines / controls
python implementation.py --paper cayley_unitary_adapters_llm --config configs/s2_layer9_cayley_reduced.json --device cuda:0
python implementation.py --paper cayley_unitary_adapters_llm --config configs/s2_layer9_lora_r1_classical.json --device cuda:0
python implementation.py --paper cayley_unitary_adapters_llm --config configs/s2_layer9_cayley_reduced.json \
  --adapter-type fixed_bdu --fixed-kind random_orthogonal --fixed-seed 0 --device cuda:0

# L1: Llama-3.1-8B, 2Q CUA on layer-7 v_proj (+ Heron-r2 noise emulation)
python implementation.py --paper cayley_unitary_adapters_llm --config configs/l1_llama_v7_cayley_reduced.json --device cuda:0

# Phase 4 MerLin adaptation (photonic block adapter; ~9 h and ~6 h on an L4;
# the env prefix avoids fragmentation OOMs in the float32 evaluation)
python implementation.py --paper cayley_unitary_adapters_llm --config configs/smoke_photonic_merlin.json   # CPU smoke, ~2 min
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python implementation.py --paper cayley_unitary_adapters_llm \
  --config configs/l1_llama_v7_photonic_n2m8_merlin.json --device cuda:0
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python implementation.py --paper cayley_unitary_adapters_llm \
  --config configs/l1_llama_v7_photonic_n3m8_merlin.json --device cuda:0
# Phase 5 baselines (same protocol as the lr-2.5e-3 Cayley run) and SmolLM2 float32 re-scoring
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python implementation.py --paper cayley_unitary_adapters_llm \
  --config configs/l1_llama_v7_lora_r1_classical.json --lr 2.5e-3 --device cuda:0
python papers/cayley_unitary_adapters_llm/utils/run_sweep.py \
  --spec papers/cayley_unitary_adapters_llm/configs/sweeps/s2_lr_tuning_rescore_float32.json \
  --sweep-dir papers/cayley_unitary_adapters_llm/outdir/sweep_s2_lr_tuning_rescore_float32 --device cuda:0
# Report (from the paper folder's utils/):
python report_photonic_results.py --reference-run ../outdir/run_20261203-131612 \
  --photonic-run ../outdir/run_20261204-103510 --photonic-run ../outdir/run_20261204-195012 --results-dir ../results
# Phase 5 comparison table and figure (from the paper folder):
python utils/report_comparison.py --llama cayley_2q=outdir/run_20261203-131612 \
  --llama lora_r1=outdir/run_20261207-101354 --llama diagonal=outdir/run_20261207-143905 \
  --llama photonic_n2m8=outdir/run_20261204-103510 --llama photonic_n3m8=outdir/run_20261204-195012 \
  --dropped "unconstrained=GPU budget, LOG.md amendment 2026-12-07" \
  --rescore-sweep-dir outdir/sweep_s2_lr_tuning_rescore_float32 --results-dir results
```

`*_original.json` configs keep the paper's 2B-token budget for reference;
they stop at the cache build because only ~130M tokens were downloaded.

## Configuration

- `cli.json` is the authoritative paper-specific CLI schema: `--epochs`,
  `--batch-size` (micro-batch), `--grad-accum`, `--lr`, `--warmup-steps`,
  `--total-tokens`, `--adapter-type`, `--block-size`, `--readout`,
  `--fixed-kind`, `--fixed-seed`, `--lora-rank`, `--sites`, `--eval-tasks`,
  `--eval-limit`, `--eval-max-length`, `--adapter-state` (evaluate a saved adapter without training; needs
  `--epochs 0`), `--wikitext-split`, `--experiment-id`. Global flags
  (`--config`, `--outdir`, `--seed`, `--dtype`, `--device`, `--log-level`,
  `--data-root`) come from the shared runtime.
- `configs/defaults.json`: smoke run; also the base every named config overlays.
- `configs/s0_compress_smollm2_original.json`: substitute backbone (S0).
- `configs/s1_all210_cayley_reduced.json`: 210-layer adapters (block-size sweep
  via `--block-size`, regimes via `--readout` / `--adapter-type`).
- `configs/s2_layer9_*`: single-layer ablation (ED Table 2) and classical baselines.
- `configs/s3_sign_ablation_cayley_reduced.json`: sign-correction ablation with
  1,024-16,384-shot emulation.
- `configs/l1_llama_v7_*`: Llama-3.1-8B layer-7 v_proj adapter and baselines.
- `configs/kat_cayley_recovery_fp32.json`: known-answer test (Cayley adapter started from a random rotation, gap
  diagnosis); `adapter.init_skew_std` > 0 only there.
- `configs/sweeps/*.json`: sweep specs (S0b rank fraction, S2 learning rate, S2 controls, float32 re-scoring).
- `configs/*_merlin.json` (Phase 4 MerLin adaptation): `adapter.type: "photonic_bdu"` with
  `adapter.photonic_blocks` (groups of `n_photons`, `n_modes`, `count` whose Fock dimensions must add up to the
  projection input exactly) and `evaluation.photonic_variants` (rows with `shots` and `phase_imprecision`).
  `evaluation.softmax_dtype: "float32"` (default) sums lm-eval log-likelihoods in float32; `"model"` keeps
  lm-eval's default, which rounds them to bfloat16 for a bfloat16 Llama.
- Top-level `dtype` is the adapter parameter dtype (float64 for Llama as in the
  paper); `backbone.torch_dtype` is the frozen backbone dtype (bf16 in the paper).
- `data_root` defaults to `../../data` (the repository data folder);
  override with `--data-root`.

## Data

Data and model weights go under `data/cayley_unitary_adapters_llm/` (resolved
via `runtime_lib.data_paths.paper_data_dir`). Every file is pinned to a Hugging
Face revision and checked by size and hash; the tracked manifests
`data/cayley_unitary_adapters_llm/sources/acquisition_manifest{,_llama}.tsv` (and the local `LOG.md`, Data Acquisition Log)
has the full list with revisions and licences.

| Path under `data/cayley_unitary_adapters_llm/` | Source | Status |
|---|---|---|
| `smollm2-135m/` | `HuggingFaceTB/SmolLM2-135M` (Apache-2.0) | downloaded, original |
| `wikitext-2-raw-v1/` | `EleutherAI/wikitext_document_level` (the copy lm-eval's `wikitext` task loads) | downloaded, original |
| `eval_benchmarks/{lambada_openai,boolq,hellaswag,mmlu,triviaqa_rc_nocontext,gsm8k}/` | lm-eval dataset repos; BoolQ from `google/boolq` instead of lm-eval's `aps/super_glue` copy | downloaded, full evaluation splits |
| `training_mix/<source>/` | One pinned shard from each of the paper's 10 training sources (FineWeb-Edu, Wikipedia-en 20231101, DCLM-Edu, smoltalk, FineMath-3+, UltraChat-200K, Cosmopedia v2, InfiWebMath-3+, SQuAD, BoolQ-train) | downloaded, **reduced scope** (4.5 GB; enough for ~130M training tokens at the paper's mix weights without reusing any document, vs. 2B tokens in the paper) |
| `../cayley_unitary_adapters_llm_llama/llama-3.1-8b-instruct/` (separate folder, see LOG.md) | `NousResearch/Meta-Llama-3.1-8B-Instruct` @ `d10aef79`, an ungated copy the user authorised in place of gated `meta-llama/Llama-3.1-8B-Instruct` (Llama 3.1 Community License) | downloaded (16.06 GB), **third-party copy**: weights are hash-identical to the official repo; `tokenizer_config.json` differs |
| `substitute-backbone-smollm2/` (built by the S0 run) | Our own compression of `smollm2-135m/` to ~94.8M params, replacing the private CompactifAI "SuperFly" model | **substitute-backbone**, built by `configs/s0_compress_smollm2_original.json` |

Re-download or resume (from the repository root):

```bash
bash data/cayley_unitary_adapters_llm/sources/download_manifest.sh \
  data/cayley_unitary_adapters_llm/sources/acquisition_manifest.tsv \
  "$PWD/data/cayley_unitary_adapters_llm"
# Llama weights (16 GB; rerun to resume after a network timeout)
bash data/cayley_unitary_adapters_llm/sources/download_manifest.sh \
  data/cayley_unitary_adapters_llm/sources/acquisition_manifest_llama.tsv \
  "$PWD/data/cayley_unitary_adapters_llm_llama"
```

Limitations from the data: the training corpus is a reduced subset, so every
trained result is `reduced-scope`. Infi-MM-WebMath is the Hugging Face
text-only filtered release (`HuggingFaceTB/finemath`, `infiwebmath-3plus`),
and the FineMath variant (3+) is our guess, since the paper names neither.
The paper does not say which Wikipedia dump it used. 22% of the mix is
Wikipedia, and WikiText is built from Wikipedia, so WikiText perplexity gains
can partly come from training on the same domain. SmolLM2 results use our own
compressed backbone (`substitute-backbone`), not CompactifAI's, so the
recovery percentages are not directly comparable with the paper's. The Llama
weights come from a third-party copy whose `tokenizer_config.json` (chat
template) differs from the official one; its untrained WikiText perplexity (8.8767 with float32 sums, 8.8780
with lm-eval's default bfloat16 sums) matches the paper's 8.877, so the copy evaluates like the official model.

Runs write `outdir/run_YYYYMMDD-HHMMSS/` with `run.log`, `run_status.json`,
`config_snapshot.json`, `metrics.json` (all benchmark results), `losses.csv`
and `adapter_state.safetensors`; the S0 run also writes `backbone/`. Curated
artifacts go in `results/`. The training-mix token cache is written to
`data/cayley_unitary_adapters_llm/token_cache/`.

## Results Obtained and Comparison with the Paper

**Scope of every number:**
- `partial` (reduced token budgets) and `preliminary` (one training seed per trained adapter; random controls use 3
  fixed seeds).
- `substitute backbone` for all SmolLM2 rows.
- Simulated noise only; no hardware.

Metric: lm-eval 0.4.9 `wikitext` word perplexity (PPL), lower is better, WikiText-2 test split unless stated, float32
log-likelihood sums. Llama window 4,096 tokens; SmolLM2 window 8,192 (model default).

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| ED Table 5 row 1: Llama base PPL | protocol check | 8.877 | 8.8767 | -0.0003 | yes | n/a | n/a | n/a (eval only) | `outdir/run_20261202-142218`; confirms evaluation and checkpoint |
| ED Table 5 row 2: 2Q CUA on v_proj-7 (C1) | adapter improves Llama | 8.752 (-1.41%) | 8.8671 (-0.11%) at lr 1e-4 | +0.115 | no | yes (direction) | partial | 1 | 10M of 2B tokens; optimizer-limited (G2) |
| same, diagnostic lr (C1) | as above | 8.752 (-1.41%) | 8.7855 (-1.03%) at lr 2.5e-3 | +0.034 | no | yes (73% of the gain) | partial | 1 | matched AdamW movement allowance; not the paper protocol |
| ED Table 5 row 3 / ED Table 4: Llama under Heron-r2 noise (C7) | 2Q noise is benign | 8.759 (+0.08% vs noiseless) | 8.8707 (+0.04%) / 8.7953 (+0.11%) | - | no (absolute) | yes (small noise cost) | partial | 1 (+ shot seed 0) | global-depolarising emulation, 8,192 shots |
| Table 1: SmolLM2-135M original | protocol check | 24.10 | 21.07 (window 8,192); 23.13 / 25.53 at 2,048 / 1,024 | - | no | n/a | n/a | n/a | paper's lm-eval window unidentified |
| ED Table 3: compressed SmolLM2 | backbone | 35.31 (1.47x) | 54.06 (2.57x) | +18.75 | no | n/a | n/a | 1 | substitute (SVD + healing); CompactifAI private |
| ED Table 2: identity / signed permutation (C4) | controls = baseline | +0.17% / +0.17% | +0.00% / +0.00% | -0.17 pts | yes (within rounding) | yes | supported | 1 / 1 | `outdir/sweep_s2_controls_float32/` |
| ED Table 2: random Gaussian (C4) | random maps degrade | +9.00% | +8.95% (95% CI +5.4 to +12.5) | -0.05 pts | yes | yes | supported | 3 | |
| ED Table 2: random orthogonal (C4) | random maps degrade | +10.57% | +8.70% (CI +2.4 to +15.0) | -1.87 pts | within CI | yes | supported | 3 | |
| ED Table 2: random permutation (C4) | random maps degrade | +18.12% | +10.37% (CI +2.0 to +18.8) | -7.75 pts | within CI | yes | supported | 3 | |
| ED Table 2: learned Cayley, layer 9 up_proj (C4, C14) | trained CUA improves SmolLM2 | 35.21 -> 34.89 (-0.91%) | 54.3149 -> 54.3377 (+0.04%), validation | +0.95 pts | no | no | not reproduced | 1 | 100M tokens, float32 (`outdir/run_20261201-091215`); no adapter family improves this backbone |

Figures:
- `results/s2_controls.png`: controls vs the paper.
- `results/s2_learning_curve.png`: flat learning curve of the trained SmolLM2 adapter.
- `results/phase5_llama_comparison.png`: all Llama adapters.
- `results/phase4_photonic_gains.png`: photonic vs Cayley.
- `results/s2_lr_tuning.png`: bfloat16-scored sweep, superseded by the float32 re-scoring; kept for the record.

Tables:
- `results/s2_statistics.md`
- `results/phase5_comparison.md`
- `results/phase4_photonic_results.md`
- `results/sweep_verification.md`

### Gap diagnosis

- **Llama (G2): budget-bound, confidence high.**
  - At lr 1e-4 the adapter moved at AdamW's maximum rate (largest parameter move 0.0077 = sum of learning rates).
  - The paper's ~3,800 steps allow about 25x more movement.
  - Matching that allowance with lr 2.5e-3 gives -1.03%.
- **SmolLM2 (G1): not budget-bound and not a bug.**
  - A known-answer test (adapter started from a random rotation) recovers toward the backbone at the optimizer's
    maximum rate.
  - No adapter family improves the substitute backbone.
  - The most likely cause is the substitute backbone itself.

### Sweeps

All sweeps were verified independently from raw `metrics.json` by `utils/verify_sweeps.py`
(`results/sweep_verification.md`, full candidate tables). For every sweep:
- coverage is complete;
- every run passes the logging validator;
- one launch and one machine per sweep;
- recomputed selections match the recorded ones.

| sweep | candidates x seeds | metric (direction, split, checkpoint) | rule | result |
|---|---|---|---|---|
| S0b rank fraction (`outdir/sweep_s0b_rank_fraction`) | 8 x 1 (8/8) | abs. log-ratio error of unhealed degradation vs the paper's 1.465x (min, WikiText-2 validation, final) | lowest, no ties | rho 0.95 selected (error 10.4): **no usable candidate**, far from target |
| S0b refinement (`..._refine`) | 4 x 1 (4/4) | same | same | rho 0.99 selected (error 7.4): still unusable; backbone built by KD healing instead (S0c) |
| S2 Sweep A, learning rate (`outdir/sweep_s2_lr_tuning`) | 4 methods x 5 lr x 1 (20/20) | validation word PPL after training (min, final) | per method, 0.5% relative tie band, ties -> lr 1e-4 | every candidate ties within 0.5% in every method; lr 1e-4 "selected" by the tie-break only. Original bfloat16 scores superseded |
| S2 Sweep A re-scored in float32 (`outdir/sweep_s2_lr_tuning_rescore_float32`) | 20 saved adapters (20/20) | same, float32 sums | same | again all tied within each method (tie-break lr 1e-4). Numerically best per method (observation, not selection): diagonal -0.032%, Cayley -0.016%, LoRA +0.005%, unconstrained +0.029%. No method reaches the -0.5% gain bar |
| S2 controls (`outdir/sweep_s2_controls_float32`; bfloat16 version superseded) | 5 kinds, 1 or 3 fixed seeds (11/11) | test word PPL (no selection; result table) | mean per kind, 95% t-interval | see ED Table 2 rows above |

## Fair Baselines

The paper compares its Llama adapter only with the unadapted model. That cannot separate the Cayley structure from
domain adaptation by any trained adapter: 22% of the training mix is Wikipedia, and WikiText is Wikipedia. Baseline
state: `MISSING_OR_UNFAIR`.

Classical adapters were trained on the same site with the identical protocol:
- same data, order, loss and evaluation;
- 151 steps; lr 2.5e-3 for every system (the same AdamW movement allowance; no method tuned); seed 0;
- all on the same NVIDIA L4.

The plan was frozen before any baseline ran (`LOG.md` "Phase 5 Comparison Plan"). The unconstrained 4x4 baseline was
dropped for GPU budget by a dated amendment, before any result was seen.

| system | role | params | WikiText-2 test change | tokens/s | run time | run |
|---|---|---:|---:|---:|---:|---|
| LoRA rank 1 | classical baseline | 5,120 | **-1.47%** | 661 | 4.2 h | `outdir/run_20261207-101354` |
| Cayley 2-qubit | paper method (reproduced) | 6,144 | -1.03% | 656 | 4.3 h | `outdir/run_20261203-131612` |
| photonic, 2 photons / 8 modes | MerLin adaptation (simulated) | 6,370 | -0.70% | 308 | 9.3 h | `outdir/run_20261204-103510` |
| diagonal scale | classical baseline | 4,096 | -0.64% | 659 | 4.2 h | `outdir/run_20261207-143905` |
| photonic, 3 photons / 8 modes | MerLin adaptation (simulated) | 1,922 | -0.62% | 465 | 6.2 h | `outdir/run_20261204-195012` |
| unconstrained 4x4 blocks | classical baseline | 16,384 | not run (dropped by amendment) | - | - | - |
| paper-reported Cayley (2B tokens, lr 1e-4) | reference only, not ranked | 6,144 | -1.41% | - | - | - |

With the pre-registered 0.2-point tie band (single seed, so no statistical claim):
- LoRA rank 1 outperforms the Cayley adapter by 0.44 points with 17% fewer parameters, and its validation curve is
  lower at every checkpoint.
- Cayley outperforms the diagonal scale and both photonic adapters.
- The photonic adapters and the diagonal scale are not separated.
- On SmolLM2 (float32 re-scoring) no method improves the substitute backbone, so the structure question cannot be
  tested there.

| claim | outcome |
|---|---|
| C1 (2Q adapter improves Llama) | partially supported: improves over the unadapted model and over the diagonal scale, but LoRA rank 1 gains more under the identical protocol |
| C13 ("implicitly favourable comparison to LoRA") | unsupported (preliminary) |
| C4 (gain specific to learned Cayley; random maps degrade) | random-map degradation reproduced; structure-specific gain unresolved (no trained adapter improves the substitute) |
| C7 (2Q noise benign) | partially supported (Llama, simulation only) |
| C14 (864-param adapter lowers SmolLM2 PPL) | not reproduced (substitute backbone) |
| C2, C3, C5, C6, C8-C12 | unresolved: experiments not run (see `LOG.md` "Claim outcomes after Phase 3") |

No quantum or photonic advantage is claimed: every adapter compared here is classically simulable, and the comparison
is about adaptation quality per parameter.

## Photonic Assessment and MerLin Extension

**Status: `PARTIAL_MERLIN_TRANSLATION`.** This is an adaptation, not the paper's method. Assessment confidence is
medium-high for the mapping and low for hardware realism.

The photonic counterpart of the paper's scaling argument is multi-photon interference:
- Each activation block is amplitude-encoded into n photons in m modes, with dimension C(m+n-1, n).
- A trainable m-mode MZI mesh (m(m-1) phases, MerLin `CircuitBuilder.add_entangling_layer`) acts on it.
- Photon-number-resolving detection gives all outcome probabilities, and the paper's sign readout rebuilds the
  activations.
- All phases set to pi give the identity, so training starts at the backbone, like the paper.

Implementation: `lib/photonic_adapter_merlin.py`, `configs/l1_llama_v7_photonic_n{2,3}m8_merlin.json`. Rejected
mappings:
- **1 photon in 4 modes:** exactly the paper's 2-qubit circuit, but classical wave optics. Kept as a test only.
- **Angle encoding:** no longer rotates the input.
- **Threshold detection:** not norm-preserving.

Not translated:
- **SmolLM2 experiments:** no adapter improves the substitute backbone.
- **Hardware:** no access to photonic hardware.
- **Qubit noise phase transition:** superconducting and photonic noise have no gate-level correspondence.

Results (Llama layer-7 v_proj, same protocol as the Cayley lr-2.5e-3 run):
- 2 photons: -0.70%; 3 photons: -0.62% (vs Cayley -1.03%). Both pass the pre-registered preservation bar (gain at
  least 0.5%).
- 8,192-shot photon counting and 0.01 rad phase noise leave the gain unchanged.
- Adding a photon on the same 8-mode chip is a tie (0.08 points) with 3.3x fewer phases.
- Against classical baselines: on par with the diagonal scale, below LoRA rank 1.

Details: `results/phase4_photonic_results.md`.

## Hardware-Aware Settings

| field | photonic, 2 photons | photonic, 3 photons |
|---|---|---|
| Computation space | `ComputationSpace.FOCK` | `ComputationSpace.FOCK` |
| Detector model | photon-number-resolving, ideal efficiency | same |
| Photon number / modes | 2 photons, 8 modes (113 blocks) + 1 block of 2 photons in 7 modes | 3 photons, 8 modes (34 blocks) + 2-photon blocks of 3 and 4 modes |
| Block dims / coverage | 36 (+28) = 4,096 exactly | 120 (+6, +10) = 4,096 exactly |
| Input state / encoding | ideal amplitude-encoded n-photon superposition per block | same |
| Measurement | `MeasurementStrategy.probs(FOCK)`, then y = sqrt(p) sgn(x) \|\|x\|\| | same |
| Postselection | none (lossless simulation) | none |
| Simulator / QPU | MerLin 0.4.2 / Perceval 1.3.1 on CUDA (NVIDIA L4); no QPU; exact autograd gradients | same |
| Shots | 0 (training, exact row); 8,192 (sampled rows; multinomial over Fock outcomes) | same |
| Noise row | phase imprecision 0.01 rad | same |
| Trainable phases | 6,370 | 1,922 |
| Wall-clock | 9.25 h (308 tokens/s) | 6.16 h (465 tokens/s) |
| Seeds | training 0, data 0, shots 0 (+ block index) | same |

## Limitations

- **Substitute SmolLM2 backbone.**
  - The CompactifAI model is not released.
  - Ours is much weaker (2.57x vs 1.47x degradation).
  - This is the most likely reason no SmolLM2 adapter shows a gain.
- **Reduced budgets.**
  - SmolLM2: at most 100M tokens.
  - Llama: 10M of 2B tokens with an 8x smaller batch.
  - At the paper's lr, the Llama gain is limited by the budget.
- **One training seed** per trained system. Every ranking is preliminary; only the random controls have 3 seeds.
- **Diagnostic learning rate.**
  - The Llama comparisons use lr 2.5e-3 for every method, with no per-method tuning; it may not be each method's
    best.
  - The unconstrained Llama baseline was dropped.
- **No QPU.** Qubit noise is emulated (global depolarising channel with Heron-r2 rates, readout flips, exact
  multinomial shots).
- **Photonic adaptation.**
  - Simulated only, with ideal amplitude-encoded state preparation: arbitrary multi-photon superpositions are not
    preparable deterministically with linear optics alone.
  - Lossless chip; ideal detectors.
- **Experiments not run:** S1 block-size sweep, S3 sign ablation, S5 noise sweep, S4/L5 benchmark panels, L3/L4
  larger Llama adapters, L6 MMLU items, S8/L8 entanglement analyses, and the L7/S6 QPU demonstrations.
- **Evaluation.**
  - The SmolLM2 lm-eval window used by the paper is unknown, so absolute SmolLM2 PPLs are not comparable.
  - lm-eval's default bfloat16 summation hides small effects; all reported values use float32 sums.

## Tests

```bash
cd papers/cayley_unitary_adapters_llm
pytest -q   # 98 tests (test_runner.py takes ~10 min); data-dependent tests skip if data/ is missing
```

The tests cover:
- the Cayley adapter math: orthogonality, eq. 1, parameter counts 864 / 6,144, identity init, sign readout, controls;
- the circuit convention against a Qiskit statevector, and the Extended Data Table 4 infidelity bookkeeping;
- SVD compression, the KD + CE training loop with chunked losses, and the dataloader;
- the float32 lm-eval summation;
- the photonic adapter (Fock space, norm preservation, identity init, gradients, seeded sampling, and single-photon
  equivalence with the CUA);
- saved-adapter re-scoring;
- end-to-end runs on a tiny random Llama.

## Citation and License

```bibtex
@misc{aizpurua2026cayley,
  title         = {Quantum-enhanced Large Language Models on Quantum Hardware via Cayley Unitary Adapters},
  author        = {Aizpurua, Borja and Singh, Sukhbinder and Kshetrimayum, Augustine and Jahromi, Saeed S. and Or{\'u}s, Rom{\'a}n},
  year          = {2026},
  eprint        = {2605.05914},
  archivePrefix = {arXiv}
}
```

This reproduction's code follows the repository licence. Model weights keep their own licences (Llama 3.1 Community
License; SmolLM2 Apache-2.0). Each dataset keeps the licence of its Hugging Face source repository, pinned by
revision in `data/cayley_unitary_adapters_llm/sources/acquisition_manifest.tsv`.
