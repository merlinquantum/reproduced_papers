# Sweep verification

## s0b_rank_fraction (`outdir/sweep_s0b_rank_fraction`): COMPLETE SWEEP

- Spec: `/Users/vassilisapostolou/Documents/reproduced_papers/papers/cayley_unitary_adapters_llm/configs/sweeps/s0b_rank_fraction.json`. Rule: `degradation.abs_log_ratio_error` (minimize), group `None`, relative tie tolerance 0.0, tie break None.
- Coverage: 8 / 8 planned runs COMPLETED with finite metrics; missing none; unplanned none; problems none. Recorded status COMPLETED.
- Logging validator: 8 / 8 runs pass with the sweep dir.
- Launch: {'stamp': '20261126-124634-gpu-reproduced-papers-1', 'machine': 'gpu-reproduced-papers-1', 'commit': 'e7beb6a4f0a7b25298e44b37083fcdcb8ebeade9', 'dirty': True, 'outcome': None, 'exit_code': 0}. Code: commit e7beb6a4 + uncommitted paper tree (one launch = one code copy for every run of the sweep).
- Undeclared config differences within a base config: none.
- Keys differing between candidate base configs (declared sweep dimension): none.

| candidate | group | n / expected | mean | s.d. |
|---|---|---:|---:|---:|
| rho_0.50 | all | 1 / 1 | 16.883929 | - |
| rho_0.60 | all | 1 / 1 | 17.646869 | - |
| rho_0.70 | all | 1 / 1 | 14.030112 | - |
| rho_0.75 | all | 1 / 1 | 14.130371 | - |
| rho_0.80 | all | 1 / 1 | 12.784938 | - |
| rho_0.85 | all | 1 / 1 | 11.400547 | - |
| rho_0.90 | all | 1 / 1 | 11.552510 | - |
| rho_0.95 | all | 1 / 1 | 10.445916 | - |

| group | best observed | tied (within tolerance) | selected |
|---|---|---|---|
| all | rho_0.95 (10.445916) | rho_0.95 | rho_0.95 |

Recomputed selection ['rho_0.95'] vs recorded ['rho_0.95']: MATCH.

## s0b_rank_fraction_refine (`outdir/sweep_s0b_rank_fraction_refine`): COMPLETE SWEEP

- Spec: `/Users/vassilisapostolou/Documents/reproduced_papers/papers/cayley_unitary_adapters_llm/configs/sweeps/s0b_rank_fraction_refine.json`. Rule: `degradation.abs_log_ratio_error` (minimize), group `None`, relative tie tolerance 0.0, tie break None.
- Coverage: 4 / 4 planned runs COMPLETED with finite metrics; missing none; unplanned none; problems none. Recorded status COMPLETED.
- Logging validator: 4 / 4 runs pass with the sweep dir.
- Launch: {'stamp': '20261126-132150-gpu-reproduced-papers-1', 'machine': 'gpu-reproduced-papers-1', 'commit': 'e7beb6a4f0a7b25298e44b37083fcdcb8ebeade9', 'dirty': True, 'outcome': None, 'exit_code': 0}. Code: commit e7beb6a4 + uncommitted paper tree (one launch = one code copy for every run of the sweep).
- Undeclared config differences within a base config: none.
- Keys differing between candidate base configs (declared sweep dimension): none.

| candidate | group | n / expected | mean | s.d. |
|---|---|---:|---:|---:|
| rho_0.96 | all | 1 / 1 | 9.443972 | - |
| rho_0.97 | all | 1 / 1 | 9.104535 | - |
| rho_0.98 | all | 1 / 1 | 8.744463 | - |
| rho_0.99 | all | 1 / 1 | 7.440798 | - |

| group | best observed | tied (within tolerance) | selected |
|---|---|---|---|
| all | rho_0.99 (7.440798) | rho_0.99 | rho_0.99 |

Recomputed selection ['rho_0.99'] vs recorded ['rho_0.99']: MATCH.

## s2_lr_tuning (`outdir/sweep_s2_lr_tuning`): COMPLETE SWEEP

- Spec: `/Users/vassilisapostolou/Documents/reproduced_papers/papers/cayley_unitary_adapters_llm/configs/sweeps/s2_lr_tuning.json`. Rule: `after_training.wikitext_validation.word_perplexity` (minimize), group `method`, relative tie tolerance 0.005, tie break {'field': 'lr', 'value': 0.0001, 'fallback_min_field': 'lr'}.
- Coverage: 20 / 20 planned runs COMPLETED with finite metrics; missing none; unplanned none; problems none. Recorded status COMPLETED.
- Logging validator: 20 / 20 runs pass with the sweep dir.
- Launch: {'stamp': '20261130-083558-gpu-reproduced-papers-1', 'machine': 'gpu-reproduced-papers-1', 'commit': 'e7beb6a4f0a7b25298e44b37083fcdcb8ebeade9', 'dirty': True, 'outcome': None, 'exit_code': 0}. Code: commit e7beb6a4 + uncommitted paper tree (one launch = one code copy for every run of the sweep).
- Undeclared config differences within a base config: none.
- Keys differing between candidate base configs (declared sweep dimension): ['adapter.rank', 'adapter.readout', 'adapter.type', 'description', 'experiment.id', 'experiment.label'].

| candidate | group | n / expected | mean | s.d. |
|---|---|---:|---:|---:|
| cayley_lr1e-4 | cayley | 1 / 1 | 54.410701 | - |
| cayley_lr3e-4 | cayley | 1 / 1 | 54.435114 | - |
| cayley_lr1e-3 | cayley | 1 / 1 | 54.418838 | - |
| cayley_lr3e-3 | cayley | 1 / 1 | 54.451396 | - |
| cayley_lr1e-2 | cayley | 1 / 1 | 54.422906 | - |
| lora_r1_lr1e-4 | lora_r1 | 1 / 1 | 54.443255 | - |
| lora_r1_lr3e-4 | lora_r1 | 1 / 1 | 54.443255 | - |
| lora_r1_lr1e-3 | lora_r1 | 1 / 1 | 54.463610 | - |
| lora_r1_lr3e-3 | lora_r1 | 1 / 1 | 54.481937 | - |
| lora_r1_lr1e-2 | lora_r1 | 1 / 1 | 54.530839 | - |
| diagonal_lr1e-4 | diagonal | 1 / 1 | 54.402566 | - |
| diagonal_lr3e-4 | diagonal | 1 / 1 | 54.443255 | - |
| diagonal_lr1e-3 | diagonal | 1 / 1 | 54.492121 | - |
| diagonal_lr3e-3 | diagonal | 1 / 1 | 54.483974 | - |
| diagonal_lr1e-2 | diagonal | 1 / 1 | 54.439184 | - |
| unconstrained_lr1e-4 | unconstrained | 1 / 1 | 54.426975 | - |
| unconstrained_lr3e-4 | unconstrained | 1 / 1 | 54.451396 | - |
| unconstrained_lr1e-3 | unconstrained | 1 / 1 | 54.455467 | - |
| unconstrained_lr3e-3 | unconstrained | 1 / 1 | 54.447325 | - |
| unconstrained_lr1e-2 | unconstrained | 1 / 1 | 54.441219 | - |

| group | best observed | tied (within tolerance) | selected |
|---|---|---|---|
| cayley | cayley_lr1e-4 (54.410701) | cayley_lr1e-2, cayley_lr1e-3, cayley_lr1e-4, cayley_lr3e-3, cayley_lr3e-4 | cayley_lr1e-4 |
| lora_r1 | lora_r1_lr1e-4 (54.443255) | lora_r1_lr1e-2, lora_r1_lr1e-3, lora_r1_lr1e-4, lora_r1_lr3e-3, lora_r1_lr3e-4 | lora_r1_lr1e-4 |
| diagonal | diagonal_lr1e-4 (54.402566) | diagonal_lr1e-2, diagonal_lr1e-3, diagonal_lr1e-4, diagonal_lr3e-3, diagonal_lr3e-4 | diagonal_lr1e-4 |
| unconstrained | unconstrained_lr1e-4 (54.426975) | unconstrained_lr1e-2, unconstrained_lr1e-3, unconstrained_lr1e-4, unconstrained_lr3e-3, unconstrained_lr3e-4 | unconstrained_lr1e-4 |

Recomputed selection ['cayley_lr1e-4', 'diagonal_lr1e-4', 'lora_r1_lr1e-4', 'unconstrained_lr1e-4'] vs recorded ['cayley_lr1e-4', 'diagonal_lr1e-4', 'lora_r1_lr1e-4', 'unconstrained_lr1e-4']: MATCH.

## s2_controls (`outdir/sweep_s2_controls`): COMPLETE SWEEP

- Spec: `/Users/vassilisapostolou/Documents/reproduced_papers/papers/cayley_unitary_adapters_llm/outdir/sweep_s2_controls/spec.json`. Rule: `after_training.wikitext_test.word_perplexity` (minimize), group `kind`, relative tie tolerance 0.005, tie break None.
- Coverage: 11 / 11 planned runs COMPLETED with finite metrics; missing none; unplanned none; problems none. Recorded status COMPLETED.
- Logging validator: 11 / 11 runs pass with the sweep dir.
- Launch: {'stamp': '20261201-090428-gpu-reproduced-papers-1', 'machine': 'gpu-reproduced-papers-1', 'commit': 'e7beb6a4f0a7b25298e44b37083fcdcb8ebeade9', 'dirty': True, 'outcome': None, 'exit_code': 0}. Code: commit e7beb6a4 + uncommitted paper tree (one launch = one code copy for every run of the sweep).
- Undeclared config differences within a base config: none.
- Keys differing between candidate base configs (declared sweep dimension): none.

| candidate | group | n / expected | mean | s.d. |
|---|---|---:|---:|---:|
| identity | identity | 1 / 1 | 54.156527 | - |
| signed_permutation | signed_permutation | 1 / 1 | 54.156527 | - |
| random_gaussian_s0 | random_gaussian | 1 / 1 | 58.155940 | - |
| random_gaussian_s1 | random_gaussian | 1 / 1 | 59.615966 | - |
| random_gaussian_s2 | random_gaussian | 1 / 1 | 59.353709 | - |
| random_orthogonal_s0 | random_orthogonal | 1 / 1 | 57.330962 | - |
| random_orthogonal_s1 | random_orthogonal | 1 / 1 | 59.385444 | - |
| random_orthogonal_s2 | random_orthogonal | 1 / 1 | 59.973492 | - |
| random_permutation_s0 | random_permutation | 1 / 1 | 58.860937 | - |
| random_permutation_s1 | random_permutation | 1 / 1 | 58.689483 | - |
| random_permutation_s2 | random_permutation | 1 / 1 | 61.868354 | - |

| group | best observed | tied (within tolerance) | selected |
|---|---|---|---|
| identity | identity (54.156527) | identity | identity |
| signed_permutation | signed_permutation (54.156527) | signed_permutation | signed_permutation |
| random_gaussian | random_gaussian_s0 (58.155940) | random_gaussian_s0 | random_gaussian_s0 |
| random_orthogonal | random_orthogonal_s0 (57.330962) | random_orthogonal_s0 | random_orthogonal_s0 |
| random_permutation | random_permutation_s1 (58.689483) | random_permutation_s0, random_permutation_s1 | random_permutation_s0, random_permutation_s1 |

Recomputed selection ['identity', 'random_gaussian_s0', 'random_orthogonal_s0', 'random_permutation_s0', 'random_permutation_s1', 'signed_permutation'] vs recorded ['identity', 'random_gaussian_s0', 'random_orthogonal_s0', 'random_permutation_s0', 'random_permutation_s1', 'signed_permutation']: MATCH.

## s2_controls (`outdir/sweep_s2_controls_float32`): COMPLETE SWEEP

- Spec: `/Users/vassilisapostolou/Documents/reproduced_papers/papers/cayley_unitary_adapters_llm/outdir/sweep_s2_controls_float32/spec.json`. Rule: `after_training.wikitext_test.word_perplexity` (minimize), group `kind`, relative tie tolerance 0.005, tie break None.
- Coverage: 11 / 11 planned runs COMPLETED with finite metrics; missing none; unplanned none; problems none. Recorded status COMPLETED.
- Logging validator: 11 / 11 runs pass with the sweep dir.
- Launch: {'stamp': '20261202-140256-gpu-reproduced-papers-1', 'machine': 'gpu-reproduced-papers-1', 'commit': 'e7beb6a4f0a7b25298e44b37083fcdcb8ebeade9', 'dirty': True, 'outcome': None, 'exit_code': 0}. Code: commit e7beb6a4 + uncommitted paper tree (one launch = one code copy for every run of the sweep).
- Undeclared config differences within a base config: none.
- Keys differing between candidate base configs (declared sweep dimension): none.

| candidate | group | n / expected | mean | s.d. |
|---|---|---:|---:|---:|
| identity | identity | 1 / 1 | 54.164606 | - |
| signed_permutation | signed_permutation | 1 / 1 | 54.164606 | - |
| random_gaussian_s0 | random_gaussian | 1 / 1 | 58.163949 | - |
| random_gaussian_s1 | random_gaussian | 1 / 1 | 59.656457 | - |
| random_gaussian_s2 | random_gaussian | 1 / 1 | 59.218466 | - |
| random_orthogonal_s0 | random_orthogonal | 1 / 1 | 57.328255 | - |
| random_orthogonal_s1 | random_orthogonal | 1 / 1 | 59.383674 | - |
| random_orthogonal_s2 | random_orthogonal | 1 / 1 | 59.916916 | - |
| random_permutation_s0 | random_permutation | 1 / 1 | 58.885524 | - |
| random_permutation_s1 | random_permutation | 1 / 1 | 58.569090 | - |
| random_permutation_s2 | random_permutation | 1 / 1 | 61.894498 | - |

| group | best observed | tied (within tolerance) | selected |
|---|---|---|---|
| identity | identity (54.164606) | identity | identity |
| signed_permutation | signed_permutation (54.164606) | signed_permutation | signed_permutation |
| random_gaussian | random_gaussian_s0 (58.163949) | random_gaussian_s0 | random_gaussian_s0 |
| random_orthogonal | random_orthogonal_s0 (57.328255) | random_orthogonal_s0 | random_orthogonal_s0 |
| random_permutation | random_permutation_s1 (58.569090) | random_permutation_s1 | random_permutation_s1 |

Recomputed selection ['identity', 'random_gaussian_s0', 'random_orthogonal_s0', 'random_permutation_s1', 'signed_permutation'] vs recorded ['identity', 'random_gaussian_s0', 'random_orthogonal_s0', 'random_permutation_s1', 'signed_permutation']: MATCH.

## s2_lr_tuning_rescore_float32 (`outdir/sweep_s2_lr_tuning_rescore_float32`): COMPLETE SWEEP

- Spec: `/Users/vassilisapostolou/Documents/reproduced_papers/papers/cayley_unitary_adapters_llm/outdir/sweep_s2_lr_tuning_rescore_float32/spec.json`. Rule: `after_training.wikitext_validation.word_perplexity` (minimize), group `method`, relative tie tolerance 0.005, tie break {'field': 'lr', 'value': 0.0001, 'fallback_min_field': 'lr'}.
- Coverage: 20 / 20 planned runs COMPLETED with finite metrics; missing none; unplanned none; problems none. Recorded status COMPLETED.
- Logging validator: 20 / 20 runs pass with the sweep dir.
- Launch: {'stamp': '20261207-102121-gpu-reproduced-papers-1', 'machine': 'gpu-reproduced-papers-1', 'commit': 'e7beb6a4f0a7b25298e44b37083fcdcb8ebeade9', 'dirty': True, 'outcome': None, 'exit_code': 0}. Code: commit e7beb6a4 + uncommitted paper tree (one launch = one code copy for every run of the sweep).
- Undeclared config differences within a base config: none.
- Keys differing between candidate base configs (declared sweep dimension): ['adapter.load_state_path', 'adapter.rank', 'adapter.readout', 'adapter.type', 'description', 'experiment.label'].

| candidate | group | n / expected | mean | s.d. |
|---|---|---:|---:|---:|
| cayley_lr1e-4 | cayley | 1 / 1 | 54.405234 | - |
| cayley_lr3e-4 | cayley | 1 / 1 | 54.403377 | - |
| cayley_lr1e-3 | cayley | 1 / 1 | 54.405325 | - |
| cayley_lr3e-3 | cayley | 1 / 1 | 54.439381 | - |
| cayley_lr1e-2 | cayley | 1 / 1 | 54.420691 | - |
| lora_r1_lr1e-4 | lora_r1 | 1 / 1 | 54.414698 | - |
| lora_r1_lr3e-4 | lora_r1 | 1 / 1 | 54.476933 | - |
| lora_r1_lr1e-3 | lora_r1 | 1 / 1 | 54.524489 | - |
| lora_r1_lr3e-3 | lora_r1 | 1 / 1 | 54.506481 | - |
| lora_r1_lr1e-2 | lora_r1 | 1 / 1 | 54.566291 | - |
| diagonal_lr1e-4 | diagonal | 1 / 1 | 54.404498 | - |
| diagonal_lr3e-4 | diagonal | 1 / 1 | 54.394731 | - |
| diagonal_lr1e-3 | diagonal | 1 / 1 | 54.492855 | - |
| diagonal_lr3e-3 | diagonal | 1 / 1 | 54.408864 | - |
| diagonal_lr1e-2 | diagonal | 1 / 1 | 54.404694 | - |
| unconstrained_lr1e-4 | unconstrained | 1 / 1 | 54.427513 | - |
| unconstrained_lr3e-4 | unconstrained | 1 / 1 | 54.453362 | - |
| unconstrained_lr1e-3 | unconstrained | 1 / 1 | 54.465544 | - |
| unconstrained_lr3e-3 | unconstrained | 1 / 1 | 54.468133 | - |
| unconstrained_lr1e-2 | unconstrained | 1 / 1 | 54.451319 | - |

| group | best observed | tied (within tolerance) | selected |
|---|---|---|---|
| cayley | cayley_lr3e-4 (54.403377) | cayley_lr1e-2, cayley_lr1e-3, cayley_lr1e-4, cayley_lr3e-3, cayley_lr3e-4 | cayley_lr1e-4 |
| lora_r1 | lora_r1_lr1e-4 (54.414698) | lora_r1_lr1e-2, lora_r1_lr1e-3, lora_r1_lr1e-4, lora_r1_lr3e-3, lora_r1_lr3e-4 | lora_r1_lr1e-4 |
| diagonal | diagonal_lr3e-4 (54.394731) | diagonal_lr1e-2, diagonal_lr1e-3, diagonal_lr1e-4, diagonal_lr3e-3, diagonal_lr3e-4 | diagonal_lr1e-4 |
| unconstrained | unconstrained_lr1e-4 (54.427513) | unconstrained_lr1e-2, unconstrained_lr1e-3, unconstrained_lr1e-4, unconstrained_lr3e-3, unconstrained_lr3e-4 | unconstrained_lr1e-4 |

Recomputed selection ['cayley_lr1e-4', 'diagonal_lr1e-4', 'lora_r1_lr1e-4', 'unconstrained_lr1e-4'] vs recorded ['cayley_lr1e-4', 'diagonal_lr1e-4', 'lora_r1_lr1e-4', 'unconstrained_lr1e-4']: MATCH.
