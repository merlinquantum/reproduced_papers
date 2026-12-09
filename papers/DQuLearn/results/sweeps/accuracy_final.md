# Sweep `accuracy_final` — COMPLETE SWEEP

Generated 2026-11-04T17:22:04Z from the runs' metrics.json files. Coverage: 36/36 runs; code states [{'commit': 'da2634a4bfb3c794b66f84225ab3feddd756bc27', 'dirty': True}].

## test_accuracy

| Candidate | Runs | Mean | Std | Median | Min | Max |
|---|---|---|---|---|---|---|
| dqulearn_pair39 | 3/3 | 0.9516 | 0.007183 | 0.9515 | 0.9445 | 0.9589 |
| quclassi_pair39 | 3/3 | 0.9495 | 0.007195 | 0.949 | 0.9425 | 0.9569 |
| logistic_pair39 | 3/3 | 0.9577 | 0.004467 | 0.9574 | 0.9534 | 0.9624 |
| dqulearn_pair38 | 3/3 | 0.7263 | 0.009114 | 0.7273 | 0.7167 | 0.7349 |
| quclassi_pair38 | 3/3 | 0.7209 | 0.01232 | 0.7182 | 0.7102 | 0.7344 |
| logistic_pair38 | 3/3 | 0.753 | 0.01115 | 0.7571 | 0.7404 | 0.7616 |
| dqulearn_pair36 | 3/3 | 0.9578 | 0.0008801 | 0.9583 | 0.9568 | 0.9583 |
| quclassi_pair36 | 3/3 | 0.9583 | 0.001344 | 0.9578 | 0.9573 | 0.9599 |
| logistic_pair36 | 3/3 | 0.9505 | 0.001784 | 0.9507 | 0.9487 | 0.9522 |
| dqulearn_pair15 | 3/3 | 0.9369 | 0.006674 | 0.9364 | 0.9304 | 0.9438 |
| quclassi_pair15 | 3/3 | 0.9392 | 0.005412 | 0.9373 | 0.9349 | 0.9452 |
| logistic_pair15 | 3/3 | 0.9502 | 0.02892 | 0.96 | 0.9176 | 0.9729 |

## validation_accuracy

| Candidate | Runs | Mean | Std | Median | Min | Max |
|---|---|---|---|---|---|---|
| dqulearn_pair39 | 3/3 | 0.9401 | 0.03872 | 0.95 | 0.8974 | 0.973 |
| quclassi_pair39 | 3/3 | 0.9226 | 0.04403 | 0.9459 | 0.8718 | 0.95 |
| logistic_pair39 | 3/3 | 0.9744 | 0.04441 | 1 | 0.9231 | 1 |
| dqulearn_pair38 | 3/3 | 0.7358 | 0.09722 | 0.7353 | 0.6389 | 0.8333 |
| quclassi_pair38 | 3/3 | 0.726 | 0.09878 | 0.7059 | 0.6389 | 0.8333 |
| logistic_pair38 | 3/3 | 0.7893 | 0.08217 | 0.7647 | 0.7222 | 0.881 |
| dqulearn_pair36 | 3/3 | 0.9722 | 0.02778 | 0.9722 | 0.9444 | 1 |
| quclassi_pair36 | 3/3 | 0.9722 | 0.02778 | 0.9722 | 0.9444 | 1 |
| logistic_pair36 | 3/3 | 0.9815 | 0.03208 | 1 | 0.9444 | 1 |
| dqulearn_pair15 | 3/3 | 0.9383 | 0.03506 | 0.9318 | 0.907 | 0.9762 |
| quclassi_pair15 | 3/3 | 0.9383 | 0.03506 | 0.9318 | 0.907 | 0.9762 |
| logistic_pair15 | 3/3 | 0.9845 | 0.02685 | 1 | 0.9535 | 1 |

## train_accuracy

| Candidate | Runs | Mean | Std | Median | Min | Max |
|---|---|---|---|---|---|---|
| dqulearn_pair39 | 3/3 | 0.9457 | 0.02289 | 0.9463 | 0.9226 | 0.9684 |
| quclassi_pair39 | 3/3 | 0.9459 | 0.02067 | 0.953 | 0.9226 | 0.962 |
| logistic_pair39 | 3/3 | 0.9502 | 0.0135 | 0.953 | 0.9355 | 0.962 |
| dqulearn_pair38 | 3/3 | 0.7354 | 0.02657 | 0.7431 | 0.7059 | 0.7574 |
| quclassi_pair38 | 3/3 | 0.7401 | 0.0296 | 0.7569 | 0.7059 | 0.7574 |
| logistic_pair38 | 3/3 | 0.7534 | 0.03163 | 0.7647 | 0.7176 | 0.7778 |
| dqulearn_pair36 | 3/3 | 0.9615 | 0.003783 | 0.96 | 0.9586 | 0.9658 |
| quclassi_pair36 | 3/3 | 0.9637 | 0.004405 | 0.9658 | 0.9586 | 0.9667 |
| logistic_pair36 | 3/3 | 0.9613 | 0.0109 | 0.9586 | 0.9521 | 0.9733 |
| dqulearn_pair15 | 3/3 | 0.9272 | 0.01381 | 0.9235 | 0.9157 | 0.9425 |
| quclassi_pair15 | 3/3 | 0.9292 | 0.01154 | 0.9235 | 0.9217 | 0.9425 |
| logistic_pair15 | 3/3 | 0.9484 | 0.04953 | 0.9713 | 0.8916 | 0.9824 |

## Comparisons (ratio candidate / reference, paired by repetition)

| Comparison | Metric | Pairs | Ratio mean | Ratio std | Reduction |
|---|---|---|---|---|---|
| dqulearn_vs_quclassi_test_39 | test_accuracy | 3 | 1.002 | 0.0003026 | -0.226% |
| dqulearn_vs_logistic_test_39 | test_accuracy | 3 | 0.9936 | 0.002878 | 0.639% |
| dqulearn_vs_quclassi_test_38 | test_accuracy | 3 | 1.008 | 0.006154 | -0.751% |
| dqulearn_vs_logistic_test_38 | test_accuracy | 3 | 0.9647 | 0.02125 | 3.53% |
| dqulearn_vs_quclassi_test_36 | test_accuracy | 3 | 0.9995 | 0.001059 | 0.0529% |
| dqulearn_vs_logistic_test_36 | test_accuracy | 3 | 1.008 | 0.002176 | -0.766% |
| dqulearn_vs_quclassi_test_15 | test_accuracy | 3 | 0.9975 | 0.002003 | 0.246% |
| dqulearn_vs_logistic_test_15 | test_accuracy | 3 | 0.9866 | 0.02934 | 1.34% |
