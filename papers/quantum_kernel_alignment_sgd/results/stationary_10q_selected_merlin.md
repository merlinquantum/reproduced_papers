Experiment: stationary_10q_selected_merlin (MerLin adaptation, simulated (not the paper's method); added confirmation on seeds 10-29)

Run: run_20261211-180131; method: pegasos_qka; seeds: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]; selected variant: None

Cells: mean ± sample standard deviation [minimum, maximum] (seeds with a value / seeds run).

| Variant | final_test_accuracy | final_theta_error_mod_pi | steps_to_test_accuracy_95 | kernel_evaluations_to_test_accuracy_95 | training_kernel_evaluations |
|---|---|---|---|---|---|
| c500_lr0.2 | 0.9280 ± 0.1449 [0.5200, 1.0000] (20/20) | 0.3826 ± 0.3270 [0.0284, 1.2368] (20/20) | 27.1176 ± 13.3552 [10.0000, 58.0000] (17/20) | 843.9412 ± 465.4560 [408.0000, 1651.0000] (17/20) | 3767.3500 ± 1352.2452 [2357.0000, 7409.0000] (20/20) |
| cold_start | 0.8400 ± 0.2113 [0.3600, 1.0000] (20/20) | 0.3824 ± 0.4711 [0.0084, 1.5247] (20/20) | 47.5000 ± 32.6585 [14.0000, 118.0000] (14/20) | 1149.2857 ± 1086.5626 [177.0000, 4070.0000] (14/20) | 2902.4500 ± 762.5439 [1364.0000, 4348.0000] (20/20) |
| reported | 0.8440 ± 0.2080 [0.4400, 1.0000] (20/20) | 0.4270 ± 0.4818 [0.0161, 1.5680] (20/20) | 34.4706 ± 24.1405 [9.0000, 93.0000] (17/20) | 1101.7059 ± 780.9180 [302.0000, 3057.0000] (17/20) | 3605.4000 ± 835.0418 [2183.0000, 5237.0000] (20/20) |
