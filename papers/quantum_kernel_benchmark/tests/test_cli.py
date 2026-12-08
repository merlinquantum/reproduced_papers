from __future__ import annotations

import json

import pytest
from common import (
    PROJECT_DIR,
    REPO_ROOT,
    build_project_cli_parser,
    load_project_defaults,
)

from runtime_lib.config import deep_update, load_config

PAPER_NAME = "quantum_kernel_benchmark"
EXPECTED_FLAGS = (
    "--n-trials",
    "--shard-index",
    "--shard-count",
    "--seed-offset",
    "--svr-max-iter",
    "--svc-max-iter",
    "--min-features",
    "--max-features",
    "--study-order",
    "--claims-dir",
    "--skip-studies-in",
)


def test_project_is_the_quantum_kernel_benchmark_paper():
    assert PROJECT_DIR.name == PAPER_NAME
    assert (PROJECT_DIR / "cli.json").exists()
    assert (PROJECT_DIR / "configs" / "defaults.json").exists()
    assert (PROJECT_DIR / "lib" / "runner.py").exists()


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_declares_the_documented_flags():
    schema = json.loads((PROJECT_DIR / "cli.json").read_text(encoding="utf-8"))
    declared = {flag for argument in schema["arguments"] for flag in argument["flags"]}
    assert set(EXPECTED_FLAGS) <= declared


def test_cli_flags_point_at_existing_config_keys():
    defaults = load_project_defaults()
    schema = json.loads((PROJECT_DIR / "cli.json").read_text(encoding="utf-8"))
    for argument in schema["arguments"]:
        node = defaults
        for key in argument["apply"]["path"].split("."):
            assert key in node, argument["flags"]
            node = node[key]


@pytest.mark.parametrize(
    "config_name, expected_quantum, expected_classical",
    [
        # 26 regression datasets x 9 circuits x 8 layers x 2 kernels x 2 methods
        # + 38 classification datasets x 9 x 8 x 2 x 1; baselines 26 x 2 + 38.
        ("performance_grid_original.json", 7488 + 5472, 90),
        # 3 regression x 9 x 3 x 2 x 2 + 2 classification x 9 x 3 x 2; 3 x 2 + 2.
        ("performance_grid_reduced.json", 324 + 108, 8),
        # 5 datasets x 9 circuits x 8 layers x 27 kernels x 1 method.
        ("pqk_design_original.json", 5 * 9 * 8 * 27, 0),
        # (3 x 2 methods + 38) datasets-methods x 9 circuits x 2 kernels.
        ("importance_original.json", (3 * 2 + 38) * 9 * 2, 0),
        # Photonic reduced grid: (3 x 2 + 2 x 1) dataset-methods x 2 architectures x 2
        # photon numbers x 3 layers x 3 kernels.
        ("photonic_grid_reduced_merlin.json", 8 * 2 * 2 * 3 * 3, 0),
        # (2 + 1) dataset-methods x 1 architecture x 1 photon number x 1 layer x 2 kernels.
        ("photonic_smoke_merlin.json", 3 * 2, 0),
        # Full photonic grid: 90 dataset-methods x 2 architectures x 4 photon
        # numbers x 8 layers x 5 kernels, minus the photon numbers above the
        # mode count (QFMNIST d=2: n = 4, 5; d=3: n = 5; KRR and SVR each).
        (
            "photonic_grid_original_merlin.json",
            90 * 2 * 4 * 8 * 5 - 3 * 2 * 2 * 8 * 5,
            0,
        ),
        # Friedman (2 methods), QFMNIST d=2 (2 methods, n = 5 left out), two
        # curves (1 method) x 2 architectures x 2 photon numbers x 1 layer x 4 kernels.
        ("photonic_smoke_full_merlin.json", (2 + 1) * 2 * 2 * 4 + 2 * 2 * 1 * 4, 0),
        # Photonic E3: 44 dataset-methods (as E3) x 2 architectures x 5
        # kernels; layers and photon numbers are tuned inside each study.
        ("photonic_importance_merlin.json", 44 * 2 * 5, 0),
        # Photonic E6: 5 dataset-methods x 2 architectures x 4 photon numbers
        # x 8 layers x (3 outer kernels x 6 measurements).
        ("photonic_pqk_design_merlin.json", 5 * 2 * 4 * 8 * 18, 0),
        # Friedman (KRR, SVR) and two curves (SVC) x 1 architecture x 2 kernels.
        ("photonic_importance_smoke_merlin.json", 3 * 2, 0),
        # QFMNIST (SVR) and hidden manifold (SVC) x 1 encoding x 3 kernels.
        ("photonic_pqk_design_smoke_merlin.json", 2 * 3, 0),
        # Fair baseline: 90 dataset-methods x 3 classical kernels.
        ("fair_baseline_classical.json", 0, 90 * 3),
        # Friedman (KRR, SVR) and two curves (SVC) x 3 classical kernels.
        ("fair_baseline_smoke_classical.json", 0, 3 * 3),
        # Gate seeds: 8 dataset-methods x 9 circuits x 8 layers x 2 kernels,
        # plus 8 x 3 classical kernels.
        ("fair_seeds_e1min.json", 8 * 9 * 8 * 2, 8 * 3),
        # Photonic seeds: 8 dataset-methods x 2 architectures x 4
        # photon numbers (every seed dataset has at least 5 modes) x 8
        # layers x 5 kernels.
        ("fair_seeds_e1min_merlin.json", 8 * 2 * 4 * 8 * 5, 0),
    ],
)
def test_named_configs_enumerate_the_planned_studies(
    config_name, expected_quantum, expected_classical
):
    import numpy as np
    from lib.data import FAMILY_TASKS, Dataset, expand_dataset_configs
    from lib.runner import enumerate_studies

    cfg = deep_update(
        load_project_defaults(), load_config(PROJECT_DIR / "configs" / config_name)
    )
    # Enumeration only needs the task and the feature count of each dataset.
    datasets = []
    for entry in expand_dataset_configs(cfg["datasets"]):
        family, variable = entry["family"], entry["variable"]
        task = FAMILY_TASKS[family]
        num_features = 4 if task == "classification" else variable
        empty = np.zeros((0, num_features))
        datasets.append(
            Dataset(
                f"{family}_{variable}",
                family,
                variable,
                task,
                empty,
                empty,
                np.zeros(0),
                np.zeros(0),
            )
        )
    studies = enumerate_studies(cfg, datasets)
    quantum = [s for s in studies if s.circuit is not None]
    classical = [s for s in studies if s.circuit is None]
    assert len(quantum) == expected_quantum
    assert len(classical) == expected_classical
    assert len({s.study_id for s in studies}) == len(studies)


def test_repository_root_is_resolved():
    assert (REPO_ROOT / "implementation.py").exists()
