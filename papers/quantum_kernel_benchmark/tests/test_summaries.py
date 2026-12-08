"""Performance summaries read one configuration spread over several sweeps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from common import PROJECT_DIR, load_runtime_ready_config

sys.path.insert(0, str(PROJECT_DIR / "utils"))
from export_study_tables import study_table  # noqa: E402
from summarize_performance import load_sweeps  # noqa: E402

# Default config: Friedman d=5, one circuit, one layer count -> 4 quantum
# studies and 2 RBF baselines.
PLANNED_STUDIES = 6


def _row(study_index: int, mse_test: float = 0.1) -> dict:
    quantum = study_index < 4
    return {
        "study_id": f"study-{study_index}",
        "study_index": study_index,
        "seed_offset": 0,
        "task": "regression",
        "mse_test": mse_test,
        "mse_train": 0.05,
        "circuit": "YZ_CX" if quantum else None,
    }


def _write_rows(sweep_dir: Path, worker: str, rows: list[dict]) -> Path:
    run_dir = sweep_dir / worker / "run_1"
    run_dir.mkdir(parents=True)
    lines = "".join(json.dumps(row) + "\n" for row in rows)
    (run_dir / "results.jsonl").write_text(lines, encoding="utf-8")
    return sweep_dir


def test_studies_split_over_two_sweeps_load_as_one_complete_set(tmp_path):
    cfg = load_runtime_ready_config()
    first = _write_rows(tmp_path / "cpu", "worker_0000", [_row(i) for i in (0, 1, 5)])
    second = _write_rows(tmp_path / "gpu", "worker_0000", [_row(i) for i in (2, 3, 4)])

    table = load_sweeps([first, second], cfg)

    assert table["study_index"].tolist() == list(range(PLANNED_STUDIES))
    assert table["primary"].tolist() == [0.1] * PLANNED_STUDIES
    assert not table["higher_is_better"].any()


def test_missing_duplicated_or_non_finite_studies_are_rejected(tmp_path):
    cfg = load_runtime_ready_config()
    partial = _write_rows(
        tmp_path / "partial", "worker_0000", [_row(i) for i in range(5)]
    )
    with pytest.raises(ValueError, match="not complete"):
        load_sweeps([partial], cfg)

    extra = _write_rows(tmp_path / "extra", "worker_0000", [_row(4), _row(5)])
    with pytest.raises(ValueError, match="not complete"):
        load_sweeps([partial, extra], cfg)

    non_finite = _write_rows(
        tmp_path / "nan",
        "worker_0000",
        [_row(i) for i in range(5)] + [_row(5, mse_test=float("nan"))],
    )
    with pytest.raises(ValueError, match="Non-finite"):
        load_sweeps([non_finite], cfg)


def test_exported_study_table_keeps_every_study_without_derived_columns(tmp_path):
    rows = [
        {**_row(i), "importance_alpha": 0.5, "param_alpha": 1e-3}
        for i in range(PLANNED_STUDIES)
    ]
    sweep = _write_rows(tmp_path / "sweep", "worker_0000", rows)

    table = study_table([sweep], "configs/defaults.json")

    assert table["study_index"].tolist() == list(range(PLANNED_STUDIES))
    assert table.columns[:3].tolist() == ["seed_offset", "study_index", "study_id"]
    assert table["param_alpha"].tolist() == [1e-3] * PLANNED_STUDIES
    dropped = {"importance_alpha", "primary", "primary_train", "higher_is_better"}
    assert not dropped & set(table.columns)

    partial = _write_rows(tmp_path / "partial", "worker_0000", rows[:5])
    with pytest.raises(ValueError, match="not complete"):
        study_table([partial], "configs/defaults.json")
