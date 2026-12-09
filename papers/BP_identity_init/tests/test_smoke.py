from __future__ import annotations

import json
import os
from pathlib import Path

from common import PROJECT_DIR

from runtime_lib import run_from_project


def test_shared_runtime_runs_defaults_end_to_end(tmp_path):
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            ["--iterations", "2", "--trials", "4", "--outdir", str(tmp_path)],
        )
    finally:
        os.chdir(original_cwd)

    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        run_dir = PROJECT_DIR / run_dir
    status = json.loads((run_dir / "run_status.json").read_text())
    snapshot = json.loads((run_dir / "config_snapshot.json").read_text())
    assert status["status"] == "COMPLETED"
    assert snapshot["training"]["iterations"] == 2
    assert snapshot["trials"] == 4
    assert (run_dir / "metrics.json").is_file()
