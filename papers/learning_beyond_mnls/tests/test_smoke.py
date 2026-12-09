from __future__ import annotations

import os
from pathlib import Path

from common import PROJECT_DIR

import runtime_lib.runtime as runtime_module
from runtime_lib import run_from_project


def test_shared_runtime_invokes_paper_runner(monkeypatch, tmp_path):
    recorded: dict[str, Path] = {}

    def fake_import_callable(name: str):
        assert name == "lib.runner.train_and_evaluate"

        def _runner(cfg, run_dir: Path):
            recorded["cfg"] = cfg
            recorded["run_dir"] = run_dir
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "scaffold_status.json").write_text("{}", encoding="utf-8")

        return _runner

    monkeypatch.setattr(runtime_module, "import_callable", fake_import_callable)
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            ["--experiment", "scaffold_smoke", "--outdir", str(tmp_path)],
        )
    finally:
        os.chdir(original_cwd)

    assert recorded.get("run_dir") == run_dir
    assert (run_dir / "scaffold_status.json").exists()
    assert recorded["cfg"]["experiment"]["name"] == "scaffold_smoke"
