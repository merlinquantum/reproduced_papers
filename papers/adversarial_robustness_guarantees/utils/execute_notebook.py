"""Execute ``notebook.ipynb`` from a fresh kernel and record the execution.

Runs every cell in order with nbclient, saves the executed notebook in place,
and writes ``results/notebook_execution.json``. The record holds:

- the command, start and end times, and elapsed seconds;
- the Python, torch and platform versions, and whether CUDA was visible;
- the code-cell execution counts and the number of error outputs;
- the exit status.

Usage (from the paper folder, with the paper venv)::

    python utils/execute_notebook.py
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import nbformat
import torch
from nbclient import NotebookClient

PROJECT_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT_DIR / "notebook.ipynb"
RECORD = PROJECT_DIR / "results" / "notebook_execution.json"


def main() -> int:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_DIR)}},
    )
    started = datetime.now(timezone.utc)
    start = time.time()
    error = None
    try:
        client.execute()
    except Exception as exc:  # recorded, then re-raised through the exit status
        error = f"{type(exc).__name__}: {str(exc)[:2000]}"
    elapsed = time.time() - start
    nbformat.write(notebook, NOTEBOOK)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    record = {
        "command": "python utils/execute_notebook.py",
        "started_at": started.isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 1),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.machine(),
        "cuda_visible": torch.cuda.is_available(),
        "kernel": "python3 (fresh, nbclient)",
        "code_cells": len(code_cells),
        "execution_counts": [cell.execution_count for cell in code_cells],
        "error_outputs": sum(
            output.output_type == "error"
            for cell in code_cells
            for output in cell.outputs
        ),
        "error": error,
    }
    record["exit_status"] = 0 if error is None and record["error_outputs"] == 0 else 1
    RECORD.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return record["exit_status"]


if __name__ == "__main__":
    sys.exit(main())
