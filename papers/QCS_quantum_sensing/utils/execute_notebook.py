"""Execute ``notebook.ipynb`` in a fresh kernel and record the execution evidence.

Usage, from inside ``papers/QCS_quantum_sensing``::

    python utils/execute_notebook.py

The notebook is executed in place, top to bottom, with a new ``python3`` kernel
started in the paper directory. The script writes
``results/notebook_execution.json`` with the command, UTC start and end times,
the elapsed time, the exit status, the kernel, interpreter and package versions,
the execution counts of all code cells, the error outputs, and the SHA-256 of
the executed notebook. A cell error stops the execution, is recorded with
``status = "FAILED"``, and gives a non-zero exit status.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

PAPER_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK = PAPER_DIR / "notebook.ipynb"
RECORD = PAPER_DIR / "results" / "notebook_execution.json"
KERNEL = "python3"
TIMEOUT_SECONDS = 1800


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> int:
    """Execute the notebook and write the execution record; return the exit status."""
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=TIMEOUT_SECONDS,
        kernel_name=KERNEL,
        resources={"metadata": {"path": str(PAPER_DIR)}},
    )
    started_at, start = _utc_now(), time.perf_counter()
    status, failure = "COMPLETED", None
    try:
        client.execute()
    except CellExecutionError as error:
        status, failure = "FAILED", str(error).splitlines()[0]
    elapsed = time.perf_counter() - start
    nbformat.write(notebook, NOTEBOOK)

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    execution_counts = [cell.execution_count for cell in code_cells]
    errors = [
        {"cell_index": index, "ename": output.ename, "evalue": output.evalue}
        for index, cell in enumerate(notebook.cells)
        if cell.cell_type == "code"
        for output in cell.outputs
        if output.output_type == "error"
    ]
    sequential = execution_counts == list(range(1, len(code_cells) + 1))
    exit_status = 0 if status == "COMPLETED" and not errors and sequential else 1
    record = {
        "notebook": NOTEBOOK.name,
        "command": "python utils/execute_notebook.py",
        "executor": f"nbclient {metadata.version('nbclient')}, fresh kernel '{KERNEL}', cwd = paper directory",
        "started_at_utc": started_at,
        "completed_at_utc": _utc_now(),
        "elapsed_seconds": round(elapsed, 1),
        "status": status,
        "failure": failure,
        "exit_status": exit_status,
        "code_cells": len(code_cells),
        "execution_counts": execution_counts,
        "execution_counts_sequential": sequential,
        "error_outputs": errors,
        "executed_notebook_sha256": hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
        "python": sys.version.split()[0],
        # Only the executable name: a full path would record the local user and folder.
        "interpreter": Path(sys.executable).name,
        "platform": platform.platform(),
        "packages": {
            name: metadata.version(name)
            for name in (
                "torch",
                "numpy",
                "scipy",
                "pandas",
                "matplotlib",
                "merlinquantum",
            )
        },
    }
    RECORD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: record[key]
                for key in (
                    "status",
                    "exit_status",
                    "elapsed_seconds",
                    "execution_counts_sequential",
                    "error_outputs",
                )
            }
        )
    )
    return exit_status


if __name__ == "__main__":
    sys.exit(main())
