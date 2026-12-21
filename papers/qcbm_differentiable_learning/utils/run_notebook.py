"""Execute a notebook top to bottom in a fresh kernel and write the outputs back into it.

Usage: ``python utils/run_notebook.py notebook.ipynb`` from the paper folder. Exits non-zero if any
cell fails; prints the elapsed time and checks that execution counts are sequential.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument(
        "--timeout", type=int, default=900, help="per-cell timeout in seconds"
    )
    args = parser.parse_args()

    notebook = nbformat.read(args.notebook, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    start = time.time()
    client = NotebookClient(
        notebook,
        timeout=args.timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(args.notebook.resolve().parent)}},
    )
    try:
        client.execute()
    finally:
        nbformat.write(notebook, args.notebook)
    counts = [c.execution_count for c in notebook.cells if c.cell_type == "code"]
    if counts != list(range(1, len(counts) + 1)):
        raise SystemExit(f"execution counts are not sequential: {counts}")
    print(f"executed {len(counts)} code cells in {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
