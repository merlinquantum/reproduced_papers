"""Execute ``notebook.ipynb`` top to bottom in a fresh kernel and save the executed copy.

Runs on the remote machine (the laptop is not used for compute). The executed copy is
written under ``outdir/`` so that ``remote.py`` fetches it back; copy it over
``notebook.ipynb`` afterwards.

Usage (from the repository root)::

    python papers/kqrc_qgp_energy_forecasting/utils/execute_notebook.py \
        --output papers/kqrc_qgp_energy_forecasting/outdir/notebook_exec/notebook.ipynb
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

PAPER_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per cell")
    args = parser.parse_args()
    notebook = nbformat.read(PAPER_DIR / "notebook.ipynb", as_version=4)
    start = time.time()
    NotebookClient(
        notebook,
        timeout=args.timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(PAPER_DIR)}},
    ).execute()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)
    print(f"executed in {time.time() - start:.0f} s -> {output}")


if __name__ == "__main__":
    main()
