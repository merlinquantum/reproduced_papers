"""Validate a sweep and all of its runs with the experiment-logging validator.

Usage
-----
``python utils/validate_sweep.py --sweep-dir <SWEEP_DIR> --validator
<path to validate_logging.py>``
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Run the validator over every run of a sweep and the sweep itself.

    Parameters
    ----------
    argv : list of str | None
        Command-line arguments. Default value is None, which reads ``sys.argv``.

    Returns
    -------
    int
        The validator's exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--validator", type=Path, required=True)
    args = parser.parse_args(argv)

    sweep_dir = args.sweep_dir.resolve()
    status = json.loads((sweep_dir / "sweep_status.json").read_text(encoding="utf-8"))
    command = [sys.executable, str(args.validator)]
    for run in status["runs"]:
        if run["status"] == "COMPLETED":
            command += ["--run-dir", str(sweep_dir / run["run_dir"])]
    command += [
        "--sweep-dir",
        str(sweep_dir),
        "--require-training",
        "--require-evaluation",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
