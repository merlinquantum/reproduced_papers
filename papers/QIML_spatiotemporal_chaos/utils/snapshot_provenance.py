"""Record the current source, configuration, data and checkpoint state.

Writes full-file SHA-256 hashes of:

* every source, config, test, notebook and document file of this paper
  (excluding ``outdir/``, caches and ``results/provenance/``), plus the shared
  runtime files it imports;
* the data files under ``data/QIML_spatiotemporal_chaos/`` (KS, KF, TCF);
* every ``model_state.pt``, ``prior.npy`` and ``config_snapshot.json`` under
  ``outdir/sweeps/``;

and the git HEAD, working-tree status of this folder, Python and package
versions.

This is evidence about the state **at snapshot time**. It is not evidence about
what code produced a historical run: runs recorded only ``commit bd09765,
dirty`` and a partial data fingerprint (size + first MiB). The snapshot tells
whether today's data and checkpoints are the same bytes as those cited.

Usage (from the paper folder)::

    python utils/snapshot_provenance.py --out results/provenance/snapshot_<date>.json
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import platform
import subprocess
from pathlib import Path

import review_common

PAPER_DIR = review_common.PAPER_DIR
REPO_ROOT = review_common.REPO_ROOT
SOURCE_SUFFIXES = {".py", ".json", ".md", ".ipynb", ".txt", ".png"}
EXCLUDED_PARTS = {"outdir", "__pycache__", ".pytest_cache", ".ruff_cache"}
RUNTIME_FILES = ("implementation.py", "runtime_lib")
PACKAGES = (
    "torch",
    "numpy",
    "matplotlib",
    "merlinquantum",
    "perceval-quandela",
    "pytest",
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _hash_tree(root: Path, relative_to: Path, include) -> dict[str, str]:
    return {
        str(path.relative_to(relative_to)): review_common.sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and include(path)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()

    def is_source(path: Path) -> bool:
        parts = set(path.relative_to(PAPER_DIR).parts)
        return (
            path.suffix in SOURCE_SUFFIXES
            and not parts & EXCLUDED_PARTS
            and "provenance" not in parts
            and path != out
        )

    sources = _hash_tree(PAPER_DIR, PAPER_DIR, is_source)
    runtime = {}
    for name in RUNTIME_FILES:
        target = REPO_ROOT / name
        if target.is_file():
            runtime[name] = review_common.sha256(target)
        else:
            runtime.update(
                _hash_tree(
                    target,
                    REPO_ROOT,
                    lambda p: p.suffix == ".py" and "__pycache__" not in p.parts,
                )
            )
    data_dir = REPO_ROOT / "data" / "QIML_spatiotemporal_chaos"
    data = _hash_tree(
        data_dir, data_dir, lambda p: p.suffix == ".npy" and "sources" not in p.parts
    )
    checkpoints = _hash_tree(
        PAPER_DIR / "outdir" / "sweeps",
        PAPER_DIR,
        lambda p: p.name in {"model_state.pt", "prior.npy", "config_snapshot.json"},
    )
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    snapshot = {
        "scope": "current state at snapshot time; not evidence of historical execution",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "paper_folder_git_status": _git("status", "--short", "--", str(PAPER_DIR))
        or "clean",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "paper_sources_sha256": sources,
        "shared_runtime_sha256": runtime,
        "data_sha256": data,
        "checkpoints_sha256": checkpoints,
        "historical_runs_recorded": {
            "code": "commit bd0976559f98f9710419b79a9ce1d1f60205f4b5, dirty (folder untracked)",
            "data": "lib.data._file_fingerprint = sha256(file size + first MiB) only",
            "code_hash_U1_U3_sweep": "207a8e1c8afdb989, recorded before and after the 2026-12-08 U1-U3 sweep only (sha256 of per-file sha256 of lib/, utils/, configs/ .py/.json and cli.json; LOG.md)",
        },
    }
    review_common.write_json(snapshot, out)


if __name__ == "__main__":
    main()
