"""Read-only coverage, comparability and selection check for one sweep directory.

For the sweep given on the command line this script verifies, from the raw
artifacts only (``sweep_spec.json``, ``sweep_status.json`` and each run's
``config_snapshot.json``, ``run_status.json`` and ``metrics.json``):

1. coverage: the planned (candidate, seed) set equals the completed set, with
   no duplicates;
2. comparability: every config snapshot equals every other one after removing
   the declared grid keys, ``seed``, ``outdir`` and the ``sweep`` bookkeeping
   block; every run records the same code commit;
3. code freshness: no source file imported (transitively) by ``lib/runner.py``,
   nor the shared runtime entry point, was modified after the sweep started;
4. finiteness: every final exact cost is finite;
5. for a sweep with a ``selection_rule`` (the e3_tuning sweep), an independent
   recomputation of the per-candidate aggregate and the selected candidate,
   compared with ``tuning_selection.json``.

It writes nothing. Exit code 0 means every check passed.

Usage
-----
python utils/check_sweep_comparability.py --sweep-dir outdir/sweeps/<sweep>
"""

from __future__ import annotations

import argparse
import ast
import copy
import itertools
import json
import math
import sys
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_DIR.parents[1]
BOOKKEEPING_KEYS = ("seed", "outdir", "sweep")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _delete_dotted(config: dict, dotted_key: str) -> None:
    *parents, leaf = dotted_key.split(".")
    node = config
    for parent in parents:
        node = node[parent]
    del node[leaf]


def _get_dotted(config: dict, dotted_key: str):
    node = config
    for part in dotted_key.split("."):
        node = node[part]
    return node


def runner_import_closure() -> set[Path]:
    """Return the paper source files reachable by imports from ``lib/runner.py``.

    Returns
    -------
    set of pathlib.Path
        ``lib/*.py`` files imported directly or transitively by the runner.
    """
    library_dir = PROJECT_DIR / "lib"
    pending, reached = [library_dir / "runner.py"], set()
    while pending:
        source = pending.pop()
        if source in reached:
            continue
        reached.add(source)
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [
                    f"{node.module}.{a.name}" for a in node.names
                ]
                if node.level:
                    names += [a.name for a in node.names] + [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            for name in names:
                candidate = library_dir / f"{name.split('.')[-1]}.py"
                if name and candidate.exists():
                    pending.append(candidate)
    return reached


def check_sweep(sweep_dir: Path) -> list[str]:
    """Run every check and return the list of failures (empty if all pass).

    Parameters
    ----------
    sweep_dir : pathlib.Path
        Sweep directory written by ``utils/run_sweep.py``.

    Returns
    -------
    list of str
        Human-readable failure descriptions.
    """
    failures: list[str] = []
    spec = _read_json(sweep_dir / "sweep_spec.json")
    status = _read_json(sweep_dir / "sweep_status.json")
    grid_keys = list(spec["grid"])
    planned = {
        (tuple(values), seed)
        for values in itertools.product(*spec["grid"].values())
        for seed in spec["seeds"]
    }

    completed, reduced_configs, commits, rows = [], [], set(), []
    for run in status["runs"]:
        run_dir = sweep_dir / run["run_dir"]
        run_status = _read_json(run_dir / "run_status.json")
        config = _read_json(run_dir / "config_snapshot.json")
        metrics = _read_json(run_dir / "metrics.json")
        if run_status["status"] != "COMPLETED":
            failures.append(f"{run['run_key']}: status {run_status['status']}")
            continue
        key = (tuple(_get_dotted(config, k) for k in grid_keys), config["seed"])
        completed.append(key)
        commits.add(run_status["code"]["commit"])
        reduced = copy.deepcopy(config)
        for dotted_key in grid_keys:
            _delete_dotted(reduced, dotted_key)
        for bookkeeping_key in BOOKKEEPING_KEYS:
            reduced.pop(bookkeeping_key, None)
        reduced_configs.append(json.dumps(reduced, sort_keys=True))
        for cost_name, value in metrics["final_exact_costs"].items():
            if not math.isfinite(value):
                failures.append(f"{run['run_key']}: non-finite final {cost_name} cost")
        rows.append({"key": key, "metrics": metrics, "config": config})

    if len(completed) != len(set(completed)):
        failures.append("duplicate (candidate, seed) among completed runs")
    if set(completed) != planned:
        failures.append(
            f"coverage mismatch: missing {sorted(planned - set(completed))}, "
            f"unplanned {sorted(set(completed) - planned)}"
        )
    if len(set(reduced_configs)) != 1:
        failures.append(f"{len(set(reduced_configs))} distinct fixed configurations")
    if len(commits) != 1:
        failures.append(f"runs record {len(commits)} code commits: {commits}")

    sweep_start = datetime.fromisoformat(
        status["started_at"].replace("Z", "+00:00")
    ).timestamp()
    sources = sorted(runner_import_closure()) + [REPOSITORY_ROOT / "implementation.py"]
    sources += sorted((REPOSITORY_ROOT / "runtime_lib").rglob("*.py"))
    for source in sources:
        if source.stat().st_mtime > sweep_start:
            failures.append(
                f"{source.relative_to(REPOSITORY_ROOT)} modified after sweep start"
            )

    print(
        f"{sweep_dir.name}: planned {len(planned)}, completed {len(completed)}, "
        f"distinct fixed configs {len(set(reduced_configs))}, commits {sorted(commits)}, "
        f"runner sources checked {len(sources)}"
    )
    if "selection_rule" in spec:
        failures += _recompute_tuning_selection(sweep_dir, grid_keys, rows)
    return failures


def _recompute_tuning_selection(
    sweep_dir: Path, grid_keys: list[str], rows: list[dict]
) -> list[str]:
    """Recompute the e3_tuning rule: mean over seeds, then over costs; 10 % tie tolerance."""
    cost_index = grid_keys.index("autoencoder.cost")
    by_candidate: dict[tuple, dict[str, list[float]]] = {}
    shots: dict[tuple, list[float]] = {}
    for row in rows:
        values = row["key"][0]
        candidate = tuple(v for i, v in enumerate(values) if i != cost_index)
        cost = values[cost_index]
        by_candidate.setdefault(candidate, {}).setdefault(cost, []).append(
            row["metrics"]["final_exact_costs"][cost]
        )
        shots.setdefault(candidate, []).append(row["metrics"]["cumulative_shots"])
    aggregates = {
        candidate: sum(sum(v) / len(v) for v in per_cost.values()) / len(per_cost)
        for candidate, per_cost in by_candidate.items()
    }
    lowest = min(aggregates.values())
    tied = [c for c, a in aggregates.items() if a <= 1.10 * lowest]
    selected = min(tied, key=lambda c: sum(shots[c]) / len(shots[c]))
    for candidate, aggregate in sorted(aggregates.items(), key=lambda item: item[1]):
        print(f"  {candidate}: aggregate {aggregate!r}")
    print(f"  recomputed selection {selected}, tied candidates {tied}")
    recorded = _read_json(sweep_dir / "tuning_selection.json")
    recorded_selected = recorded["selected"]
    recorded_tuple = tuple(
        recorded_selected[k] for k in grid_keys if k != "autoencoder.cost"
    )
    failures = []
    if recorded_tuple != selected:
        failures.append(f"recorded selection {recorded_tuple} != recomputed {selected}")
    if not math.isclose(recorded["lowest_aggregate"], lowest, rel_tol=1e-12):
        failures.append("recorded lowest aggregate differs from recomputation")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", required=True, type=Path)
    args = parser.parse_args()
    failures = check_sweep(args.sweep_dir)
    for failure in failures:
        print(f"FAIL: {failure}")
    print("ALL CHECKS PASSED" if not failures else f"{len(failures)} check(s) failed")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
