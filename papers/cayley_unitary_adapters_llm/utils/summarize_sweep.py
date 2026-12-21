"""Build a sweep result table from structured run artifacts.

Usage (from the repository root)::

    python papers/cayley_unitary_adapters_llm/utils/summarize_sweep.py \
        --sweep-dir papers/cayley_unitary_adapters_llm/outdir/sweep_<name>

Reads ``sweep_status.json`` and every listed run's ``metrics.json`` (never
logs), applies the selection rule declared in the sweep spec
(``selection``: dotted ``metric`` path inside ``metrics.json``,
``direction``, ``group_by`` candidate field, relative ``tie_tolerance``,
``tie_break`` preference: candidates whose ``field`` equals ``value`` win a
tie; if several tied candidates remain and ``fallback_min_field`` is set, the
one with the smallest value of that field is chosen), and writes ``summary.json`` and ``summary.md`` in
the sweep directory. Values are compared at full precision; a group whose
planned runs are not all completed is reported as partial and gets no
unqualified selection.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def _lookup(metrics: dict, dotted: str) -> float:
    node = metrics
    for part in dotted.split("."):
        node = node[part]
    return float(node)


def summarize(
    sweep_dir: Path, spec_path: Path | None = None
) -> tuple[Path, list[str], bool]:
    """Write the summary files and return ``(path, selected, complete)``.

    ``spec_path`` overrides the spec recorded in ``sweep_status.json``, for
    sweeps launched before the coordinator kept its own copy. Default value
    is None.
    """
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    spec_file = spec_path if spec_path is not None else sweep_dir / status["spec_path"]
    spec = json.loads(spec_file.read_text())
    rule = spec["selection"]
    candidates = {c["name"]: c for c in spec["candidates"]}

    rows = []
    for name, candidate in candidates.items():
        planned = [r for r in status["runs"] if r["candidate"] == name]
        values = []
        problems = []
        for run in planned:
            if run["status"] != "COMPLETED":
                problems.append(f"seed {run['seed']}: {run['status']}")
                continue
            metrics = json.loads((sweep_dir / run["metrics_path"]).read_text())
            value = _lookup(metrics, rule["metric"])
            if not math.isfinite(value):
                problems.append(f"seed {run['seed']}: non-finite {value}")
                continue
            values.append(value)
        rows.append(
            {
                "candidate": name,
                "group": candidate.get(rule["group_by"])
                if rule.get("group_by")
                else "all",
                "fields": {
                    k: v
                    for k, v in candidate.items()
                    if k not in ("config", "overrides", "seeds")
                },
                "successful_runs": len(values),
                "expected_runs": len(planned),
                "values": values,
                "mean": statistics.fmean(values) if values else None,
                "std": statistics.stdev(values) if len(values) > 1 else None,
                "status": "COMPLETE" if len(values) == len(planned) else "PARTIAL",
                "problems": problems,
            }
        )

    sign = 1.0 if rule["direction"] == "minimize" else -1.0
    selected: list[str] = []
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row["group"]), []).append(row)
    group_results = {}
    for group, members in groups.items():
        complete = all(m["status"] == "COMPLETE" for m in members)
        scored = [m for m in members if m["mean"] is not None]
        if not scored:
            group_results[group] = {
                "complete": complete,
                "selected": [],
                "best_observed": None,
            }
            continue
        best = min(scored, key=lambda m: sign * m["mean"])
        tolerance = abs(best["mean"]) * float(rule["tie_tolerance"])
        tied = [m for m in scored if abs(m["mean"] - best["mean"]) <= tolerance]
        tie_break = rule.get("tie_break")
        if len(tied) > 1 and tie_break:
            preferred = [
                m
                for m in tied
                if m["fields"].get(tie_break["field"]) == tie_break["value"]
            ]
            chosen = preferred or tied
            fallback_field = tie_break.get("fallback_min_field")
            if len(chosen) > 1 and fallback_field:
                chosen = [min(chosen, key=lambda m: m["fields"][fallback_field])]
        else:
            chosen = tied
        group_results[group] = {
            "complete": complete,
            "best_observed": best["candidate"],
            "tied": [m["candidate"] for m in tied],
            "selected": [m["candidate"] for m in chosen] if complete else [],
        }
        if complete:
            selected.extend(m["candidate"] for m in chosen)

    sweep_complete = all(r["status"] == "COMPLETE" for r in rows)
    summary = {
        "sweep_id": status["sweep_id"],
        "selection_rule": rule,
        "complete_sweep": sweep_complete,
        "rows": rows,
        "groups": group_results,
        "selected_candidates": selected,
    }
    summary_path = sweep_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    lines = [
        f"# Sweep {status['sweep_id']} ({'COMPLETE SWEEP' if sweep_complete else 'PARTIAL SWEEP'})",
        "",
        f"Metric: `{rule['metric']}` ({rule['direction']}), group by `{rule.get('group_by')}`, "
        f"tie tolerance {rule['tie_tolerance']} (relative).",
        "",
        "| Candidate | Group | Successful / expected | Mean | Std | Status |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        mean = f"{row['mean']:.6f}" if row["mean"] is not None else "-"
        std = f"{row['std']:.6f}" if row["std"] is not None else "-"
        lines.append(
            f"| {row['candidate']} | {row['group']} | {row['successful_runs']} / {row['expected_runs']} "
            f"| {mean} | {std} | {row['status']} |"
        )
    lines += [
        "",
        "| Group | Complete | Best observed | Tied | Selected |",
        "|---|---|---|---|---|",
    ]
    for group, result in group_results.items():
        lines.append(
            f"| {group} | {result['complete']} | {result.get('best_observed')} | "
            f"{', '.join(result.get('tied', []))} | {', '.join(result['selected']) or '-'} |"
        )
    (sweep_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path, selected, sweep_complete


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", required=True, type=Path)
    parser.add_argument(
        "--spec",
        type=Path,
        default=None,
        help="Sweep spec, if sweep_status.json points to a copy that no longer exists",
    )
    args = parser.parse_args(argv)
    spec = args.spec.resolve() if args.spec else None
    path, selected, complete = summarize(args.sweep_dir.resolve(), spec)
    print((args.sweep_dir / "summary.md").read_text())  # CLI output, not evidence
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
