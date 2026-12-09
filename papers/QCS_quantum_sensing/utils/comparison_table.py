"""Build the Phase 5 fair-comparison table from structured sweep artifacts.

Usage::

    python papers/QCS_quantum_sensing/utils/comparison_table.py \
        --sweep e1=<dir> --sweep e2=<dir> --sweep e3=<dir> --sweep e4e5=<dir> \
        --sweep c2=<dir> --sweep countbayes=<dir> --sweep merlin=<dir>

Reads each sweep's ``summary.json`` (aggregates computed by
``utils/summarize_sweep.py``) and every run's ``run_status.json`` and
``config_snapshot.json``. It applies the protocol frozen in ``LOG.md``
(``## Phase 5 Comparison Plan``):

* metric: error %, minimized; mean and sample std over seeds;
* separation: A beats B when ``mean_B - mean_A > std_A + std_B``, otherwise the
  pair is "not separated";
* rows compared within a group must use the same dataset cache (sha256), task
  section and sensing budget N, else the script fails.

Writes ``phase5_comparison.json``, ``phase5_comparison.csv`` and
``phase5_comparison.md`` to ``results/`` and prints the Markdown table.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]

# Paper-reported values (%), labelled separately from local results.
PAPER_VALUES = {
    ("C1", "QCS"): 15.0,
    ("C1", "QS Ramsey"): 41.1,
    ("C3", "QCS"): 7.8,
    ("C3", "QS"): 35.5,
    ("C4", "QCS"): 6.6,
    ("C4", "QS"): 28.2,
}

QCS, QS = "method (QCS)", "baseline (QS)"


def _system(claim, group, name, role, sweep, candidate, metric, readout, n, provenance):
    return {
        "claim": claim,
        "group": group,
        "system": name,
        "role": role,
        "sweep": sweep,
        "candidate": candidate,
        "metric": metric,
        "readout": readout,
        "N": n,
        "provenance": provenance,
    }


def planned_systems() -> list[dict]:
    """Every system of the frozen comparison protocol."""
    systems = [
        _system(
            "C1",
            "C1",
            "QCS L=64 S=1",
            QCS,
            "e1",
            "L64_S1",
            "bayes_error_val_selected",
            "exact Bayes",
            64,
            "Phase 3 reproduction",
        ),
        _system(
            "C1",
            "C1",
            "QS Ramsey (analytic)",
            QS,
            "e3",
            "R6_qs_ramsey_bayes",
            "bayes_error_ramsey_N64",
            "exact Bayes",
            64,
            "Phase 3 paper baseline",
        ),
        _system(
            "C1",
            "C1",
            "QS trained L=1 S=64",
            QS,
            "e1",
            "L1_S64",
            "bayes_error_val_selected",
            "exact Bayes",
            64,
            "Phase 3 (planned control b)",
        ),
    ]
    for kind, sweep in (("equal", "e2"), ("unequal", "e3")):
        for r in range(1, 7):
            group = f"C2 {kind} R={r}"
            systems += [
                _system(
                    "C2",
                    group,
                    "QCS L=64 S=1",
                    QCS,
                    sweep,
                    f"R{r}_qcs_L64_S1",
                    "bayes_error_val_selected",
                    "exact Bayes",
                    64,
                    "Phase 3 reproduction",
                ),
                _system(
                    "C2",
                    group,
                    "QS Ramsey (analytic)",
                    QS,
                    sweep,
                    f"R{r}_qs_ramsey_bayes",
                    "bayes_error_ramsey_N64",
                    "exact Bayes",
                    64,
                    "Phase 3 paper baseline",
                ),
                _system(
                    "C2",
                    group,
                    "QS trained L=1 S=64",
                    QS,
                    "c2",
                    f"R{r}_{kind}_qs_trained_L1_S64",
                    "bayes_error_val_selected",
                    "exact Bayes",
                    64,
                    "Phase 5 control B-C2",
                ),
            ]
    for claim, task, n in (("C3", "binary", 32), ("C4", "4class", 64)):
        qcs = [
            ("QCS fixed entanglers", f"{task}_qcs_ent_fixed"),
            ("QCS trained entanglers", f"{task}_qcs_ent_trained"),
        ]
        qs = [
            ("QS Ramsey", f"{task}_qs_ramsey"),
            ("QS entangled, angle 2", f"{task}_qs_general_angle2"),
            ("QS entangled, angle 1 (authors' code)", f"{task}_qs_general_angle1"),
        ]
        for name, cand in qcs + qs:
            role = QCS if name.startswith("QCS") else QS
            systems.append(
                _system(
                    claim,
                    f"{claim} MLP read-out",
                    name,
                    role,
                    "e4e5",
                    cand,
                    "test_error_val_selected",
                    "trained MLP",
                    n,
                    "Phase 3 reproduction",
                )
            )
            systems.append(
                _system(
                    claim,
                    f"{claim} Bayes read-out",
                    name,
                    role,
                    "countbayes",
                    f"{cand}_countbayes",
                    "count_bayes_test_error",
                    "Bayes on counts",
                    n,
                    "Phase 5 control B-C34",
                )
            )
        systems += [
            _system(
                claim,
                f"{claim} MerLin adaptation",
                "photonic QCS",
                QCS,
                "merlin",
                f"{task}_merlin_qcs_L{n}_S1",
                "test_error_val_selected",
                "trained MLP",
                n,
                "Phase 4 MerLin adaptation",
            ),
            _system(
                claim,
                f"{claim} MerLin adaptation",
                "photonic QS (L=1)",
                QS,
                "merlin",
                f"{task}_merlin_qs_L1_S{n}",
                "test_error_val_selected",
                "trained MLP",
                n,
                "Phase 4 MerLin adaptation",
            ),
        ]
    return systems


def _seconds(status: dict) -> float:
    start = datetime.fromisoformat(status["started_at"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(status["completed_at"].replace("Z", "+00:00"))
    return (end - start).total_seconds()


def _run_facts(sweep_dir: Path, candidate: str) -> dict:
    """Dataset identity, task section, wall-clock and parameter count over the runs."""
    caches, tasks, seconds, params = set(), set(), [], set()
    for status_path in sorted(
        sweep_dir.glob(f"runs/{candidate}_s*/run_*/run_status.json")
    ):
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status["status"] != "COMPLETED":
            continue
        snapshot = json.loads(
            (status_path.parent / "config_snapshot.json").read_text(encoding="utf-8")
        )
        metrics = json.loads(
            (status_path.parent / "metrics.json").read_text(encoding="utf-8")
        )
        caches.add(status["dataset"]["cache_sha256"])
        tasks.add(json.dumps(snapshot["task"], sort_keys=True))
        seconds.append(_seconds(status))
        if "trainable_parameters" in metrics:
            params.add(metrics["trainable_parameters"])
    return {
        "caches": caches,
        "tasks": tasks,
        "wall_clock_s_mean": statistics.fmean(seconds) if seconds else None,
        "trainable_parameters": sorted(params),
    }


def separation(a: dict, b: dict) -> str:
    """Frozen rule: A beats B when ``mean_B - mean_A > std_A + std_B``."""
    margin = (a["std"] or 0.0) + (b["std"] or 0.0)
    if b["mean"] - a["mean"] > margin:
        return "method lower" if a["role"] == QCS else "baseline lower"
    if a["mean"] - b["mean"] > margin:
        return "baseline lower" if a["role"] == QCS else "method lower"
    return "not separated"


def build(sweeps: dict[str, Path]) -> dict:
    """Rows, per-group checks and pairwise verdicts."""
    summaries = {
        key: json.loads((path / "summary.json").read_text(encoding="utf-8"))
        for key, path in sweeps.items()
    }
    rows = []
    for system in planned_systems():
        summary = summaries[system["sweep"]]
        candidate = summary["candidates"][system["candidate"]]
        metric = candidate["metrics"][system["metric"]]
        facts = _run_facts(sweeps[system["sweep"]], system["candidate"])
        rows.append(
            {
                **system,
                "mean": metric["mean"],
                "std": metric["std"],
                "n": metric["n"],
                "successful_runs": candidate["successful_runs"],
                "expected_runs": candidate["expected_runs"],
                "candidate_status": candidate["status"],
                "sweep_complete": summary["complete_sweep"],
                "sweep_label": summary.get("label"),
                "wall_clock_s_mean": facts["wall_clock_s_mean"],
                "trainable_parameters": facts["trainable_parameters"],
                "_caches": facts["caches"],
                "_tasks": facts["tasks"],
            }
        )

    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    pairs = []
    for group, members in groups.items():
        if len({c for row in members for c in row["_caches"]}) != 1:
            raise ValueError(f"{group}: rows use different dataset caches")
        if len({t for row in members for t in row["_tasks"]}) != 1:
            raise ValueError(f"{group}: rows use different task sections")
        if len({row["N"] for row in members}) != 1:
            raise ValueError(f"{group}: rows use different sensing budgets N")
        baselines = [row for row in members if row["role"] == QS]
        strongest = min(baselines, key=lambda row: row["mean"])
        for method in (row for row in members if row["role"] == QCS):
            for baseline in baselines:
                pairs.append(
                    {
                        "group": group,
                        "method": method["system"],
                        "baseline": baseline["system"],
                        "method_mean": method["mean"],
                        "baseline_mean": baseline["mean"],
                        "difference_pp": baseline["mean"] - method["mean"],
                        "margin_pp": (method["std"] or 0.0) + (baseline["std"] or 0.0),
                        "verdict": separation(method, baseline),
                        "strongest_baseline": baseline is strongest,
                    }
                )
    for row in rows:
        row.pop("_caches")
        row.pop("_tasks")
    return {
        "rows": rows,
        "pairs": pairs,
        "paper_values": {f"{c}|{s}": v for (c, s), v in PAPER_VALUES.items()},
    }


def _fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def to_markdown(result: dict) -> str:
    lines = [
        "| Claim | Group | System | Role | Provenance | Read-out | N | Runs | Error % (mean) | Std | Wall-clock / run (s) | Trainable params |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['claim']} | {row['group']} | {row['system']} | {row['role']} | {row['provenance']} | {row['readout']} | {row['N']} "
            f"| {row['successful_runs']}/{row['expected_runs']} | {_fmt(row['mean'])} | {_fmt(row['std'])} "
            f"| {_fmt(row['wall_clock_s_mean'], 0)} | {', '.join(map(str, row['trainable_parameters'])) or '—'} |"
        )
    lines += [
        "",
        "| Group | Method | Baseline | Baseline − method (pp) | Margin std_A + std_B (pp) | Verdict | Strongest baseline in group |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for pair in result["pairs"]:
        lines.append(
            f"| {pair['group']} | {pair['method']} | {pair['baseline']} | {_fmt(pair['difference_pp'])} | {_fmt(pair['margin_pp'])} "
            f"| {pair['verdict']} | {'yes' if pair['strongest_baseline'] else ''} |"
        )
    lines += [
        "",
        "Paper-reported values (not local results): "
        + "; ".join(f"{k} = {v} %" for k, v in result["paper_values"].items()),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sweep", action="append", required=True, help="KEY=SWEEP_DIR")
    args = parser.parse_args()
    sweeps = {
        key: Path(path) for key, path in (item.split("=", 1) for item in args.sweep)
    }
    result = build(sweeps)
    result["sweeps"] = {key: str(path) for key, path in sweeps.items()}
    results = PAPER_DIR / "results"
    results.mkdir(exist_ok=True)
    (results / "phase5_comparison.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    with (results / "phase5_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])
    markdown = to_markdown(result)
    (results / "phase5_comparison.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
