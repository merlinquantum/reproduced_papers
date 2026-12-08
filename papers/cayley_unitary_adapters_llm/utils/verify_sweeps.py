"""Independently verify every sweep's coverage, logging, comparability and selection.

For each sweep directory this reads only durable artifacts (the sweep spec,
``sweep_status.json``, each run's ``run_status.json``, ``config_snapshot.json``
and ``metrics.json``, and the remote launch record) and checks:

1. coverage: the planned candidate x seed set equals the set of runs whose own
   ``run_status.json`` is COMPLETED and whose metric is finite;
2. logging: ``validate_logging.py`` passes for every run with the sweep dir;
3. comparability: within one candidate base config, run configs differ only in
   the paths set by the candidate's declared CLI overrides (plus run-specific
   keys); keys that differ between base configs are listed as declared
   dimensions; all runs come from one launch (one code copy, one machine);
4. selection: the declared rule (metric, direction, group, relative tie
   tolerance, tie break) recomputed here at full precision, without using
   ``summarize_sweep.py``, and compared with the recorded ``summary.json``.

Usage (from the paper folder)::

    python utils/verify_sweeps.py --validator <path>/validate_logging.py \\
        --sweep outdir/sweep_s2_controls_float32 [--sweep ... --spec configs/sweeps/x.json] \\
        --out-dir results

``--spec`` may be given once per ``--sweep`` (same order; ``-`` keeps the spec
recorded in ``sweep_status.json``) for sweeps whose recorded spec path lived in
a deleted remote launch copy. Writes ``sweep_verification.json`` and
``sweep_verification.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
RUN_SPECIFIC_KEYS = {"seed", "outdir", "device", "data_root"}
RUN_SPECIFIC_PREFIXES = ("logging.",)


def _flatten(node, prefix: str = "") -> dict:
    if isinstance(node, dict):
        flat = {}
        for key, value in node.items():
            if key.startswith("_comment"):
                continue
            flat.update(_flatten(value, f"{prefix}{key}."))
        return flat
    return {prefix[:-1]: node}


def _lookup(metrics: dict, dotted: str) -> float:
    node = metrics
    for part in dotted.split("."):
        node = node[part]
    return float(node)


def _flag_paths() -> dict[str, str]:
    schema = json.loads((PAPER_DIR / "cli.json").read_text())
    paths = {}
    for argument in schema["arguments"]:
        apply = argument.get("apply", {})
        if apply.get("kind") == "config_path":
            for flag in argument["flags"]:
                paths[flag] = apply["path"]
    return paths


def _override_paths(overrides: list[str], flag_paths: dict[str, str]) -> set[str]:
    return {flag_paths[token] for token in overrides if token in flag_paths}


def _is_run_specific(key: str) -> bool:
    return key in RUN_SPECIFIC_KEYS or key.startswith(RUN_SPECIFIC_PREFIXES)


def _launch_for(sweep_dir: Path) -> dict | None:
    remote = PAPER_DIR / "outdir" / "remote"
    matches = []
    for launch_file in sorted(remote.glob("*/launch.json")):
        launch = json.loads(launch_file.read_text())
        tokens = launch["command"].split()
        sweep_arg = f"papers/cayley_unitary_adapters_llm/outdir/{sweep_dir.name}"
        if any(
            a == "--sweep-dir" and b == sweep_arg
            for a, b in zip(tokens, tokens[1:], strict=False)
        ):
            summary_file = launch_file.parent / "summary.json"
            summary = (
                json.loads(summary_file.read_text()) if summary_file.exists() else {}
            )
            matches.append(
                {
                    "stamp": launch["stamp"],
                    "machine": launch["machine"],
                    "commit": launch["code"]["commit"],
                    "dirty": launch["code"]["dirty"],
                    "outcome": summary.get("outcome"),
                    "exit_code": summary.get("exit_code"),
                }
            )
    if len(matches) != 1:
        return {
            "error": f"expected 1 launch for {sweep_dir.name}, found {len(matches)}"
        }
    return matches[0]


def _select(rows: list[dict], rule: dict) -> tuple[list[str], dict]:
    sign = 1.0 if rule["direction"] == "minimize" else -1.0
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row["group"]), []).append(row)
    selected, per_group = [], {}
    for group, members in groups.items():
        best = min(members, key=lambda m: sign * m["mean"])
        tolerance = abs(best["mean"]) * float(rule["tie_tolerance"])
        tied = [m for m in members if abs(m["mean"] - best["mean"]) <= tolerance]
        chosen = tied
        tie_break = rule.get("tie_break")
        if len(tied) > 1 and tie_break:
            preferred = [
                m
                for m in tied
                if m["fields"].get(tie_break["field"]) == tie_break["value"]
            ]
            chosen = preferred or tied
            if len(chosen) > 1 and tie_break.get("fallback_min_field"):
                field = tie_break["fallback_min_field"]
                chosen = [min(chosen, key=lambda m: m["fields"][field])]
        per_group[group] = {
            "best_observed": best["candidate"],
            "best_mean": best["mean"],
            "tied": sorted(m["candidate"] for m in tied),
            "selected": sorted(m["candidate"] for m in chosen),
        }
        selected.extend(m["candidate"] for m in chosen)
    return sorted(selected), per_group


def verify_sweep(sweep_dir: Path, spec_path: Path | None, validator: Path) -> dict:
    """Verify one sweep directory and return its report dictionary."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    spec_file = spec_path or sweep_dir / status["spec_path"]
    spec = json.loads(spec_file.read_text())
    rule = spec["selection"]
    flag_paths = _flag_paths()
    candidates = {c["name"]: c for c in spec["candidates"]}

    expected = {
        (name, int(seed)) for name, c in candidates.items() for seed in c["seeds"]
    }
    ledger = {(r["candidate"], int(r["seed"])): r for r in status["runs"]}
    observed, problems, validation = set(), [], {}
    values: dict[str, list[float]] = {name: [] for name in candidates}
    snapshots: dict[tuple[str, int], dict] = {}
    for key, entry in sorted(ledger.items()):
        run_dir = sweep_dir / entry["run_dir"]
        run_status = json.loads((run_dir / "run_status.json").read_text())
        snapshot = json.loads((run_dir / "config_snapshot.json").read_text())
        snapshots[key] = snapshot
        args = [
            sys.executable,
            str(validator),
            "--run-dir",
            str(run_dir),
            "--sweep-dir",
            str(sweep_dir),
            "--require-evaluation",
        ]
        # Evaluation-only runs (fixed controls, or saved adapters re-scored
        # with epochs 0) have no training evidence to require.
        trains = (
            snapshot["experiment"]["kind"] in ("train_adapter", "heal_backbone")
            and snapshot["adapter"]["type"] != "fixed_bdu"
            and int(snapshot["training"]["epochs"]) > 0
            and snapshot["adapter"].get("load_state_path") is None
        )
        if trains:
            args.append("--require-training")
        result = subprocess.run(args, capture_output=True, text=True)
        output = (result.stdout + result.stderr).strip().splitlines()
        validation[entry["run_dir"]] = {
            "passed": result.returncode == 0,
            "require_training": trains,
            "last_line": output[-1] if output else "",
        }
        if result.returncode != 0:
            problems.append(f"{entry['run_dir']}: validator failed")
        if run_status.get("status") != "COMPLETED" or entry["status"] != "COMPLETED":
            problems.append(f"{entry['run_dir']}: status {run_status.get('status')}")
            continue
        value = _lookup(
            json.loads((run_dir / "metrics.json").read_text()), rule["metric"]
        )
        if not math.isfinite(value):
            problems.append(f"{entry['run_dir']}: non-finite metric {value}")
            continue
        observed.add(key)
        values[key[0]].append(value)

    by_config: dict[str, list[tuple[str, int]]] = {}
    for key in snapshots:
        by_config.setdefault(candidates[key[0]]["config"], []).append(key)
    undeclared, declared_between_configs = [], set()
    reference_flat = {}
    for config, keys in by_config.items():
        flats = {k: _flatten(snapshots[k]) for k in keys}
        reference = flats[keys[0]]
        reference_flat[config] = reference
        for key, flat in flats.items():
            allowed = _override_paths(
                candidates[key[0]]["overrides"], flag_paths
            ) | _override_paths(candidates[keys[0][0]]["overrides"], flag_paths)
            for path in set(flat) | set(reference):
                if flat.get(path) != reference.get(path) and not _is_run_specific(path):
                    if path not in allowed:
                        undeclared.append(f"{key[0]} seed {key[1]}: {path}")
    configs = list(reference_flat)
    for other in configs[1:]:
        a, b = reference_flat[configs[0]], reference_flat[other]
        declared_between_configs |= {
            p
            for p in set(a) | set(b)
            if a.get(p) != b.get(p) and not _is_run_specific(p)
        }

    rows = []
    for name, candidate in candidates.items():
        vals = values[name]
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
                "n": len(vals),
                "expected": len(candidates[name]["seeds"]),
                "values": vals,
                "mean": statistics.fmean(vals) if vals else None,
                "sd": statistics.stdev(vals) if len(vals) > 1 else None,
            }
        )
    complete = observed == expected and not problems
    recomputed_selected, groups = (
        _select(rows, rule) if all(r["mean"] is not None for r in rows) else ([], {})
    )
    recorded = json.loads((sweep_dir / "summary.json").read_text())
    return {
        "sweep_dir": str(sweep_dir.relative_to(PAPER_DIR)),
        "sweep_id": status["sweep_id"],
        "spec": str(spec_file if spec_path is None else spec_path),
        "selection_rule": rule,
        "expected_runs": len(expected),
        "observed_completed_runs": len(observed),
        "missing": sorted(f"{c} seed {s}" for c, s in expected - observed),
        "unplanned": sorted(f"{c} seed {s}" for c, s in observed - expected),
        "problems": problems,
        "classification": "COMPLETE SWEEP" if complete else "PARTIAL SWEEP",
        "recorded_status": status["status"],
        "validation": validation,
        "all_validations_passed": all(v["passed"] for v in validation.values()),
        "undeclared_config_differences": undeclared,
        "keys_differing_between_candidate_configs": sorted(declared_between_configs),
        "launch": _launch_for(sweep_dir),
        "code": status["code"],
        "rows": rows,
        "groups": groups,
        "recomputed_selected": recomputed_selected,
        "recorded_selected": sorted(recorded["selected_candidates"]),
        "selection_matches_record": recomputed_selected
        == sorted(recorded["selected_candidates"]),
    }


def render_markdown(reports: list[dict]) -> str:
    """Render the verification reports as Markdown."""
    lines = ["# Sweep verification", ""]
    for r in reports:
        launch = r["launch"]
        lines += [
            f"## {r['sweep_id']} (`{r['sweep_dir']}`): {r['classification']}",
            "",
            f"- Spec: `{r['spec']}`. Rule: `{r['selection_rule']['metric']}` "
            f"({r['selection_rule']['direction']}), group `{r['selection_rule'].get('group_by')}`, "
            f"relative tie tolerance {r['selection_rule']['tie_tolerance']}, "
            f"tie break {r['selection_rule'].get('tie_break')}.",
            f"- Coverage: {r['observed_completed_runs']} / {r['expected_runs']} planned runs COMPLETED "
            f"with finite metrics; missing {r['missing'] or 'none'}; unplanned {r['unplanned'] or 'none'}; "
            f"problems {r['problems'] or 'none'}. Recorded status {r['recorded_status']}.",
            f"- Logging validator: {sum(v['passed'] for v in r['validation'].values())} / "
            f"{len(r['validation'])} runs pass with the sweep dir.",
            f"- Launch: {launch}. Code: commit {r['code']['commit'][:8]} + uncommitted paper tree "
            "(one launch = one code copy for every run of the sweep).",
            f"- Undeclared config differences within a base config: "
            f"{r['undeclared_config_differences'] or 'none'}.",
            f"- Keys differing between candidate base configs (declared sweep dimension): "
            f"{r['keys_differing_between_candidate_configs'] or 'none'}.",
            "",
            "| candidate | group | n / expected | mean | s.d. |",
            "|---|---|---:|---:|---:|",
        ]
        for row in r["rows"]:
            mean = "-" if row["mean"] is None else f"{row['mean']:.6f}"
            sd = "-" if row["sd"] is None else f"{row['sd']:.6f}"
            lines.append(
                f"| {row['candidate']} | {row['group']} | {row['n']} / {row['expected']} | {mean} | {sd} |"
            )
        lines += [
            "",
            "| group | best observed | tied (within tolerance) | selected |",
            "|---|---|---|---|",
        ]
        for group, g in r["groups"].items():
            lines.append(
                f"| {group} | {g['best_observed']} ({g['best_mean']:.6f}) | {', '.join(g['tied'])} | {', '.join(g['selected'])} |"
            )
        lines += [
            "",
            f"Recomputed selection {r['recomputed_selected']} vs recorded {r['recorded_selected']}: "
            f"{'MATCH' if r['selection_matches_record'] else 'MISMATCH'}.",
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--validator", type=Path, required=True)
    parser.add_argument("--sweep", type=Path, action="append", required=True)
    parser.add_argument("--spec", action="append", default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    specs = args.spec or ["-"] * len(args.sweep)
    if len(specs) != len(args.sweep):
        raise ValueError("give --spec once per --sweep (use '-' for the recorded spec)")
    reports = [
        verify_sweep(
            sweep.resolve(),
            None if spec == "-" else Path(spec).resolve(),
            args.validator,
        )
        for sweep, spec in zip(args.sweep, specs, strict=True)
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "sweep_verification.json").write_text(
        json.dumps(reports, indent=2, default=str) + "\n"
    )
    (args.out_dir / "sweep_verification.md").write_text(render_markdown(reports))
    print(render_markdown(reports))


if __name__ == "__main__":
    main()
