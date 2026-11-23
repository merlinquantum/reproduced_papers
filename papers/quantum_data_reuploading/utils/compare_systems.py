"""Generate the Phase 5 comparison tables from structured artifacts.

For every task it lines up, at each number of layers L, the reproduced gate model, the
parameter-matched classical control and (where it ran) the MerLin adaptation, next to the
paper's reported value. Everything is read from ``summary.json`` and the per-run
``metrics.json`` of the sweeps; nothing is typed by hand. A sweep that is not a complete
sweep is rejected. The script writes ``results/comparison_summary.md`` and
``results/comparison_summary.json`` and prints the Markdown.

The protocol (metric, aggregation, tie rule) is the one frozen in ``LOG.md`` (Phase 5
Comparison Plan): primary metric ``best_validation`` test accuracy, also the final-epoch
value; mean and sample standard deviation over seeds; two systems are *tied* when their
mean difference is smaller than the larger of their standard deviations.

Usage
-----
``python utils/compare_systems.py --task <TITLE> --gate <DIR> --classical <DIR>
[--merlin <DIR>] [--task ...] [--swap-test <THEORY_RUN_DIR>]
[--probe <PURITY_REGRESSION_SWEEP_DIR>]``
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

SYSTEMS = {
    "gate": (
        "Re-uploading gate model (reproduced)",
        "paper method, reproduced",
        "paper-setting hyperparameters, synthetic data, 5 seeds",
    ),
    "classical": (
        "Classical tanh network, exact features",
        "oracle-feature control",
        "parameter-matched to the gate model, exact classical state description, 5 seeds",
    ),
    "merlin": (
        "MerLin dual-rail adaptation",
        "photonic adaptation",
        "reduced scope: pure single-qubit inputs, exact simulation, 5 seeds",
    ),
}
COMMENSURABILITY = {
    "gate": "COMMENSURABLE (reference)",
    "classical": "PARTIALLY_COMMENSURABLE: same data, metric and protocol; exact-feature "
    "access the quantum model lacks; parameters only approximately matched",
    "merlin": "PARTIALLY_COMMENSURABLE: same data, metric and seeds; reduced scope and "
    "different parameterization",
}


def _load_sweep(directory: Path) -> dict:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if not summary["complete_sweep"]:
        raise ValueError(f"{directory} is not a complete sweep: {summary['problems']}")
    status = json.loads((directory / "sweep_status.json").read_text(encoding="utf-8"))
    wall = {}
    for run in status["runs"]:
        metrics = json.loads(
            (directory / run["metrics_path"]).read_text(encoding="utf-8")
        )
        wall.setdefault(run["label"], []).append(metrics["training"]["wall_seconds"])
    return {"summary": summary, "wall": wall, "directory": directory.name}


def _layers(label: str) -> int:
    return int(label.lstrip("L"))


def _aggregate(candidate: dict, rule: str) -> tuple[float, float]:
    values = candidate[rule]["test_accuracy"]
    return values["mean"], values["std"]


def build_records(task: str, sweeps: dict[str, dict]) -> list[dict]:
    """Collect one record per (system, L) for a task.

    Parameters
    ----------
    task : str
        Task title.
    sweeps : dict
        Maps system key (``gate``, ``classical``, ``merlin``) to a loaded sweep.

    Returns
    -------
    list of dict
        Records with accuracies, parameters, wall-clock, run counts and provenance,
        ordered by L and then system.
    """
    records = []
    depths = sorted(
        {
            _layers(label)
            for sweep in sweeps.values()
            for label in sweep["summary"]["candidates"]
        }
    )
    for depth in depths:
        label = f"L{depth}"
        for key, sweep in sweeps.items():
            candidate = sweep["summary"]["candidates"].get(label)
            if candidate is None:
                continue
            best_mean, best_std = _aggregate(candidate, "best_validation")
            final_mean, final_std = _aggregate(candidate, "final_epoch")
            records.append(
                {
                    "task": task,
                    "layers": depth,
                    "system": key,
                    "name": SYSTEMS[key][0],
                    "role": SYSTEMS[key][1],
                    "provenance": "local run",
                    "scope": SYSTEMS[key][2],
                    "runs": f"{candidate['successful_runs']}/{candidate['expected_runs']}",
                    "best_validation": [best_mean, best_std],
                    "final_epoch": [final_mean, final_std],
                    "parameters": candidate["parameter_count"],
                    "wall_seconds_mean": statistics.fmean(sweep["wall"][label]),
                    "paper_value": candidate.get("paper_test_accuracy"),
                    "commensurability": COMMENSURABILITY[key],
                    "sweep": sweep["directory"],
                }
            )
    return records


def separation(records: list[dict], system: str, reference: str = "gate") -> list[str]:
    """State, per L, whether a system differs from the reference by more than the seed spread.

    Parameters
    ----------
    records : list of dict
        Output of :func:`build_records` for one task.
    system : str
        System compared with the reference.
    reference : str
        Reference system. Default value is ``"gate"``.

    Returns
    -------
    list of str
        One sentence per depth with the difference and the verdict (separated or tied).
    """
    lines = []
    for depth in sorted({r["layers"] for r in records}):
        picked = {r["system"]: r for r in records if r["layers"] == depth}
        if system not in picked or reference not in picked:
            continue
        mean_s, std_s = picked[system]["best_validation"]
        mean_r, std_r = picked[reference]["best_validation"]
        difference = mean_s - mean_r
        verdict = "separated" if abs(difference) > max(std_s, std_r) else "tied"
        lines.append(
            f"L = {depth}: {system} minus {reference} = {difference:+.3f} "
            f"(larger std {max(std_s, std_r):.3f}): {verdict}"
        )
    return lines


def render(
    per_task: dict[str, list[dict]], swap: dict | None, probe: dict | None
) -> str:
    """Render the comparison as Markdown.

    Parameters
    ----------
    per_task : dict
        Maps task title to its records.
    swap : dict | None
        The ``swap_test`` block of a theory-check run, or ``None``.
    probe : dict | None
        The purity-regression sweep summary, or ``None``.

    Returns
    -------
    str
        Markdown text.
    """
    lines = [
        "### Phase 5 comparison (generated by `utils/compare_systems.py`)",
        "",
        "Test accuracy, mean ± sample standard deviation over seeds 0-4; primary rule "
        "`best_validation`, final epoch alongside. Paper-reported values are single runs "
        "taken from the paper, not locally executed. Wall-clock is the training time of "
        "one run (Apple M3 CPU, one thread, exact simulation). Two systems are tied when "
        "their mean difference is smaller than the larger standard deviation.",
        "",
        "| Task | L | System | Role | Provenance | Runs | Best validation | Final epoch | Paper | Params | Wall-clock / run | Status |",
        "|---|---:|---|---|---|---:|---|---|---:|---:|---:|---|",
    ]
    for task, records in per_task.items():
        for r in records:
            paper = "" if r["paper_value"] is None else f"{r['paper_value']:.2f}"
            lines.append(
                f"| {task} | {r['layers']} | {r['name']} | {r['role']} | {r['provenance']} | "
                f"{r['runs']} | {r['best_validation'][0]:.3f} ± {r['best_validation'][1]:.3f} | "
                f"{r['final_epoch'][0]:.3f} ± {r['final_epoch'][1]:.3f} | {paper} | "
                f"{r['parameters']} | {r['wall_seconds_mean']:.1f} s | {r['commensurability'].split(':')[0]} |"
            )
    lines += ["", "Status notes:"]
    for key, text in COMMENSURABILITY.items():
        lines.append(f"- {SYSTEMS[key][0]}: {text}.")
    lines += [
        "",
        "### Differences from the gate model (best validation, tie rule above)",
        "",
    ]
    for task, records in per_task.items():
        for system in ("classical", "merlin"):
            sentences = separation(records, system)
            if sentences:
                lines.append(f"**{task}, {SYSTEMS[system][0]}**")
                lines += [f"- {sentence}" for sentence in sentences]
    if swap is not None and probe is not None:
        lines += [
            "",
            "### Purity at matched copies (Observation 1 control)",
            "",
            "| System | Copies | Qubits | Fit to tr(rho^2): unexplained variance | Provenance |",
            "|---|---:|---:|---|---|",
            f"| Swap-test circuit (global unitary) | {swap['copies']} | {swap['qubits']} | "
            f"{swap['unexplained_variance_fraction']:.3g} (max abs error {swap['max_abs_error']:.2g}) | "
            "exact simulation, theory-check run |",
        ]
        for candidate in probe["candidates"].values():
            lines.append(
                f"| Re-uploading, best of {candidate['successful_runs']} restarts | "
                f"{candidate['layers']} | 2 | "
                f"{candidate['final_unexplained_variance_fraction']['min']:.3g} | "
                "training fit, purity-regression sweep |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write the comparison files and print the Markdown.

    Parameters
    ----------
    argv : list of str | None
        Command-line arguments. Default value is None, which reads ``sys.argv``.

    Returns
    -------
    int
        Zero on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--task",
        nargs="+",
        action="append",
        required=True,
        metavar="TITLE_THEN_DIRS",
        help="TITLE GATE_DIR CLASSICAL_DIR [MERLIN_DIR]",
    )
    parser.add_argument("--swap-test", type=Path)
    parser.add_argument("--probe", type=Path)
    args = parser.parse_args(argv)

    per_task = {}
    for entry in args.task:
        title, gate, classical, *merlin = entry
        sweeps = {
            "gate": _load_sweep(Path(gate)),
            "classical": _load_sweep(Path(classical)),
        }
        if merlin:
            sweeps["merlin"] = _load_sweep(Path(merlin[0]))
        per_task[title] = build_records(title, sweeps)
    swap = None
    if args.swap_test:
        swap = json.loads(
            (args.swap_test / "metrics.json").read_text(encoding="utf-8")
        )["swap_test"]
    probe = None
    if args.probe:
        probe = json.loads((args.probe / "summary.json").read_text(encoding="utf-8"))
    markdown = render(per_task, swap, probe)
    results = PROJECT_DIR / "results"
    results.mkdir(exist_ok=True)
    (results / "comparison_summary.md").write_text(markdown, encoding="utf-8")
    (results / "comparison_summary.json").write_text(
        json.dumps({"records": per_task, "swap_test": swap}, indent=2), encoding="utf-8"
    )
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
