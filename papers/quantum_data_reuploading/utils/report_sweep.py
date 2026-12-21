"""Print and save the result table of a sweep from its ``summary.json``.

Every number comes from the structured metrics aggregated by the sweep
coordinator; nothing is read from logs or typed by hand. The table is written to
``results/<plan name>_summary.md`` and to the sweep directory.

Usage
-----
``python utils/report_sweep.py --sweep-dir <SWEEP_DIR> [--sweep-dir ...]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
RULES = ("final_epoch", "best_validation", "best_test_reference")


def _format(aggregate: dict | None, digits: int = 3) -> str:
    if aggregate is None:
        return "n/a"
    if aggregate["std"] is None:
        return f"{aggregate['mean']:.{digits}f} (n=1)"
    return f"{aggregate['mean']:.{digits}f} ± {aggregate['std']:.{digits}f}"


def _classification_rows(summary: dict) -> list[str]:
    header = (
        "| Candidate | Runs | Params | Final epoch | Best validation (primary) "
        "| Best test (reference rule, leaky) | Paper |"
    )
    rows = [header, "|---|---:|---:|---|---|---|---:|"]
    for label, record in summary["candidates"].items():
        paper = record["paper_test_accuracy"]
        rows.append(
            "| {label} | {ok}/{expected} | {params} | {final} | {valid} | {ref} | {paper} |".format(
                label=label,
                ok=record["successful_runs"],
                expected=record["expected_runs"],
                params=record.get("parameter_count", "n/a"),
                final=_format(record["final_epoch"]["test_accuracy"]),
                valid=_format(record["best_validation"]["test_accuracy"]),
                ref=_format(record["best_test_reference"]["test_accuracy"]),
                paper="n/a" if paper is None else f"{paper:.2f}",
            )
        )
    return rows


def _regression_rows(summary: dict) -> list[str]:
    first = next(iter(summary["candidates"].values()))
    has_ceiling = "polynomial_least_squares_mse" in first
    has_variance = "final_unexplained_variance_fraction" in first
    columns = ["Candidate", "Runs", "Layers", "Final MSE", "Best-epoch MSE"]
    if has_ceiling:
        columns.append("Degree-L least-squares MSE")
    if has_variance:
        columns += ["Lowest final MSE", "Unexplained variance (final)"]
    rows = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for label, record in summary["candidates"].items():
        cells = [
            label,
            f"{record['successful_runs']}/{record['expected_runs']}",
            str(record["layers"]),
            _format(record["final_mse"], 6),
            _format(record["best_mse"], 6),
        ]
        if has_ceiling:
            cells.append(_format(record["polynomial_least_squares_mse"], 6))
        if has_variance:
            cells.append(f"{record['final_mse']['min']:.3e}")
            cells.append(_format(record["final_unexplained_variance_fraction"], 4))
        rows.append("| " + " | ".join(cells) + " |")
    return rows


def render(summary: dict) -> str:
    """Render a sweep summary as Markdown.

    Parameters
    ----------
    summary : dict
        Parsed ``summary.json``.

    Returns
    -------
    str
        Markdown with the coverage line, the result table and any problems.
    """
    first = next(iter(summary["candidates"].values()))
    classification = "best_validation" in first
    lines = [
        f"### {summary['plan_name']}",
        "",
        summary["description"],
        "",
        f"Coverage: **{summary['coverage']}** ({summary['successful_runs']} of "
        f"{summary['expected_runs']} planned runs). Values are mean ± sample standard "
        "deviation over seeds; "
        + (
            "accuracy is on the test split under each epoch-selection rule."
            if classification
            else "MSE is on the training grid."
        ),
        "",
        *(
            _classification_rows(summary)
            if classification
            else _regression_rows(summary)
        ),
    ]
    if summary["problems"]:
        lines += ["", "Problems:", *[f"- {problem}" for problem in summary["problems"]]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write the Markdown table for each sweep directory and print it.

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
    parser.add_argument("--sweep-dir", type=Path, action="append", required=True)
    args = parser.parse_args(argv)
    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    for sweep_dir in args.sweep_dir:
        summary = json.loads((sweep_dir / "summary.json").read_text(encoding="utf-8"))
        markdown = render(summary)
        (sweep_dir / "summary.md").write_text(markdown, encoding="utf-8")
        (results_dir / f"{summary['plan_name']}_summary.md").write_text(
            markdown, encoding="utf-8"
        )
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
