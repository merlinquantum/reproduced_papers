"""Compare the MerLin dual-rail adaptation with the gate model and report hardware fields.

Everything is read from structured artifacts: the ``summary.json``, ``sweep_status.json``
and per-run ``metrics.json`` files of a MerLin sweep and of the gate-model sweep with the
same seeds. The script applies the tolerance pre-declared in ``LOG.md`` (Phase 4
Adaptation Plan): a cell preserves the learning behavior if the photonic mean final-epoch
test accuracy lies within ``--tolerance`` of the gate-model mean. It writes
``results/merlin_adaptation_summary.md``.

Usage
-----
``python utils/report_photonic.py --pair <MERLIN_SWEEP_DIR> <GATE_SWEEP_DIR> [--pair ...]
[--diagnostic <SWEEP_DIR> <GATE_SWEEP_DIR> <LABEL_TO_GATE_LABEL>] --tolerance 0.05``
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
LOSS_MATCH = (
    0.005  # a run "reaches the gate loss" if within this of the same seed's loss
)


def _load_runs(sweep_dir: Path) -> dict[tuple[str, int], dict]:
    status = json.loads((sweep_dir / "sweep_status.json").read_text(encoding="utf-8"))
    return {
        (run["label"], run["seed"]): json.loads(
            (sweep_dir / run["metrics_path"]).read_text(encoding="utf-8")
        )
        for run in status["runs"]
        if run["status"] == "COMPLETED"
    }


def _final(runs: list[dict], key: str) -> list[float]:
    return [run["curves"][key][-1] for run in runs]


def _mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), statistics.stdev(values)


def comparison_rows(
    merlin_dir: Path, gate_dir: Path, tolerance: float, label_map: dict[str, str] | None
) -> list[dict]:
    """Compare every candidate of a MerLin sweep with its gate-model counterpart.

    Parameters
    ----------
    merlin_dir : pathlib.Path
        MerLin sweep directory.
    gate_dir : pathlib.Path
        Gate-model sweep directory run on the same seeds.
    tolerance : float
        Allowed difference of the mean final-epoch test accuracy.
    label_map : dict | None
        Maps a MerLin candidate label to the gate-model label; ``None`` keeps labels.

    Returns
    -------
    list of dict
        One record per candidate with means, differences, the tolerance verdict, the
        number of seeds whose final loss matches the gate model's, and the
        hardware-aware fields.
    """
    merlin_runs, gate_runs = _load_runs(merlin_dir), _load_runs(gate_dir)
    labels = sorted({label for label, _ in merlin_runs}, key=lambda s: (len(s), s))
    rows = []
    for label in labels:
        gate_label = label_map.get(label, label) if label_map else label
        seeds = sorted(seed for lab, seed in merlin_runs if lab == label)
        merlin = [merlin_runs[(label, seed)] for seed in seeds]
        gate = [gate_runs[(gate_label, seed)] for seed in seeds]
        merlin_mean, merlin_std = _mean_std(_final(merlin, "test_accuracy"))
        gate_mean, gate_std = _mean_std(_final(gate, "test_accuracy"))
        reaches = [
            m["curves"]["loss"][-1] <= g["curves"]["loss"][-1] + LOSS_MATCH
            for m, g in zip(merlin, gate, strict=True)
        ]
        photonic = merlin[0]["photonic"]
        rows.append(
            {
                "label": label,
                "gate_label": gate_label,
                "layers": merlin[0]["model"]["layers"],
                "seeds": seeds,
                "photonic_mean": merlin_mean,
                "photonic_std": merlin_std,
                "gate_mean": gate_mean,
                "gate_std": gate_std,
                "difference": merlin_mean - gate_mean,
                "within_tolerance": abs(merlin_mean - gate_mean) <= tolerance,
                "seeds_reaching_gate_loss": sum(reaches),
                "parameters": merlin[0]["model"]["parameter_count"],
                "epochs": merlin[0]["training"]["epochs"],
                "wall_seconds_mean": statistics.fmean(
                    run["training"]["wall_seconds"] for run in merlin
                ),
                "success_mean": statistics.fmean(
                    run["photonic"]["test_success_probability"]["mean"]
                    for run in merlin
                ),
                "photonic": photonic,
            }
        )
    return rows


def trend_verdict(rows: list[dict], jump_label: str) -> str:
    """State whether accuracy jumps at the gate model's jump depth.

    Parameters
    ----------
    rows : list of dict
        Output of :func:`comparison_rows` for one rule.
    jump_label : str
        Candidate label at which the gate model's accuracy jumps.

    Returns
    -------
    str
        The jump size, the larger seed standard deviation and the verdict.
    """
    by_label = {row["label"]: row for row in rows}
    previous = by_label[f"L{int(jump_label[1:]) - 1}"]
    jump = by_label[jump_label]
    size = jump["photonic_mean"] - previous["photonic_mean"]
    spread = max(jump["photonic_std"], previous["photonic_std"])
    verdict = "preserved" if size > spread else "NOT preserved"
    return (
        f"jump {previous['label']} to {jump_label}: {size:+.3f} against the larger seed "
        f"standard deviation {spread:.3f}: depth trend {verdict}"
    )


def render(pairs: list[tuple[str, list[dict], str]], tolerance: float) -> str:
    """Render the comparison and hardware-aware tables as Markdown.

    Parameters
    ----------
    pairs : list of tuple
        ``(rule title, rows, trend sentence)`` for every MerLin sweep.
    tolerance : float
        Tolerance used for the verdict column.

    Returns
    -------
    str
        Markdown text.
    """
    lines = [
        "### MerLin dual-rail adaptation versus the gate model (final-epoch test accuracy)",
        "",
        "Adaptation of the paper's model, not the original method; reduced scope "
        "(pure single-qubit inputs, Bloch-sphere rules only); 5 seeds, paired with the "
        f"gate-model sweeps; tolerance for 'preserved' is {tolerance:.2f}. Mean ± sample "
        "standard deviation over seeds.",
        "",
        "| Rule | L | Photons / modes | Params | MerLin | Gate model | Difference | Within tolerance | Seeds at gate loss |",
        "|---|---:|---|---:|---|---|---:|---|---:|",
    ]
    for title, rows, _ in pairs:
        for row in rows:
            lines.append(
                f"| {title} | {row['layers']} | {row['photonic']['photon_number']} / "
                f"{row['photonic']['modes']} | {row['parameters']} | "
                f"{row['photonic_mean']:.3f} ± {row['photonic_std']:.3f} | "
                f"{row['gate_mean']:.3f} ± {row['gate_std']:.3f} | "
                f"{row['difference']:+.3f} | "
                f"{'yes' if row['within_tolerance'] else 'no'} | "
                f"{row['seeds_reaching_gate_loss']}/{len(row['seeds'])} |"
            )
    lines += ["", *[f"- {title}: {trend}" for title, _, trend in pairs]]
    lines += [
        "",
        "### Hardware-aware report (every executed MerLin configuration)",
        "",
        "| Rule | L | Computation space | Detector model | Photons | Modes | Input state | Encoding | Measurement | Postselection | Simulator | Shots | Wall-clock per run | Mean success probability | Seeds |",
        "|---|---:|---|---|---:|---:|---|---|---|---|---|---|---:|---:|---|",
    ]
    for title, rows, _ in pairs:
        for row in rows:
            record = row["photonic"]
            lines.append(
                f"| {title} | {row['layers']} | {record['computation_space']} | "
                f"{record['detector_model']} | {record['photon_number']} | {record['modes']} | "
                f"{record['input_state']} | {record['encoding']} | "
                f"{record['measurement_strategy']} | {record['postselection']} | "
                f"{record['simulator']} | {record['shots']} | "
                f"{row['wall_seconds_mean']:.0f} s ({row['epochs']} epochs) | "
                f"{row['success_mean']:.3f} | {','.join(map(str, row['seeds']))} |"
            )
    lines += [
        "",
        "Simulated only, no hardware execution. Gradients are exact (autograd through the "
        "simulation). Wall-clock is the training time of one run on one CPU thread.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Write ``results/merlin_adaptation_summary.md`` and print it.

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
        "--pair",
        nargs=3,
        action="append",
        required=True,
        metavar=("TITLE", "MERLIN_SWEEP_DIR", "GATE_SWEEP_DIR"),
    )
    parser.add_argument(
        "--jump-label",
        nargs=2,
        action="append",
        required=True,
        metavar=("TITLE", "LABEL"),
    )
    parser.add_argument("--tolerance", type=float, required=True)
    args = parser.parse_args(argv)
    jump_labels = dict(args.jump_label)
    pairs = []
    for title, merlin_dir, gate_dir in args.pair:
        rows = comparison_rows(Path(merlin_dir), Path(gate_dir), args.tolerance, None)
        pairs.append((title, rows, trend_verdict(rows, jump_labels[title])))
    markdown = render(pairs, args.tolerance)
    destination = PROJECT_DIR / "results" / "merlin_adaptation_summary.md"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
