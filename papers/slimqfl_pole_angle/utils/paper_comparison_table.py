"""Paper-vs-reproduction table for the README (Phase 6).

Usage (repository root)::

    .venv/bin/python papers/slimqfl_pole_angle/utils/paper_comparison_table.py \
        --summary papers/slimqfl_pole_angle/results/results_summary.json \
        --out papers/slimqfl_pole_angle/results/paper_comparison.md

Reads ``results_summary.json`` (written by ``utils/report_results.py`` from the
sweep metrics) and the digitised paper values in ``report_results.py``, and
writes one row per paper item with the delta (ours minus paper, percentage
points). Agreement labels follow a fixed rule: metric agreement "yes" when
|delta| <= 3 pp (the digitisation uncertainty), else "no". Trend and claim
columns quote the verdicts recorded in LOG.md ("Phase 3 Results and Claim
Verdicts", "Phase 5 Results and Claim Outcomes").
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(PROJECT_DIR),
    str(PROJECT_DIR.parents[1]),
    str(PROJECT_DIR / "utils"),
]

from report_results import PAPER_FIG6, PAPER_FIG7, PAPER_TABLES  # noqa: E402

AGREEMENT_PP = 3.0
FIG6_CLAIMS = {
    "slimqfl": (
        "C1, C2",
        "no: ours flat (-2 pp), paper -23 pp",
        "C1 unresolved, C2 unsupported",
    ),
    "vanilla_qfl": ("C1", "no: ours flat (-2 pp), paper -33 pp", "C1 unresolved"),
    "slimqfl_pole": ("C4", "yes: flat and lowest", "C4 supported"),
    "classical_fl": (
        "C3",
        "partial: lower at -20 dB",
        "C3 unsupported (tuned baseline wins)",
    ),
}
FIG7_CLAIMS = {
    "federated.num_devices": (
        "Fig. 7(a), N",
        "C6",
        "yes: rises with N",
        "C6 trend supported",
    ),
    "training.local_iterations": (
        "Fig. 7(b), L",
        "C7",
        "partial: monotone, no L 5 dip",
        "C7 trend supported",
    ),
    "training.batch_size": (
        "Fig. 7(c), B",
        "C8",
        "yes: no consistent effect",
        "C8 supported",
    ),
}
LABELS = {
    "slimqfl": "SlimQFL",
    "vanilla_qfl": "Vanilla QFL",
    "slimqfl_pole": "SlimQFL-Pole",
    "classical_fl": "Classical FL (ours: MLP 16-3-4)",
}


def row(item, claim, paper, ours_mean, ours_std, trend, support, seeds, comment) -> str:
    """One markdown row; values in percent."""
    delta = 100 * (ours_mean - paper)
    agreement = "yes" if abs(delta) <= AGREEMENT_PP else "no"
    return (
        f"| {item} | {claim} | {100 * paper:.1f} | {100 * ours_mean:.1f} +- {100 * ours_std:.1f} "
        f"| {delta:+.1f} | {agreement} | {trend} | {support} | {seeds} | {comment} |"
    )


def main() -> int:
    """Write the paper comparison table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    lines = [
        "# Paper vs reproduction (last-10-round mean test accuracy, %, mean +- std over seeds 0-4)",
        "",
        f"Metric agreement: |delta| <= {AGREEMENT_PP:.0f} pp (digitisation uncertainty of Figs. 6-7). "
        "Scope: paper-accurate (inferred protocol), simulated, primary protocol (u_whole 8, Algorithm 2, pi*x encoding, lr 0.01).",
        "",
        "| Paper item | Claim tested | Paper value | Reproduced value | Delta (pp) | Metric agreement | Trend agreement | Claim support | Seeds | Comment |",
        "|---|---|---:|---:|---:|---|---|---|---:|---|",
    ]
    for method, (claim, trend, support) in FIG6_CLAIMS.items():
        rows = summary["e1"]["methods"][method]["rows"]
        for noise in (-40.0, -30.0, -20.0):
            stats = rows[str(noise)]
            lines.append(
                row(
                    f"Fig. 6, {LABELS[method]}, {int(noise)} dB",
                    claim,
                    PAPER_FIG6[method][noise],
                    stats["mean"],
                    stats["std"],
                    trend,
                    support,
                    stats["n"],
                    "digitised +-3 pp; thresholds inferred",
                )
            )
    for factor, (item, claim, trend, support) in FIG7_CLAIMS.items():
        for value, paper in PAPER_FIG7[factor].items():
            stats = summary["fig7"][factor][str(value)]
            lines.append(
                row(
                    f"{item} = {value}",
                    claim,
                    paper,
                    stats["mean"],
                    stats["std"],
                    trend,
                    support,
                    stats["n"],
                    "SlimQFL, -20 dB; panels inconsistent in the paper",
                )
            )
    for method, paper_values in PAPER_TABLES.items():
        for noise, paper in paper_values.items():
            stats = summary["e5"][method][str(noise)]
            lines.append(
                row(
                    f"Tables 4-6, {LABELS[method]}, {int(noise)} dB",
                    "C9",
                    paper,
                    stats["mean"],
                    stats["std"],
                    "partial: no channel effect on Pole",
                    "C9 partially supported",
                    stats["n"],
                    "Medical MNIST at 4x4 is separable by brightness",
                )
            )
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
