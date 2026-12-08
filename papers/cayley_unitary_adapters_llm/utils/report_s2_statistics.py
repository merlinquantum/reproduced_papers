"""Write the S2 statistics report (controls, learning-rate sweep, learning curve).

Usage (from the paper folder)::

    python utils/report_s2_statistics.py \
        --controls-sweep-dir outdir/sweep_s2_controls \
        --lr-sweep-dir outdir/sweep_s2_lr_tuning \
        --curve-run-dir outdir/run_20261201-091215 \
        --out-dir results

Writes ``s2_statistics.json`` and ``s2_statistics.md`` into ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from s2_results import (
    PAPER_CONTROLS_BASELINE,
    PAPER_TRAINED_CAYLEY_LAYER9,
    SCOPE_LABEL,
    control_statistics,
    learning_curve_statistics,
    lr_tuning_statistics,
)


def _fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _pct(value: float) -> str:
    return f"{value * 100:+.2f}%"


def render_markdown(report: dict) -> str:
    """Render the report dictionary as a Markdown document."""
    controls = report["controls"]
    lines = [
        "# S2 statistics (single adapted layer, `model.layers.9.mlp.up_proj`)",
        "",
        f"Scope: {SCOPE_LABEL}.",
        "",
        "## Fixed controls (WikiText-2 test word PPL, bfloat16 backbone)",
        "",
        f"Untrained substitute backbone: {_fmt(controls['backbone_test_ppl'])}. "
        f"Paper baseline (ED Table 2): {PAPER_CONTROLS_BASELINE}.",
        "",
        "| control | n | mean | s.d. | 95% CI | vs backbone | t-test p vs backbone | paper | paper vs baseline |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for kind, row in controls["kinds"].items():
        ci = (
            "-"
            if row["ci_low"] is None
            else f"[{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
        )
        p_value = row.get("t_test_vs_backbone_p")
        lines.append(
            f"| {kind} | {row['n']} | {_fmt(row['mean'])} | {_fmt(row['sd'], 2)} | {ci} | "
            f"{_pct(row['relative_change'])} | {'-' if p_value is None else f'{p_value:.3f}'} | "
            f"{row['paper_ppl']} | {_pct(row['paper_relative_change'])} |"
        )
    lr = report["lr_tuning"]
    lines += [
        "",
        "## Learning-rate sweep (WikiText-2 validation word PPL, bfloat16, 20M tokens, 1 seed)",
        "",
        "**Unreliable.** These runs scored WikiText with lm-eval's default bfloat16 log-likelihood "
        "sums, which round each window total to bfloat16 steps (up to 128 nats); the changes below are "
        "smaller than that rounding (LOG.md, 2026-12-02). Run C1 below (float32) answers the same question.",
        "",
        "| method | lr | before | after | change | held-out CE first -> last |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in lr["rows"]:
        lines.append(
            f"| {row['method']} | {row['lr']:g} | {_fmt(row['before'])} | {_fmt(row['after'])} | "
            f"{_pct(row['relative_change'])} | {row['heldout_ce_first']:.6f} -> {row['heldout_ce_last']:.6f} |"
        )
    lines += [
        "",
        f"All 20 changes lie in [{_pct(lr['relative_change_min'])}, {_pct(lr['relative_change_max'])}]; "
        f"s.d. of the 20 post-training values {lr['after_sd_all_runs']:.4f} PPL. "
        "No method separates from the untrained backbone or from another method.",
    ]
    curve = report["learning_curve"]
    low, high = curve["slope_ci95_per_100_steps"]
    lines += [
        "",
        "## Learning curve, run C1 (float32, Cayley 2Q, lr 0.003, WikiText-2 validation)",
        "",
        f"Tokens seen {curve['tokens_seen']:,} over {curve['optimizer_steps']} optimizer steps "
        f"({curve['tokens_per_second']:.0f} tokens/s).",
        "",
        "| step | 0 | "
        + " | ".join(str(p["step"]) for p in curve["curve"])
        + " | final |",
        "|---" * (len(curve["curve"]) + 3) + "|",
        f"| PPL | {_fmt(curve['before'])} | "
        + " | ".join(_fmt(p["ppl"]) for p in curve["curve"])
        + f" | {_fmt(curve['after'])} |",
        "",
        f"- Final vs untrained: {_pct(curve['relative_change'])} "
        f"(pre-registered threshold for a gain: below -0.5%).",
        f"- Least-squares slope over checkpoints: {curve['slope_per_100_steps']:+.5f} PPL per 100 steps, "
        f"95% CI [{low:+.5f}, {high:+.5f}].",
        f"- Held-out training-mix CE drop: {curve['heldout_ce_drop']:.5f} nats.",
        f"- Paper (ED Table 2): trained Cayley on the same site 35.21 -> {PAPER_TRAINED_CAYLEY_LAYER9} "
        f"({_pct(PAPER_TRAINED_CAYLEY_LAYER9 / PAPER_CONTROLS_BASELINE - 1)}).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--controls-sweep-dir", type=Path, required=True)
    parser.add_argument("--lr-sweep-dir", type=Path, required=True)
    parser.add_argument("--curve-run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    report = {
        "scope": SCOPE_LABEL,
        "sources": {
            "controls_sweep_dir": str(args.controls_sweep_dir),
            "lr_sweep_dir": str(args.lr_sweep_dir),
            "curve_run_dir": str(args.curve_run_dir),
        },
        "controls": control_statistics(args.controls_sweep_dir),
        "lr_tuning": lr_tuning_statistics(args.lr_sweep_dir),
        "learning_curve": learning_curve_statistics(args.curve_run_dir),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "s2_statistics.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n"
    )
    (args.out_dir / "s2_statistics.md").write_text(render_markdown(report))
    print(
        f"wrote {args.out_dir / 's2_statistics.json'} and {args.out_dir / 's2_statistics.md'}"
    )


if __name__ == "__main__":
    main()
