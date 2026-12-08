"""Phase 5 comparison table (Llama adapters + SmolLM2 float32 re-scoring), from run artifacts only.

Applies the frozen rule of LOG.md "Phase 5 Comparison Plan": per run, the relative
change of WikiText-2 word PPL after training vs the same run's untrained value;
single seed per system (no aggregation); two systems are separated only when
their gains differ by more than 0.2 percentage points. Paper-reported values are
listed separately and never mixed into the ranking.

Usage (from the paper folder)::

    python utils/report_comparison.py \\
        --llama cayley_2q=outdir/run_20261203-131612 \\
        --llama lora_r1=outdir/run_<...> --llama diagonal=outdir/run_<...> \\
        --llama unconstrained=outdir/run_<...> \\
        --llama photonic_n2m8=outdir/run_20261204-103510 \\
        --llama photonic_n3m8=outdir/run_20261204-195012 \\
        --rescore-sweep-dir outdir/sweep_s2_lr_tuning_rescore_float32 \\
        --results-dir results

A system whose run directory is missing or not COMPLETED is reported as
``EVIDENCE_MISSING`` (it is never silently dropped). Writes
``phase5_comparison.json``/``.md`` and ``phase5_llama_comparison.png``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from s2_plot_style import (
    SERIES_COLORS,
    TEXT_SECONDARY,
    add_scope_label,
    apply_style,
    save_figure,
)

TIE_POINTS = 0.002  # 0.2 percentage points (frozen in the Phase 5 plan)
SMOLLM2_GAIN = 0.005  # a SmolLM2 adapter "gains" only below -0.5% (Phase 3 threshold)

LLAMA_SYSTEMS = {
    # name: (role, family, provenance note)
    "cayley_2q": ("paper method (reproduced)", "quantum-compatible", "Phase 3 G2 run"),
    "lora_r1": ("fair classical baseline", "classical", "Phase 5"),
    "diagonal": ("fair classical baseline", "classical", "Phase 5"),
    "unconstrained": ("fair classical baseline", "classical", "Phase 5"),
    "photonic_n2m8": ("MerLin adaptation", "photonic (simulated)", "Phase 4"),
    "photonic_n3m8": ("MerLin adaptation", "photonic (simulated)", "Phase 4"),
}
PAPER_LLAMA = {"untrained": 8.877, "cayley_2q": 8.752, "cayley_2q_noisy": 8.759}
SCOPE_LABEL = (
    "preliminary (1 training seed) · partial (10M of 2B tokens) · lr 2.5e-3 for every system (matched AdamW "
    "movement allowance) · photonic rows simulated (MerLin adaptation)"
)


def _timestamp(value: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))


def _finite(value: float, where: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"non-finite metric in {where}")
    return value


def load_llama_run(name: str, run_dir: Path | None) -> dict:
    """Read one Llama system's run; missing or incomplete runs become EVIDENCE_MISSING."""
    role, family, provenance = LLAMA_SYSTEMS[name]
    row = {
        "system": name,
        "role": role,
        "family": family,
        "provenance": provenance,
        "run_dir": str(run_dir) if run_dir else None,
    }
    if run_dir is None or not (run_dir / "run_status.json").exists():
        return {**row, "status": "EVIDENCE_MISSING", "reason": "no run directory"}
    status = json.loads((run_dir / "run_status.json").read_text())
    if status["status"] != "COMPLETED":
        return {
            **row,
            "status": "EVIDENCE_MISSING",
            "reason": f"run status {status['status']}",
        }
    cfg = json.loads((run_dir / "config_snapshot.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    before = _finite(
        metrics["before_training"]["wikitext_test"]["word_perplexity"], str(run_dir)
    )
    after = _finite(
        metrics["after_training"]["wikitext_test"]["word_perplexity"], str(run_dir)
    )
    noisy = {}
    for key in ("emulation", "photonic_evaluation"):
        for variant, result in (metrics.get(key) or {}).items():
            value = _finite(
                result["results"]["wikitext_test"]["word_perplexity"], str(run_dir)
            )
            noisy[variant] = {"ppl": value, "change": value / before - 1.0}
    training = metrics["training"]
    return {
        **row,
        "status": "COMPLETED",
        "adapter_type": cfg["adapter"]["type"],
        "site": cfg["adapter"]["sites"],
        "lr": cfg["training"]["lr"],
        "tokens": training["tokens_seen"],
        "steps": training["optimizer_steps"],
        "seed": cfg["seed"],
        "params": metrics["parameters"]["adapter_trainable"],
        "before": before,
        "after": after,
        "change": after / before - 1.0,
        "noisy": noisy,
        "tokens_per_second": training["tokens_per_second"],
        "train_wall_h": training["wall_clock_seconds"] / 3600,
        "run_wall_h": (
            _timestamp(status["completed_at"]) - _timestamp(status["started_at"])
        ).total_seconds()
        / 3600,
    }


def check_llama_protocol(rows: list[dict]) -> list[str]:
    """Return protocol mismatches among completed Llama runs (must be empty)."""
    done = [r for r in rows if r["status"] == "COMPLETED"]
    problems = []
    for key in ("site", "lr", "tokens", "steps", "seed"):
        values = {json.dumps(r[key]) for r in done}
        if len(values) > 1:
            problems.append(f"{key} differs: {sorted(values)}")
    befores = [r["before"] for r in done]
    if befores and (max(befores) / min(befores) - 1.0) > 1e-4:
        problems.append(f"untrained PPL differs by more than 0.01%: {befores}")
    return problems


def pairwise(rows: list[dict], reference: str) -> list[dict]:
    """Compare every completed system with ``reference`` using the 0.2-point rule."""
    by_name = {r["system"]: r for r in rows if r["status"] == "COMPLETED"}
    if reference not in by_name:
        return []
    ref_gain = -by_name[reference]["change"]
    out = []
    for name, row in by_name.items():
        if name == reference:
            continue
        diff = (
            -row["change"] - ref_gain
        )  # positive: `name` gains more than the reference
        verdict = (
            "no clear separation"
            if abs(diff) <= TIE_POINTS
            else (
                f"{name} outperforms {reference}"
                if diff > 0
                else f"{reference} outperforms {name}"
            )
        )
        out.append(
            {
                "system": name,
                "reference": reference,
                "gain_difference": diff,
                "verdict": verdict,
            }
        )
    return out


def load_rescore(sweep_dir: Path) -> dict:
    """Read the SmolLM2 float32 re-scoring sweep and summarise each candidate and method."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    spec = json.loads((sweep_dir / "spec.json").read_text())
    expected = {c["name"]: c for c in spec["candidates"]}
    rows, problems = [], []
    for entry in status["runs"]:
        run_dir = sweep_dir / entry["run_dir"] if entry.get("run_dir") else None
        if entry["status"] != "COMPLETED" or run_dir is None:
            problems.append(f"{entry['candidate']}: {entry['status']}")
            continue
        metrics = json.loads((run_dir / "metrics.json").read_text())
        before = _finite(
            metrics["before_training"]["wikitext_validation"]["word_perplexity"],
            str(run_dir),
        )
        after = _finite(
            metrics["after_training"]["wikitext_validation"]["word_perplexity"],
            str(run_dir),
        )
        candidate = expected[entry["candidate"]]
        rows.append(
            {
                "candidate": entry["candidate"],
                "method": candidate["method"],
                "lr": candidate["lr"],
                "run_dir": str(run_dir),
                "adapter": metrics["loaded_adapter_state"]["path"],
                "params": metrics["parameters"]["adapter_trainable"],
                "before": before,
                "after": after,
                "change": after / before - 1.0,
            }
        )
    observed = {r["candidate"] for r in rows}
    missing = sorted(set(expected) - observed)
    methods = {}
    for method in sorted({r["method"] for r in rows}):
        members = [r for r in rows if r["method"] == method]
        best = min(members, key=lambda r: r["change"])
        methods[method] = {
            "n": len(members),
            "params": members[0]["params"],
            "best_lr": best["lr"],
            "best_change": best["change"],
            "range": [
                min(r["change"] for r in members),
                max(r["change"] for r in members),
            ],
            "gain_below_threshold": best["change"] < -SMOLLM2_GAIN,
        }
    befores = [r["before"] for r in rows]
    return {
        "expected": len(expected),
        "observed": len(rows),
        "missing": missing,
        "problems": problems,
        "backbone_spread": (max(befores) / min(befores) - 1.0) if befores else None,
        "rows": rows,
        "methods": methods,
        "complete": not missing and not problems,
    }


def _figure(rows: list[dict], directories: list[Path]) -> list[Path]:
    done = [r for r in rows if r["status"] == "COMPLETED"]
    colors = {
        "quantum-compatible": SERIES_COLORS[0],
        "classical": SERIES_COLORS[2],
        "photonic (simulated)": SERIES_COLORS[1],
    }
    apply_style()
    figure, axis = plt.subplots(figsize=(8.5, 4.2))
    labels = [f"{r['system']}\n({r['params']:,} params)" for r in done]
    values = [100 * r["change"] for r in done]
    bars = axis.bar(
        range(len(done)), values, color=[colors[r["family"]] for r in done], width=0.6
    )
    for bar, value in zip(bars, values, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value - 0.03,
            f"{value:+.2f}%",
            ha="center",
            va="top",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
    axis.axhline(0, color=TEXT_SECONDARY, linewidth=1)
    paper_change = 100 * (PAPER_LLAMA["cayley_2q"] / PAPER_LLAMA["untrained"] - 1.0)
    axis.axhline(
        paper_change,
        color=TEXT_SECONDARY,
        linewidth=1,
        linestyle=":",
        label=f"paper-reported Cayley 2Q, 2B tokens ({paper_change:+.2f}%)",
    )
    handles, _ = axis.get_legend_handles_labels()
    handles += [
        Patch(color=color, label=family)
        for family, color in colors.items()
        if any(r["family"] == family for r in done)
    ]
    axis.set_xticks(range(len(done)), labels, fontsize=8)
    axis.set_ylabel("WikiText-2 test word PPL change (%)")
    low = min(values + [paper_change])
    axis.set_ylim(low - 0.25, 0.15)
    axis.set_title(
        "Llama-3.1-8B layer-7 v_proj adapters, identical protocol (local runs)",
        fontsize=10,
    )
    axis.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    add_scope_label(figure, SCOPE_LABEL)
    return save_figure(figure, "phase5_llama_comparison.png", directories)


def render_markdown(report: dict) -> str:
    """Render the comparison report as Markdown."""
    lines = [
        "# Phase 5 comparison",
        "",
        f"Scope (Llama): {SCOPE_LABEL}.",
        "",
        "## Llama-3.1-8B layer-7 v_proj (WikiText-2 test word PPL, float32 sums, window 4,096)",
        "",
        "| system | role | provenance | runs (ok / expected) | params | untrained | after | change | noisy rows | lr | tokens/s | run wall (h) | status |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for r in report["llama"]["rows"]:
        if r["status"] != "COMPLETED":
            lines.append(
                f"| {r['system']} | {r['role']} | {r['provenance']} | 0 / 1 | - | - | - | - | - | - | - | - | EVIDENCE_MISSING ({r['reason']}) |"
            )
            continue
        noisy = (
            "; ".join(f"{k}: {100 * v['change']:+.2f}%" for k, v in r["noisy"].items())
            or "-"
        )
        lines.append(
            f"| {r['system']} | {r['role']} | local, `{r['run_dir']}` | 1 / 1 | {r['params']:,} | {r['before']:.5f} | "
            f"{r['after']:.5f} | {100 * r['change']:+.3f}% | {noisy} | {r['lr']:g} | {r['tokens_per_second']:.0f} | "
            f"{r['run_wall_h']:.2f} | COMPLETED |"
        )
    paper = PAPER_LLAMA
    lines += [
        "",
        f"Paper-reported (not run here; 2B tokens, lr 1e-4): untrained {paper['untrained']}, Cayley 2Q "
        f"{paper['cayley_2q']} ({100 * (paper['cayley_2q'] / paper['untrained'] - 1):+.2f}%), with Heron-r2 hardware "
        f"noise {paper['cayley_2q_noisy']}. No classical adapter is reported in the paper.",
        "",
    ]
    problems = report["llama"]["protocol_problems"]
    lines.append(
        f"Protocol check across completed runs (site, lr, tokens, steps, seed, untrained PPL): "
        f"{'OK' if not problems else problems}."
    )
    lines += [
        "",
        "Pairwise against the reproduced Cayley 2Q (tie band 0.2 points; single seed, so no statistical claim):",
        "",
    ]
    for p in report["llama"]["pairwise_vs_cayley"]:
        lines.append(
            f"- {p['system']}: gain difference {100 * p['gain_difference']:+.2f} points -> {p['verdict']}."
        )
    for ref, comparisons in report["llama"]["pairwise_vs_classical"].items():
        photonic = [c for c in comparisons if c["system"].startswith("photonic")]
        if photonic:
            lines += [
                "",
                f"MerLin adaptation against the classical baseline {ref} (same rule):",
                "",
            ]
            for c in photonic:
                lines.append(
                    f"- {c['system']}: gain difference {100 * c['gain_difference']:+.2f} points -> {c['verdict']}."
                )
    resc = report.get("smollm2_rescore")
    if resc:
        lines += [
            "",
            "## SmolLM2 substitute, layer 9 up_proj: Sweep A adapters re-scored with float32 sums "
            "(WikiText-2 validation, 20M training tokens)",
            "",
            f"Coverage: {resc['observed']} / {resc['expected']} runs; missing {resc['missing'] or 'none'}; "
            f"problems {resc['problems'] or 'none'}; spread of the per-run backbone value "
            f"{100 * resc['backbone_spread']:.4f}%."
            if resc["backbone_spread"] is not None
            else "No runs.",
            "",
            "| method | params | runs | best lr | best change | range over lrs | gain (< -0.5%)? |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        for method, m in resc["methods"].items():
            lines.append(
                f"| {method} | {m['params']:,} | {m['n']} | {m['best_lr']:g} | {100 * m['best_change']:+.3f}% | "
                f"[{100 * m['range'][0]:+.3f}%, {100 * m['range'][1]:+.3f}%] | {m['gain_below_threshold']} |"
            )
        lines += ["", "| candidate | before | after | change |", "|---|---:|---:|---:|"]
        for r in sorted(resc["rows"], key=lambda r: (r["method"], r["lr"])):
            lines.append(
                f"| {r['candidate']} | {r['before']:.4f} | {r['after']:.4f} | {100 * r['change']:+.3f}% |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llama", action="append", default=[], help="name=run_dir")
    parser.add_argument(
        "--dropped",
        action="append",
        default=[],
        help="name=reason for a system removed by a dated plan amendment",
    )
    parser.add_argument("--rescore-sweep-dir", type=Path)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    given = dict(item.split("=", 1) for item in args.llama)
    unknown = set(given) - set(LLAMA_SYSTEMS)
    if unknown:
        raise ValueError(
            f"unknown Llama systems {sorted(unknown)}; expected {sorted(LLAMA_SYSTEMS)}"
        )
    dropped = dict(item.split("=", 1) for item in args.dropped)
    rows = []
    for name in LLAMA_SYSTEMS:
        row = load_llama_run(name, Path(given[name]) if name in given else None)
        if name in dropped and row["status"] == "EVIDENCE_MISSING":
            row["reason"] = f"dropped by amendment: {dropped[name]}"
        rows.append(row)
    report = {
        "scope": SCOPE_LABEL,
        "tie_points": TIE_POINTS,
        "llama": {
            "rows": rows,
            "protocol_problems": check_llama_protocol(rows),
            "pairwise_vs_cayley": pairwise(rows, "cayley_2q"),
            "pairwise_vs_classical": {
                ref: pairwise(rows, ref)
                for ref in ("lora_r1", "diagonal", "unconstrained")
            },
            "paper_reported": PAPER_LLAMA,
        },
    }
    if (
        args.rescore_sweep_dir
        and (args.rescore_sweep_dir / "sweep_status.json").exists()
    ):
        report["smollm2_rescore"] = load_rescore(args.rescore_sweep_dir)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "phase5_comparison.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (args.results_dir / "phase5_comparison.md").write_text(render_markdown(report))
    run_dirs = [
        Path(r["run_dir"])
        for r in rows
        if r["status"] == "COMPLETED" and LLAMA_SYSTEMS[r["system"]][2] == "Phase 5"
    ]
    for path in _figure(rows, [args.results_dir, *run_dirs]):
        print(f"wrote {path}")
    print(render_markdown(report))


if __name__ == "__main__":
    main()
