"""Hardware-aware report of the Phase 4 MerLin photonic adapter runs (adaptation, not the paper).

Reads only run artifacts (``config_snapshot.json``, ``metrics.json``,
``run_status.json``) of the Cayley reference run and the photonic runs, and
writes ``phase4_photonic_results.json``/``.md`` plus ``phase4_photonic_gains.png``
into ``--results-dir`` (the figure is also copied into every photonic run dir).

Usage (from the paper folder)::

    python utils/report_photonic_results.py \\
        --reference-run outdir/run_20261203-131612 \\
        --photonic-run outdir/run_20261204-103510 --photonic-run outdir/run_20261204-195012 \\
        --results-dir results
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from s2_plot_style import (
    SERIES_COLORS,
    TEXT_SECONDARY,
    add_scope_label,
    apply_style,
    save_figure,
)

SCOPE_LABEL = (
    "Phase 4 MerLin adaptation · simulated (no QPU) · ideal amplitude-encoded state preparation · "
    "reduced budget (10M tokens) · 1 training seed · lr 2.5e-3 (diagnostic)"
)
# Pre-registered in LOG.md "Phase 4 Adaptation Plan".
PRESERVE_GAIN = 0.005
COMPARABLE_POINTS = 0.003
SCALING_TIE_POINTS = 0.002
NOT_PRESERVED_GAIN = 0.002


def _timestamp(value: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))


def _load(run_dir: Path) -> dict:
    cfg = json.loads((run_dir / "config_snapshot.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    status = json.loads((run_dir / "run_status.json").read_text())
    if status["status"] != "COMPLETED":
        raise ValueError(f"{run_dir} is not COMPLETED: {status['status']}")
    before = metrics["before_training"]["wikitext_test"]["word_perplexity"]
    after = metrics["after_training"]["wikitext_test"]["word_perplexity"]
    rows = {"exact (analytic)": after}
    for key in ("emulation", "photonic_evaluation"):
        for name, row in (metrics.get(key) or {}).items():
            rows[name] = row["results"]["wikitext_test"]["word_perplexity"]
    for value in [before, *rows.values()]:
        if not math.isfinite(value):
            raise ValueError(f"non-finite PPL in {run_dir}")
    wall = (
        _timestamp(status["completed_at"]) - _timestamp(status["started_at"])
    ).total_seconds()
    return {
        "run_dir": str(run_dir),
        "cfg": cfg,
        "metrics": metrics,
        "status": status,
        "before": before,
        "rows": rows,
        "changes": {name: value / before - 1.0 for name, value in rows.items()},
        "run_wall_clock_s": wall,
    }


def _hardware_fields(run: dict) -> dict:
    cfg = run["cfg"]
    groups = cfg["adapter"]["photonic_blocks"]
    blocks = ", ".join(
        f"{g['count']} x ({g['n_photons']} photons, {g['n_modes']} modes, "
        f"{math.comb(g['n_modes'] + g['n_photons'] - 1, g['n_photons'])}-dim)"
        for g in groups
    )
    variants = cfg["evaluation"]["photonic_variants"]
    return {
        "configuration": cfg["experiment"]["id"],
        "computation_space": "FOCK (ComputationSpace.FOCK)",
        "detector_model": "photon-number-resolving (PNR), ideal efficiency",
        "photon_number": sorted({g["n_photons"] for g in groups}, reverse=True),
        "modes": sorted({g["n_modes"] for g in groups}, reverse=True),
        "block_layout": blocks,
        "input_state": "ideal amplitude-encoded n-photon superposition x_n/||x_n|| over the Fock basis (per block)",
        "encoding": "amplitude encoding of each activation block (MerLin complex amplitude input, cookbook Pattern C form 2)",
        "measurement_strategy": "MeasurementStrategy.probs(computation_space=FOCK): all Fock outcomes, then y = sqrt(p) sgn(x) ||x|| (eq. 5)",
        "postselection": "none (lossless simulation; on hardware, n-photon coincidences)",
        "simulator_or_qpu": "MerLin 0.4.2 / Perceval 1.3.1 simulator on CUDA (NVIDIA L4); no QPU",
        "gradients": "exact (autograd through the analytic MerLin simulation)",
        "shots": {
            "training and exact row": 0,
            **{v["name"]: v["shots"] for v in variants},
        },
        "phase_imprecision_rad": {v["name"]: v["phase_imprecision"] for v in variants},
        "seeds": {
            "training": cfg["seed"],
            "data": cfg["data"]["seed"],
            **{f"{v['name']} (shots: seed + block index)": v["seed"] for v in variants},
        },
        "trainable_phases": run["metrics"]["parameters"]["adapter_trainable"],
        "tokens_per_second": run["metrics"]["training"]["tokens_per_second"],
        "training_wall_clock_h": run["metrics"]["training"]["wall_clock_seconds"]
        / 3600,
        "run_wall_clock_h": run["run_wall_clock_s"] / 3600,
    }


def _readings(reference: dict, photonic: list[dict]) -> dict:
    reference_gain = -reference["changes"]["exact (analytic)"]
    readings = {}
    for run in photonic:
        gain = -run["changes"]["exact (analytic)"]
        if gain >= PRESERVE_GAIN:
            verdict = "preserves the original behaviour"
        elif gain < NOT_PRESERVED_GAIN:
            verdict = "does not preserve"
        else:
            verdict = "between the pre-registered bands (partial)"
        noisy = [k for k in run["changes"] if k != "exact (analytic)"]
        readings[run["cfg"]["experiment"]["id"]] = {
            "gain": gain,
            "verdict": verdict,
            "comparable_to_cayley": abs(gain - reference_gain) <= COMPARABLE_POINTS,
            "points_from_cayley": gain - reference_gain,
            "noise_rows_keep_gain": {k: -run["changes"][k] >= gain / 2 for k in noisy},
        }
    if len(photonic) == 2:
        first, second = (-run["changes"]["exact (analytic)"] for run in photonic)
        readings["scaling_second_minus_first_points"] = second - first
        readings["scaling_reading"] = (
            "tie" if abs(second - first) <= SCALING_TIE_POINTS else "difference"
        )
    readings["reference_gain"] = reference_gain
    return readings


def _figure(
    reference: dict, photonic: list[dict], directories: list[Path]
) -> list[Path]:
    labels = ["Cayley 2Q\n(6,144 params)"] + [
        f"{_hardware_fields(r)['photon_number'][0]} photons, 8 modes\n"
        f"({r['metrics']['parameters']['adapter_trainable']:,} phases)"
        for r in photonic
    ]
    exact = [reference["changes"]["exact (analytic)"]] + [
        r["changes"]["exact (analytic)"] for r in photonic
    ]
    noisy = [reference["changes"]["heron_r2_noise_8192"]] + [
        r["changes"]["phase_noise_0p01_shots_8192"] for r in photonic
    ]
    apply_style()
    figure, axis = plt.subplots(figsize=(7.5, 4))
    width = 0.36
    positions = range(len(labels))
    for offset, values, color, name in (
        (-width / 2, exact, SERIES_COLORS[0], "noiseless (exact probabilities)"),
        (
            width / 2,
            noisy,
            SERIES_COLORS[1],
            "noisy + 8,192 shots (qubit: Heron r2; photonic: 0.01 rad phases)",
        ),
    ):
        bars = axis.bar(
            [p + offset for p in positions],
            [100 * v for v in values],
            width=width - 0.02,
            color=color,
            label=name,
        )
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                100 * value - 0.03,
                f"{100 * value:+.2f}%",
                ha="center",
                va="top",
                fontsize=8,
                color=TEXT_SECONDARY,
            )
    axis.axhline(0, color=TEXT_SECONDARY, linewidth=1)
    axis.axhline(
        -100 * PRESERVE_GAIN,
        color=TEXT_SECONDARY,
        linewidth=1,
        linestyle="--",
        label="pre-registered preservation bar (-0.5%)",
    )
    axis.set_xticks(list(positions), labels)
    axis.set_ylabel("WikiText-2 test word PPL change (%)")
    axis.set_ylim(-1.4, 0.15)
    axis.set_title(
        "Llama-3.1-8B layer-7 v_proj adapters, same protocol (10M tokens, lr 2.5e-3)",
        fontsize=10,
    )
    axis.legend(frameon=False, fontsize=8, loc="lower left")
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    add_scope_label(figure, SCOPE_LABEL)
    return save_figure(figure, "phase4_photonic_gains.png", directories)


def render_markdown(report: dict) -> str:
    """Render the report dictionary as Markdown."""
    reference = report["reference"]
    lines = [
        "# Phase 4 MerLin photonic adapter results (adaptation, not the paper's method)",
        "",
        f"Scope: {SCOPE_LABEL}.",
        "",
        "## WikiText-2 test word PPL (full test set, float32 sums, window 4,096)",
        "",
        "| adapter | run | trainable params | untrained | after training | noisy / sampled rows |",
        "|---|---|---:|---:|---:|---|",
    ]
    for run in [reference, *report["photonic"]]:
        rows = "; ".join(
            f"{name}: {value:.5f} ({100 * run['changes'][name]:+.2f}%)"
            for name, value in run["rows"].items()
            if name != "exact (analytic)"
        )
        lines.append(
            f"| {run['cfg']['experiment']['id']} | `{run['run_dir']}` | "
            f"{run['metrics']['parameters']['adapter_trainable']:,} | {run['before']:.5f} | "
            f"{run['rows']['exact (analytic)']:.5f} ({100 * run['changes']['exact (analytic)']:+.2f}%) | {rows} |"
        )
    lines += ["", "## Hardware-aware fields", ""]
    fields = [_hardware_fields(run) for run in report["photonic"]]
    keys = list(fields[0])
    lines.append("| field | " + " | ".join(f["configuration"] for f in fields) + " |")
    lines.append("|---" * (len(fields) + 1) + "|")
    for key in keys[1:]:
        cells = []
        for f in fields:
            value = f[key]
            cells.append(f"{value:.2f}" if isinstance(value, float) else str(value))
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    readings = report["readings"]
    lines += ["", "## Pre-registered readings (LOG.md Phase 4 Adaptation Plan)", ""]
    lines.append(
        f"- Reference gain (Cayley 2Q, same protocol): {100 * readings['reference_gain']:.2f}%."
    )
    for name, r in readings.items():
        if not isinstance(r, dict):
            continue
        lines.append(
            f"- {name}: gain {100 * r['gain']:.2f}% -> {r['verdict']}; comparable to Cayley "
            f"(within 0.3 points): {r['comparable_to_cayley']} ({100 * r['points_from_cayley']:+.2f} points); "
            f"noise rows keep at least half the gain: {r['noise_rows_keep_gain']}."
        )
    if "scaling_reading" in readings:
        lines.append(
            f"- Scaling (second photonic run minus first): {100 * readings['scaling_second_minus_first_points']:+.2f} "
            f"points -> {readings['scaling_reading']} (tie band 0.2 points; one seed each, no statistical claim)."
        )
    lines.append("")
    lines.append("Figure: `phase4_photonic_gains.png`.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--photonic-run", type=Path, action="append", required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    reference = _load(args.reference_run)
    photonic = [_load(path) for path in args.photonic_run]
    report = {
        "scope": SCOPE_LABEL,
        "reference": reference,
        "photonic": photonic,
        "hardware_fields": [_hardware_fields(run) for run in photonic],
        "readings": _readings(reference, photonic),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    serialisable = {
        "scope": report["scope"],
        "reference": {
            k: reference[k] for k in ("run_dir", "before", "rows", "changes")
        },
        "photonic": [
            {
                k: run[k]
                for k in ("run_dir", "before", "rows", "changes", "run_wall_clock_s")
            }
            for run in photonic
        ],
        "hardware_fields": report["hardware_fields"],
        "readings": report["readings"],
    }
    (args.results_dir / "phase4_photonic_results.json").write_text(
        json.dumps(serialisable, indent=2) + "\n"
    )
    (args.results_dir / "phase4_photonic_results.md").write_text(
        render_markdown(report)
    )
    for path in _figure(reference, photonic, [args.results_dir, *args.photonic_run]):
        print(f"wrote {path}")
    print(f"wrote {args.results_dir / 'phase4_photonic_results.md'}")


if __name__ == "__main__":
    main()
