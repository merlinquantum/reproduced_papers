"""Build result tables and paired comparisons from completed sweeps.

Usage (repository root)::

    .venv/bin/python papers/slimqfl_pole_angle/utils/report_results.py \
        --sweeps-dir papers/slimqfl_pole_angle/outdir/sweeps --out papers/slimqfl_pole_angle/results

Reads only ``sweep_status.json`` and the runs' ``metrics.json`` (through
``lib.analysis.load_sweep_runs``). Writes ``results/results_summary.json`` and
``results/results_tables.md``. Every number is computed at full precision from
the structured artifacts; sweeps that are missing or not ``COMPLETED`` are
reported as such.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
sys.path[:0] = [str(PROJECT_DIR), str(REPO_ROOT)]

from lib.analysis import load_sweep_runs, paired_comparison  # noqa: E402
from lib.experiment_logging import configure_logging, write_json  # noqa: E402

logger = logging.getLogger("report")
METRIC = "last10_mean_test_accuracy"
NOISE_LEVELS = (-40.0, -30.0, -20.0)
# Paper values digitised from Fig. 6 at epoch 200 (LOG.md Paper Analysis Notes, +-3 points).
PAPER_FIG6 = {
    "slimqfl": {-40.0: 0.75, -30.0: 0.65, -20.0: 0.52},
    "vanilla_qfl": {-40.0: 0.75, -30.0: 0.55, -20.0: 0.42},
    "slimqfl_pole": {-40.0: 0.42, -30.0: 0.39, -20.0: 0.35},
    "classical_fl": {-40.0: 0.47, -30.0: 0.40, -20.0: 0.43},
}
PAPER_TABLES = {  # Tables 4-6, accuracy
    "slimqfl": {-40.0: 0.9710, -30.0: 0.9720, -20.0: 0.9708},
    "slimqfl_pole": {-40.0: 0.9603, -30.0: 0.9631, -20.0: 0.8701},
    "vanilla_qfl": {-40.0: 0.9705, -30.0: 0.9706, -20.0: 0.9700},
    "classical_fl": {-40.0: 0.9998, -30.0: 0.9997, -20.0: 0.9997},
}
PAPER_FIG7 = {
    "federated.num_devices": {2: 0.52, 5: 0.63, 10: 0.72, 20: 0.82},
    "training.local_iterations": {2: 0.47, 5: 0.42, 10: 0.55, 20: 0.72},
    "training.batch_size": {4: 0.72, 8: 0.80, 16: 0.63, 32: 0.75},
}


def _key(metrics: dict, snapshot: dict) -> tuple:
    channel = snapshot["channel"]
    return (
        metrics["method"],
        channel["kind"],
        float(channel["noise_power_db"]),
        float(channel["u_whole"]),
        snapshot["federated"]["aggregation"],
        snapshot["federated"]["num_devices"],
        snapshot["training"]["local_iterations"],
        snapshot["training"]["batch_size"],
    )


def collect(sweep_dir: Path) -> dict:
    """Group the completed runs of one sweep by setting; values are per-seed dicts."""
    status, records = load_sweep_runs(sweep_dir)
    grouped: dict[tuple, dict] = defaultdict(dict)
    for record in records:
        metrics = record["metrics"]
        key = _key(metrics, record["snapshot"])
        grouped[key][record["seed"]] = metrics
    return {
        "status": status["status"],
        "expected": status["expected_runs"],
        "groups": grouped,
    }


def stats_row(per_seed: dict, name: str = METRIC) -> dict:
    """Mean, sample std and per-seed values of one metric."""
    values = [float(per_seed[seed][name]) for seed in sorted(per_seed)]
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
        "values": values,
    }


def metric_by_seed(per_seed: dict, name: str = METRIC) -> dict[int, float]:
    """Per-seed values of one metric."""
    return {seed: float(metrics[name]) for seed, metrics in per_seed.items()}


def find(
    groups: dict,
    method: str,
    kind: str = "rayleigh",
    noise=None,
    u_whole=8.0,
    aggregation="algorithm2",
    n=10,
    local=10,
    batch=32,
):
    """Return the per-seed dict of one setting (or None)."""
    for key, per_seed in groups.items():
        if key[0] != method or key[1] != kind:
            continue
        if kind == "rayleigh" and key[2] != noise:
            continue
        if key[3:] == (u_whole, aggregation, n, local, batch):
            return per_seed
    return None


def fmt(row: dict | None) -> str:
    """Mean +- std as percent."""
    if row is None:
        return "n/a"
    return f"{100 * row['mean']:.1f} +- {100 * row['std']:.1f}"


def fmt_pair(pair: dict) -> str:
    """Paired difference with CI and tests, in percentage points."""
    return (
        f"{100 * pair['mean_difference']:+.1f} [{100 * pair['ci95_low']:+.1f}, {100 * pair['ci95_high']:+.1f}] "
        f"(t p={pair['t_pvalue']:.3g}, W p={pair['wilcoxon_pvalue']:.3g}, {pair['positive_seeds']}/{pair['n']} > 0)"
    )


def main() -> int:
    """Write the result tables and JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweeps-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure_logging(args.out / "report_results.log")

    sweeps = {}
    skipped: dict[str, str] = {}
    for name in (
        "e1_main",
        "a1_ideal",
        "s1_sensitivity",
        "s2_severe_outage",
        "e1_std_encoding",
        "fig7_scaling",
        "e5_medical",
    ):
        path = args.sweeps_dir / name
        if (path / "sweep_status.json").is_file():
            sweep = collect(path)
            if sweep["status"] != "COMPLETED":
                # Paired statistics need every planned seed; a running or partial
                # sweep is listed but not tabulated.
                skipped[name] = sweep["status"]
                logger.warning(
                    "SWEEP_NOT_COMPLETE | sweep=%s | status=%s", name, sweep["status"]
                )
                continue
            sweeps[name] = sweep
            logger.info(
                "SWEEP_LOADED | sweep=%s | status=%s", name, sweeps[name]["status"]
            )
        else:
            logger.warning("SWEEP_MISSING | sweep=%s", name)
    summary: dict = {
        "metric": METRIC,
        "sweeps": {
            k: {"status": v["status"], "expected": v["expected"]}
            for k, v in sweeps.items()
        },
    }
    lines = [
        f"# SlimQFL reproduction: result tables (metric `{METRIC}`, mean +- sample std over seeds, %)",
        "",
    ]
    for name, info in summary["sweeps"].items():
        lines.append(
            f"- `{name}`: sweep status {info['status']} ({info['expected']} planned runs)"
        )
    for name, status in skipped.items():
        lines.append(
            f"- `{name}`: sweep status {status}; not tabulated until COMPLETED"
        )
    summary["not_tabulated"] = skipped
    lines.append("")

    if "e1_main" in sweeps:
        groups = sweeps["e1_main"]["groups"]
        methods = [
            "slimqfl",
            "vanilla_qfl",
            "slimqfl_pole",
            "classical_fl",
            "classical_slimfl",
            "logistic_fl",
        ]
        e1 = {}
        lines += [
            "## E1 (Fig. 6): mini-MNIST, u_whole 8, Algorithm-2 aggregation",
            "",
            "| Method | "
            + " | ".join(f"{int(n)} dB (paper)" for n in NOISE_LEVELS)
            + " | drop -40 -> -20 |",
            "|---|" + "---:|" * (len(NOISE_LEVELS) + 1),
        ]
        for method in methods:
            cells, rows = [], {}
            for noise in NOISE_LEVELS:
                per_seed = find(groups, method, noise=noise)
                rows[noise] = stats_row(per_seed) if per_seed else None
                paper = PAPER_FIG6.get(method, {}).get(noise)
                cells.append(
                    fmt(rows[noise]) + (f" ({100 * paper:.0f})" if paper else "")
                )
            drop = None
            if find(groups, method, noise=-40.0) and find(groups, method, noise=-20.0):
                drop = paired_comparison(
                    metric_by_seed(find(groups, method, noise=-20.0)),
                    metric_by_seed(find(groups, method, noise=-40.0)),
                )
            e1[method] = {
                "rows": {str(k): v for k, v in rows.items()},
                "drop_m20_minus_m40": drop,
            }
            lines.append(
                f"| {method} | "
                + " | ".join(cells)
                + f" | {fmt_pair(drop) if drop else 'n/a'} |"
            )
        lines += [
            "",
            "Paired differences (percentage points, 95 % t-interval, paired t-test, exact Wilcoxon):",
            "",
        ]
        comparisons = {}
        for noise in NOISE_LEVELS:
            for a, b in [
                ("slimqfl", "vanilla_qfl"),
                ("slimqfl", "classical_fl"),
                ("vanilla_qfl", "classical_fl"),
                ("vanilla_qfl", "logistic_fl"),
                ("classical_slimfl", "classical_fl"),
                ("slimqfl", "slimqfl_pole"),
            ]:
                pa, pb = find(groups, a, noise=noise), find(groups, b, noise=noise)
                if pa and pb:
                    pair = paired_comparison(metric_by_seed(pa), metric_by_seed(pb))
                    comparisons[f"{a} - {b} @ {int(noise)} dB"] = pair
                    lines.append(f"- {a} - {b} @ {int(noise)} dB: {fmt_pair(pair)}")
        # Mechanism rule: compare robustness margins (gap at -20 minus gap at -40) quantum vs classical slimming.
        margins = {}
        for a, b in [("slimqfl", "vanilla_qfl"), ("classical_slimfl", "classical_fl")]:
            if all(find(groups, m, noise=n) for m in (a, b) for n in (-40.0, -20.0)):
                margin = {}
                for seed in metric_by_seed(find(groups, a, noise=-20.0)):
                    margin[seed] = (
                        metric_by_seed(find(groups, a, noise=-20.0))[seed]
                        - metric_by_seed(find(groups, b, noise=-20.0))[seed]
                    ) - (
                        metric_by_seed(find(groups, a, noise=-40.0))[seed]
                        - metric_by_seed(find(groups, b, noise=-40.0))[seed]
                    )
                margins[f"{a} vs {b}"] = margin
        if len(margins) == 2:
            quantum, classical = margins.values()
            pair = paired_comparison(quantum, classical)
            comparisons[
                "robustness margin: (slimqfl-vanilla) - (classical_slimfl-classical_fl), (-20) - (-40)"
            ] = pair
            lines.append(
                f"- robustness-margin difference, quantum slimming minus classical slimming: {fmt_pair(pair)}"
            )
        reception = {}
        for method in methods:
            for noise in NOISE_LEVELS:
                per_seed = find(groups, method, noise=noise)
                if per_seed:
                    reception[f"{method} @ {int(noise)}"] = {
                        "fraction_rounds_updated": float(
                            np.mean(
                                [
                                    m["fraction_rounds_updated"]
                                    for m in per_seed.values()
                                ]
                            )
                        ),
                        "fraction_received": {
                            g: float(
                                np.mean(
                                    [
                                        m["reception_totals"][g]["fraction_received"]
                                        for m in per_seed.values()
                                    ]
                                )
                            )
                            for g in next(iter(per_seed.values()))["reception_totals"]
                        },
                    }
        lines += [
            "",
            "Reception (mean over seeds): fraction of rounds with a global update; fraction of messages received per group.",
            "",
        ]
        for key, value in reception.items():
            lines.append(
                f"- {key}: updated {value['fraction_rounds_updated']:.2f}; received {', '.join(f'{g} {v:.3f}' for g, v in value['fraction_received'].items())}"
            )
        initial = [
            m["initial_test_accuracy"]
            for per_seed in groups.values()
            for m in per_seed.values()
            if m["model_kind"] == "qsnn"
        ]
        lines += [
            "",
            f"Untrained QSNN (seeded init, round 0) test accuracy over all QSNN runs: {100 * np.mean(initial):.1f} +- {100 * np.std(initial, ddof=1):.1f} %",
            "",
        ]
        summary["e1"] = {
            "methods": e1,
            "comparisons": comparisons,
            "reception": reception,
            "untrained_qsnn_mean": float(np.mean(initial)),
        }

    if "a1_ideal" in sweeps:
        groups = sweeps["a1_ideal"]["groups"]
        lines += [
            "## A1: ideal channel (every message received)",
            "",
            "| Method | last-10 mean | final round |",
            "|---|---:|---:|",
        ]
        a1 = {}
        for method in [
            "slimqfl",
            "vanilla_qfl",
            "vanilla_qfl_2l",
            "slimqfl_joint",
            "slimqfl_pole",
            "classical_fl",
            "classical_slimfl",
            "logistic_fl",
        ]:
            per_seed = find(groups, method, kind="ideal")
            if per_seed:
                a1[method] = {
                    "last10": stats_row(per_seed),
                    "final": stats_row(per_seed, "final_test_accuracy"),
                }
                lines.append(
                    f"| {method} | {fmt(a1[method]['last10'])} | {fmt(a1[method]['final'])} |"
                )
        lines.append("")
        comparisons = {}
        for a, b in [
            ("slimqfl", "vanilla_qfl"),
            ("slimqfl", "vanilla_qfl_2l"),
            ("slimqfl", "slimqfl_joint"),
            ("vanilla_qfl_2l", "vanilla_qfl"),
            ("slimqfl", "classical_fl"),
            ("slimqfl", "logistic_fl"),
        ]:
            pa, pb = find(groups, a, kind="ideal"), find(groups, b, kind="ideal")
            if pa and pb:
                comparisons[f"{a} - {b} (ideal)"] = paired_comparison(
                    metric_by_seed(pa), metric_by_seed(pb)
                )
                lines.append(
                    f"- {a} - {b} (ideal): {fmt_pair(comparisons[f'{a} - {b} (ideal)'])}"
                )
        lines.append("")
        summary["a1"] = {"methods": a1, "comparisons": comparisons}

    if "s1_sensitivity" in sweeps:
        groups = sweeps["s1_sensitivity"]["groups"]
        base = sweeps.get("e1_main", {}).get("groups", {})
        lines += [
            "## S1: threshold and aggregation sensitivity",
            "",
            "| Setting | SlimQFL | Vanilla QFL | SlimQFL - Vanilla (paired) |",
            "|---|---:|---:|---|",
        ]
        s1 = {}
        for u_whole in (6.0, 8.0, 10.0):
            for noise in (-30.0, -20.0):
                source = base if u_whole == 8.0 else groups
                ps, pv = (
                    find(source, "slimqfl", noise=noise, u_whole=u_whole),
                    find(source, "vanilla_qfl", noise=noise, u_whole=u_whole),
                )
                if ps and pv:
                    pair = paired_comparison(metric_by_seed(ps), metric_by_seed(pv))
                    s1[f"u{u_whole:g} @ {int(noise)}"] = {
                        "slimqfl": stats_row(ps),
                        "vanilla_qfl": stats_row(pv),
                        "difference": pair,
                    }
                    lines.append(
                        f"| u_whole {u_whole:g}, {int(noise)} dB | {fmt(stats_row(ps))} | {fmt(stats_row(pv))} | {fmt_pair(pair)} |"
                    )
        lines.append("")
        for noise in (-30.0, -20.0):
            pg = find(groups, "slimqfl", noise=noise, aggregation="per_group")
            a2 = find(base, "slimqfl", noise=noise)
            pv = find(base, "vanilla_qfl", noise=noise)
            if pg and a2 and pv:
                s1[f"per_group @ {int(noise)}"] = {
                    "per_group": stats_row(pg),
                    "per_group_minus_algorithm2": paired_comparison(
                        metric_by_seed(pg), metric_by_seed(a2)
                    ),
                    "per_group_minus_vanilla": paired_comparison(
                        metric_by_seed(pg), metric_by_seed(pv)
                    ),
                }
                lines.append(
                    f"- SlimQFL per-group aggregation @ {int(noise)} dB: {fmt(stats_row(pg))}; minus Algorithm 2: {fmt_pair(s1[f'per_group @ {int(noise)}']['per_group_minus_algorithm2'])}; minus Vanilla QFL: {fmt_pair(s1[f'per_group @ {int(noise)}']['per_group_minus_vanilla'])}"
                )
        lines.append("")
        summary["s1"] = s1

    if "s2_severe_outage" in sweeps:
        groups = sweeps["s2_severe_outage"]["groups"]
        e1_groups = sweeps.get("e1_main", {}).get("groups", {})
        lines += [
            "## S2: severe outage at -20 dB (plan amendment, gap diagnosis H2)",
            "",
            "| u_whole | Vanilla QFL | SlimQFL (Algorithm 2) | SlimQFL (per group) "
            "| per group - Vanilla (paired) | Algorithm 2 - Vanilla (paired) |",
            "|---|---:|---:|---:|---|---|",
        ]
        s2 = {}
        for u_whole in (9.0, 9.5, 10.0):
            vanilla = find(groups, "vanilla_qfl", noise=-20.0, u_whole=u_whole)
            slim_a2 = find(groups, "slimqfl", noise=-20.0, u_whole=u_whole)
            slim_pg = find(
                groups, "slimqfl", noise=-20.0, u_whole=u_whole, aggregation="per_group"
            )
            if not (vanilla and slim_a2 and slim_pg):
                continue
            pg_pair = paired_comparison(
                metric_by_seed(slim_pg), metric_by_seed(vanilla)
            )
            a2_pair = paired_comparison(
                metric_by_seed(slim_a2), metric_by_seed(vanilla)
            )
            s2[f"u{u_whole:g}"] = {
                "vanilla_qfl": stats_row(vanilla),
                "slimqfl_algorithm2": stats_row(slim_a2),
                "slimqfl_per_group": stats_row(slim_pg),
                "per_group_minus_vanilla": pg_pair,
                "algorithm2_minus_vanilla": a2_pair,
            }
            lines.append(
                f"| {u_whole:g} | {fmt(stats_row(vanilla))} | {fmt(stats_row(slim_a2))} "
                f"| {fmt(stats_row(slim_pg))} | {fmt_pair(pg_pair)} | {fmt_pair(a2_pair)} |"
            )
        pole = find(e1_groups, "slimqfl_pole", noise=-20.0)
        if pole:
            lines.append(
                f"\nReference: SlimQFL-Pole at -20 dB (E1) {fmt(stats_row(pole))}; "
                "untrained QSNN floor in the E1 section."
            )
        lines.append("")
        summary["s2"] = s2

    if "e1_std_encoding" in sweeps:
        groups = sweeps["e1_std_encoding"]["groups"]
        base = sweeps.get("e1_main", {}).get("groups", {})
        methods = [
            "slimqfl",
            "vanilla_qfl",
            "slimqfl_pole",
            "classical_fl",
            "classical_slimfl",
            "logistic_fl",
        ]
        lines += [
            "## E1 with standardised encoding (plan amendment, gap diagnosis G1)",
            "",
            "`dataset.feature_scaling = mnist_standardise`; otherwise as E1.",
            "",
            "| Method | "
            + " | ".join(f"{int(n)} dB (paper)" for n in NOISE_LEVELS)
            + " | minus unit encoding @ -40 dB (paired) |",
            "|---|" + "---:|" * len(NOISE_LEVELS) + "---|",
        ]
        std_section = {"methods": {}, "comparisons": {}}
        for method in methods:
            cells, rows = [], {}
            for noise in NOISE_LEVELS:
                per_seed = find(groups, method, noise=noise)
                rows[str(noise)] = stats_row(per_seed) if per_seed else None
                paper = PAPER_FIG6.get(method, {}).get(noise)
                cells.append(
                    fmt(rows[str(noise)]) + (f" ({100 * paper:.0f})" if paper else "")
                )
            std_40, unit_40 = (
                find(groups, method, noise=-40.0),
                find(base, method, noise=-40.0),
            )
            encoding_pair = (
                paired_comparison(metric_by_seed(std_40), metric_by_seed(unit_40))
                if std_40 and unit_40
                else None
            )
            std_section["methods"][method] = {
                "rows": rows,
                "minus_unit_m40": encoding_pair,
            }
            lines.append(
                f"| {method} | "
                + " | ".join(cells)
                + f" | {fmt_pair(encoding_pair) if encoding_pair else 'n/a'} |"
            )
        lines.append("")
        pairs = [
            ("slimqfl", "vanilla_qfl"),
            ("slimqfl", "classical_fl"),
            ("vanilla_qfl", "logistic_fl"),
            ("classical_slimfl", "classical_fl"),
        ]
        for noise in NOISE_LEVELS:
            for a, b in pairs:
                pa, pb = find(groups, a, noise=noise), find(groups, b, noise=noise)
                if pa and pb:
                    pair = paired_comparison(metric_by_seed(pa), metric_by_seed(pb))
                    std_section["comparisons"][f"{a} - {b} @ {int(noise)} dB"] = pair
                    lines.append(f"- {a} - {b} @ {int(noise)} dB: {fmt_pair(pair)}")
        vanilla = find(groups, "vanilla_qfl", noise=-20.0, u_whole=9.0)
        slim_a2 = find(groups, "slimqfl", noise=-20.0, u_whole=9.0)
        slim_pg = find(
            groups, "slimqfl", noise=-20.0, u_whole=9.0, aggregation="per_group"
        )
        if vanilla and slim_a2 and slim_pg:
            pg_pair = paired_comparison(
                metric_by_seed(slim_pg), metric_by_seed(vanilla)
            )
            a2_pair = paired_comparison(
                metric_by_seed(slim_a2), metric_by_seed(vanilla)
            )
            std_section["u9_m20"] = {
                "vanilla_qfl": stats_row(vanilla),
                "slimqfl_algorithm2": stats_row(slim_a2),
                "slimqfl_per_group": stats_row(slim_pg),
                "per_group_minus_vanilla": pg_pair,
                "algorithm2_minus_vanilla": a2_pair,
            }
            lines += [
                "",
                f"- u_whole 9, -20 dB: Vanilla {fmt(stats_row(vanilla))}; SlimQFL Algorithm 2 "
                f"{fmt(stats_row(slim_a2))}; SlimQFL per group {fmt(stats_row(slim_pg))}",
                f"- per group - Vanilla: {fmt_pair(pg_pair)}",
                f"- Algorithm 2 - Vanilla: {fmt_pair(a2_pair)}",
            ]
        lines.append("")
        summary["e1_std_encoding"] = std_section

    if "fig7_scaling" in sweeps:
        groups = sweeps["fig7_scaling"]["groups"]
        lines += ["## E2-E4 (Fig. 7): SlimQFL at -20 dB", ""]
        fig7 = {}
        for path, values in PAPER_FIG7.items():
            lines += [f"| {path} | ours | paper (~epoch 200) |", "|---|---:|---:|"]
            fig7[path] = {}
            for value, paper in values.items():
                kwargs = {"n": 10, "local": 10, "batch": 32}
                kwargs[
                    {
                        "federated.num_devices": "n",
                        "training.local_iterations": "local",
                        "training.batch_size": "batch",
                    }[path]
                ] = value
                per_seed = find(groups, "slimqfl", noise=-20.0, **kwargs)
                row = stats_row(per_seed) if per_seed else None
                fig7[path][str(value)] = row
                lines.append(f"| {value} | {fmt(row)} | {100 * paper:.0f} |")
            lines.append("")
        summary["fig7"] = fig7

    if "e5_medical" in sweeps:
        groups = sweeps["e5_medical"]["groups"]
        lines += [
            "## E5 (Tables 4-6): Medical MNIST AbdomenCT vs HeadCT",
            "",
            "| Method | "
            + " | ".join(f"{int(n)} dB (paper)" for n in NOISE_LEVELS)
            + " |",
            "|---|" + "---:|" * len(NOISE_LEVELS),
        ]
        e5 = {}
        for method in ["slimqfl", "slimqfl_pole", "vanilla_qfl", "classical_fl"]:
            cells = []
            e5[method] = {}
            for noise in NOISE_LEVELS:
                per_seed = find(groups, method, noise=noise)
                row = stats_row(per_seed) if per_seed else None
                if per_seed:
                    row["final_macro_f1_mean"] = float(
                        np.mean(
                            [m["final_report"]["macro_f1"] for m in per_seed.values()]
                        )
                    )
                e5[method][str(noise)] = row
                cells.append(f"{fmt(row)} ({100 * PAPER_TABLES[method][noise]:.2f})")
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
        lines.append("")
        summary["e5"] = e5

    write_json(args.out / "results_summary.json", summary)
    (args.out / "results_tables.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    logger.info("ARTIFACT_WRITTEN | path=%s", args.out / "results_tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
