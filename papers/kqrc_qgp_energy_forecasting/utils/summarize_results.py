"""Summarize completed runs with the predeclared paired decision rules.

Usage (from the paper folder)::

    python utils/summarize_results.py --run-dir outdir/run_A [--run-dir outdir/run_B:_per_series] \
        --name e3_kqrc_benchmark

``DIR:suffix`` appends ``suffix`` to every model name of that run so that a variant run
(for example the per-series KQRC-RM readout) can be compared with the baselines of the
main run. All runs given together must be of the same experiment. The summary is written
to ``results/<name>_summary.json`` and printed as Markdown.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER_DIR))
sys.path.insert(0, str(PAPER_DIR.parents[1]))  # repository root, for runtime_lib

from lib import analysis  # noqa: E402

# Paper-reported values (simulator unless stated), for side-by-side reporting only.
PAPER_VALUES = {
    "kqrc_benchmark": {
        "triplet B MAE: KQRC-RM sim / hw / ESN-KRR / naive (Sec. IV, Fig. 7a)": [
            0.10,
            0.34,
            0.16,
            0.36,
        ],
        "triplet B KQRC-RM improvement vs ESN-KRR": 0.3692,
        "triplet A per-customer sim MAE (Fig. 4)": [0.052, 0.071, 0.120],
    },
    "qgp_groups": {
        "group A MAE: QGP sim / hw / classical MO-GP / naive (Sec. IV, Fig. 7b)": [
            0.16,
            0.24,
            0.41,
            0.28,
        ],
        "group A QGP improvement vs MO-GP (sim)": 0.6201,
        "average MSE sim, groups A / B / C (Fig. 6)": [0.023, 0.079, 0.042],
    },
    "qgp_utility": {
        "hardware tier shares low / medium / high (Table I)": [0.49, 0.31, 0.20],
    },
    "kqrc_scaling": {
        "relative error: 0.74 at 2 qubits -> about 0.26-0.30 from about 8 qubits (Fig. 10)": None
    },
    "pkqrc_scaling": {
        "MerLin adaptation (no paper value); compare with the qubit reservoir E4 trend": None
    },
    "kernel_diagnostics": {
        "g_CQ about 17 -> 36 over sqrt(N) 30 -> 65 (Fig. 3a); kappa_Q < kappa_RBF, kappa_RQ": None
    },
}


def _load(spec: str) -> tuple[dict, list, dict]:
    # The suffix must start with "_" so a Windows drive letter ("C:/...") is not split off.
    path, sep, suffix = spec.rpartition(":")
    if not sep or not suffix.startswith("_"):
        path, suffix = spec, ""
    run_dir = Path(path)
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "COMPLETED":
        raise SystemExit(f"{run_dir} is {status['status']}, not COMPLETED")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    records = json.loads((run_dir / "records.json").read_text(encoding="utf-8"))
    if suffix:
        for row in records:
            row["model"] = row["model"] + suffix
    for row in records:
        for key in ("mae", "mse", "relative_error"):
            if key in row and not math.isfinite(row[key]):
                raise SystemExit(f"non-finite {key} in {run_dir}")
    source = {
        "run_dir": run_dir.as_posix(),
        "suffix": suffix,
        "run_id": status["run_id"],
        "code": status["code"],
        "dataset_fingerprint": status["dataset"]["fingerprint"],
        "seed": status["seed"],
        "device": status["device"],
        "wall_clock_seconds": metrics["wall_clock_seconds"],
    }
    return metrics, records, source


def _models(records: list) -> list:
    return list(dict.fromkeys(r["model"] for r in records))


def _comparisons(records, unit_keys, focus_models, scope_key, scopes):
    out = {}
    models = _models(records)
    for scope in scopes:
        filters = {} if scope == "all" else {scope_key: scope}
        errors = {
            m: analysis.unit_errors(records, m, unit_keys, **filters) for m in models
        }
        errors = {m: e for m, e in errors.items() if e}
        block = {
            "models": {m: analysis.model_summary(e) for m, e in errors.items()},
            "mse": {
                m: analysis.model_summary(
                    analysis.unit_errors(records, m, unit_keys, "mse", **filters)
                )
                for m in errors
            },
            "per_horizon_mae": {
                m: analysis.per_horizon_mae(records, m, **filters) for m in errors
            },
            "paired": {},
        }
        for focus in focus_models:
            if focus not in errors:
                continue
            for other in errors:
                if other != focus:
                    block["paired"][f"{focus} vs {other}"] = analysis.paired_comparison(
                        errors[focus], errors[other]
                    )
        out[scope] = block
    return out


def _seed_level(records, scope_key):
    """Mean MAE per model seed (over all units of a scope) and mean +- SD across seeds."""
    out = {}
    for model in _models(records):
        seeds = sorted(
            {r["model_seed"] for r in records if r["model"] == model},
            key=lambda s: -1 if s is None else s,
        )
        if seeds == [None]:
            continue
        scopes = sorted({r[scope_key] for r in records if r["model"] == model})
        block = {}
        for scope in [*scopes, "all"]:
            per_seed = [
                float(
                    np.mean(
                        [
                            r["mae"]
                            for r in records
                            if r["model"] == model
                            and r["model_seed"] == s
                            and (scope == "all" or r[scope_key] == scope)
                        ]
                    )
                )
                for s in seeds
            ]
            block[scope] = {
                "per_seed_mean_mae": dict(zip(map(str, seeds), per_seed, strict=True)),
                "mean": float(np.mean(per_seed)),
                "sd_across_seeds": float(np.std(per_seed, ddof=1))
                if len(per_seed) > 1
                else None,
            }
        out[model] = block
    return out


def summarize_benchmark(records, experiment):
    unit_keys = analysis.UNIT_KEYS[experiment]
    scope_key = "triplet" if experiment == "kqrc_benchmark" else "group"
    scopes = sorted({r[scope_key] for r in records})
    if len(scopes) > 1:
        scopes.append("all")
    focus = [
        m for m in _models(records) if m.startswith(("kqrc_rm", "pkqrc", "qgp", "pqgp"))
    ]
    summary = {
        "comparisons": _comparisons(records, unit_keys, focus, scope_key, scopes),
        "seed_level": _seed_level(records, scope_key),
    }
    if experiment in ("qgp_groups", "qgp_utility"):
        summary["qgp_fits"] = {}
        for model in [m for m in _models(records) if m.startswith(("qgp", "pqgp"))]:
            qgp_info = [r["info"] for r in records if r["model"] == model and r["info"]]
            histories = np.array([i["nll_history"] for i in qgp_info])
            final = histories[:, -1:]
            span = histories[:, :1] - final
            # first iteration whose NLL is within 1% of the total decrease from the end value
            reached = np.argmax(histories - final <= 0.01 * np.abs(span), axis=1) + 1
            summary["qgp_fits"][model] = {
                "n_fits": len(qgp_info),
                "theta_grad_max_abs_max": float(
                    max(i["theta_grad_max_abs"] for i in qgp_info)
                ),
                "iterations_to_99pct_nll_decrease_median": float(np.median(reached)),
                "selected_lr_counts": {
                    str(lr): int(sum(i["lr"] == lr for i in qgp_info))
                    for lr in sorted({i["lr"] for i in qgp_info})
                },
            }
    return summary


def summarize_scaling(records):
    seeds_avg = {}
    for r in records:
        seeds_avg.setdefault((r["n_qubits"], r["coupling"], r["window"]), []).append(
            r["relative_error"]
        )
    unit = {k: float(np.mean(v)) for k, v in seeds_avg.items()}
    n_list = sorted({k[0] for k in unit})
    couplings = sorted({k[1] for k in unit})
    table = {}
    for n in n_list:
        row = {}
        for c in couplings:
            vals = np.array([v for k, v in unit.items() if k[0] == n and k[1] == c])
            row[c] = {
                "mean_relative_error": float(vals.mean()),
                "se": float(vals.std(ddof=1) / math.sqrt(len(vals))),
                "n_windows": len(vals),
            }
        if {"chain", "none"} <= set(couplings):
            a = {k[2]: v for k, v in unit.items() if k[0] == n and k[1] == "chain"}
            b = {k[2]: v for k, v in unit.items() if k[0] == n and k[1] == "none"}
            row["chain vs none"] = analysis.paired_comparison(a, b)
        table[str(n)] = row
    return {"by_n_qubits": table}


def summarize_utility(records, metrics):
    summary = summarize_benchmark(records, "qgp_utility")
    summary["tiers"] = metrics["tiers"]
    return summary


def summarize_diagnostics(records):
    n_list = sorted({r["N"] for r in records})
    keys = [k for k in records[0] if k.startswith(("g_CQ", "kappa"))]
    by_n = {}
    for n in n_list:
        rows = [r for r in records if r["N"] == n]
        by_n[str(n)] = {
            k: {
                "mean": float(np.mean([r[k] for r in rows])),
                "se": float(
                    np.std([r[k] for r in rows], ddof=1) / math.sqrt(len(rows))
                ),
            }
            for k in keys
        }
    trends = {}
    sqrt_n = np.sqrt([r["N"] for r in records])
    for k in keys:
        if k.startswith("g_CQ"):
            y = np.array([r[k] for r in records])
            slope, intercept = np.polyfit(sqrt_n, y, 1)
            trends[k] = {
                "slope_vs_sqrtN": float(slope),
                "intercept": float(intercept),
                "pearson_r": float(np.corrcoef(sqrt_n, y)[0, 1]),
            }
    kappa_q = np.array([r["kappa_Q"] for r in records])
    kappa_order = {}
    for k in keys:
        if k.startswith("kappa_") and k != "kappa_Q":
            other = np.array([r[k] for r in records])
            kappa_order[f"kappa_Q < {k}"] = {
                "fraction_of_draws": float(np.mean(kappa_q < other)),
                "n_draws": len(other),
            }
    return {"by_N": by_n, "g_trends": trends, "kappa_order": kappa_order}


def _markdown(name, experiment, summary) -> str:
    lines = [f"## {name} ({experiment})"]
    if "comparisons" in summary:
        for scope, block in summary["comparisons"].items():
            lines.append(f"\n### scope = {scope}")
            lines.append("| model | mean MAE (kWh) | SE | mean MSE | units |")
            lines.append("|---|---:|---:|---:|---:|")
            for m, s in block["models"].items():
                lines.append(
                    f"| {m} | {s['mean']:.4f} | {s['se']:.4f} | {block['mse'][m]['mean']:.4f} | {s['n_units']} |"
                )
            lines.append(
                "\n| comparison (a vs b) | diff a-b | SE | 2SE verdict | improvement 1-a/b [95% CI] |"
            )
            lines.append("|---|---:|---:|---|---|")
            for label, p in block["paired"].items():
                lo, hi = p["improvement_ci95"]
                lines.append(
                    f"| {label} | {p['mean_diff']:+.4f} | {p['se_diff']:.4f} | {p['verdict_2se']} "
                    f"| {p['improvement']:+.1%} [{lo:+.1%}, {hi:+.1%}] |"
                )
    if "by_n_qubits" in summary:
        lines.append(
            "| n_qubits | chain rel. err (SE) | none rel. err (SE) | chain - none (SE) | verdict |"
        )
        lines.append("|---:|---|---|---|---|")
        for n, row in summary["by_n_qubits"].items():
            p = row["chain vs none"]
            lines.append(
                f"| {n} | {row['chain']['mean_relative_error']:.4f} ({row['chain']['se']:.4f}) "
                f"| {row['none']['mean_relative_error']:.4f} ({row['none']['se']:.4f}) "
                f"| {p['mean_diff']:+.4f} ({p['se_diff']:.4f}) | {p['verdict_2se']} |"
            )
    if "by_N" in summary:
        keys = list(next(iter(summary["by_N"].values())))
        lines.append("| N | " + " | ".join(keys) + " |")
        lines.append("|---:|" + "---:|" * len(keys))
        for n, row in summary["by_N"].items():
            lines.append(
                f"| {n} | " + " | ".join(f"{row[k]['mean']:.3g}" for k in keys) + " |"
            )
        lines.append(f"\ng trends: {json.dumps(summary['g_trends'], indent=1)}")
        lines.append(f"\nkappa order: {json.dumps(summary['kappa_order'], indent=1)}")
    if "tiers" in summary:
        lines.append(f"\ntiers: {json.dumps(summary['tiers'], indent=1)}")
    if "qgp_fits" in summary:
        lines.append(f"\nQGP fits: {json.dumps(summary['qgp_fits'])}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--results-dir", default=str(PAPER_DIR / "results"))
    args = parser.parse_args()

    loaded = [_load(spec) for spec in args.run_dir]
    experiments = {m["experiment"] for m, _, _ in loaded}
    if len(experiments) != 1:
        raise SystemExit(f"runs mix experiments: {experiments}")
    experiment = experiments.pop()
    records = [row for _, rows, _ in loaded for row in rows]
    if experiment in ("kqrc_benchmark", "qgp_groups"):
        summary = summarize_benchmark(records, experiment)
    elif experiment == "qgp_utility":
        summary = summarize_utility(records, loaded[0][0])
    elif experiment in ("kqrc_scaling", "pkqrc_scaling"):
        summary = summarize_scaling(records)
    elif experiment == "kernel_diagnostics":
        summary = summarize_diagnostics(records)
    else:
        raise SystemExit(f"unknown experiment {experiment!r}")

    out = {
        "name": args.name,
        "experiment": experiment,
        "scope_label": "substitute-data (GoiEner), simulator; paper values are on the E.ON data",
        "decision_rule": "paired over customer x realization units, stochastic models seed-averaged "
        "per unit; difference counts if |mean diff| > 2 SE; improvement 1 - a/b with paired "
        "bootstrap 95% CI (10000 resamples, seed 0)",
        "sources": [s for _, _, s in loaded],
        "paper_values": PAPER_VALUES[experiment],
        **summary,
    }
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{args.name}_summary.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(_markdown(args.name, experiment, summary))
    print(f"\nwrote {path.as_posix()}")


if __name__ == "__main__":
    main()
