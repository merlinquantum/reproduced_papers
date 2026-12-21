"""Build the paper-comparison statistics tables from validated sweep artifacts.

Usage (from the paper folder)::

    python utils/report_statistics.py --sweeps results/sweep_index.json

``sweep_index.json`` maps a role (``table1_<dataset>_original``,
``table1_<dataset>_classical``, ``fig8a`` ... ``fig9``, ``precision``) to a sweep
directory. The script writes ``results/statistics.md`` and ``results/statistics.json``.

Conventions:

- accuracies are final-epoch test accuracies in percent, mean and sample std over the
  repetitions (5 unless stated);
- "Delta" is reproduced minus paper;
- "agrees" means |Delta| <= max(reproduced std, paper std), plus 1 point for values
  read off a figure;
- paired comparisons use the Phase 1 rule: a difference counts only when the mean
  per-repetition difference exceeds 2 standard errors; otherwise it is a tie.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

# Paper folder (for ``lib``) and repository root (for ``runtime_lib``).
sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

from lib.reporting import (  # noqa: E402
    DATASET_LABELS,
    DATASETS,
    PAPER_DIR,
    PAPER_FIG2,
    PAPER_FIG7,
    PAPER_FIG8,
    PAPER_FIG9,
    PAPER_TABLE1,
    PAPER_TABLE1_STD,
    PAPER_TABLE2,
    RESULTS_DIR,
    load_sweep_index,
    scope_label,
    sweep_metrics,
)

FIGURE_READ_TOLERANCE = 1.0


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample std (0 for a single value)."""
    return statistics.fmean(values), statistics.stdev(values) if len(
        values
    ) > 1 else 0.0


def agreement(
    delta: float, ours_std: float, paper_std: float, figure_read: bool
) -> str:
    """'agrees' when |delta| is inside the declared tolerance, else 'differs'."""
    tolerance = max(ours_std, paper_std) + (FIGURE_READ_TOLERANCE if figure_read else 0)
    return "agrees" if abs(delta) <= tolerance else "differs"


def paired(first: dict[int, float], second: dict[int, float]) -> dict:
    """Paired per-repetition comparison of two methods (first minus second), percent."""
    common = sorted(set(first) & set(second))
    differences = [first[rep] - second[rep] for rep in common]
    mean, std = mean_std(differences)
    standard_error = std / math.sqrt(len(differences))
    if abs(mean) > 2 * standard_error:
        verdict = "first better" if mean > 0 else "second better"
    else:
        verdict = "tie"
    return {
        "n": len(common),
        "mean_diff": mean,
        "se": standard_error,
        "verdict": verdict,
    }


def kernel_by_photons(sweep_dir: Path) -> dict[int, dict[int, float]]:
    """{n_photons: {repetition: accuracy %}} for a kernel-model sweep."""
    table: dict[int, dict[int, float]] = {}
    for record in sweep_metrics(sweep_dir)["records"]:
        table.setdefault(record["n_photons"], {})[record["repetition"]] = (
            100 * record["test_accuracy"]
        )
    return table


def baselines_by_name(sweep_dir: Path) -> dict[str, dict[int, float]]:
    """{baseline name: {repetition: accuracy %}} for a classical-baseline sweep."""
    table: dict[str, dict[int, float]] = {}
    for record in sweep_metrics(sweep_dir)["records"]:
        for name, value in record.items():
            if isinstance(value, dict) and "test_accuracy" in value:
                table.setdefault(name, {})[record["repetition"]] = (
                    100 * value["test_accuracy"]
                )
    return table


def fmt(mean: float, std: float, digits: int = 2) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def table1(index: dict) -> tuple[list[str], dict]:
    lines = [
        "## Table I and Fig. 2: photonic kernel (n = 5) and the paper's baselines",
        "",
        "Test accuracy (%), mean ± std over 5 repetitions. Paper values are exact (Table I).",
        "",
        "| Dataset | Method | Paper | Reproduced | Delta | Agreement | Scope |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    data = {}
    for dataset in DATASETS:
        kernel_dir = Path(index[f"table1_{dataset}_original"])
        baseline_dir = Path(index[f"table1_{dataset}_classical"])
        kernel = kernel_by_photons(kernel_dir)
        baselines = baselines_by_name(baseline_dir)
        rows = {"quantum": kernel[5]}
        rows.update(
            {key: baselines[f"paper_{key}"] for key in ("linear", "sigmoid", "nn")}
        )
        data[dataset] = {}
        for key, per_rep in rows.items():
            mean, std = mean_std(list(per_rep.values()))
            paper = PAPER_TABLE1[dataset][key]
            paper_std = PAPER_TABLE1_STD[dataset] if key == "quantum" else 0.0
            delta = mean - paper
            verdict = agreement(delta, std, paper_std, figure_read=False)
            data[dataset][key] = {
                "mean": mean,
                "std": std,
                "paper": paper,
                "delta": delta,
                "agreement": verdict,
            }
            lines.append(
                f"| {DATASET_LABELS[dataset]} | {key} | {paper:.2f} | {fmt(mean, std)} | "
                f"{delta:+.2f} | {verdict} | {scope_label(kernel_dir)} |"
            )
    lines += [
        "",
        "### Fig. 2: accuracy against photon number",
        "",
        "Paper values are read off Fig. 2 (about ±1 point).",
        "",
        "| Dataset | n | Paper (figure-read) | Reproduced | Delta | Agreement |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for dataset in DATASETS:
        kernel = kernel_by_photons(Path(index[f"table1_{dataset}_original"]))
        data[dataset]["by_photons"] = {}
        for n in range(1, 6):
            mean, std = mean_std(list(kernel[n].values()))
            paper = PAPER_FIG2[dataset][n - 1]
            delta = mean - paper
            verdict = agreement(delta, std, 0.0, figure_read=True)
            data[dataset]["by_photons"][n] = {"mean": mean, "std": std, "paper": paper}
            lines.append(
                f"| {DATASET_LABELS[dataset]} | {n} | {paper:.1f} | {fmt(mean, std)} | "
                f"{delta:+.2f} | {verdict} |"
            )
    lines += [
        "",
        "### Paired comparisons (photonic kernel n = 5 minus baseline, per repetition)",
        "",
        "Decision rule (Phase 1): a difference counts when |mean| > 2 SE; otherwise tie.",
        "The tuned baselines are the predeclared fair baselines (B1, B2); their full",
        "assessment belongs to Phase 5.",
        "",
        "| Dataset | Baseline | Baseline acc. | Mean diff | 2 SE | Verdict |",
        "|---|---|---:|---:|---:|---|",
    ]
    for dataset in DATASETS:
        kernel = kernel_by_photons(Path(index[f"table1_{dataset}_original"]))[5]
        baselines = baselines_by_name(Path(index[f"table1_{dataset}_classical"]))
        data[dataset]["paired"] = {}
        for name in sorted(baselines):
            result = paired(kernel, baselines[name])
            verdict = {
                "first better": "photonic better",
                "second better": "baseline better",
                "tie": "tie",
            }[result["verdict"]]
            mean, std = mean_std(list(baselines[name].values()))
            data[dataset]["paired"][name] = {**result, "verdict": verdict}
            lines.append(
                f"| {DATASET_LABELS[dataset]} | {name} | {fmt(mean, std)} | "
                f"{result['mean_diff']:+.2f} | {2 * result['se']:.2f} | {verdict} |"
            )
    return lines, data


def table2_and_fig7(index: dict) -> tuple[list[str], dict]:
    lines = [
        "",
        "## Table II: feature-adaptation diagnostics (n = 3)",
        "",
        "Mean ± std over 5 repetitions. Paper values are exact (Table II). The MI",
        "estimator is `mutual_info_classif` (the paper does not name one).",
        "",
        "| Dataset | Metric | Paper | Reproduced | Agreement |",
        "|---|---|---:|---:|---|",
    ]
    data: dict = {"table2": {}, "fig7": {}}
    for dataset in ("spambase", "mnist", "fashion_mnist"):
        records = [
            r
            for r in sweep_metrics(Path(index[f"table1_{dataset}_original"]))["records"]
            if r["n_photons"] == 3
        ]
        data["table2"][dataset] = {}
        for metric, (paper, paper_std) in PAPER_TABLE2[dataset].items():
            mean, std = mean_std([r["diagnostics"][metric] for r in records])
            verdict = agreement(mean - paper, std, paper_std, figure_read=False)
            # Table II rounds to two decimals; treat rounding as part of the tolerance.
            if verdict == "differs" and abs(mean - paper) <= 0.005 + max(
                std, paper_std
            ):
                verdict = "agrees (rounding)"
            data["table2"][dataset][metric] = {
                "mean": mean,
                "std": std,
                "paper": paper,
                "paper_std": paper_std,
                "agreement": verdict,
            }
            lines.append(
                f"| {DATASET_LABELS[dataset]} | {metric} | {paper:g} ± {paper_std:g} | "
                f"{mean:.4g} ± {std:.2g} | {verdict} |"
            )
    lines += [
        "",
        "## Fig. 7: kernel-value separation (n = 3)",
        "",
        "JSD between same-class and different-class kernel histograms (bin width 0.05,",
        "diagonal excluded) and the Chernoff readout estimate at eps = 0.1. The paper",
        "reports one iteration and does not say whether train or test pairs are used;",
        "both are shown, mean ± std over 5 repetitions.",
        "",
        "| Dataset | Paper JSD | JSD train | JSD test | Paper N_readout | N_readout test |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        records = [
            r
            for r in sweep_metrics(Path(index[f"table1_{dataset}_original"]))["records"]
            if r["n_photons"] == 3
        ]
        train = mean_std([r["separation"]["train"]["jsd"] for r in records])
        test = mean_std([r["separation"]["test"]["jsd"] for r in records])
        readout = mean_std(
            [r["separation"]["test"]["n_readout_eps0.1"] for r in records]
        )
        paper = PAPER_FIG7[dataset]
        data["fig7"][dataset] = {
            "jsd_train": train,
            "jsd_test": test,
            "n_readout_test": readout,
            "paper": paper,
        }
        lines.append(
            f"| {DATASET_LABELS[dataset]} | {paper['jsd']:.2f} | {fmt(*train, 3)} | "
            f"{fmt(*test, 3)} | {paper['n_readout']} | {fmt(*readout, 1)} |"
        )
    return lines, data


def figure8(index: dict) -> tuple[list[str], dict]:
    lines = [
        "",
        "## Fig. 8: robustness (MNIST, n = 3, m = l = 12)",
        "",
        "Paper values are read off Fig. 8 (about ±1 point); M = 100 is also quoted as",
        "91.6 % in the text.",
        "",
        "| Panel | Setting | Value | Paper (figure-read) | Reproduced | Delta | Agreement |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    data: dict = {}
    for panel, key in (
        ("fig8a", "shots"),
        ("fig8b", "tbu_loss"),
        ("fig8c", "phase_noise"),
        ("fig8d", "v_hom"),
    ):
        data[panel] = {}
        for row in sweep_metrics(Path(index[panel]))["summary"]:
            mean, std = 100 * row["test_accuracy_mean"], 100 * row["test_accuracy_std"]
            setting = row[key]
            paper = PAPER_FIG8[key][setting]
            delta = mean - paper
            verdict = agreement(delta, std, 0.0, figure_read=True)
            data[panel][str(setting)] = {
                "mean": mean,
                "std": std,
                "paper": paper,
                "agreement": verdict,
            }
            lines.append(
                f"| {panel} | {key} | {setting} | {paper:.1f} | {fmt(mean, std)} | "
                f"{delta:+.2f} | {verdict} |"
            )
    return lines, data


def figure9(index: dict) -> tuple[list[str], dict]:
    lines = [
        "",
        "## Fig. 9: embedding-network depth (MNIST, m = l = 12)",
        "",
        "No hidden layer is the Table I MNIST sweep; one and two hidden layers of 256",
        "units come from the Fig. 9 sweep. Paper values are read off Fig. 9 (about ±1).",
        "",
        "| Hidden layers | n | Paper (figure-read) | Reproduced | Delta | Agreement |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    by_depth = {
        0: {
            n: mean_std(list(v.values()))
            for n, v in kernel_by_photons(Path(index["table1_mnist_original"])).items()
        }
    }
    for row in sweep_metrics(Path(index["fig9"]))["summary"]:
        depth = len(row["hidden_dims"])
        by_depth.setdefault(depth, {})[row["n_photons"]] = (
            100 * row["test_accuracy_mean"],
            100 * row["test_accuracy_std"],
        )
    data: dict = {}
    for depth in sorted(by_depth):
        data[depth] = {}
        for n in range(1, 6):
            mean, std = by_depth[depth][n]
            paper = PAPER_FIG9[depth][n - 1]
            delta = mean - paper
            verdict = agreement(delta, std, 0.0, figure_read=True)
            data[depth][n] = {
                "mean": mean,
                "std": std,
                "paper": paper,
                "agreement": verdict,
            }
            lines.append(
                f"| {depth} | {n} | {paper:.1f} | {fmt(mean, std)} | {delta:+.2f} | "
                f"{verdict} |"
            )
    return lines, data


def precision(index: dict) -> tuple[list[str], dict]:
    lines = [
        "",
        "## Precision control (MNIST, repetition 0, preliminary: one repetition)",
        "",
        "| n | float32 / complex64 (Table I run) | float64 / complex128 | Difference |",
        "|---:|---:|---:|---:|",
    ]
    single = kernel_by_photons(Path(index["table1_mnist_original"]))
    double = kernel_by_photons(Path(index["precision"]))
    data = {}
    for n in sorted(double):
        low, high = single[n][0], double[n][0]
        data[n] = {"float32": low, "float64": high}
        lines.append(f"| {n} | {low:.2f} | {high:.2f} | {high - low:+.2f} |")
    return lines, data


def main(argv: list[str] | None = None) -> int:
    index = load_sweep_index(argv, __doc__.splitlines()[0])
    sources = "\n".join(
        f"- `{role}`: `{path.relative_to(PAPER_DIR).as_posix()}`"
        for role, path in index.items()
    )
    lines = [
        "# Reproduction statistics (generated by utils/report_statistics.py)",
        "",
        "Source sweeps:",
        "",
        sources,
        "",
    ]
    data = {}
    for name, builder in (
        ("table1", table1),
        ("table2_fig7", table2_and_fig7),
        ("fig8", figure8),
        ("fig9", figure9),
        ("precision", precision),
    ):
        section, values = builder(index)
        lines += section
        data[name] = values
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "statistics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "statistics.json").write_text(
        json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
