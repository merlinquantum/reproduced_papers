"""Compare the MerLin dual-rail adaptation (sweeps m1 to m3) with the Phase 3 qubit results.

Reads ``metrics.json`` of every run under ``--sweeps-root`` and writes
``photonic_comparison.json`` / ``.md`` and ``fig8_photonic_vs_qubit.png`` to ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

COMPARISONS = [  # (label, photonic sweep, candidate, qubit sweep, candidate)
    (
        "Adam N=2000",
        "m1_bas_dual_rail",
        "adam_n2000",
        "s1_e2_bas_original",
        "adam_n2000",
    ),
    (
        "Adam N=20000",
        "m1_bas_dual_rail",
        "adam_n20000",
        "s1_e2_bas_original",
        "adam_n20000",
    ),
    (
        "Adam exact",
        "m1_bas_dual_rail",
        "adam_exact",
        "s1_e2_bas_original",
        "adam_exact",
    ),
    (
        "L-BFGS-B exact",
        "m1_bas_dual_rail",
        "lbfgsb_exact",
        "s1_e2_bas_original",
        "lbfgsb_exact",
    ),
]


def runs(sweeps_root: Path, sweep: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for path in sorted((sweeps_root / sweep).glob("runs/*/run_*/metrics.json")):
        grouped.setdefault(path.parents[1].name.rsplit("_s", 1)[0], []).append(
            json.loads(path.read_text())
        )
    return grouped


def column(metrics: list[dict], *keys: str) -> np.ndarray:
    values = []
    for entry in metrics:
        for key in keys:
            entry = entry[key]
        values.append(entry)
    return np.asarray(values, dtype=float)


def summarize(values: np.ndarray) -> dict:
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "median": float(np.median(values)),
        "n": int(values.size),
    }


def compare(
    photonic: np.ndarray, qubit: np.ndarray, higher_is_better: bool = True
) -> dict:
    difference = float(photonic.mean() - qubit.mean())
    tolerance = float(max(photonic.std(ddof=1), qubit.std(ddof=1)))
    p_value = float(stats.mannwhitneyu(photonic, qubit, alternative="two-sided").pvalue)
    verdict = (
        "preserved"
        if abs(difference) <= tolerance
        else ("better" if (difference > 0) == higher_is_better else "worse")
    )
    return {
        "difference_of_means": difference,
        "tolerance_max_std": tolerance,
        "mann_whitney_p": p_value,
        "verdict": verdict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--photonic-prefix",
        default="",
        help="prefix of the photonic sweep ids (e.g. p4r_ for the Phase 4 redo)",
    )
    args = parser.parse_args()
    root = args.sweeps_root

    report: dict = {"bas_valid_rate": {}, "layers": {}, "mixture": {}, "hardware": {}}
    photonic_cache: dict[str, dict] = {}
    for label, p_sweep, p_name, q_sweep, q_name in COMPARISONS:
        p_sweep = args.photonic_prefix + p_sweep
        photonic_cache.setdefault(p_sweep, runs(root, p_sweep))
        p_runs = photonic_cache[p_sweep][p_name]
        q_runs = runs(root, q_sweep)[q_name]
        p_valid, q_valid = (column(r, "final", "valid_rate") for r in (p_runs, q_runs))
        p_mmd, q_mmd = (column(r, "final", "mmd_to_target") for r in (p_runs, q_runs))
        report["bas_valid_rate"][label] = {
            "photonic": summarize(p_valid),
            "qubit": summarize(q_valid),
            "valid_rate_comparison": compare(p_valid, q_valid),
            "mmd_comparison": compare(p_mmd, q_mmd, higher_is_better=False),
            "photonic_fraction_valid_above_0.95": float(np.mean(p_valid > 0.95)),
            "qubit_fraction_valid_above_0.95": float(np.mean(q_valid > 0.95)),
        }

    layer_runs = {
        "layers_1": photonic_cache[args.photonic_prefix + "m1_bas_dual_rail"][
            "lbfgsb_exact"
        ]
    }
    layer_runs.update(runs(root, args.photonic_prefix + "m2_bas_dual_rail_layers"))
    for name, metrics in sorted(layer_runs.items()):
        report["layers"][name] = {
            "valid_rate": summarize(column(metrics, "final", "valid_rate")),
            "mmd_to_target": summarize(column(metrics, "final", "mmd_to_target")),
            "num_parameters": int(metrics[0]["num_parameters"]),
        }

    mixture = runs(root, args.photonic_prefix + "m3_gaussian_mixture_dual_rail")[
        "lr_0.01"
    ]
    qubit_mixture = runs(root, "s4_e5_gaussian_mixture_lr")["lr_0.01"]
    for key in ("mmd_to_training", "mmd_to_validation", "mmd_to_test"):
        photonic_values, qubit_values = (
            column(r, "final", key) for r in (mixture, qubit_mixture)
        )
        report["mixture"][key] = {
            "photonic": summarize(photonic_values),
            "qubit": summarize(qubit_values),
            "comparison": compare(
                photonic_values, qubit_values, higher_is_better=False
            ),
        }

    for sweep in (
        args.photonic_prefix + "m1_bas_dual_rail",
        args.photonic_prefix + "m2_bas_dual_rail_layers",
        args.photonic_prefix + "m3_gaussian_mixture_dual_rail",
    ):
        for candidate, metrics in runs(root, sweep).items():
            report["hardware"][f"{sweep}/{candidate}"] = {
                "num_parameters": int(metrics[0]["num_parameters"]),
                "num_modes": metrics[0]["photonic"]["num_modes"],
                "num_photons": metrics[0]["photonic"]["num_photons"],
                "postselection_probability_final": summarize(
                    column(metrics, "photonic", "postselection_probability_final")
                ),
                "training_wall_clock_seconds": summarize(
                    column(metrics, "training_wall_clock_seconds")
                ),
                "seeds": sorted(int(m["seed"]) for m in metrics),
            }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "photonic_comparison.json").write_text(json.dumps(report, indent=2))

    lines = [
        "# MerLin dual-rail adaptation vs qubit circuit (generated by utils/report_photonic.py)",
        "",
        "## BAS valid rate (5 seeds each; tolerance = larger seed std)",
        "",
        "| setting | photonic mean ± std | qubit mean ± std | difference | tolerance | verdict | Mann-Whitney p | photonic P(valid>0.95) |",
        "|---|---|---|---:|---:|---|---:|---:|",
    ]
    for label, row in report["bas_valid_rate"].items():
        c = row["valid_rate_comparison"]
        lines.append(
            f"| {label} | {row['photonic']['mean']:.3f} ± {row['photonic']['std']:.3f} | "
            f"{row['qubit']['mean']:.3f} ± {row['qubit']['std']:.3f} | {c['difference_of_means']:+.3f} | "
            f"{c['tolerance_max_std']:.3f} | {c['verdict']} | {c['mann_whitney_p']:.2f} | "
            f"{row['photonic_fraction_valid_above_0.95']:.2f} |"
        )
    lines += [
        "",
        "## Stacked interferometers, L-BFGS-B exact",
        "",
        "| layers | parameters | valid rate mean ± std | median MMD |",
        "|---|---:|---|---:|",
    ]
    for name, row in report["layers"].items():
        lines.append(
            f"| {name} | {row['num_parameters']} | {row['valid_rate']['mean']:.3f} ± {row['valid_rate']['std']:.3f} | {row['mmd_to_target']['median']:.2e} |"
        )
    lines += [
        "",
        "## Gaussian mixture (Adam lr 0.01, N=20000)",
        "",
        "| metric | photonic mean ± std | qubit mean ± std | verdict | Mann-Whitney p |",
        "|---|---|---|---|---:|",
    ]
    for key, row in report["mixture"].items():
        lines.append(
            f"| {key} | {row['photonic']['mean']:.2e} ± {row['photonic']['std']:.1e} | {row['qubit']['mean']:.2e} ± {row['qubit']['std']:.1e} | {row['comparison']['verdict']} | {row['comparison']['mann_whitney_p']:.2f} |"
        )
    lines += [
        "",
        "## Hardware-aware fields (simulator, DUAL_RAIL, threshold detection, post-selection one photon per pair)",
        "",
        "| sweep/candidate | modes | photons | parameters | final post-selection probability (mean) | training wall-clock s (mean) | seeds |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, row in report["hardware"].items():
        lines.append(
            f"| {name} | {row['num_modes']} | {row['num_photons']} | {row['num_parameters']} | {row['postselection_probability_final']['mean']:.3g} | {row['training_wall_clock_seconds']['mean']:.1f} | {row['seeds']} |"
        )
    (args.out_dir / "photonic_comparison.md").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(8, 4))
    positions = np.arange(len(COMPARISONS))
    for offset, key, color in ((-0.18, "photonic", "C1"), (0.18, "qubit", "C0")):
        means = [report["bas_valid_rate"][c[0]][key]["mean"] for c in COMPARISONS]
        stds = [report["bas_valid_rate"][c[0]][key]["std"] for c in COMPARISONS]
        ax.bar(
            positions + offset,
            means,
            0.35,
            yerr=stds,
            capsize=3,
            color=color,
            label=key,
        )
    ax.set_xticks(positions, [c[0] for c in COMPARISONS])
    ax.set_ylabel("valid rate (mean ± std, 5 seeds)")
    ax.set_title(
        "3x3 BAS: MerLin dual-rail (1 interferometer) vs paper qubit circuit (d=10)",
        fontsize=9,
    )
    ax.legend()
    fig.text(
        0.01,
        -0.03,
        "ADAPTATION (simulator, lossless, post-selected); not the paper's circuit",
        fontsize=6,
        color="gray",
    )
    fig.savefig(
        args.out_dir / "fig8_photonic_vs_qubit.png", dpi=150, bbox_inches="tight"
    )


if __name__ == "__main__":
    main()
