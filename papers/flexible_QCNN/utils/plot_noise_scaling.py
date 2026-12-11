"""Smallest model reaching a target accuracy under pixel noise (Phase 4, P2).

Reads the ``merged_summary.json`` of the merged photonic (``merlin``) and
classical sweeps (``utils/merge_shards.py``) and applies the rule declared in
LOG.md ("Phase 4 Adaptation Plan"):

* for each family, pair and sigma, the *smallest model* is the lowest
  parameter count whose mean test accuracy over seeds is >= the target
  (0.80); otherwise the cell is "not reached";
* sensitivity: the same with the lower 95 % t-bound >= the target;
* per pair, the hypothesis "the photonic size grows more slowly with sigma" is
  ``supported`` if the photonic family reaches the target at every sigma where
  the classical CNN family does and its smallest size grows by a smaller
  factor from sigma = 0 to the largest sigma both reach; ``contradicted`` if
  the opposite holds on both counts; ``mixed`` otherwise.

Logistic regression is reported as a reference point, not as part of the
classical size ladder. Writes ``noise_scaling.json``, ``noise_scaling.csv``,
``noise_scaling_min_size.png`` and ``noise_scaling_accuracy.png`` to every
``--out`` directory.

Usage (from the repository root)::

    python papers/flexible_QCNN/utils/plot_noise_scaling.py \
        --merlin <merged merlin dir> --classical <merged classical dir> \
        --out <merged dir> papers/flexible_QCNN/results
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

TARGET = 0.80
FAMILIES = {"photonic_qcnn": "Photonic QCNN (MerLin)", "cnn": "Classical CNN"}
COLORS = {"photonic_qcnn": "#2a6fdb", "cnn": "#d55e00", "logistic": "#6b6b6b"}
SCOPE_LABEL = "MerLin adaptation (simulated), not in the paper"


def _lower_bound(values: list[float]) -> float:
    if len(values) < 2:
        return float("nan")
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    return mean - stats.t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))


def _cells(summaries: list[dict]) -> dict:
    """``{(model, pair, sigma): [(parameters, size, mean, lower, n), ...]}`` sorted by size."""
    cells: dict[tuple, list] = defaultdict(list)
    for row in summaries:
        cells[(row["model"], row["pair"], row["sigma"])].append(
            (
                row["parameters"],
                row["size"],
                row["mean"],
                _lower_bound(row["values"]),
                row["n"],
            )
        )
    return {key: sorted(rows) for key, rows in cells.items()}


def _smallest(rows: list[tuple], use_lower_bound: bool) -> dict | None:
    for parameters, size, mean, lower, n in rows:
        score = lower if use_lower_bound else mean
        if score >= TARGET:
            return {
                "parameters": parameters,
                "size": size,
                "mean": mean,
                "lower": lower,
                "n": n,
            }
    return None


def _verdict(photonic: dict, classical: dict, sigmas: list[float]) -> dict:
    """Apply the declared comparison to ``{sigma: smallest or None}`` per family."""
    classical_reached = [s for s in sigmas if classical[s] is not None]
    photonic_reached = [s for s in sigmas if photonic[s] is not None]
    reach_ok = all(photonic[s] is not None for s in classical_reached)
    reach_worse = all(classical[s] is not None for s in photonic_reached) and set(
        photonic_reached
    ) < set(classical_reached)
    both = [s for s in sigmas if photonic[s] is not None and classical[s] is not None]
    growth = None
    if both and both[0] == sigmas[0] and len(both) > 1:
        top = both[-1]
        growth = {
            "sigma_max_both": top,
            "photonic_factor": photonic[top]["parameters"]
            / photonic[sigmas[0]]["parameters"],
            "classical_factor": classical[top]["parameters"]
            / classical[sigmas[0]]["parameters"],
        }
    if growth is None:
        return {"verdict": "undetermined", "growth": growth, "reach_ok": reach_ok}
    slower = growth["photonic_factor"] < growth["classical_factor"]
    faster = growth["photonic_factor"] > growth["classical_factor"]
    if reach_ok and slower:
        verdict = "supported"
    elif reach_worse and faster:
        verdict = "contradicted"
    else:
        verdict = "mixed"
    return {"verdict": verdict, "growth": growth, "reach_ok": reach_ok}


def analyse(merlin: dict, classical: dict) -> dict:
    cells = _cells(merlin["summary"] + classical["summary"])
    pairs = sorted({key[1] for key in cells})
    sigmas = sorted({key[2] for key in cells})
    result = {"target_accuracy": TARGET, "pairs": {}, "sweeps": {}}
    for name, merged in (("merlin", merlin), ("classical", classical)):
        result["sweeps"][name] = {
            "verdict": merged["verdict"],
            "completed_runs": merged["completed_runs"],
            "planned_runs": merged["planned_runs"],
        }
    for pair in pairs:
        entry: dict = {}
        for rule, use_lower in (("mean", False), ("lower_t_bound", True)):
            smallest = {
                model: {
                    s: _smallest(cells.get((model, pair, s), []), use_lower)
                    for s in sigmas
                }
                for model in FAMILIES
            }
            entry[rule] = {
                "smallest": {
                    m: {str(s): v for s, v in by.items()} for m, by in smallest.items()
                },
                **_verdict(smallest["photonic_qcnn"], smallest["cnn"], sigmas),
            }
        entry["logistic"] = {
            str(s): cells[("logistic", pair, s)][0][2]
            for s in sigmas
            if ("logistic", pair, s) in cells
        }
        result["pairs"][pair] = entry
    result["sigmas"] = sigmas
    result["cells"] = {
        f"{m}|{p}|{s:g}": [
            {"parameters": r[0], "size": r[1], "mean": r[2], "lower": r[3], "n": r[4]}
            for r in rows
        ]
        for (m, p, s), rows in cells.items()
    }
    return result


def _plot_min_size(result: dict, path: Path) -> None:
    pairs = list(result["pairs"])
    sigmas = result["sigmas"]
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 4), sharey=True)
    for ax, pair in zip(axes, pairs):
        smallest = result["pairs"][pair]["mean"]["smallest"]
        for model, label in FAMILIES.items():
            xs = [s for s in sigmas if smallest[model][str(s)] is not None]
            ys = [smallest[model][str(s)]["parameters"] for s in xs]
            ax.plot(xs, ys, "-o", color=COLORS[model], lw=2, ms=6, label=label)
            missed = [s for s in sigmas if smallest[model][str(s)] is None]
            if missed:
                ax.scatter(
                    missed, [1.5] * len(missed), marker="x", s=50, color=COLORS[model]
                )
        ax.set_yscale("log")
        ax.set_title(
            f"Pair {pair}: verdict {result['pairs'][pair]['mean']['verdict']}",
            fontsize=10,
        )
        ax.set_xlabel("pixel noise σ ([0, 1] pixel units)")
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel(
        f"smallest model with mean test acc. ≥ {TARGET:.0%}\n(trainable parameters)"
    )
    axes[0].legend(
        frameon=False, fontsize=9, title="× at bottom: not reached", title_fontsize=8
    )
    fig.suptitle(
        f"Smallest model vs pixel noise, 8×8 MNIST pairs — {SCOPE_LABEL}", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_accuracy(result: dict, path: Path) -> None:
    pairs = list(result["pairs"])
    sigmas = result["sigmas"]
    fig, axes = plt.subplots(
        len(pairs),
        len(sigmas),
        figsize=(2.3 * len(sigmas), 2.6 * len(pairs)),
        sharey=True,
    )
    for row, pair in enumerate(pairs):
        for col, sigma in enumerate(sigmas):
            ax = axes[row][col]
            for model in (*FAMILIES, "logistic"):
                rows = result["cells"].get(f"{model}|{pair}|{sigma:g}", [])
                if not rows:
                    continue
                xs = [r["parameters"] for r in rows]
                ys = [r["mean"] for r in rows]
                style = "o" if model == "logistic" else "-o"
                ax.plot(xs, ys, style, color=COLORS[model], lw=1.5, ms=3.5)
            ax.axhline(TARGET, color="#999999", lw=0.8, ls="--")
            ax.set_xscale("log")
            ax.set_title(f"{pair}, σ={sigma:g}", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3, lw=0.5)
    for ax in axes[-1]:
        ax.set_xlabel("parameters", fontsize=8)
    for row in axes:
        row[0].set_ylabel("mean test acc.", fontsize=8)
    handles = [
        plt.Line2D([], [], color=COLORS[m], marker="o", lw=1.5, label=lbl)
        for m, lbl in (
            *FAMILIES.items(),
            ("logistic", "Logistic regression (reference)"),
        )
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Test accuracy vs size per σ — {SCOPE_LABEL}", fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--merlin", type=Path, required=True)
    parser.add_argument("--classical", type=Path, required=True)
    parser.add_argument("--out", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)

    merlin = json.loads((args.merlin / "merged_summary.json").read_text())
    classical = json.loads((args.classical / "merged_summary.json").read_text())
    result = analyse(merlin, classical)
    for out in args.out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "noise_scaling.json").write_text(json.dumps(result, indent=2) + "\n")
        with (out / "noise_scaling.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["pair", "sigma", "rule", "family", "parameters", "size", "mean"]
            )
            for pair, entry in result["pairs"].items():
                for rule in ("mean", "lower_t_bound"):
                    for model, by_sigma in entry[rule]["smallest"].items():
                        for sigma, cell in by_sigma.items():
                            writer.writerow(
                                [
                                    pair,
                                    sigma,
                                    rule,
                                    model,
                                    *(
                                        (
                                            cell["parameters"],
                                            cell["size"],
                                            f"{cell['mean']:.4f}",
                                        )
                                        if cell
                                        else ("not reached", "", "")
                                    ),
                                ]
                            )
        _plot_min_size(result, out / "noise_scaling_min_size.png")
        _plot_accuracy(result, out / "noise_scaling_accuracy.png")
    for pair, entry in result["pairs"].items():
        print(pair, entry["mean"]["verdict"], entry["mean"]["growth"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
