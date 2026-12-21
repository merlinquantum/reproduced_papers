"""Pair P11 fits of two readouts by data seed and compare their training MSE.

Both inputs are outputs of ``utils/p11_fit_vs_constant.py``. Fits are paired on
(encoding, n_photons, n_modes, repetition, init); paired fits share the same
training labels, which is checked through the label variance.

Usage::

    python utils/p11_paired_readout_comparison.py \
        --baseline results/p11_fit_vs_constant.json --baseline-label mean_n0 \
        --candidate results/p11_parity_fit_vs_constant.json --candidate-label parity_n0 \
        --name p11_paired_parity_vs_mean_n0
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]


def fit_key(fit: dict) -> tuple:
    """Return the pairing key of one fit record."""
    return (
        fit["encoding"],
        fit["n_photons"],
        fit["n_modes"],
        fit["repetition"],
        fit["init"],
    )


def compare(baseline: dict, candidate: dict) -> dict:
    """Pair fits and summarise per (case, init) group.

    Parameters
    ----------
    baseline, candidate : dict
        Outputs of ``p11_fit_vs_constant.py``.

    Returns
    -------
    dict
        Per-group and overall paired statistics.

    Raises
    ------
    ValueError
        If the fit sets differ or paired fits do not share their labels.
    """
    base_fits = {fit_key(f): f for f in baseline["fits"]}
    cand_fits = {fit_key(f): f for f in candidate["fits"]}
    if set(base_fits) != set(cand_fits):
        raise ValueError("baseline and candidate do not contain the same fits")
    groups: dict[tuple, list[tuple[dict, dict]]] = {}
    for key in sorted(base_fits):
        base, cand = base_fits[key], cand_fits[key]
        if (
            abs(base["label_variance"] - cand["label_variance"])
            > 1e-12 * base["label_variance"]
        ):
            raise ValueError(f"paired fits {key} do not share their training labels")
        groups.setdefault(key[:3] + key[4:], []).append((base, cand))
    rows = []
    for (encoding, n_photons, n_modes, init), pairs in groups.items():
        mse_ratios = [c["train_mse"] / b["train_mse"] for b, c in pairs]
        rows.append(
            {
                "encoding": encoding,
                "n_photons": n_photons,
                "n_modes": n_modes,
                "init": init,
                "pairs": len(pairs),
                "candidate_lower": sum(r < 1 for r in mse_ratios),
                "median_train_mse_ratio": statistics.median(mse_ratios),
                "baseline_median_ratio_to_variance": statistics.median(
                    b["ratio_to_variance"] for b, _ in pairs
                ),
                "candidate_median_ratio_to_variance": statistics.median(
                    c["ratio_to_variance"] for _, c in pairs
                ),
            }
        )
    return {
        "groups": rows,
        "total_pairs": sum(r["pairs"] for r in rows),
        "candidate_lower_total": sum(r["candidate_lower"] for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--baseline-label", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    baseline = json.loads(Path(args.baseline).read_text())
    candidate = json.loads(Path(args.candidate).read_text())
    result = {
        "baseline": {
            "label": args.baseline_label,
            "path": args.baseline,
            "source": baseline["source"],
        },
        "candidate": {
            "label": args.candidate_label,
            "path": args.candidate,
            "source": candidate["source"],
        },
        **compare(baseline, candidate),
    }
    out = PAPER_DIR / "results" / f"{args.name}.json"
    out.write_text(json.dumps(result, indent=2))
    header = (
        f"| Case, init | {args.candidate_label} lower | median MSE ratio "
        f"| train MSE/Var(y) {args.baseline_label} | {args.candidate_label} |"
    )
    print(header)
    print("|---|---:|---:|---:|---:|")
    for r in result["groups"]:
        print(
            f"| {r['encoding']} ({r['n_photons']},{r['n_modes']}) {r['init']} "
            f"| {r['candidate_lower']}/{r['pairs']} | {r['median_train_mse_ratio']:.1e} "
            f"| {r['baseline_median_ratio_to_variance']:.3g} | {r['candidate_median_ratio_to_variance']:.2g} |"
        )
    print(f"overall: {result['candidate_lower_total']}/{result['total_pairs']}")
    print(out)


if __name__ == "__main__":
    main()
