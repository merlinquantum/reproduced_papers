"""E7: calibrate u' against the paper's Table II power allocations.

Table II reports nu* for L=2 and L=3 without stating the channel constants. This
script solves the sign-corrected Eq. 31 for a grid of rate thresholds u' and
average SNRs and reports how close each (u', SNR) pair comes to the paper's
nu* for both L simultaneously. It uses no training data, so choosing u' here
does not touch the test set. It also compares the closed form of Corollary 1
(L=2, low SNR) with the numerical optimum.

Usage (from the paper directory)::

    python utils/check_power_allocation.py --out results/power_allocation_check.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lib import channel  # noqa: E402

logger = logging.getLogger("check_power_allocation")

PAPER_NU_STAR = {2: [0.8969, 0.1059], 3: [0.8909, 0.0989, 0.0102]}
PAPER_NU_REFERENCE = {2: [0.8333, 0.1667], 3: [0.9170, 0.0820, 0.0010]}


def corollary_one(u_prime: float) -> list[float]:
    """Closed form of Corollary 1 (paper Eq. 32), valid for u' >= (1+sqrt(5))/2."""
    root = np.sqrt(u_prime + 1.0)
    nu_1 = -(root - u_prime**2 + 1.0) / (u_prime**2 + u_prime)
    return [float(nu_1), float(1.0 - nu_1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--u-prime", type=float, nargs="+", default=[0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    )
    parser.add_argument("--snr-db", type=float, nargs="+", default=[11, 13, 15, 17, 19])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = []
    for u_prime in args.u_prime:
        for snr_db in args.snr_db:
            gamma = channel.db_to_linear(snr_db)
            row = {"u_prime": u_prime, "snr_db": snr_db}
            distances = []
            for layers in (2, 3):
                try:
                    nu = channel.solve_power_allocation(layers, gamma, u_prime)
                except (RuntimeError, ValueError) as error:
                    row[f"L{layers}"] = {"error": str(error)}
                    distances.append(np.inf)
                    continue
                distance = float(np.linalg.norm(nu - np.array(PAPER_NU_STAR[layers])))
                decoding = channel.decoding_probabilities(
                    channel.decode_thresholds(
                        "superposition_coding", layers, gamma, u_prime, nu
                    )
                )
                row[f"L{layers}"] = {
                    "nu": nu.tolist(),
                    "distance_to_paper_nu_star": distance,
                    "decoding_probabilities": decoding.tolist(),
                }
                distances.append(distance)
            row["joint_distance"] = float(np.sqrt(np.sum(np.square(distances))))
            rows.append(row)

    best = sorted(rows, key=lambda r: r["joint_distance"])[:5]
    cor = {}
    for u_prime in args.u_prime:
        if u_prime >= (1 + 5**0.5) / 2:
            gamma = channel.db_to_linear(11.0)
            cor[str(u_prime)] = {
                "closed_form": corollary_one(u_prime),
                "numerical_at_11dB": channel.solve_power_allocation(
                    2, gamma, u_prime
                ).tolist(),
            }
    report = {
        "paper_nu_star": PAPER_NU_STAR,
        "paper_nu_reference": PAPER_NU_REFERENCE,
        "grid": rows,
        "best_five_by_joint_distance": best,
        "corollary_one_check": cor,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in best:
        logger.info(
            "u'=%.2f snr=%gdB joint_distance=%.4f nu_L2=%s nu_L3=%s",
            row["u_prime"],
            row["snr_db"],
            row["joint_distance"],
            np.round(row["L2"].get("nu", []), 4).tolist(),
            np.round(row["L3"].get("nu", []), 4).tolist(),
        )
    logger.info("Corollary 1 check: %s", json.dumps(cor))
    logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
