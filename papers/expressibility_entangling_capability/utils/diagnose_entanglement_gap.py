"""Diagnose the entangling-capability gap against Table II/III and the digitized Fig. 4.

Regenerates the exact states of the E2 and E5 runs (same per-grid-point seeds,
n = 4, 5000 pairs, seeds 0-4) and scores the Meyer-Wallach ``Q`` (Eq. 19) and
the diagnostic family ``mean_k (2 (1 - tr rho_k^2)) ** p`` against the paper.

Usage (from the paper folder)::

    python utils/diagnose_entanglement_gap.py

Writes ``results/entanglement_gap_diagnosis.json`` and
``results/entanglement_gap_diagnosis.png``. No run directory is involved: the
states are regenerated deterministically from the seeds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paper_values as paper  # noqa: E402
from lib.data import InstanceSpec, sample_instance  # noqa: E402
from lib.descriptors import entanglement_power_variant  # noqa: E402
from lib.plotting import (  # noqa: E402
    OURS_COLOR,
    PAPER_COLOR,
    REFERENCE_COLOR,
    RESULTS_DIR,
    SERIES_COLORS,
    TEXT_COLOR,
    _style_axes,
    plt,
)
from lib.statevector import simulate  # noqa: E402

N_QUBITS = 4
N_PAIRS = 5000
SEEDS = (0, 1, 2, 3, 4)
POWERS = (1.0, 0.75, 0.65, 0.6, 0.55, 0.5)
PARAMETER_RANGE = (0.0, 2 * np.pi)


def variant_means(
    circuit_id: str, layers: int | None
) -> dict[float, tuple[float, float]]:
    """Mean and seed std of each power variant for one grid point."""
    per_seed = {power: [] for power in POWERS}
    for seed in SEEDS:
        batch = sample_instance(
            InstanceSpec(circuit_id, N_QUBITS, layers, N_PAIRS, seed),
            PARAMETER_RANGE,
            torch.float64,
            "cpu",
        )
        states = (
            batch.states
            if batch.states is not None
            else simulate(batch.circuit, batch.parameters)
        )
        for power in POWERS:
            per_seed[power].append(
                entanglement_power_variant(states, N_QUBITS, power).mean().item()
            )
    return {
        power: (float(np.mean(v)), float(np.std(v, ddof=1)))
        for power, v in per_seed.items()
    }


def main() -> None:
    fig4 = {
        (c, layers + 1): v
        for c, values in paper.FIG4_DIGITIZED_APPROX.items()
        for layers, v in enumerate(values)
    }
    tables = {c: v[1] for c, v in paper.TABLE_II.items()} | {
        c: v[1] for c, v in paper.TABLE_III.items()
    }
    points = {key: variant_means(*key) for key in fig4}
    points |= {(c, 1): variant_means(c, 1) for c in paper.TABLE_III}
    points[("haar", None)] = variant_means("haar", None)

    scores = {}
    for power in POWERS:
        fig4_errors = np.array(
            [points[key][power][0] - value for key, value in fig4.items()]
        )
        table_errors = np.array(
            [points[(c, 1)][power][0] - value for c, value in tables.items()]
        )
        scores[str(power)] = {
            "fig4_rmse": float(np.sqrt(np.mean(fig4_errors**2))),
            "fig4_bias": float(fig4_errors.mean()),
            "tables_rmse": float(np.sqrt(np.mean(table_errors**2))),
            "tables_bias": float(table_errors.mean()),
            "haar_mean": points[("haar", None)][power][0],
        }
    for power, score in scores.items():
        print(
            f"p = {power:>4s}: Fig. 4 RMSE {score['fig4_rmse']:.3f} (bias {score['fig4_bias']:+.3f}); "
            f"Tables II/III RMSE {score['tables_rmse']:.3f} (bias {score['tables_bias']:+.3f}); "
            f"Haar mean {score['haar_mean']:.3f}"
        )

    result = {
        "settings": {
            "n_qubits": N_QUBITS,
            "n_pairs": N_PAIRS,
            "seeds": list(SEEDS),
            "powers": list(POWERS),
        },
        "scores": scores,
        "points": {
            f"{c}|{layers}": {str(p): v for p, v in values.items()}
            for (c, layers), values in points.items()
        },
        "note": "p = 1 is the Meyer-Wallach Q of Eq. 19; p < 1 variants are diagnostics. Fig. 4 values are digitized (+-0.02).",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "entanglement_gap_diagnosis.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    figure, axes = plt.subplots(figsize=(5.6, 5.2))
    paper_values = np.array(list(fig4.values()))
    for color, power, label in (
        (OURS_COLOR, 1.0, "Eq. 19 Q (p = 1)"),
        (SERIES_COLORS[2], 0.5, "p = 0.5 variant"),
    ):
        ours = np.array([points[key][power][0] for key in fig4])
        rmse = scores[str(power)]["fig4_rmse"]
        axes.scatter(
            paper_values,
            ours,
            s=22,
            color=color,
            edgecolors="white",
            lw=0.8,
            label=f"{label}, RMSE {rmse:.3f}",
        )
    axes.plot([0, 1], [0, 1], color=REFERENCE_COLOR, ls="--", lw=1, label="y = x")
    haar_q = (2**N_QUBITS - 2) / (2**N_QUBITS + 1)
    axes.axvline(
        haar_q, color=PAPER_COLOR, ls=":", lw=1, label="paper <Q>_Haar line (0.8235)"
    )
    axes.set_xlabel("Paper Fig. 4 value (digitized, L = 1..5)")
    axes.set_ylabel("Reproduction (5 seeds, 5000 pairs)")
    axes.legend(frameon=False, fontsize=8, loc="upper left")
    _style_axes(axes)
    axes.set_title(
        "Entangling-capability gap diagnosis, n = 4", fontsize=10, color=TEXT_COLOR
    )
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "entanglement_gap_diagnosis.png", dpi=150)
    print(f"wrote {RESULTS_DIR / 'entanglement_gap_diagnosis.json'}")


if __name__ == "__main__":
    main()
