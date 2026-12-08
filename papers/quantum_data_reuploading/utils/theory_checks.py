"""Run the paper's analytic checks and write contract-compliant run artifacts.

Three evaluation-only checks, all exact simulation (arXiv:2509.18530):

``eq27``
    The untrained polynomial circuit of Eq. (27) approaches its target as the
    rotation scale ``Delta`` shrinks (Fig. 5b).
``eq26``
    The weak-upload simulation error stays below ``6 * sum t_j^2 / N_j`` (Eq. 26).
``swap_test``
    The two-copy swap test (Appendix D), the paper's global-unitary comparator at L = 2,
    reproduces the purity ``tr(rho^2)`` of Bloch-ball states exactly.

No model is trained here. The representability probe for Observation 1 (the
purity function with L = 2, 3, 4 layers) trains models, so it runs as the
``purity_regression_depth`` sweep of the shared runner instead.

Usage
-----
``python utils/theory_checks.py --outdir outdir/theory_checks --seed 0``
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for _path in (REPO_ROOT, PROJECT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from lib.data import polynomial_target_values, sample_bloch_ball  # noqa: E402
from lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from lib.quantum import density_from_bloch, purity  # noqa: E402
from lib.theory import (  # noqa: E402
    constructive_polynomial_outputs,
    polynomial_values,
    swap_test_purity,
    weak_upload_error_curve,
)

logger = logging.getLogger("theory_checks")

SCHEMA_VERSION = 1
# Fig. 5b: the Delta values shown for each target, and the targets' ascending
# coefficients v_1..v_{L+1} (lambda; quartic from the Fig. 5 caption).
EQ27_CASES = {
    "lambda": {
        "coefficients_ascending": [0.0, 1.0],
        "deltas": [1.0, 1 / 2, 1 / 3, 1 / 4, 1 / 10, 1 / 100],
    },
    "quartic": {
        "coefficients_ascending": [0.3, 0.6, -1.65, -0.6, 3.0],
        "deltas": [1 / 3, 1 / 5, 1 / 10, 1 / 100],
    },
}
EQ26_ANGLES = [0.7, -1.3, 2.0]
# Extended to 256 (Amendment 3) to see whether the error-to-bound ratio saturates.
EQ26_MULTIPLIERS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def check_eq27() -> dict:
    """Return the maximum error of the Eq. (27) circuit for every case and Delta."""
    lambdas = torch.linspace(-1.0, 1.0, 201, dtype=torch.float64)
    results = {}
    for name, case in EQ27_CASES.items():
        coefficients = case["coefficients_ascending"]
        target = polynomial_values(coefficients, lambdas)
        if name == "quartic":
            # The coefficient list must equal the Fig. 5 caption's function.
            reference = polynomial_target_values("quartic", lambdas)
            assert torch.allclose(target, reference, atol=1e-12)
        errors = []
        for delta in case["deltas"]:
            outputs = constructive_polynomial_outputs(coefficients, delta, lambdas)
            errors.append((outputs - target).abs().max().item())
            logger.info(
                "EVALUATION_COMPLETED | check=eq27 | target=%s | delta=%.5g | "
                "max_abs_error=%.6g",
                name,
                delta,
                errors[-1],
            )
        results[name] = {
            "deltas": case["deltas"],
            "max_abs_error": errors,
            "error_decreases_with_delta": all(
                later <= earlier + 1e-12 for earlier, later in zip(errors, errors[1:])
            ),
        }
    return results


def check_eq26(seed: int) -> dict:
    """Return the Eq. (26) error curve for one- and two-qubit inputs."""
    results = {}
    for qubits in (1, 2):
        curve = weak_upload_error_curve(
            qubits=qubits,
            rotation_angles=EQ26_ANGLES,
            multipliers=EQ26_MULTIPLIERS,
            state_count=100,
            seed=seed + qubits,
        )
        for entry in curve:
            logger.info(
                "EVALUATION_COMPLETED | check=eq26 | qubits=%d | uploads=%d | "
                "max_trace_norm_error=%.6g | bound=%.6g | ratio=%.4f",
                qubits,
                entry["total_uploads"],
                entry["max_trace_norm_error"],
                entry["bound"],
                entry["ratio"],
            )
        results[f"qubits_{qubits}"] = {
            "curve": curve,
            "bound_holds": all(entry["ratio"] <= 1.0 for entry in curve),
        }
    return results


def check_swap_test(seed: int) -> dict:
    """Compare the two-copy swap test with the exact purity of Bloch-ball states."""
    generator = torch.Generator().manual_seed(seed)
    states = density_from_bloch(sample_bloch_ball(1000, generator, torch.float32))
    exact = purity(states)
    estimate = swap_test_purity(states)
    error = (estimate - exact).abs().max().item()
    unexplained = (((estimate - exact) ** 2).mean() / exact.var(unbiased=False)).item()
    logger.info(
        "EVALUATION_COMPLETED | check=swap_test | copies=2 | qubits=3 | "
        "max_abs_error=%.6g | unexplained_variance_fraction=%.6g",
        error,
        unexplained,
    )
    return {
        "copies": 2,
        "qubits": 3,
        "states": 1000,
        "max_abs_error": error,
        "unexplained_variance_fraction": unexplained,
    }


def main(argv: list[str] | None = None) -> Path:
    """Run the checks and return the run directory."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)

    run_dir = args.outdir.resolve() / time.strftime("run_%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(run_dir / "run.log")
    config = {
        "seed": args.seed,
        "eq27_cases": EQ27_CASES,
        "eq26": {"angles": EQ26_ANGLES, "multipliers": EQ26_MULTIPLIERS},
    }
    write_json(run_dir / "config_snapshot.json", config)
    status = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": None,
        "candidate": {"experiment": "theory_checks"},
        "seed": args.seed,
        "repetition": 0,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "dataset": {
            "name": "analytic theory checks",
            "splits": {
                "eq27_lambda_grid": 201,
                "eq26_random_states": 100,
                "swap_test_states": 1000,
            },
            "preprocessing": "none; states are generated analytically",
            "subset": None,
        },
        # Evaluation only: nothing is selected. The contract still needs a valid
        # direction, so the one reported scalar per check is declared as errors
        # to be minimized.
        "selection": {
            "name": "none; evaluation only, nothing is selected",
            "direction": "minimize",
            "split": "not_applicable",
            "checkpoint": "not_applicable",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(run_dir / "config_snapshot.json"),
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }
    write_json(run_dir / "run_status.json", status)
    logger.info("RUN_STARTED | run_id=%s | seed=%d", run_dir.name, args.seed)
    try:
        logger.info(
            "DATASET_READY | name=theory_checks | eq27_grid=201 | eq26_states=100"
        )
        metrics = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_dir.name,
            "seed": args.seed,
            "eq27": check_eq27(),
            "eq26": check_eq26(args.seed),
            "swap_test": check_swap_test(args.seed),
        }
        _require_finite(metrics)
        write_json(run_dir / "metrics.json", metrics)
        logger.info("METRICS_WRITTEN | path=metrics.json")
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_sha256=sha256(run_dir / "metrics.json"),
        )
        write_json(run_dir / "run_status.json", status)
        logger.info("RUN_COMPLETED | run_id=%s", run_dir.name)
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(run_dir / "run_status.json", status)
        logger.exception("RUN_FAILED | run_id=%s", run_dir.name)
        raise
    return run_dir


def _require_finite(node: object) -> None:
    if isinstance(node, dict):
        for value in node.values():
            _require_finite(value)
    elif isinstance(node, list):
        for value in node:
            _require_finite(value)
    elif isinstance(node, float) and not math.isfinite(node):
        raise FloatingPointError("Non-finite value in theory-check metrics.")


if __name__ == "__main__":
    main()
