"""Check that a GPU computes the same kernels as the CPU before a sweep uses it.

For every encoding circuit at the given qubit counts, the fidelity Gram matrix
(FQK) and the Pauli expectation values of the projected kernel (PQK, XYZ1) of
random inputs are computed on the CPU and on ``--device``; the largest absolute
difference must stay below ``--tolerance``. The script also times one
simulation of a training-set-sized batch on both devices.

Both devices use complex128, so the results should agree to about 1e-13. The
downstream hyperparameter search can still diverge slightly, because an
ill-conditioned kernel ridge solve amplifies such differences.

Exit status 0 when every check passes, 1 otherwise (also when CUDA is not
available). ``utils/slurm_run_shards.sbatch`` runs this before a GPU sweep and
stops the job on failure, before any study is claimed.

Example (inside a GPU job)::

    python utils/check_device_equivalence.py --device cuda:0 \\
        --report outdir/device_checks/check.json
"""

from __future__ import annotations

import argparse
import logging
import platform
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from lib.circuits import CIRCUIT_NAMES, build_encoding_circuit  # noqa: E402
from lib.experiment_logging import utc_now, write_json  # noqa: E402
from lib.kernels import KernelSpec, embed, gram_matrix  # noqa: E402
from lib.statevector import simulate  # noqa: E402

logger = logging.getLogger("device_check")
FIDELITY = KernelSpec("FQK", None, None)
PROJECTED = KernelSpec("PQK", "gaussian", "XYZ1")


def _random_features(encoding, num_samples: int, rng: np.random.Generator):
    """Draw inputs inside the circuit's domain (paper feature range otherwise)."""
    low, high = (
        encoding.feature_bounds
        if encoding.feature_bounds is not None
        else (-np.pi / 2, np.pi / 2)
    )
    return rng.uniform(low, high, size=(num_samples, encoding.compiled.num_features))


def compare_circuit(
    name: str, num_qubits: int, num_layers: int, num_samples: int, device
):
    """Return the largest CPU / device differences of both kernels for one circuit."""
    encoding = build_encoding_circuit(name, num_qubits, num_qubits, num_layers, 0)
    features = _random_features(
        encoding, num_samples, np.random.default_rng(num_qubits)
    )
    fidelity = {}
    for target in ("cpu", device):
        states = embed(FIDELITY, encoding, features, target)
        fidelity[str(target)] = gram_matrix(FIDELITY, {}, states, states)
    expectations = {
        str(target): embed(PROJECTED, encoding, features, target)
        for target in ("cpu", device)
    }
    return {
        "circuit": name,
        "num_qubits": num_qubits,
        "num_layers": num_layers,
        "fqk_max_abs_diff": float(
            np.max(np.abs(fidelity["cpu"] - fidelity[str(device)]))
        ),
        "pqk_expectation_max_abs_diff": float(
            np.max(np.abs(expectations["cpu"] - expectations[str(device)]))
        ),
    }


def time_simulation(device, num_qubits: int, num_layers: int, num_samples: int) -> dict:
    """Time one batch simulation on the CPU and on the device."""
    encoding = build_encoding_circuit("HZY_CZ", num_qubits, num_qubits, num_layers, 0)
    features = _random_features(encoding, num_samples, np.random.default_rng(0))
    seconds = {}
    for target in ("cpu", device):
        simulate(encoding.compiled, features[:2], encoding.parameters, target)
        if str(target).startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        simulate(encoding.compiled, features, encoding.parameters, target)
        if str(target).startswith("cuda"):
            torch.cuda.synchronize()
        seconds[str(target)] = time.perf_counter() - started
    return {
        "circuit": "HZY_CZ",
        "num_qubits": num_qubits,
        "num_layers": num_layers,
        "num_samples": num_samples,
        "seconds": seconds,
        "speedup": seconds["cpu"] / seconds[str(device)],
    }


def main(argv: list[str] | None = None) -> int:
    """Run the checks, write the report and return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", required=True, help="Device to check, e.g. cuda:0")
    parser.add_argument("--report", type=Path, required=True, help="JSON report path")
    parser.add_argument("--qubits", type=int, nargs="+", default=[13, 15])
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--timing-qubits", type=int, default=15)
    parser.add_argument("--timing-layers", type=int, default=4)
    parser.add_argument("--timing-samples", type=int, default=240)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)sZ [%(levelname)s] %(message)s"
    )
    logging.Formatter.converter = time.gmtime
    # Qiskit logs every transpiler pass at INFO.
    logging.getLogger("qiskit").setLevel(logging.WARNING)

    report = {
        "started_at": utc_now(),
        "host": platform.node(),
        "device": args.device,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_name": None,
        "tolerance": args.tolerance,
        "comparisons": [],
        "timing": None,
        "passed": False,
    }
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            logger.error("DEVICE_CHECK_FAILED | reason=CUDA is not available")
            write_json(args.report, report)
            return 1
        report["device_name"] = torch.cuda.get_device_name(torch.device(args.device))
    device = torch.device(args.device)
    worst = 0.0
    for num_qubits in args.qubits:
        for name in CIRCUIT_NAMES:
            result = compare_circuit(
                name, num_qubits, args.layers, args.samples, device
            )
            report["comparisons"].append(result)
            worst = max(
                worst,
                result["fqk_max_abs_diff"],
                result["pqk_expectation_max_abs_diff"],
            )
            logger.info(
                "DEVICE_COMPARED | circuit=%s | qubits=%d | fqk_diff=%.2e | pqk_diff=%.2e",
                name,
                num_qubits,
                result["fqk_max_abs_diff"],
                result["pqk_expectation_max_abs_diff"],
            )
    report["timing"] = time_simulation(
        device, args.timing_qubits, args.timing_layers, args.timing_samples
    )
    report["passed"] = bool(worst <= args.tolerance)
    report["completed_at"] = utc_now()
    write_json(args.report, report)
    logger.info(
        "DEVICE_CHECK_%s | worst_diff=%.2e | tolerance=%.0e | speedup=%.1f | report=%s",
        "PASSED" if report["passed"] else "FAILED",
        worst,
        args.tolerance,
        report["timing"]["speedup"],
        args.report,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
