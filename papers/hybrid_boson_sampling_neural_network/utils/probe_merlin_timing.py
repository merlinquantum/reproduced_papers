"""Time one kernel block (forward + backward) for the MerLin and reference kernels.

Usage (from the paper folder)::

    python utils/probe_merlin_timing.py --device cuda:0 --output results/merlin_timing_probe.json

For each case it times ``kernel_block`` on random embeddings for
``merlin_fidelity`` and ``boson_indistinguishable``, checks that both agree, and
extrapolates one training epoch (all upper blocks of the ``N_train x N_train``
Gram matrix, forward and backward) and one evaluation (train Gram + test-vs-train,
forward only).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

import torch  # noqa: E402
from lib.kernels import KernelSpec, kernel_block  # noqa: E402
from lib.mesh import n_circuit_parameters  # noqa: E402

logger = logging.getLogger("probe_merlin_timing")

# (label, m, n, block, n_train, n_test): Phase 3 split sizes.
CASES = (
    ("ionosphere_n5", 6, 5, 280, 280, 71),
    ("ionosphere_n2", 6, 2, 280, 280, 71),
    ("mnist_n3", 12, 3, 256, 4285, 715),
)


def _time_block(spec, left, right, backward: bool) -> float:
    if left.is_cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    if backward:
        left = left.detach().requires_grad_(True)
        right = right.detach().requires_grad_(True)
        kernel_block(left, right, spec).sum().backward()
    else:
        with torch.no_grad():
            kernel_block(left, right, spec)
    if left.is_cuda:
        torch.cuda.synchronize()
    return time.perf_counter() - started


def probe_case(label, n_modes, n_photons, block, n_train, n_test, device) -> dict:
    """Time both kernels on one ``block x block`` block; extrapolate an epoch."""
    generator = torch.Generator().manual_seed(0)
    width = n_circuit_parameters(n_modes, n_modes)
    left = torch.rand(block, width, generator=generator).to(device)
    right = torch.rand(block, width, generator=generator).to(device)
    blocks_train = math.ceil(n_train / block)
    upper_blocks = blocks_train * (blocks_train + 1) // 2
    eval_blocks = upper_blocks + math.ceil(n_test / block) * blocks_train
    result = {"case": label, "m": n_modes, "n": n_photons, "block": block}
    values = {}
    for kind in ("merlin_fidelity", "boson_indistinguishable"):
        spec = KernelSpec(
            kind=kind,
            n_modes=n_modes,
            depth=n_modes,
            n_photons=n_photons,
            complex_dtype=torch.complex64,
        )
        _time_block(spec, left[:8], right[:8], backward=True)  # warm-up and caches
        forward = _time_block(spec, left, right, backward=False)
        train = _time_block(spec, left, right, backward=True)
        with torch.no_grad():
            values[kind] = kernel_block(left[:32], right[:32], spec).double().cpu()
        result[kind] = {
            "block_forward_s": forward,
            "block_forward_backward_s": train,
            "epoch_train_s_estimate": train * upper_blocks,
            "evaluation_s_estimate": forward * eval_blocks,
        }
        logger.info("PROBE | %s | kernel=%s | %s", label, kind, result[kind])
    result["max_abs_difference_32x32"] = float(
        (values["merlin_fidelity"] - values["boson_indistinguishable"]).abs().max()
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = torch.device(args.device)
    results = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "cases": [probe_case(*case, device=device) for case in CASES],
    }
    import merlin
    import perceval

    results["merlin"] = merlin.__version__
    results["perceval"] = perceval.__version__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("PROBE_WRITTEN | %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
