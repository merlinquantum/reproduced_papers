"""Check that the current SPT generator reproduces the cached E6 inputs.

Regenerates instance 0 of each requested case with the current ``lib/spt.py``
and compares every array with the cache read by the E6 primary run.

Usage (from the paper folder)::

    PYTHONPATH=../.. .venv/bin/python utils/check_spt_cache_equivalence.py \
        outdir/run_20261210-175504 --cases trs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import spt  # noqa: E402
from lib.data import rng_for, spt_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--cases", nargs="+", default=["trs"])
    parser.add_argument("--instance", type=int, default=0)
    args = parser.parse_args()
    cfg = json.loads((args.run_dir / "config_snapshot.json").read_text())
    gen = cfg["data"]["spt"]
    for case in args.cases:
        cached_arrays, identity = spt_dataset(cfg, case, args.instance)
        fresh = spt.generate_case(
            case,
            gen["n_qubits"],
            gen["n_per_phase"],
            gen["n_snapshots"],
            gen["noise_scale"],
            rng_for(args.instance, "train"),
        )
        print(f"{case}: cache {identity.get('cache')}")
        for key, value in fresh.items():
            stored = np.asarray(cached_arrays[key])
            if stored.shape != value.shape:
                print(f"  {key}: shape {stored.shape} vs {value.shape}")
            elif value.dtype.kind in "fc":
                print(f"  {key}: max|diff| {float(np.max(np.abs(stored - value))):.3g}")
            else:
                print(f"  {key}: {int(np.sum(stored != value))} of {value.size} differ")


if __name__ == "__main__":
    main()
