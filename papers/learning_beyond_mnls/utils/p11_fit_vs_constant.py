"""Compare P11 final train MSE with the train-label variance (the constant-predictor MSE).

Usage::

    python utils/p11_fit_vs_constant.py --config configs/<p11 config>.json \
        (--records outdir/<run>/records.json | --log outdir/<run>/run.log) --name <stem>

A ratio train_mse / Var(y_train) near 1 means the trained photonic model fits the
training labels no better than their mean; above 1 means worse. ``--log`` reads the
final ``step=<max>/<max>`` training lines of a run that was stopped before writing
``records.json``. Labels are regenerated from the same keyed data streams with
``n_test = 0`` (the train streams do not depend on the test set); no model is trained.
Writes ``results/<name>.json``.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER_DIR))
sys.path.insert(0, str(PAPER_DIR.parents[1]))

from lib.experiments import overparameterised_dataset  # noqa: E402
from lib.photonic_experiments import photonic_spectrum  # noqa: E402

FINAL_STEP = re.compile(
    r"(\w+) n=(\d+) m=(\d+) rep=(\d+) init=(\w+) \| optimizer=\w+ \| "
    r"step=(\d+)/(\d+) \| train_mse=([0-9.eE+-]+)"
)


def fits_from_records(path: Path) -> list[dict]:
    records = json.loads(path.read_text())
    records = records["records"] if isinstance(records, dict) else records
    return [r for r in records if "init" in r]


def fits_from_log(path: Path) -> list[dict]:
    fits = []
    for line in path.read_text().splitlines():
        match = FINAL_STEP.search(line)
        if match and match.group(6) == match.group(7):
            encoding, n, m, rep, init, _, _, mse = match.groups()
            fits.append(
                {
                    "encoding": encoding,
                    "n_photons": int(n),
                    "n_modes": int(m),
                    "repetition": int(rep),
                    "init": init,
                    "train_mse": float(mse),
                }
            )
    return fits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--records")
    source.add_argument("--log")
    parser.add_argument("--name", required=True, help="output stem under results/")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    params = json.loads(Path(args.config).read_text())["params"]["p11_photonic_vs_mnls"]
    params = dict(params, n_test=0)
    fits = (
        fits_from_records(Path(args.records))
        if args.records
        else fits_from_log(Path(args.log))
    )
    case_M = {
        (c["encoding"], c["n_photons"], c["n_modes"]): c["M"] for c in params["cases"]
    }
    rows = []
    for fit in fits:
        case = (fit["encoding"], fit["n_photons"], fit["n_modes"])
        _, _, omegas = photonic_spectrum(*case)
        y = overparameterised_dataset(
            params,
            args.seed,
            omegas,
            True,
            case_M[case],
            ("p11", *case, case_M[case], fit["repetition"]),
        )["y_train"]
        rows.append(
            {
                **{
                    k: fit[k]
                    for k in ("encoding", "n_photons", "n_modes", "repetition", "init")
                },
                "M": case_M[case],
                "train_mse": fit["train_mse"],
                "label_variance": float(np.var(y)),
                "label_mean_square": float(np.mean(y**2)),
                "ratio_to_variance": fit["train_mse"] / float(np.var(y)),
            }
        )
    out = PAPER_DIR / "results" / f"{args.name}.json"
    out.write_text(
        json.dumps({"source": args.records or args.log, "fits": rows}, indent=2)
    )
    for r in rows:
        print(
            f"{r['encoding']} ({r['n_photons']},{r['n_modes']}) rep={r['repetition']} "
            f"{r['init']}: train_mse={r['train_mse']:.3e} var(y)={r['label_variance']:.3e} "
            f"ratio={r['ratio_to_variance']:.3f}"
        )
    print(out)


if __name__ == "__main__":
    main()
