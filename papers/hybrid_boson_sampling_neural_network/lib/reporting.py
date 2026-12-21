"""Read sweep artifacts, verify their coverage, and hold the paper's reference values.

Every number reported or plotted by ``utils/`` comes from a sweep directory written by
``lib.runner.run_sweep``:

```text
<sweep_dir>/
|-- sweep_status.json    expected_runs, one entry per candidate run
|-- config_snapshot.json resolved sweep config
|-- metrics.json         {"records": [...], "summary": [...]}
`-- runs/<cNNNN_slug>/   run_status.json, metrics.json, run.log
```

Paper values are transcribed from arXiv:2510.13332v2. Table I, Table II and the
numbers quoted in the text are exact. Values read off figures carry a reading
uncertainty of about one percentage point and are labelled ``figure-read``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_DIR / "results"

DATASETS = ("ionosphere", "spambase", "mnist", "fashion_mnist")
DATASET_LABELS = {
    "ionosphere": "Ionosphere",
    "spambase": "Spambase",
    "mnist": "MNIST",
    "fashion_mnist": "Fashion-MNIST",
}

# Table I (exact, percent). "nn" is the paper's "Neural Network" / "CNN" column.
PAPER_TABLE1 = {
    "ionosphere": {"quantum": 93.24, "linear": 86.20, "sigmoid": 64.79, "nn": 64.79},
    "spambase": {"quantum": 90.84, "linear": 89.49, "sigmoid": 79.28, "nn": 60.50},
    "mnist": {"quantum": 92.94, "linear": 91.82, "sigmoid": 83.17, "nn": 80.31},
    "fashion_mnist": {"quantum": 82.89, "linear": 80.36, "sigmoid": 35.77, "nn": 60.76},
}
# Std of the n=5 quantum result quoted on p. 7 (exact, percent).
PAPER_TABLE1_STD = {
    "ionosphere": 2.1,
    "spambase": 0.9,
    "mnist": 0.5,
    "fashion_mnist": 0.8,
}

# Fig. 2, quantum kernel accuracy for n = 1..5 (figure-read, percent).
PAPER_FIG2 = {
    "ionosphere": [87.5, 88.7, 91.7, 92.2, 93.2],
    "spambase": [87.4, 88.1, 89.7, 90.3, 90.8],
    "mnist": [88.0, 91.1, 92.8, 92.8, 92.9],
    "fashion_mnist": [78.0, 80.5, 82.0, 82.0, 82.9],
}

# Table II (exact; mean +/- std as printed, fractions).
PAPER_TABLE2 = {
    "spambase": {
        "mi_mean_raw": (0.06, 0.0008),
        "mi_mean_embedded": (0.15, 0.007),
        "mse_reconstruction": (0.001, 0.00008),
        "linear_svm_raw": (0.89, 0.006),
        "linear_svm_embedded": (0.86, 0.005),
    },
    "mnist": {
        "mi_mean_raw": (0.07, 0.0009),
        "mi_mean_embedded": (0.30, 0.004),
        "mse_reconstruction": (0.01, 0.0002),
        "linear_svm_raw": (0.92, 0.004),
        "linear_svm_embedded": (0.91, 0.01),
    },
    "fashion_mnist": {
        "mi_mean_raw": (0.26, 0.004),
        "mi_mean_embedded": (0.43, 0.01),
        "mse_reconstruction": (0.01, 0.0005),
        "linear_svm_raw": (0.80, 0.008),
        "linear_svm_embedded": (0.81, 0.009),
    },
}

# Fig. 7 text (p. 9, exact): JSD and Chernoff readout count at eps = 0.1, n = 3,
# one iteration. The paper does not say whether train or test pairs are used.
PAPER_FIG7 = {
    "ionosphere": {"jsd": 0.31, "n_readout": 6},
    "spambase": {"jsd": 0.06, "n_readout": 34},
    "mnist": {"jsd": 0.43, "n_readout": 4},
    "fashion_mnist": {"jsd": 0.40, "n_readout": 4},
}

# Fig. 8, MNIST n = 3, m = l = 12 (figure-read, percent). Fig. 8a at M = 100 is
# also quoted exactly in the text as 91.6 +/- 0.01 %.
PAPER_FIG8 = {
    "shots": {
        10: 89.9,
        30: 90.7,
        100: 91.6,
        300: 92.2,
        1000: 92.2,
        3000: 92.3,
        10000: 92.4,
    },
    "tbu_loss": {0.0: 92.8, 0.0025: 92.3, 0.005: 92.3, 0.0075: 92.0, 0.01: 92.0},
    "phase_noise": {0.0: 92.7, 0.02: 92.2, 0.04: 91.8, 0.06: 91.7},
    "v_hom": {0.93: 92.4, 0.95: 92.5, 0.97: 92.7, 0.99: 92.8, 1.0: 92.8},
}

# Fig. 9, MNIST m = l = 12, n = 1..5 (figure-read, percent). Keys: hidden layers.
PAPER_FIG9 = {
    0: [88.0, 91.0, 93.0, 93.0, 93.0],
    1: [86.0, 89.0, 92.0, 92.0, 92.0],
    2: [81.0, 87.0, 89.0, 89.0, 90.5],
}

# Fig. 3b heatmap, MNIST n = 3 (figure-read, percent). Rows m = 3..12, columns
# l = 1..12. The m = 3, l = 1 cell has no readable label.
PAPER_FIG3B = {
    3: [None, 45, 56, 69, 70, 72, 72, 72, 73, 75, 78, 81],
    4: [31, 59, 73, 77, 80, 81, 83, 84, 87, 88, 88, 88],
    5: [32, 71, 80, 82, 82, 86, 87, 89, 89, 90, 90, 91],
    6: [32, 73, 82, 83, 86, 87, 89, 89, 90, 91, 91, 91],
    7: [32, 73, 82, 84, 87, 88, 88, 90, 91, 92, 92, 92],
    8: [32, 75, 82, 85, 87, 88, 89, 91, 92, 92, 92, 92],
    9: [34, 76, 82, 85, 86, 87, 88, 91, 91, 92, 92, 92],
    10: [32, 74, 82, 84, 87, 88, 90, 91, 92, 92, 92, 93],
    11: [32, 74, 81, 85, 87, 88, 89, 91, 92, 92, 93, 93],
    12: [33, 74, 82, 84, 86, 88, 89, 91, 92, 92, 93, 93],
}


def load_sweep_index(argv: list[str] | None, description: str) -> dict[str, Path]:
    """Parse ``--sweeps <index.json>`` and return {role: sweep directory}.

    Relative directories in the index are resolved against the paper folder, so the
    same index works from any working directory.

    Parameters
    ----------
    argv : list of str or None
        Command-line arguments; ``None`` reads ``sys.argv``.
    description : str
        Help text of the calling script.

    Returns
    -------
    dict
        Role name to absolute sweep directory.
    """
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--sweeps",
        type=Path,
        required=True,
        help="JSON file mapping roles (table1_mnist_original, fig5_mnist, ...) to sweep dirs",
    )
    args = parser.parse_args(argv)
    index = read_json(args.sweeps)
    return {
        role: path if path.is_absolute() else PAPER_DIR / path
        for role, path in ((role, Path(value)) for role, value in index.items())
    }


def read_json(path: Path) -> dict:
    """Read one JSON artifact.

    Parameters
    ----------
    path : pathlib.Path
        File to read.

    Returns
    -------
    dict
        Parsed content.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_sweep(sweep_dir: Path) -> dict:
    """Compare a sweep's planned runs with the runs that completed with valid metrics.

    A run counts as observed only when its ``run_status.json`` is ``COMPLETED``, its
    metrics file is readable, and every accuracy in it is finite. Candidates are
    compared by their JSON form, so a duplicated candidate is reported.

    Parameters
    ----------
    sweep_dir : pathlib.Path
        Sweep directory written by ``lib.runner.run_sweep``.

    Returns
    -------
    dict
        ``config_name``, ``sweep_status``, ``expected``, ``observed``, ``missing``,
        ``invalid``, ``duplicates`` and ``complete`` (bool).
    """
    sweep_dir = Path(sweep_dir)
    status = read_json(sweep_dir / "sweep_status.json")
    config = read_json(sweep_dir / "config_snapshot.json")
    seen: dict[str, str] = {}
    duplicates, invalid, missing = [], [], []
    for entry in status["runs"]:
        key = json.dumps(entry["candidate"], sort_keys=True)
        if key in seen:
            duplicates.append(entry["run_id"])
        seen[key] = entry["run_id"]
        run_status_path = sweep_dir / entry["run_status"]
        metrics_path = sweep_dir / entry["metrics_path"]
        if not run_status_path.exists() or not metrics_path.exists():
            missing.append(entry["run_id"])
            continue
        if read_json(run_status_path)["status"] != "COMPLETED":
            invalid.append(entry["run_id"])
            continue
        accuracies = list(_accuracies(read_json(metrics_path)))
        if not accuracies or not all(math.isfinite(value) for value in accuracies):
            invalid.append(entry["run_id"])
    observed = len(status["runs"]) - len(missing) - len(invalid) - len(duplicates)
    expected = status["expected_runs"]
    return {
        "config_name": config["experiment"]["name"],
        "sweep_status": status["status"],
        "expected": expected,
        "observed": observed,
        "missing": missing,
        "invalid": invalid,
        "duplicates": duplicates,
        "complete": status["status"] == "COMPLETED" and observed == expected,
    }


def _accuracies(metrics: dict):
    for record in metrics["records"]:
        for key, value in record.items():
            if key == "test_accuracy":
                yield float(value)
            elif isinstance(value, dict) and "test_accuracy" in value:
                yield float(value["test_accuracy"])


def sweep_metrics(sweep_dir: Path) -> dict:
    """Return the sweep-level ``metrics.json`` (all records and the summary)."""
    return read_json(Path(sweep_dir) / "metrics.json")


def sweep_config(sweep_dir: Path) -> dict:
    """Return the sweep's resolved ``config_snapshot.json``."""
    return read_json(Path(sweep_dir) / "config_snapshot.json")


def scope_label(sweep_dir: Path) -> str:
    """Result-scope label for a sweep, following the reproduction's validity policy.

    ``paper-accurate`` needs the paper's data and hyperparameters with at least three
    repetitions; fewer repetitions give ``partial`` (two) or ``preliminary`` (one).
    The count is the smallest number of repetitions behind any summary row.
    """
    count = min(row["n_repetitions"] for row in sweep_metrics(sweep_dir)["summary"])
    if count >= 3:
        return "paper-accurate"
    return "partial" if count == 2 else "preliminary"


def save_figure(figure, name: str, sweep_dirs) -> list[Path]:
    """Save a figure as PNG into ``results/`` and into every source sweep directory.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to save.
    name : str
        File stem, e.g. ``fig2_photons``.
    sweep_dirs : iterable of pathlib.Path
        Sweep directories the figure was built from.

    Returns
    -------
    list of pathlib.Path
        Written files.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    targets = [RESULTS_DIR / f"{name}.png"]
    targets += [Path(sweep_dir) / f"{name}.png" for sweep_dir in sweep_dirs]
    for target in targets:
        figure.savefig(target, dpi=150, bbox_inches="tight")
    return targets


# Sequential blue ramp (light -> dark) for the ordered photon count n = 1..5, with a
# distinct marker per n as secondary encoding. Grey is reserved for paper values.
PHOTON_COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
PHOTON_MARKERS = ["o", "P", "^", "s", "D"]
PAPER_GREY = "#666666"
GRID_COLOR = "#e7e7e7"


def mean_std_by(records: list[dict], key, value) -> dict:
    """Group records by ``key(record)`` and return {group: (mean, sample std)} of
    ``value(record)``, scaled to percent."""
    import numpy as np

    groups: dict = {}
    for record in records:
        groups.setdefault(key(record), []).append(100 * value(record))
    return {
        group: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
        for group, v in sorted(groups.items())
    }


def photon_line(axes, xs, means, stds, n: int, **kwargs) -> None:
    """Plot one photon-number series with error bars in the shared photon style."""
    axes.errorbar(
        xs,
        means,
        yerr=stds,
        color=PHOTON_COLORS[n - 1],
        marker=PHOTON_MARKERS[n - 1],
        markersize=5,
        linewidth=2,
        capsize=2,
        label=f"n = {n}",
        **kwargs,
    )


def scope_note(figure, text: str) -> None:
    """Write the result-scope label in the bottom-right corner of a figure."""
    figure.text(
        0.995, 0.005, text, ha="right", va="bottom", fontsize=7, color="#666666"
    )


def style_axes(axes) -> None:
    """Recessive grid and spines shared by every figure."""
    axes.grid(True, color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color("#c2c2c2")
    axes.tick_params(colors="#666666")
