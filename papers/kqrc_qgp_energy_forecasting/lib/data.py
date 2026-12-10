"""GoiEner smart-meter data (substitute for the paper's E.ON set): loading, customer
selection, rolling forecast windows and scaling.

The paper (arXiv:2605.24252, Sec. II A, App. B) uses hourly winter consumption of 103
households, a subset of the 15 most correlated customers (indices 1-15), QGP groups and
KQRC-RM triplets defined by those indices, and rolling windows of 15 training hours
followed by a 5-hour forecast (5 realizations). The E.ON data is not public, so the
same construction is applied to the GoiEner substitute with the declared rules below
(fixed before any result; README, Data):

* window: hours ending 2017-12-01 01:00 .. 2018-02-01 00:00 (1488 h, none imputed);
* exclusion: customers whose mean consumption in the window is below
  ``min_mean_kwh`` (inactive meters);
* the 103 customers: the first 103 of the acquisition rank order
  (``subset_manifest.json``) that pass the exclusion; the 100-customer set is the
  first 100 of those;
* the "15 most correlated": greedy on Pearson correlations over the selection period
  (before every forecast window): start from the most correlated pair, then add the
  customer with the highest mean correlation to the chosen set; paper index = order
  of addition (1-based);
* forecast windows: configured start timestamps of the 15-hour training window.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from runtime_lib.data_paths import resolve_data_root as _resolve_shared_root

logger = logging.getLogger(__name__)

PAPER_NAME = "kqrc_qgp_energy_forecasting"
DATASET_SLUG = "goiener_smart_meters"
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

# Paper index sets (App. B, Fig. 9d), in terms of the 1-based correlated-subset index.
QGP_GROUPS = {"A": (1, 2, 4, 8, 11), "B": (3, 7, 9, 10, 15), "C": (1, 2, 3, 4, 5)}
KQRC_TRIPLETS = {"A": (4, 8, 11), "B": (1, 2, 4), "C": (1, 4, 11)}


def require(mapping: dict, key: str, where: str):
    """Return ``mapping[key]`` or fail with the dotted config path."""
    if key not in mapping:
        raise KeyError(f"Missing required config key '{where}.{key}'")
    return mapping[key]


PROJECT_DIR = Path(__file__).resolve().parents[1]


def resolve_data_root(cfg: dict) -> Path:
    """Directory holding the GoiEner subset (``<data root>/<paper>/goiener_smart_meters``).

    The data root follows the shared runtime: ``--data-root`` / ``cfg["data_root"]``,
    then ``DATA_DIR``, then ``<repo>/data``. A relative root is resolved against this
    paper folder. ``configs/defaults.json`` sets ``"../../data"`` (the repository data
    root) because the runtime's own fallback detects the paper folder as the repository
    root (it contains an ``implementation.py``) once it has changed into it.
    """
    return (
        _resolve_shared_root(cfg.get("data_root"), PROJECT_DIR)
        / PAPER_NAME
        / DATASET_SLUG
    )


@dataclass(frozen=True)
class SmartMeterData:
    """Hourly consumption of the selected customers over the analysis window.

    Attributes
    ----------
    timestamps : list of str
        End-of-interval timestamps, length ``T``.
    values : numpy.ndarray
        kWh per hour, shape ``(T, C)``; column ``c`` is customer ``ids[c]``.
    ids : list of str
        Anonymised (hashed) customer IDs in pool order.
    fingerprint : str
        SHA-256 of the value matrix and IDs (dataset identity for run_status).
    """

    timestamps: list
    values: np.ndarray
    ids: list
    fingerprint: str

    def index_of(self, timestamp: str) -> int:
        """Row index of an end-of-interval timestamp."""
        try:
            return self.timestamps.index(timestamp)
        except ValueError as exc:
            raise KeyError(
                f"timestamp {timestamp!r} is outside the analysis window"
            ) from exc


def _read_series(path: Path, start: str, end: str) -> tuple[list, np.ndarray]:
    stamps, values = [], []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            stamp = row["timestamp"]
            if start <= stamp <= end:
                if row["imputed"] != "0":
                    raise ValueError(
                        f"{path.name}: imputed hour {stamp} inside the window"
                    )
                stamps.append(stamp)
                values.append(float(row["kWh"]))
    return stamps, np.asarray(values, dtype=np.float64)


def load_smart_meter(cfg: dict) -> SmartMeterData:
    """Load the customer pool for the analysis window and apply the exclusion rule.

    Parameters
    ----------
    cfg : dict
        Resolved config; uses ``dataset.window_start``, ``dataset.window_end``,
        ``dataset.min_mean_kwh``, ``dataset.n_customers`` and the data root.

    Returns
    -------
    SmartMeterData
        The first ``n_customers`` customers of the acquisition rank order that pass
        the exclusion rule.

    Raises
    ------
    FileNotFoundError
        If the data directory or a listed series is missing.
    ValueError
        If a series has gaps or imputed hours in the window, or too few customers pass.
    """
    dataset = require(cfg, "dataset", "")
    start = require(dataset, "window_start", "dataset")
    end = require(dataset, "window_end", "dataset")
    min_mean = float(require(dataset, "min_mean_kwh", "dataset"))
    n_customers = int(require(dataset, "n_customers", "dataset"))
    root = resolve_data_root(cfg)
    manifest_path = root / "subset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} not found; acquire the data first (README, Data section)"
        )
    ranked = json.loads(manifest_path.read_text(encoding="utf-8"))[
        "selected_users_in_rank_order"
    ]
    timestamps, columns, ids = None, [], []
    excluded = 0
    for user in ranked:
        stamps, series = _read_series(root / "imp_csv" / f"{user}.csv", start, end)
        if timestamps is None:
            timestamps = stamps
        elif stamps != timestamps:
            raise ValueError(f"{user}: timestamps differ from the first series")
        if series.mean() < min_mean:
            excluded += 1
            continue
        columns.append(series)
        ids.append(user)
        if len(ids) == n_customers:
            break
    if len(ids) < n_customers:
        raise ValueError(f"only {len(ids)} customers pass min_mean_kwh={min_mean}")
    values = np.stack(columns, axis=1)
    digest = hashlib.sha256(values.tobytes() + "".join(ids).encode()).hexdigest()
    logger.info(
        "Loaded %d customers x %d hours (%s .. %s); excluded %d inactive before the cut",
        len(ids),
        len(timestamps),
        timestamps[0],
        timestamps[-1],
        excluded,
    )
    return SmartMeterData(
        timestamps=timestamps, values=values, ids=ids, fingerprint=digest
    )


def correlated_subset(data: SmartMeterData, selection_end: str, size: int) -> list[int]:
    """Greedy "most correlated" subset; returns pool column indices in paper-index order.

    Correlations use only hours up to and including ``selection_end`` (before every
    forecast window), so no forecast hour influences the subset.
    """
    stop = data.index_of(selection_end) + 1
    corr = np.corrcoef(data.values[:stop].T)
    np.fill_diagonal(corr, -np.inf)
    first, second = np.unravel_index(np.argmax(corr), corr.shape)
    chosen = [int(first), int(second)]
    np.fill_diagonal(corr, np.nan)
    while len(chosen) < size:
        remaining = [c for c in range(corr.shape[0]) if c not in chosen]
        scores = [np.nanmean(corr[c, chosen]) for c in remaining]
        chosen.append(remaining[int(np.argmax(scores))])
    return chosen


def paper_index_map(data: SmartMeterData, dataset_cfg: dict) -> dict[int, int]:
    """Map paper customer index (1..15) to a pool column, by the greedy rule."""
    columns = correlated_subset(
        data,
        require(dataset_cfg, "selection_end", "dataset"),
        int(require(dataset_cfg, "correlated_size", "dataset")),
    )
    return {index + 1: column for index, column in enumerate(columns)}


@dataclass(frozen=True)
class ForecastWindow:
    """One realization: training hours ``[start, start + n_train)``, then ``n_test`` hours."""

    start: int
    n_train: int
    n_test: int

    @property
    def train(self) -> slice:
        return slice(self.start, self.start + self.n_train)

    @property
    def test(self) -> slice:
        return slice(self.start + self.n_train, self.start + self.n_train + self.n_test)

    @property
    def origin(self) -> int:
        """Index of the last observed (training) hour."""
        return self.start + self.n_train - 1


def forecast_windows(data: SmartMeterData, protocol: dict) -> list[ForecastWindow]:
    """The configured rolling windows (one per realization)."""
    n_train = int(require(protocol, "n_train", "protocol"))
    n_test = int(require(protocol, "n_test", "protocol"))
    windows = []
    for stamp in require(protocol, "window_starts", "protocol"):
        window = ForecastWindow(data.index_of(stamp), n_train, n_test)
        if window.test.stop > len(data.timestamps):
            raise ValueError(f"window starting {stamp} runs past the analysis window")
        windows.append(window)
    return windows


@dataclass(frozen=True)
class MinMaxScaler:
    """Per-column min-max scaling fitted on training hours only."""

    low: np.ndarray
    span: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> MinMaxScaler:
        low = values.min(axis=0)
        span = values.max(axis=0) - low
        # A flat training window has no scale; keep unit span so inverse == shift.
        return cls(low=low, span=np.where(span > 0, span, 1.0))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.low) / self.span

    def inverse(self, scaled: np.ndarray) -> np.ndarray:
        return scaled * self.span + self.low


def build_dataloader(cfg: dict, split: str) -> DataLoader:
    """One-step multivariate pairs (x_t -> x_{t+1}) of the first window, scaled.

    Used for the Phase 2 data check and the QGP mapping; ``split`` is ``"train"``
    (pairs inside the 15 training hours) or ``"test"`` (the 5 forecast targets with
    their preceding hour).
    """
    data = load_smart_meter(cfg)
    dataset_cfg = cfg["dataset"]
    index = paper_index_map(data, dataset_cfg)
    group = [index[i] for i in QGP_GROUPS[require(dataset_cfg, "group", "dataset")]]
    window = forecast_windows(data, require(cfg, "protocol", ""))[0]
    series = data.values[:, group]
    scaler = MinMaxScaler.fit(series[window.train])
    scaled = scaler.transform(series)
    if split == "train":
        rows = np.arange(window.train.start, window.train.stop - 1)
    elif split == "test":
        rows = np.arange(window.test.start - 1, window.test.stop - 1)
    else:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    inputs = torch.as_tensor(scaled[rows])
    targets = torch.as_tensor(scaled[rows + 1])
    return DataLoader(
        TensorDataset(inputs, targets), batch_size=len(rows), shuffle=False
    )
