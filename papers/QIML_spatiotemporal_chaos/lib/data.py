"""Kuramoto–Sivashinsky (KS) data access for the QIML reproduction.

The authors' KS array (Zenodo record 16994052, ``KS_data.npy``) has shape
``(trajectory, time, space) = (1200, 2000, 512)`` in float64. This repository
stores the leading 300 trajectories as
``data/QIML_spatiotemporal_chaos/ks/KS_data_traj0000-0299.npy`` (see LOG.md,
Data Acquisition Log).

Conventions that, if broken, silently corrupt results:

* Splits are made at the **trajectory** level with a dedicated ``split_seed``,
  so no test trajectory contributes training pairs or prior statistics. The
  released code drew KS priors from trajectories 0–499 regardless of its random
  split (LOG.md D9); here every prior is fitted on training trajectories only.
* A training pair is ``(u_{t-1}, u_t)`` for ``t`` in ``[t_start, t_end)``, which
  matches the authors' ``train_a = data[:, T_in-1:T_out-1]`` /
  ``train_u = data[:, T_in:T_out]`` with ``T_in = 200``.
* Field values are used unnormalised, as in the released KS script.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from runtime_lib.data_paths import paper_data_dir

logger = logging.getLogger(__name__)

PAPER_NAME = "QIML_spatiotemporal_chaos"
SPLIT_NAMES = ("train", "val", "test")


@dataclass
class KSSplits:
    """Trajectory-level KS splits after subsetting and spatial subsampling.

    Attributes
    ----------
    trajectories : dict[str, numpy.ndarray]
        Arrays of shape ``(n_traj, n_time, n_space)`` per split, float32.
    indices : dict[str, list[int]]
        Source-file trajectory indices per split.
    info : dict
        Provenance (file path, checksum prefix, subset, preprocessing).
    """

    trajectories: dict[str, np.ndarray]
    indices: dict[str, list[int]]
    info: dict[str, Any] = field(default_factory=dict)


def _require(cfg: dict, key: str) -> Any:
    if key not in cfg:
        raise KeyError(f"Missing required dataset config key: dataset.{key}")
    return cfg[key]


def resolve_ks_path(cfg: dict) -> Path:
    """Return the KS ``.npy`` path under the shared data root.

    Parameters
    ----------
    cfg : dict
        Resolved run configuration (needs ``data_root`` and ``dataset.file``).

    Returns
    -------
    pathlib.Path
        Existing data file.

    Raises
    ------
    FileNotFoundError
        If the file is absent; run ``utils/fetch_data.py --only ks`` first.
    """
    data_dir = paper_data_dir(PAPER_NAME, cfg.get("data_root"), ensure_exists=False)
    path = data_dir / _require(cfg["dataset"], "file")
    if not path.exists():
        raise FileNotFoundError(
            f"KS data not found at {path}. Run "
            "`python papers/QIML_spatiotemporal_chaos/utils/fetch_data.py --only ks`."
        )
    return path


def _file_fingerprint(path: Path, n_bytes: int = 1 << 20) -> str:
    """SHA-256 of the file size and first MiB (cheap identity check for 2.5 GB files)."""
    digest = hashlib.sha256(str(path.stat().st_size).encode())
    with path.open("rb") as handle:
        digest.update(handle.read(n_bytes))
    return digest.hexdigest()


def split_trajectory_indices(
    n_trajectories: int, fractions: list[float], split_seed: int
) -> dict[str, list[int]]:
    """Split trajectory indices into train/val/test with a dedicated seed.

    Parameters
    ----------
    n_trajectories : int
        Number of trajectories used (leading trajectories of the file).
    fractions : list of float
        Train, validation and test fractions; must sum to 1.
    split_seed : int
        Seed of the permutation, independent of the model seed.

    Returns
    -------
    dict
        ``{"train": [...], "val": [...], "test": [...]}`` sorted index lists.
    """
    if len(fractions) != 3 or not np.isclose(sum(fractions), 1.0):
        raise ValueError(
            f"dataset.split_fractions must be three numbers summing to 1, got {fractions}"
        )
    permutation = np.random.default_rng(split_seed).permutation(n_trajectories)
    n_train = int(round(fractions[0] * n_trajectories))
    n_val = int(round(fractions[1] * n_trajectories))
    if min(n_train, n_val, n_trajectories - n_train - n_val) < 1:
        raise ValueError(
            f"Split of {n_trajectories} trajectories by {fractions} leaves an empty split"
        )
    parts = np.split(permutation, [n_train, n_train + n_val])
    return {
        name: sorted(int(i) for i in part) for name, part in zip(SPLIT_NAMES, parts)
    }


def load_ks_splits(cfg: dict) -> KSSplits:
    """Load the configured KS subset and split it by trajectory.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with a ``dataset`` section containing ``file``,
        ``n_trajectories``, ``split_fractions``, ``split_seed``, ``t_start``,
        ``t_end`` and ``space_stride``.

    Returns
    -------
    KSSplits
        Float32 trajectories restricted to ``[t_start - 1, t_end)`` in time so
        that the first training input ``u_{t_start-1}`` is available.
    """
    ds = cfg["dataset"]
    path = resolve_ks_path(cfg)
    source = np.load(path, mmap_mode="r")
    n_available = source.shape[0]
    n_trajectories = int(_require(ds, "n_trajectories"))
    if n_trajectories > n_available:
        raise ValueError(
            f"dataset.n_trajectories={n_trajectories} exceeds {n_available} in {path.name}"
        )
    t_start, t_end = int(_require(ds, "t_start")), int(_require(ds, "t_end"))
    if not 1 <= t_start < t_end <= source.shape[1]:
        raise ValueError(
            f"Invalid time window [{t_start}, {t_end}) for {source.shape[1]} frames"
        )
    space_stride = int(_require(ds, "space_stride"))

    indices = split_trajectory_indices(
        n_trajectories,
        list(_require(ds, "split_fractions")),
        int(_require(ds, "split_seed")),
    )
    trajectories = {
        name: np.ascontiguousarray(
            source[idx, t_start - 1 : t_end, ::space_stride], dtype=np.float32
        )
        for name, idx in indices.items()
    }
    info = {
        "file": str(path),
        "file_fingerprint_sha256": _file_fingerprint(path),
        "source_shape": list(source.shape),
        "subset": f"leading {n_trajectories} of {n_available} local trajectories (file holds 300 of the paper's 1,200)",
        "splits": {name: len(idx) for name, idx in indices.items()},
        "split_unit": "trajectory",
        "split_seed": int(ds["split_seed"]),
        "preprocessing": f"time [{t_start - 1}, {t_end}), space stride {space_stride}, no normalisation, float32",
    }
    logger.debug("KS split indices: %s", indices)
    return KSSplits(trajectories=trajectories, indices=indices, info=info)


def one_step_pairs(trajectories: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten trajectories into one-step ``(u_{t-1}, u_t)`` pairs.

    Parameters
    ----------
    trajectories : numpy.ndarray
        Shape ``(n_traj, n_time, n_space)``.

    Returns
    -------
    tuple of torch.Tensor
        Inputs and targets, each ``(n_traj * (n_time - 1), n_space)``.
    """
    inputs = torch.from_numpy(trajectories[:, :-1].reshape(-1, trajectories.shape[-1]))
    targets = torch.from_numpy(trajectories[:, 1:].reshape(-1, trajectories.shape[-1]))
    return inputs, targets


def build_dataloader(
    cfg: dict, split: str, splits: KSSplits | None = None
) -> DataLoader:
    """Build the one-step pair loader for a split.

    Parameters
    ----------
    cfg : dict
        Resolved configuration.
    split : {"train", "val", "test"}
        Split name.
    splits : KSSplits, optional
        Pre-loaded splits; loaded from disk when omitted. Default value is None.

    Returns
    -------
    torch.utils.data.DataLoader
        Batches of ``(inputs, targets)`` with shape ``(batch, n_space)``.
        Shuffled only for the training split; the generator is seeded with
        ``cfg["seed"]``.
    """
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {split!r}")
    splits = splits if splits is not None else load_ks_splits(cfg)
    # Training uses the first `train_window` transitions of each trajectory (a
    # reduced-compute knob; the released code used all 1,600). Validation and
    # test loaders use the full window, which also hosts the rollout evaluation.
    trajectories = splits.trajectories[split]
    if split == "train":
        trajectories = trajectories[
            :, : int(_require(cfg["dataset"], "train_window")) + 1
        ]
    inputs, targets = one_step_pairs(trajectories)
    generator = torch.Generator().manual_seed(int(cfg["seed"]))
    return DataLoader(
        TensorDataset(inputs, targets),
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=split == "train",
        generator=generator,
        drop_last=False,
    )
