"""Data loading for the QCS reproduction.

The static-signal tasks have no external dataset: the authors generate them with
seeded numpy samplers, ported in :mod:`lib.tasks`. Generated splits are cached as
``<data_root>/QCS_quantum_sensing/generated/<task_key>.npz`` so that every run of a
sweep reads identical arrays. ``data_root`` comes from ``cfg["data_root"]`` (set by
``--data-root``), then the ``DATA_DIR`` environment variable, then ``<repo>/data``.

# TODO: the MEG task (Fig. 4) reads
# ``<data_root>/QCS_quantum_sensing/zenodo_15692099/extracted/QubitSensorsTimeVarying/MEG_nB_10_nCh_35.npy``;
# it is part of the second implementation increment (see LOG.md, Session Handoff).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from runtime_lib.data_paths import resolve_data_root

from .tasks import TaskData, build_task

PAPER_DATA_DIRNAME = "QCS_quantum_sensing"
_TASK_KEYS = (
    "name",
    "num_samples_per_class",
    "num_regions",
    "start_spacing",
    "permutation_index",
    "equal_spacing",
)


def generated_data_dir(cfg: dict) -> Path:
    """Directory holding cached generated task splits."""
    return resolve_data_root(cfg.get("data_root")) / PAPER_DATA_DIRNAME / "generated"


def task_cache_key(task_cfg: dict) -> str:
    """Stable file stem identifying one generated task."""
    identity = {key: task_cfg[key] for key in _TASK_KEYS if key in task_cfg}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
        :12
    ]
    return f"{task_cfg['name']}_{digest}"


def load_task(cfg: dict) -> tuple[TaskData, Path]:
    """Generate the configured task, or load it from the cache.

    Parameters
    ----------
    cfg : dict
        Resolved config with a ``task`` section.

    Returns
    -------
    tuple of (TaskData, pathlib.Path)
        The task and its cache file.
    """
    task_cfg = cfg["task"]
    cache_path = generated_data_dir(cfg) / f"{task_cache_key(task_cfg)}.npz"
    task = build_task(task_cfg) if not cache_path.exists() else None
    if task is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            x_train=task.x_train,
            y_train=task.y_train,
            x_val=task.x_val,
            y_val=task.y_val,
            x_test=task.x_test,
            y_test=task.y_test,
            meta=json.dumps(
                {
                    "name": task.name,
                    "num_classes": task.num_classes,
                    "class_intervals": task.class_intervals,
                    "bounds": task.bounds,
                    "info": task.info,
                }
            ),
        )
        return task, cache_path
    with np.load(cache_path) as cached:
        meta = json.loads(str(cached["meta"]))
        task = TaskData(
            name=meta["name"],
            x_train=cached["x_train"],
            y_train=cached["y_train"],
            x_val=cached["x_val"],
            y_val=cached["y_val"],
            x_test=cached["x_test"],
            y_test=cached["y_test"],
            num_classes=meta["num_classes"],
            class_intervals=meta["class_intervals"],
            bounds=meta["bounds"],
            info=meta["info"],
        )
    return task, cache_path


def tensors_for_split(
    task: TaskData, split: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(inputs, labels)`` tensors of one split on ``device``."""
    if split == "train":
        x, y = task.x_train, task.y_train
    elif split == "validation":
        x, y = task.x_val, task.y_val
    elif split == "test":
        x, y = task.x_test, task.y_test
    else:
        raise ValueError(f"Unknown split {split!r}; expected train, validation or test")
    return (
        torch.tensor(x, dtype=torch.float64, device=device),
        torch.tensor(y, dtype=torch.long, device=device),
    )


def build_dataloader(cfg: dict, split: str, task: TaskData | None = None) -> DataLoader:
    """Build the loader of one split.

    Parameters
    ----------
    cfg : dict
        Resolved config with ``task``, ``training.batch_size`` and ``device``.
    split : str
        ``"train"`` (shuffled), ``"validation"`` or ``"test"``.
    task : TaskData | None
        Already loaded task; loaded from ``cfg`` if omitted. Default value is None.

    Returns
    -------
    torch.utils.data.DataLoader
        Batches of ``(inputs [B, d] float64, labels [B] long)``.
    """
    if task is None:
        task, _ = load_task(cfg)
    inputs, labels = tensors_for_split(task, split, torch.device(cfg["device"]))
    return DataLoader(
        TensorDataset(inputs, labels),
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=split == "train",
    )
