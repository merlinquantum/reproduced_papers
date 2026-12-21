"""Runtime entry point of the quantum kernel benchmark reproduction.

Reproduces Schnabel & Roth, "Quantum Kernel Methods under Scrutiny: A
Benchmarking Study" (arXiv:2409.04406). One run executes a list of
hyperparameter studies, one per combination of dataset, encoding circuit,
number of layers, kernel and kernel method named in the configuration.

Artifacts written to ``run_dir`` (paths in ``run_status.json`` are relative):

``run.log``
    Lifecycle, one line per Optuna trial and per evaluated study.
``run_status.json``
    Structured run state (experiment-logging contract).
``config_snapshot.json``
    Resolved configuration (written by the shared runtime).
``results.jsonl``
    One JSON object per finished study, appended as studies finish.
``results.csv``
    The same rows as a table, written at the end.
``metrics.json``
    Run summary and all study rows.
``gram/<index>.npz``
    Training Gram matrix of each refitted best model, only when
    ``artifacts.save_gram_matrices`` is true.
``trials/<index>.json``
    Every Optuna trial of each study (state, objective value, parameters),
    only when ``artifacts.save_trials`` is true. Written before the study's
    row, so a finished row always has its trial file.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .circuits import CIRCUIT_NAMES, QUBITS_EQUAL_FEATURES_ONLY
from .data import (
    CLASSIFICATION_NUM_FEATURES,
    FAMILY_TASKS,
    Dataset,
    expand_dataset_configs,
    load_dataset,
)
from .estimators import METHODS_BY_TASK
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .hpo import StudySpec, run_study
from .kernels import KernelSpec
from .photonic_kernels import (
    PHOTONIC_ARCHITECTURES,
    PHOTONIC_MEASUREMENTS,
    photonic_mode_count,
)
from .work_sharing import (
    ClaimOwner,
    StudyClaims,
    finished_study_ids,
    in_feature_window,
    order_studies,
)

logger = logging.getLogger(__name__)

_PROJECT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PROJECT_DIR.parents[1]
STATUS_SCHEMA_VERSION = 1


def resolve_seeds(seeds_cfg: dict[str, Any]) -> dict[str, int]:
    """Add the configured offset to every base seed.

    Parameters
    ----------
    seeds_cfg : dict
        Required integer keys: ``split``, ``cv``, ``sampler``, ``parameter``,
        ``svc`` (base seeds; the defaults are those of the authors' QKMTuner
        demo) and ``offset`` (0 for the paper setting; other values give
        independent repetitions).

    Returns
    -------
    dict
        Seeds with the offset applied.
    """
    offset = int(seeds_cfg["offset"])
    names = ("split", "cv", "sampler", "parameter", "svc")
    return {name: int(seeds_cfg[name]) + offset for name in names}


def enumerate_studies(cfg: dict[str, Any], datasets: list[Dataset]) -> list[StudySpec]:
    """List every study of the configuration in a deterministic order.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Required keys: ``circuits``, ``num_layers``,
        ``kernels``, ``methods``, ``classical_baseline`` and ``experiment``;
        ``num_photons`` (list of photon numbers) when a photonic circuit
        (MerLin adaptation) is listed.
    datasets : list of Dataset
        Datasets built from ``cfg["datasets"]``.

    Returns
    -------
    list of StudySpec
        Quantum studies first (dataset, circuit, photons, layers, kernel,
        method; gate-based circuits have no photon axis, so their order is
        the same as before the photonic axis was added), then the classical baselines. Photon
        numbers above the dataset's mode count are left out (see
        :func:`oversized_photon_counts`).

    Raises
    ------
    ValueError
        If a circuit or kernel method name is unknown, or a photonic circuit
        is listed without ``num_photons``.
    """
    for circuit in cfg["circuits"]:
        if circuit not in CIRCUIT_NAMES and circuit not in PHOTONIC_ARCHITECTURES:
            raise ValueError(f"Unknown encoding circuit '{circuit}'.")
    known_methods = {m for methods in METHODS_BY_TASK.values() for m in methods}
    for method in cfg["methods"]:
        if method not in known_methods:
            raise ValueError(f"Unknown kernel method '{method}'.")
    tune_architecture = bool(cfg["experiment"]["tune_architecture"])
    photon_grid: list[int | None] = []
    if any(circuit in PHOTONIC_ARCHITECTURES for circuit in cfg["circuits"]):
        if tune_architecture:
            # Optuna samples the photon number of each trial (lib.hpo).
            photon_grid = [None]
        elif "num_photons" not in cfg:
            raise ValueError("Photonic circuits need the config key 'num_photons'.")
        else:
            photon_grid = [int(n) for n in cfg["num_photons"]]
    kernel_specs = [
        KernelSpec(k["family"], k.get("outer_kernel"), k.get("measurement"))
        for k in cfg["kernels"]
    ]
    for circuit in cfg["circuits"]:
        photonic = circuit in PHOTONIC_ARCHITECTURES
        for kernel in kernel_specs:
            if (
                kernel.family == "PQK"
                and (kernel.measurement in PHOTONIC_MEASUREMENTS) != photonic
            ):
                raise ValueError(
                    f"PQK measurement '{kernel.measurement}' does not fit circuit "
                    f"'{circuit}': photonic circuits take {tuple(PHOTONIC_MEASUREMENTS)}, "
                    f"gate-based circuits Pauli measurements."
                )
    # With a tuned architecture the layer grid collapses to one study.
    layer_grid = [None] if tune_architecture else [int(n) for n in cfg["num_layers"]]

    studies = []
    for dataset in datasets:
        methods = [m for m in METHODS_BY_TASK[dataset.task] if m in cfg["methods"]]
        for circuit in cfg["circuits"]:
            photonic = circuit in PHOTONIC_ARCHITECTURES
            photon_counts = photon_grid if photonic else [None]
            # Paper Sec. 4.1: n_qubits fixed to the number of features unless
            # the architecture is tuned. Photonic: d feature modes plus the
            # reference mode.
            register_width = (
                photonic_mode_count(dataset.num_features)
                if photonic
                else dataset.num_features
            )
            for num_photons in photon_counts:
                # More photons than modes leave no collision-free input state,
                # so such studies do not exist.
                if num_photons is not None and num_photons > register_width:
                    continue
                for num_layers in layer_grid:
                    for kernel in kernel_specs:
                        for method in methods:
                            studies.append(
                                StudySpec(
                                    dataset=dataset,
                                    circuit=circuit,
                                    num_layers=num_layers,
                                    # Tuned gate-based registers are sampled;
                                    # photonic mode counts stay d + 1.
                                    num_qubits=(
                                        None
                                        if tune_architecture and not photonic
                                        else register_width
                                    ),
                                    kernel=kernel,
                                    method=method,
                                    tune_architecture=tune_architecture,
                                    num_photons=num_photons,
                                )
                            )
    baseline = cfg["classical_baseline"]
    if baseline["enabled"]:
        for dataset in datasets:
            methods = [m for m in METHODS_BY_TASK[dataset.task] if m in cfg["methods"]]
            for outer_kernel in baseline["outer_kernels"]:
                for method in methods:
                    studies.append(
                        StudySpec(
                            dataset=dataset,
                            circuit=None,
                            num_layers=None,
                            num_qubits=None,
                            kernel=KernelSpec("classical", outer_kernel),
                            method=method,
                        )
                    )
    return studies


def dataset_feature_count(entry: dict[str, Any]) -> int:
    """Return the number of features of an expanded dataset entry.

    Classification families have a fixed width; for the regression families
    the swept variable is the number of features.
    """
    task = FAMILY_TASKS[entry["family"]]
    if task == "classification":
        return CLASSIFICATION_NUM_FEATURES
    return int(entry["variable"])


def placeholder_dataset(entry: dict[str, Any]) -> Dataset:
    """Return an empty dataset with the entry's task and width.

    Placeholders keep the global study indices of a configuration stable
    without loading (or generating) the data.
    """
    empty = np.zeros((0, dataset_feature_count(entry)))
    return Dataset(
        name=f"{entry['family']}_{entry['variable']}",
        family=entry["family"],
        variable=entry["variable"],
        task=FAMILY_TASKS[entry["family"]],
        x_train=empty,
        x_test=empty,
        y_train=np.zeros(0),
        y_test=np.zeros(0),
    )


def oversized_photon_counts(
    cfg: dict[str, Any], datasets: list[Dataset]
) -> list[tuple[str, int]]:
    """Return the (dataset, photon number) pairs with more photons than modes.

    :func:`enumerate_studies` leaves these out: ``n`` photons in ``d + 1``
    modes have a collision-free input state only if ``n <= d + 1``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; ``num_photons`` is read only when a photonic
        circuit is listed.
    datasets : list of Dataset
        Datasets of the configuration.

    Returns
    -------
    list of tuple
        ``(dataset name, photon number)`` pairs, in dataset order.
    """
    if not any(circuit in PHOTONIC_ARCHITECTURES for circuit in cfg["circuits"]):
        return []
    if cfg["experiment"]["tune_architecture"]:
        # The sampled photon number is capped at the mode count (lib.hpo).
        return []
    return [
        (dataset.name, int(num_photons))
        for dataset in datasets
        for num_photons in cfg["num_photons"]
        if int(num_photons) > photonic_mode_count(dataset.num_features)
    ]


def planned_study_count(cfg: dict[str, Any]) -> int:
    """Count the studies of a configuration without building any dataset.

    Parameters
    ----------
    cfg : dict
        Configuration with the keys :func:`enumerate_studies` needs.

    Returns
    -------
    int
        Number of studies :func:`enumerate_studies` would return.
    """
    placeholders = [
        placeholder_dataset(entry) for entry in expand_dataset_configs(cfg["datasets"])
    ]
    return len(enumerate_studies(cfg, placeholders))


def planned_study_indices(cfg: dict[str, Any]) -> list[int]:
    """Return the global indices of the studies inside the feature window.

    Parameters
    ----------
    cfg : dict
        Configuration with the keys :func:`enumerate_studies` needs and the
        ``work_sharing`` block (``min_features``, ``max_features``).

    Returns
    -------
    list of int
        Indices into the full study list of the configuration, ascending.
    """
    window = cfg["work_sharing"]
    placeholders = [
        placeholder_dataset(entry) for entry in expand_dataset_configs(cfg["datasets"])
    ]
    return [
        index
        for index, study in enumerate(enumerate_studies(cfg, placeholders))
        if in_feature_window(
            study.dataset.num_features, window["min_features"], window["max_features"]
        )
    ]


def _project_path(value: str | Path) -> Path:
    """Resolve a configured path relative to the paper folder."""
    path = Path(value)
    return path if path.is_absolute() else _PROJECT_DIR / path


def select_shard(studies: list[StudySpec], shard_cfg: dict[str, Any]) -> list[tuple]:
    """Return ``(global_index, study)`` pairs of this run's shard.

    Parameters
    ----------
    studies : list of StudySpec
        Output of :func:`enumerate_studies`.
    shard_cfg : dict
        ``count`` (number of shards) and ``index`` (this shard, 0-based).
        Study ``i`` belongs to shard ``i mod count``, which spreads cheap and
        expensive studies evenly over the jobs of a Slurm array.

    Returns
    -------
    list of tuple
        Pairs of the study's index in the full list and the study.
    """
    count, index = int(shard_cfg["count"]), int(shard_cfg["index"])
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"Invalid shard {index} of {count}.")
    return [(i, s) for i, s in enumerate(studies) if i % count == index]


def _initial_status(cfg: dict[str, Any], run_dir: Path, seeds: dict) -> dict[str, Any]:
    shard = cfg["shard"]
    return {
        "schema_version": STATUS_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": cfg["experiment"].get("sweep_id"),
        "candidate": {
            "experiment": cfg["experiment"]["name"],
            "shard_index": int(shard["index"]),
            "shard_count": int(shard["count"]),
            "n_trials": int(cfg["hpo"]["n_trials"]),
        },
        "seed": seeds,
        "repetition": int(cfg["seeds"]["offset"]),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_REPO_ROOT),
        "dataset": {
            "name": cfg["experiment"]["name"],
            "splits": None,
            "preprocessing": (
                "features min-max scaled to a tuned range inside each CV fold; "
                "regression targets min-max scaled to [0, 1] inside each fold"
            ),
            "subset": None,
        },
        "selection": {
            "name": "min(mean, median) of 5-fold CV score (ROC-AUC or -MSE)",
            "direction": "maximize",
            "split": "cross-validation on the training set",
            "checkpoint": "best Optuna trial refitted on the training set",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": None,
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate study rows into a small summary for ``metrics.json``."""
    if not rows:
        # Every selected study was finished or claimed elsewhere.
        return {
            "n_studies": 0,
            "n_failed_trials": 0,
            "n_trials_hit_iteration_cap": 0,
            "wall_seconds_studies": 0.0,
            "by_task_kernel_method": [],
        }
    table = pd.DataFrame(rows)
    summary: dict[str, Any] = {
        "n_studies": len(rows),
        "n_failed_trials": int(table["n_trials_failed"].sum()),
        "n_trials_hit_iteration_cap": int(table["n_trials_hit_iteration_cap"].sum()),
        "wall_seconds_studies": float(table["wall_seconds"].sum()),
        "by_task_kernel_method": [],
    }
    for task, metric in (
        ("regression", "mse_test"),
        ("classification", "roc_auc_test"),
    ):
        subset = table[table["task"] == task]
        if subset.empty:
            continue
        grouped = subset.groupby(["kernel", "method"])[metric]
        for (kernel, method), values in grouped:
            summary["by_task_kernel_method"].append(
                {
                    "task": task,
                    "kernel": kernel,
                    "method": method,
                    "metric": metric,
                    "n": int(values.count()),
                    "median": float(values.median()),
                    "best": float(
                        values.min() if task == "regression" else values.max()
                    ),
                }
            )
    return summary


def _load_datasets(cfg: dict[str, Any], split_seed: int) -> tuple[list[Dataset], list]:
    """Load the datasets inside the feature window; stand in for the others.

    Returns
    -------
    tuple
        ``(datasets, loaded)``: one entry per configured dataset in config
        order (placeholders outside the window keep the global study indices
        stable) and the subset that was actually loaded.
    """
    window = cfg["work_sharing"]
    datasets, loaded = [], []
    for entry in expand_dataset_configs(cfg["datasets"]):
        width = dataset_feature_count(entry)
        if not in_feature_window(width, window["min_features"], window["max_features"]):
            datasets.append(placeholder_dataset(entry))
            continue
        dataset = load_dataset(entry, cfg["data_root"], split_seed)
        if dataset.num_features != width:
            raise ValueError(
                f"Dataset {dataset.name} has {dataset.num_features} features; "
                f"the configuration implies {width}."
            )
        datasets.append(dataset)
        loaded.append(dataset)
    return datasets, loaded


def _execute(cfg: dict[str, Any], run_dir: Path, status: dict, seeds: dict) -> None:
    device = torch.device(cfg["device"])
    sharing = cfg["work_sharing"]
    datasets, loaded = _load_datasets(cfg, seeds["split"])
    status["dataset"]["splits"] = {
        d.name: {"train": len(d.y_train), "test": len(d.y_test)} for d in loaded
    }
    status["dataset"]["subset"] = [d.name for d in loaded]
    write_json(run_dir / "run_status.json", status)
    logger.info(
        "DATASET_READY | datasets=%d | names=%s",
        len(loaded),
        [d.name for d in loaded],
    )

    all_studies = enumerate_studies(cfg, datasets)
    oversized = oversized_photon_counts(cfg, datasets)
    if oversized:
        logger.info(
            "PHOTON_GRID_RESTRICTED | reason=photons exceed modes | pairs=%d | %s",
            len(oversized),
            ", ".join(f"{name} n={photons}" for name, photons in oversized),
        )
    eligible = [
        (index, study)
        for index, study in enumerate(all_studies)
        if in_feature_window(
            study.dataset.num_features, sharing["min_features"], sharing["max_features"]
        )
    ]
    # Shards are taken round-robin over the eligible studies; without a
    # feature window this is study i -> shard i mod count, as before.
    in_shard = select_shard([study for _, study in eligible], cfg["shard"])
    selected = order_studies(
        [eligible[position] for position, _ in in_shard], sharing["order"]
    )

    finished_elsewhere = finished_study_ids(
        _project_path(path) for path in sharing["skip_studies_in"]
    )
    claims = None
    if sharing["claims_dir"]:
        claims = StudyClaims(
            _project_path(sharing["claims_dir"]),
            ClaimOwner.from_environment(run_dir, str(device)),
        )
    logger.info(
        "TRAINING_STARTED | optimizer=optuna-tpe | studies=%d of %d | eligible=%d | "
        "order=%s | finished_elsewhere_known=%d | claims_dir=%s | trials_per_study=%d "
        "| device=%s",
        len(selected),
        len(all_studies),
        len(eligible),
        sharing["order"],
        len(finished_elsewhere),
        sharing["claims_dir"],
        int(cfg["hpo"]["n_trials"]),
        device,
    )
    save_gram = bool(cfg["artifacts"]["save_gram_matrices"])
    save_trials = bool(cfg["artifacts"]["save_trials"])
    rows: list[dict[str, Any]] = []
    skipped = {"finished_elsewhere": 0, "claimed": 0}
    results_path = run_dir / "results.jsonl"
    started = time.perf_counter()
    for position, (global_index, study) in enumerate(selected, start=1):
        study_id = study.study_id
        if study_id in finished_elsewhere:
            skipped["finished_elsewhere"] += 1
            logger.debug(
                "STUDY_SKIPPED | study_index=%d | reason=finished_elsewhere",
                global_index,
            )
            continue
        if claims is not None:
            holder = claims.claim(global_index, study_id)
            if holder is not None:
                skipped["claimed"] += 1
                logger.debug(
                    "STUDY_SKIPPED | study_index=%d | reason=claimed | job=%s",
                    global_index,
                    holder.get("job_id"),
                )
                continue
        if study.tune_architecture and study.circuit in QUBITS_EQUAL_FEATURES_ONLY:
            logger.debug("Study %s keeps n_qubits = n_features.", study_id)
        row, gram_train = run_study(
            study, cfg["hpo"], seeds, device, f"study {position}/{len(selected)}"
        )
        trial_history = row.pop("trial_history")
        if save_trials:
            trials_dir = run_dir / "trials"
            trials_dir.mkdir(exist_ok=True)
            (trials_dir / f"{global_index:06d}.json").write_text(
                json.dumps({"study_id": study_id, "trials": trial_history}),
                encoding="utf-8",
            )
        row["study_index"] = global_index
        row["seed_offset"] = int(cfg["seeds"]["offset"])
        row["device"] = str(device)
        rows.append(row)
        with results_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        if claims is not None:
            claims.mark_done(global_index, study_id)
        if save_gram:
            gram_dir = run_dir / "gram"
            gram_dir.mkdir(exist_ok=True)
            np.savez_compressed(
                gram_dir / f"{global_index:06d}.npz", gram_train=gram_train
            )
    logger.info(
        "TRAINING_COMPLETED | studies=%d | skipped_finished_elsewhere=%d | "
        "skipped_claimed=%d | seconds=%.1f",
        len(rows),
        skipped["finished_elsewhere"],
        skipped["claimed"],
        time.perf_counter() - started,
    )

    if not selected:
        raise RuntimeError("The selected shard contains no study.")
    if rows:
        pd.DataFrame(rows).to_csv(run_dir / "results.csv", index=False)
    metrics = {
        "experiment": cfg["experiment"]["name"],
        "shard": {k: int(v) for k, v in cfg["shard"].items()},
        "n_studies_total": len(all_studies),
        "n_studies_selected": len(selected),
        "skipped": skipped,
        "work_sharing": sharing,
        "summary": _summarize(rows),
        "studies": rows,
    }
    write_json(run_dir / "metrics.json", metrics)
    status["metrics_sha256"] = sha256(run_dir / "metrics.json")
    logger.info("METRICS_WRITTEN | path=metrics.json | studies=%d", len(rows))


def train_and_evaluate(cfg: dict[str, Any], run_dir: Path) -> None:
    """Run the configured hyperparameter studies and write their artifacts.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (see ``configs/defaults.json`` and
        ``cli.json``).
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Raises
    ------
    Exception
        Any failure is recorded in ``run_status.json`` and ``run.log`` and
        re-raised.
    """
    run_dir = Path(run_dir)
    level = getattr(logging, str(cfg["logging"]["level"]).upper())
    configure_logging(run_dir / "run.log", level=level)
    # Qiskit logs every transpiler pass at INFO; keep the run log readable.
    logging.getLogger("qiskit").setLevel(logging.WARNING)
    seeds = resolve_seeds(cfg["seeds"])
    status = _initial_status(cfg, run_dir, seeds)
    snapshot_path = run_dir / "config_snapshot.json"
    if not snapshot_path.exists():
        # The shared runtime writes the snapshot; direct callers (tests) do not.
        write_json(snapshot_path, json.loads(json.dumps(cfg, default=str)))
    status["config_sha256"] = sha256(snapshot_path)
    write_json(run_dir / "run_status.json", status)
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | shard=%d/%d | seeds=%s",
        status["run_id"],
        cfg["experiment"]["name"],
        int(cfg["shard"]["index"]),
        int(cfg["shard"]["count"]),
        seeds,
    )
    try:
        _execute(cfg, run_dir, status, seeds)
        status.update(status="COMPLETED", completed_at=utc_now())
        write_json(run_dir / "run_status.json", status)
        logger.info("RUN_COMPLETED | run_id=%s", status["run_id"])
    except Exception as error:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(error).__name__, "message": str(error)},
        )
        write_json(run_dir / "run_status.json", status)
        logger.exception("RUN_FAILED | run_id=%s", status["run_id"])
        raise
