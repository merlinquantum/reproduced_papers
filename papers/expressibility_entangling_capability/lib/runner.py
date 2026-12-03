"""Runtime entry point: descriptor evaluation over a grid of circuit instances.

Artifacts written to ``run_dir`` (part of the reproduction's public contract):

- ``run.log``: lifecycle and one ``EVALUATION_COMPLETED`` line per grid point;
- ``run_status.json``: structured status (experiment-logging contract);
- ``config_snapshot.json``: resolved configuration (written by the runtime, or
  here when the runner is called directly);
- ``metrics.json``: one record per grid point plus a per-configuration summary
  (mean and sample standard deviation over seeds);
- ``histograms.npz``: the normalised fidelity histogram of every record
  (key ``record_<index>``) and the Haar reference masses per width.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import build_dataloader, grid_specs
from .descriptors import (
    HAAR_REFERENCES,
    expressibility,
    frame_potentials,
    haar_fidelity_bin_masses,
    meyer_wallach,
    meyer_wallach_haar_mean,
    pair_fidelities,
    welch_bounds,
)
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .statevector import simulate

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_VERSION = 1


def _descriptor_settings(cfg: dict) -> dict:
    descriptors = cfg["descriptors"]
    for key in (
        "n_bins",
        "haar_reference",
        "frame_potential_moments",
        "parameter_range",
    ):
        if key not in descriptors:
            raise KeyError(f"Missing required config key 'descriptors.{key}'")
    if descriptors["haar_reference"] not in HAAR_REFERENCES:
        raise ValueError(
            f"descriptors.haar_reference must be one of {HAAR_REFERENCES}, "
            f"got {descriptors['haar_reference']!r}"
        )
    return {
        "n_bins": int(descriptors["n_bins"]),
        "haar_reference": descriptors["haar_reference"],
        "frame_potential_moments": int(descriptors["frame_potential_moments"]),
        "parameter_range": [float(value) for value in descriptors["parameter_range"]],
    }


def evaluate_instance(batch, settings: dict) -> tuple[dict, np.ndarray]:
    """Compute every descriptor for one sampled grid point.

    Parameters
    ----------
    batch : lib.data.InstanceBatch
        Sampled parameters (or Haar states) of the grid point.
    settings : dict
        Output of ``_descriptor_settings``.

    Returns
    -------
    tuple of (dict, numpy.ndarray)
        The metric record and the normalised fidelity histogram.
    """
    spec = batch.spec
    states = (
        batch.states
        if batch.circuit is None
        else simulate(batch.circuit, batch.parameters)
    )
    dimension = 2**spec.n_qubits
    fidelities = pair_fidelities(states).cpu().numpy()
    expr, histogram = expressibility(
        fidelities, dimension, settings["n_bins"], settings["haar_reference"]
    )
    moments = settings["frame_potential_moments"]
    record = {
        "circuit": spec.circuit_id,
        "n_qubits": spec.n_qubits,
        "layers": spec.layers,
        "n_pairs": spec.n_pairs,
        "seed": spec.seed,
        "expressibility": expr,
        "frame_potentials": frame_potentials(fidelities, moments),
        "welch_bounds": welch_bounds(dimension, moments),
        "mean_fidelity": float(np.mean(fidelities)),
    }
    if spec.n_qubits >= 2:
        # Eq. 21 averages Q over all 2 * n_pairs sampled states (the paper
        # recycles the expressibility states: 10^4 states for 5000 pairs).
        q_values = meyer_wallach(states, spec.n_qubits).cpu().numpy()
        record["entangling_capability"] = float(np.mean(q_values))
        record["entangling_capability_sample_std"] = float(np.std(q_values, ddof=1))
        record["meyer_wallach_haar_mean"] = meyer_wallach_haar_mean(dimension)
    if batch.circuit is not None:
        record["n_parameters"] = batch.circuit.n_parameters
        record["n_two_qubit_gates"] = batch.circuit.n_two_qubit_gates
        record["depth_drawn"] = batch.circuit.depth_drawn
        record["depth_asap"] = batch.circuit.depth_asap
    return record, histogram


STATEVECTOR_BACKEND = "statevector"
PHOTONIC_BACKEND = "merlin_photonic"
BACKENDS = (STATEVECTOR_BACKEND, PHOTONIC_BACKEND)
_GROUP_KEYS = {
    STATEVECTOR_BACKEND: ("circuit", "n_qubits", "layers", "n_pairs"),
    PHOTONIC_BACKEND: ("circuit", "n_modes", "n_photons", "layers", "n_pairs"),
}
_SUMMARY_METRICS = {
    STATEVECTOR_BACKEND: ("expressibility", "entangling_capability"),
    PHOTONIC_BACKEND: (
        "expressibility",
        "mode_entangling_capability",
        "one_body_purity",
        "bunching_probability",
    ),
}
_COST_KEYS = (
    "n_parameters",
    "n_two_qubit_gates",
    "depth_drawn",
    "depth_asap",
    "n_two_mode_elements",
    "fock_dimension",
)


def summarize(records: list[dict], backend: str = STATEVECTOR_BACKEND) -> list[dict]:
    """Aggregate records over seeds (mean and sample standard deviation).

    Parameters
    ----------
    records : list of dict
        One record per grid point and seed.
    backend : str
        Selects the grouping keys and metrics. Default value is ``"statevector"``.
    """
    group_keys = _GROUP_KEYS[backend]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        groups[tuple(record[key] for key in group_keys)].append(record)
    summary = []
    for key, members in groups.items():
        entry = dict(zip(group_keys, key))
        entry.update(n_seeds=len(members), seeds=[member["seed"] for member in members])
        for metric in _SUMMARY_METRICS[backend]:
            values = [member[metric] for member in members if metric in member]
            if values:
                entry[f"{metric}_mean"] = float(np.mean(values))
                entry[f"{metric}_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else None
                )
        for cost in _COST_KEYS:
            if cost in members[0]:
                entry[cost] = members[0][cost]
        summary.append(entry)
    return summary


def _initial_status(cfg: dict, run_dir: Path, n_instances: int) -> dict:
    return {
        "schema_version": _SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": None,
        "candidate": {
            "experiment": cfg.get("experiment_name", "unnamed"),
            "n_instances": n_instances,
        },
        "seed": cfg["descriptors"]["seeds"],
        "repetition": None,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_REPO_ROOT),
        "dataset": {
            "name": "simulated parameterized-circuit states (no external data)",
            "splits": ["samples"],
            "preprocessing": "none",
            "subset": "full grid of configured circuit instances",
        },
        # No candidate is selected: the run only evaluates descriptors. The
        # direction records the metric's meaning (lower D_KL = more expressible).
        "selection": {
            "name": "expressibility (no selection performed)",
            "direction": "minimize",
            "split": "samples",
            "checkpoint": "none",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": None,
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }


def train_and_evaluate(cfg: dict, run_dir: Path) -> None:
    """Evaluate expressibility and entangling capability on the configured grid.

    Parameters
    ----------
    cfg : dict
        Resolved configuration after defaults, overlays, and CLI flags.
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Raises
    ------
    KeyError
        If a required configuration key is missing.
    """
    run_dir = Path(run_dir)
    configure_logging(run_dir / "run.log")
    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    settings = _descriptor_settings(cfg)
    backend = cfg.get("backend")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == PHOTONIC_BACKEND:
        # MerLin adaptation (Phase 04): the `circuits` section is not used.
        from .photonic_merlin import (
            build_photonic_dataloader,
            evaluate_photonic_instance,
            fock_dimension,
            photonic_grid_specs,
        )

        specs = photonic_grid_specs(cfg)
    else:
        specs = grid_specs(cfg)
    status = _initial_status(cfg, run_dir, len(specs))
    if backend == PHOTONIC_BACKEND:
        status["dataset"]["name"] = (
            "simulated Fock states of parameterised linear interferometers "
            "(MerLin adaptation; no external data)"
        )
    status["config_sha256"] = sha256(config_path)
    write_json(run_dir / "run_status.json", status)

    try:
        logger.info(
            "RUN_STARTED | run_id=%s | backend=%s | instances=%d | seeds=%s | device=%s",
            run_dir.name,
            backend,
            len(specs),
            cfg["descriptors"]["seeds"],
            cfg["device"],
        )
        if backend == PHOTONIC_BACKEND:
            logger.info(
                "PHOTONIC_SETUP | templates=%s | geometries=%s | layers=%s | "
                "computation_space=FOCK | measurement=amplitudes | input=spread single photons | "
                "simulator=MerLin analytic (shots n/a) | circuits_section=ignored",
                cfg["photonic"]["templates"],
                cfg["photonic"]["geometries"],
                cfg["photonic"]["layers"],
            )
            loader = build_photonic_dataloader(cfg)
            evaluate = evaluate_photonic_instance
            entanglement_key = "mode_entangling_capability"
        else:
            loader = build_dataloader(cfg, split="samples")
            evaluate = evaluate_instance
            entanglement_key = "entangling_capability"
        logger.info(
            "DATASET_READY | source=simulated | instances=%d | parameter_range=%s | "
            "n_bins=%d | haar_reference=%s",
            len(specs),
            settings["parameter_range"],
            settings["n_bins"],
            settings["haar_reference"],
        )

        records: list[dict] = []
        histograms: dict[str, np.ndarray] = {}
        for index, batch in enumerate(loader, start=1):
            logger.debug("EVALUATION_STARTED | %s", batch.spec.label)
            started = time.perf_counter()
            record, histogram = evaluate(batch, settings)
            record["seconds"] = time.perf_counter() - started
            histograms[f"record_{len(records)}"] = histogram
            records.append(record)
            logger.info(
                "EVALUATION_COMPLETED | %d/%d | %s | expr=%.6f | ent=%s | seconds=%.2f",
                index,
                len(specs),
                batch.spec.label,
                record["expressibility"],
                f"{record[entanglement_key]:.6f}"
                if entanglement_key in record
                else "n/a",
                record["seconds"],
            )

        if backend == PHOTONIC_BACKEND:
            geometries = sorted({(r["n_modes"], r["n_photons"]) for r in records})
            for n_modes, n_photons in geometries:
                histograms[f"haar_m{n_modes}_n{n_photons}"] = haar_fidelity_bin_masses(
                    fock_dimension(n_modes, n_photons),
                    settings["n_bins"],
                    settings["haar_reference"],
                )
        else:
            for n_qubits in sorted({record["n_qubits"] for record in records}):
                histograms[f"haar_n{n_qubits}"] = haar_fidelity_bin_masses(
                    2**n_qubits, settings["n_bins"], settings["haar_reference"]
                )
        np.savez_compressed(run_dir / "histograms.npz", **histograms)
        logger.info("ARTIFACT_WRITTEN | path=histograms.npz | records=%d", len(records))

        metrics = {
            "backend": backend,
            "settings": settings,
            "records": records,
            "summary": summarize(records, backend),
        }
        write_json(run_dir / "metrics.json", metrics)
        status["metrics_sha256"] = sha256(run_dir / "metrics.json")
        logger.info("METRICS_WRITTEN | path=metrics.json | records=%d", len(records))

        status.update(status="COMPLETED", completed_at=utc_now())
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
