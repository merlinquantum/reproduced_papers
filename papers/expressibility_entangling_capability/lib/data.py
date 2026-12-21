"""Sampled "data" of the reproduction: parameter vectors of circuit instances.

The paper uses no dataset. Every descriptor is a Monte Carlo estimate over
states ``U(theta)|0>`` whose parameters are drawn uniformly at random (Sec. II A).
This module turns the configured grid of circuit instances into batches of
parameter vectors (or Haar-random states for the ``"haar"`` reference sampler).

There is no external data: ``DATA_DIR`` and ``--data-root`` are accepted by
the shared runtime but nothing is read from them.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass

import torch

from .circuits import HAAR_SAMPLER_ID, Circuit, build_circuit
from .statevector import haar_random_states

SAMPLE_SPLIT = "samples"


@dataclass(frozen=True)
class InstanceSpec:
    """One point of the experiment grid.

    Parameters
    ----------
    circuit_id : str
        Circuit template or ``"haar"``.
    n_qubits : int
        Circuit width.
    layers : int | None
        Number of layers; ``None`` for the Haar sampler.
    n_pairs : int
        Number of independent state pairs (``2 * n_pairs`` states).
    seed : int
        Repetition seed.
    """

    circuit_id: str
    n_qubits: int
    layers: int | None
    n_pairs: int
    seed: int

    @property
    def label(self) -> str:
        layers = "-" if self.layers is None else self.layers
        return (
            f"circuit={self.circuit_id} n={self.n_qubits} L={layers} "
            f"pairs={self.n_pairs} seed={self.seed}"
        )


@dataclass(frozen=True)
class InstanceBatch:
    """Sampled inputs of one grid point.

    Parameters
    ----------
    spec : InstanceSpec
        Grid point.
    circuit : Circuit | None
        Unrolled circuit, ``None`` for the Haar sampler.
    parameters : torch.Tensor | None
        Parameter vectors of shape ``(2 * n_pairs, n_parameters)``.
    states : torch.Tensor | None
        Haar-random states of shape ``(2 * n_pairs, 2 ** n)`` for ``"haar"``.
    """

    spec: InstanceSpec
    circuit: Circuit | None
    parameters: torch.Tensor | None
    states: torch.Tensor | None


def _require(mapping: dict, key: str, section: str):
    if key not in mapping:
        raise KeyError(f"Missing required config key '{section}.{key}'")
    return mapping[key]


def instance_seed(spec: InstanceSpec) -> int:
    """Stable 63-bit seed for one grid point.

    Seeds depend only on the grid point, not on its position in the loop, so a
    subset of the grid reproduces exactly the same samples as the full grid.
    """
    key = f"{spec.circuit_id}|{spec.n_qubits}|{spec.layers}|{spec.n_pairs}|{spec.seed}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") >> 1


def grid_specs(cfg: dict) -> list[InstanceSpec]:
    """Expand the configured grid into instance specifications.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``circuits`` and ``descriptors`` sections.

    Returns
    -------
    list of InstanceSpec
        Ordered grid: circuit, width, layers, pair count, seed.

    Raises
    ------
    KeyError
        If a required config key is missing.
    """
    circuits_cfg = _require(cfg, "circuits", "root")
    descriptors_cfg = _require(cfg, "descriptors", "root")
    ids = [str(identifier) for identifier in _require(circuits_cfg, "ids", "circuits")]
    widths = _require(circuits_cfg, "n_qubits", "circuits")
    layers_list = _require(circuits_cfg, "layers", "circuits")
    pair_counts = _require(descriptors_cfg, "n_sample_pairs", "descriptors")
    seeds = _require(descriptors_cfg, "seeds", "descriptors")

    specs: list[InstanceSpec] = []
    for circuit_id in ids:
        for n_qubits in widths:
            instance_layers = [None] if circuit_id == HAAR_SAMPLER_ID else layers_list
            for layers in instance_layers:
                for n_pairs in pair_counts:
                    for seed in seeds:
                        specs.append(
                            InstanceSpec(
                                circuit_id,
                                int(n_qubits),
                                layers,
                                int(n_pairs),
                                int(seed),
                            )
                        )
    return specs


def sample_instance(
    spec: InstanceSpec,
    parameter_range: tuple[float, float],
    real_dtype: torch.dtype,
    device: torch.device | str,
) -> InstanceBatch:
    """Draw the parameter vectors (or Haar states) for one grid point.

    Parameters are i.i.d. uniform on ``[low, high)`` for every rotation angle;
    consecutive rows ``(2k, 2k + 1)`` form the independent pairs of Eq. 13.
    """
    # Samples are always drawn with a CPU generator and then moved to the
    # device: CPU and CUDA generators give different streams for one seed, so
    # this keeps local and remote-GPU runs on identical samples.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(instance_seed(spec))
    n_states = 2 * spec.n_pairs
    if spec.circuit_id == HAAR_SAMPLER_ID:
        states = haar_random_states(
            spec.n_qubits, n_states, generator, real_dtype, "cpu"
        )
        return InstanceBatch(spec, None, None, states.to(device))

    circuit = build_circuit(spec.circuit_id, spec.n_qubits, spec.layers)
    low, high = parameter_range
    uniform = torch.rand(
        (n_states, circuit.n_parameters), generator=generator, dtype=real_dtype
    )
    parameters = (low + (high - low) * uniform).to(device)
    return InstanceBatch(spec, circuit, parameters, None)


def build_dataloader(cfg: dict, split: str) -> Iterator[InstanceBatch]:
    """Yield one :class:`InstanceBatch` per configured grid point.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``descriptors.parameter_range``, the
        grid keys read by :func:`grid_specs`, ``device`` and ``dtype``.
    split : str
        Must be ``"samples"``: the experiment has no train/validation/test
        partition.

    Yields
    ------
    InstanceBatch
        Sampled inputs of one grid point.

    Raises
    ------
    ValueError
        If ``split`` is not ``"samples"``.
    """
    if split != SAMPLE_SPLIT:
        raise ValueError(
            f"Only split '{SAMPLE_SPLIT}' exists for this paper, got '{split}'"
        )
    parameter_range = tuple(
        _require(cfg["descriptors"], "parameter_range", "descriptors")
    )
    if len(parameter_range) != 2:
        raise ValueError("descriptors.parameter_range must be [low, high]")
    real_dtype = _real_dtype(cfg)
    device = _require(cfg, "device", "root")
    for spec in grid_specs(cfg):
        yield sample_instance(spec, parameter_range, real_dtype, device)


def _real_dtype(cfg: dict) -> torch.dtype:
    from runtime_lib.dtypes import dtype_torch

    dtype = dtype_torch(_require(cfg, "dtype", "root"))
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(
            f"dtype must be float32 or float64 for simulation, got {dtype}"
        )
    return dtype
