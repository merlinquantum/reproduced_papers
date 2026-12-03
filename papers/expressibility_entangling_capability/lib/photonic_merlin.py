"""Photonic-native adaptation (Phase 04): descriptors of parameterised interferometers.

This is a MerLin *adaptation*, not part of the paper reproduction. The paper's
descriptors are evaluated on the n-photon, m-mode Fock state produced by a
linear interferometer with uniformly random phases, without any qubit encoding
or postselection:

- expressibility: the paper's fidelity-histogram KL divergence (Eq. 17), with
  the Haar fidelity law at the Fock-space dimension ``N_F = C(m + n - 1, n)``;
- mode entangling capability: the generalised Meyer-Wallach measure for qudits
  (Scott, PRA 69, 052330, 2004), ``Q_mode = d/(d-1) (1 - mean_k tr rho_k^2)``
  over the m modes, ``d = n + 1``. With a fixed total photon number the
  single-mode reduced state ``rho_k`` is diagonal in photon number, so
  ``tr rho_k^2`` is the purity of mode k's photon-number distribution;
- diagnostics: the normalised one-body (1-RDM) purity, which no interferometer
  can change (``rho -> U rho U^dagger``), and the bunching probability.

States of interferometer templates come from ``merlin.QuantumLayer`` with every
phase routed as an input parameter, so one forward pass maps a batch of sampled
phase vectors to a batch of Fock amplitudes (``MeasurementStrategy.amplitudes``
in ``ComputationSpace.FOCK``). Two references are sampled without MerLin:
``fock_haar`` (Haar states on the whole Fock space: the paper's Haar floor) and
``lo_haar`` (a Haar-random U(m) applied to the input state through exact
permanents: the best any interferometer can reach).
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache, lru_cache

import merlin as ml
import numpy as np
import perceval as pcvl
import torch

PARAMETER_PREFIX = "px"
DEPTH_FREE_TEMPLATES = ("phase", "lo_haar", "fock_haar")
MESH_TEMPLATES = ("brick_mzi", "brick_bsps", "butterfly_mzi")
PHOTONIC_TEMPLATES = MESH_TEMPLATES + DEPTH_FREE_TEMPLATES
REFERENCE_TEMPLATES = ("lo_haar", "fock_haar")


@dataclass(frozen=True)
class PhotonicSpec:
    """One point of the photonic grid.

    Parameters
    ----------
    template : str
        One of :data:`PHOTONIC_TEMPLATES`.
    n_modes : int
        Number of optical modes m.
    n_photons : int
        Number of photons n.
    layers : int | None
        Number of mesh columns L; ``None`` for depth-free templates.
    n_pairs : int
        Number of independent state pairs (``2 * n_pairs`` states).
    seed : int
        Repetition seed.
    """

    template: str
    n_modes: int
    n_photons: int
    layers: int | None
    n_pairs: int
    seed: int

    @property
    def label(self) -> str:
        layers = "-" if self.layers is None else self.layers
        return (
            f"template={self.template} m={self.n_modes} n={self.n_photons} "
            f"L={layers} pairs={self.n_pairs} seed={self.seed}"
        )


@dataclass(frozen=True)
class PhotonicBatch:
    """Sampled Fock states of one grid point.

    Parameters
    ----------
    spec : PhotonicSpec
        Grid point.
    states : torch.Tensor
        Complex amplitudes of shape ``(2 * n_pairs, N_F)`` in :func:`fock_keys` order.
    n_parameters : int | None
        Number of phases of the interferometer, ``None`` for references.
    n_two_mode_elements : int | None
        Number of beam splitters (BS-PS template) or MZIs, ``None`` for references.
    """

    spec: PhotonicSpec
    states: torch.Tensor
    n_parameters: int | None
    n_two_mode_elements: int | None


def _require(mapping: dict, key: str, section: str):
    if key not in mapping:
        raise KeyError(f"Missing required config key '{section}.{key}'")
    return mapping[key]


def fock_dimension(n_modes: int, n_photons: int) -> int:
    """Dimension ``C(m + n - 1, n)`` of the n-photon Fock space on m modes."""
    return math.comb(n_modes + n_photons - 1, n_photons)


@cache
def fock_keys(n_modes: int, n_photons: int) -> tuple[tuple[int, ...], ...]:
    """Occupation patterns in MerLin's FOCK output order (descending lexicographic)."""
    if n_modes == 1:
        return ((n_photons,),)
    keys = []
    for first in range(n_photons, -1, -1):
        for rest in fock_keys(n_modes - 1, n_photons - first):
            keys.append((first,) + rest)
    return tuple(keys)


def spread_input_state(n_modes: int, n_photons: int) -> list[int]:
    """Single photons at modes ``floor(k m / n)``, k = 0..n-1.

    Photon placement is a modelling choice: spreading the photons evenly puts
    every mode inside the light cone of the first mesh columns and gives the
    same input pattern ``|1,0,1,0,...>`` whenever ``m = 2 n``.
    """
    if not 1 <= n_photons <= n_modes:
        raise ValueError(
            f"need 1 <= n_photons <= n_modes, got n={n_photons}, m={n_modes}"
        )
    state = [0] * n_modes
    for photon in range(n_photons):
        state[(photon * n_modes) // n_photons] = 1
    return state


class _ParameterNames:
    """Zero-padded phase names: MerLin and Perceval then agree on the order."""

    def __init__(self) -> None:
        self.count = 0

    def next(self) -> pcvl.Parameter:
        name = f"{PARAMETER_PREFIX}{self.count:04d}"
        self.count += 1
        return pcvl.P(name)


def _add_element(
    circuit: pcvl.Circuit, mode: int, kind: str, names: _ParameterNames
) -> None:
    if kind == "mzi":
        circuit.add(mode, pcvl.BS())
        circuit.add(mode, pcvl.PS(names.next()))
        circuit.add(mode, pcvl.BS())
        circuit.add(mode, pcvl.PS(names.next()))
    elif kind == "bsps":
        circuit.add(mode, pcvl.BS())
        circuit.add(mode, pcvl.PS(names.next()))
    else:
        raise ValueError(f"unknown element kind {kind!r}")


def butterfly_pairs(n_modes: int, column: int) -> list[tuple[int, int]]:
    """Mode pairs ``(i, i + s)`` of butterfly column ``column``, stride ``s = 2^(column mod log2 m)``."""
    stages = int(math.log2(n_modes))
    if 2**stages != n_modes:
        raise ValueError(
            f"butterfly meshes need a power-of-two mode count, got {n_modes}"
        )
    stride = 2 ** (column % stages)
    return [(i, i + stride) for i in range(n_modes) if (i // stride) % 2 == 0]


def build_photonic_circuit(
    template: str, n_modes: int, layers: int | None
) -> tuple[pcvl.Circuit, int]:
    """Perceval circuit of one interferometer template.

    Parameters
    ----------
    template : str
        ``phase``, ``brick_mzi``, ``brick_bsps`` or ``butterfly_mzi``.
    n_modes : int
        Number of modes m.
    layers : int | None
        Number of mesh columns L (ignored for ``phase``).

    Returns
    -------
    tuple of (perceval.Circuit, int)
        The circuit, whose phases are named ``px0000, px0001, ...``, and the
        number of two-mode elements (MZIs or beam splitters).

    Notes
    -----
    A brick column l couples modes ``(i, i + 1)`` for ``i = l mod 2, l mod 2 + 2, ...``;
    L = m columns of MZIs form a Clements rectangular mesh. Every mesh ends with a
    phase screen on all modes, which the ``phase`` template consists of alone.
    MZI = BS, PS, BS, PS on the upper mode (two phases); BS-PS = one fixed 50:50
    beam splitter followed by one phase.
    """
    names = _ParameterNames()
    circuit = pcvl.Circuit(n_modes)
    elements = 0
    if template in ("brick_mzi", "brick_bsps"):
        kind = "mzi" if template == "brick_mzi" else "bsps"
        for column in range(_require_layers(template, layers)):
            for mode in range(column % 2, n_modes - 1, 2):
                _add_element(circuit, mode, kind, names)
                elements += 1
    elif template == "butterfly_mzi":
        for column in range(_require_layers(template, layers)):
            pairs = butterfly_pairs(n_modes, column)
            order = [mode for pair in pairs for mode in pair]
            # PERM(P) sends input mode k to output mode P[k]: bring each pair
            # (i, i + s) to adjacent positions (2j, 2j + 1), mix, then undo.
            gather = [0] * n_modes
            for position, mode in enumerate(order):
                gather[mode] = position
            circuit.add(0, pcvl.PERM(gather))
            for j in range(len(pairs)):
                _add_element(circuit, 2 * j, "mzi", names)
                elements += 1
            circuit.add(0, pcvl.PERM(order))
    elif template != "phase":
        raise ValueError(f"{template!r} is not an interferometer template")
    for mode in range(n_modes):
        circuit.add(mode, pcvl.PS(names.next()))
    return circuit, elements


def _require_layers(template: str, layers: int | None) -> int:
    if layers is None or layers < 1:
        raise ValueError(f"template {template!r} needs layers >= 1, got {layers}")
    return int(layers)


@lru_cache(maxsize=32)
def _interferometer_layer(
    template: str,
    n_modes: int,
    n_photons: int,
    layers: int | None,
    dtype: torch.dtype,
    device: str,
) -> tuple[ml.QuantumLayer, int, int]:
    circuit, elements = build_photonic_circuit(template, n_modes, layers)
    n_parameters = len(circuit.get_parameters())
    layer = ml.QuantumLayer(
        circuit=circuit,
        input_parameters=[PARAMETER_PREFIX],
        trainable_parameters=[],
        n_photons=n_photons,
        input_state=spread_input_state(n_modes, n_photons),
        measurement_strategy=ml.MeasurementStrategy.amplitudes(
            computation_space=ml.ComputationSpace.FOCK
        ),
        dtype=dtype,
        device=torch.device(device),
    )
    if tuple(tuple(key) for key in layer.output_keys) != fock_keys(n_modes, n_photons):
        raise RuntimeError("MerLin FOCK output order differs from fock_keys()")
    layer.eval()
    return layer, n_parameters, elements


def interferometer_states(
    template: str,
    n_modes: int,
    n_photons: int,
    layers: int | None,
    phases: torch.Tensor,
) -> torch.Tensor:
    """Fock amplitudes of ``U(phases)|input>`` for a batch of phase vectors via MerLin."""
    layer, n_parameters, _ = _interferometer_layer(
        template, n_modes, n_photons, layers, phases.dtype, str(phases.device)
    )
    if phases.shape[-1] != n_parameters:
        raise ValueError(f"expected {n_parameters} phases, got {phases.shape[-1]}")
    with torch.no_grad():
        return layer(phases)


def haar_unitaries(
    n_matrices: int, dimension: int, generator: torch.Generator, real_dtype: torch.dtype
) -> torch.Tensor:
    """Haar-random U(dimension) matrices (QR of a Ginibre matrix with the phase fix)."""
    gaussian = torch.randn(
        (n_matrices, dimension, dimension, 2), generator=generator, dtype=real_dtype
    )
    ginibre = torch.complex(gaussian[..., 0], gaussian[..., 1])
    q, r = torch.linalg.qr(ginibre)
    diagonal = torch.diagonal(r, dim1=-2, dim2=-1)
    return q * (diagonal / diagonal.abs()).unsqueeze(-2)


def _permanents(matrices: torch.Tensor) -> torch.Tensor:
    """Permanents of a batch of ``(..., n, n)`` matrices (Ryser's formula)."""
    size = matrices.shape[-1]
    total = torch.zeros(
        matrices.shape[:-2], dtype=matrices.dtype, device=matrices.device
    )
    for subset_size in range(1, size + 1):
        sign = (-1) ** subset_size
        for columns in itertools.combinations(range(size), subset_size):
            row_sums = matrices[..., list(columns)].sum(dim=-1)
            total = total + sign * row_sums.prod(dim=-1)
    return (-1) ** size * total


def fock_amplitudes_from_unitaries(
    unitaries: torch.Tensor, input_state: list[int], n_photons: int
) -> torch.Tensor:
    """Output Fock amplitudes ``<s| U |t>`` for every key s, batched over unitaries.

    ``<s|U|t> = Perm(U[rows(s), cols(t)]) / sqrt(prod s_i! prod t_j!)`` with
    ``U[i, j]`` the amplitude from input mode j to output mode i (the column
    convention MerLin uses; checked in the tests).
    """
    n_modes = unitaries.shape[-1]
    keys = fock_keys(n_modes, n_photons)
    columns = [mode for mode, count in enumerate(input_state) for _ in range(count)]
    input_norm = math.prod(math.factorial(count) for count in input_state)
    rows = torch.tensor(
        [
            [mode for mode, count in enumerate(key) for _ in range(count)]
            for key in keys
        ],
        device=unitaries.device,
    )
    norms = torch.tensor(
        [
            math.sqrt(math.prod(math.factorial(c) for c in key) * input_norm)
            for key in keys
        ],
        dtype=unitaries.real.dtype,
        device=unitaries.device,
    )
    selected = unitaries[:, :, columns]  # (batch, m, n)
    submatrices = selected[:, rows, :]  # (batch, N_F, n, n)
    return _permanents(submatrices) / norms


def haar_fock_states(
    dimension: int, n_states: int, generator: torch.Generator, real_dtype: torch.dtype
) -> torch.Tensor:
    """Haar-random pure states on ``C^dimension`` (normalised complex Gaussians)."""
    gaussian = torch.randn(
        (n_states, dimension, 2), generator=generator, dtype=real_dtype
    )
    states = torch.complex(gaussian[..., 0], gaussian[..., 1])
    return states / torch.linalg.vector_norm(states, dim=1, keepdim=True)


@cache
def _occupations(n_modes: int, n_photons: int) -> np.ndarray:
    return np.array(fock_keys(n_modes, n_photons), dtype=np.int64)


def mode_entangling_capability(
    states: torch.Tensor, n_modes: int, n_photons: int
) -> torch.Tensor:
    """Generalised Meyer-Wallach ``Q_mode`` of each Fock state over its m modes.

    ``Q_mode = d/(d-1) (1 - (1/m) sum_k sum_j p_k(j)^2)``, ``d = n + 1``, where
    ``p_k(j)`` is the probability of j photons in mode k. A Fock basis state
    (no interference) gives 0.
    """
    occupations = torch.as_tensor(
        _occupations(n_modes, n_photons), device=states.device
    )
    probabilities = states.abs() ** 2
    levels = n_photons + 1
    purity_sum = torch.zeros(
        states.shape[0], dtype=probabilities.dtype, device=states.device
    )
    for mode in range(n_modes):
        one_hot = torch.nn.functional.one_hot(occupations[:, mode], levels).to(
            probabilities.dtype
        )
        marginal = probabilities @ one_hot
        purity_sum += (marginal**2).sum(dim=1)
    return levels / (levels - 1) * (1.0 - purity_sum / n_modes)


@cache
def _hopping_terms(n_modes: int, n_photons: int):
    """Index lists for ``<a_i^dagger a_j>``: (flat index i*m+j, source key, target key, coefficient)."""
    keys = fock_keys(n_modes, n_photons)
    index_of = {key: index for index, key in enumerate(keys)}
    flat, source, target, coefficient = [], [], [], []
    for index, key in enumerate(keys):
        for j in range(n_modes):
            if key[j] == 0:
                continue
            for i in range(n_modes):
                moved = list(key)
                moved[j] -= 1
                moved[i] += 1
                flat.append(i * n_modes + j)
                source.append(index)
                target.append(index_of[tuple(moved)])
                coefficient.append(math.sqrt(key[j] * moved[i]))
    return (
        np.array(flat),
        np.array(source),
        np.array(target),
        np.array(coefficient),
    )


def one_body_purity(states: torch.Tensor, n_modes: int, n_photons: int) -> torch.Tensor:
    """``tr(rho^2)`` of the normalised one-body density matrix ``rho_ij = <a_i^dagger a_j> / n``.

    A linear interferometer maps ``rho -> U rho U^dagger``, so this purity is a
    property of the input state alone: ``1/n`` for n single photons.
    """
    flat, source, target, coefficient = (
        torch.as_tensor(array, device=states.device)
        for array in _hopping_terms(n_modes, n_photons)
    )
    contributions = (
        states[:, target].conj() * states[:, source] * coefficient.to(states.real.dtype)
    )
    density = torch.zeros(
        (states.shape[0], n_modes * n_modes), dtype=states.dtype, device=states.device
    )
    density.index_add_(1, flat, contributions)
    density = density / n_photons
    return (density.abs() ** 2).sum(dim=1)


def bunching_probability(
    states: torch.Tensor, n_modes: int, n_photons: int
) -> torch.Tensor:
    """Probability of any mode holding two or more photons (lost by threshold detectors)."""
    bunched = torch.as_tensor(
        (_occupations(n_modes, n_photons) > 1).any(axis=1), device=states.device
    )
    return (states.abs() ** 2)[:, bunched].sum(dim=1)


def photonic_instance_seed(spec: PhotonicSpec) -> int:
    """Stable 63-bit seed of one photonic grid point (independent of loop position)."""
    key = (
        f"photonic|{spec.template}|{spec.n_modes}|{spec.n_photons}|{spec.layers}|"
        f"{spec.n_pairs}|{spec.seed}"
    )
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") >> 1


def photonic_grid_specs(cfg: dict) -> list[PhotonicSpec]:
    """Expand ``cfg["photonic"]`` and the descriptor sample settings into grid points.

    Raises
    ------
    KeyError
        If a required config key is missing.
    ValueError
        If a template or geometry is invalid.
    """
    photonic = _require(cfg, "photonic", "root")
    descriptors = _require(cfg, "descriptors", "root")
    templates = [
        str(template) for template in _require(photonic, "templates", "photonic")
    ]
    geometries = _require(photonic, "geometries", "photonic")
    layers_list = _require(photonic, "layers", "photonic")
    pair_counts = _require(descriptors, "n_sample_pairs", "descriptors")
    seeds = _require(descriptors, "seeds", "descriptors")
    unknown = sorted(set(templates) - set(PHOTONIC_TEMPLATES))
    if unknown:
        raise ValueError(
            f"unknown photonic templates {unknown}; known: {PHOTONIC_TEMPLATES}"
        )
    specs = []
    for n_modes, n_photons in geometries:
        spread_input_state(int(n_modes), int(n_photons))
        for template in templates:
            depths = [None] if template in DEPTH_FREE_TEMPLATES else layers_list
            for layers in depths:
                for n_pairs in pair_counts:
                    for seed in seeds:
                        specs.append(
                            PhotonicSpec(
                                template,
                                int(n_modes),
                                int(n_photons),
                                None if layers is None else int(layers),
                                int(n_pairs),
                                int(seed),
                            )
                        )
    return specs


def sample_photonic_instance(
    spec: PhotonicSpec,
    parameter_range: tuple[float, float],
    real_dtype: torch.dtype,
    device: str,
) -> PhotonicBatch:
    """Draw the ``2 * n_pairs`` Fock states of one grid point.

    Random numbers always come from a CPU generator seeded by
    :func:`photonic_instance_seed`, so CPU and GPU runs see identical samples.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(photonic_instance_seed(spec))
    n_states = 2 * spec.n_pairs
    if spec.template == "fock_haar":
        states = haar_fock_states(
            fock_dimension(spec.n_modes, spec.n_photons),
            n_states,
            generator,
            real_dtype,
        )
        return PhotonicBatch(spec, states.to(device), None, None)
    if spec.template == "lo_haar":
        unitaries = haar_unitaries(n_states, spec.n_modes, generator, real_dtype).to(
            device
        )
        input_state = spread_input_state(spec.n_modes, spec.n_photons)
        chunks = [
            fock_amplitudes_from_unitaries(chunk, input_state, spec.n_photons)
            for chunk in torch.split(unitaries, 1000)
        ]
        return PhotonicBatch(spec, torch.cat(chunks), None, None)
    _, n_parameters, elements = _interferometer_layer(
        spec.template, spec.n_modes, spec.n_photons, spec.layers, real_dtype, device
    )
    low, high = parameter_range
    uniform = torch.rand(
        (n_states, n_parameters), generator=generator, dtype=real_dtype
    )
    phases = (low + (high - low) * uniform).to(device)
    states = interferometer_states(
        spec.template, spec.n_modes, spec.n_photons, spec.layers, phases
    )
    return PhotonicBatch(spec, states, n_parameters, elements)


def build_photonic_dataloader(cfg: dict) -> Iterator[PhotonicBatch]:
    """Yield one :class:`PhotonicBatch` per photonic grid point (the "samples" split)."""
    from .data import _real_dtype

    parameter_range = tuple(
        _require(cfg["descriptors"], "parameter_range", "descriptors")
    )
    if len(parameter_range) != 2:
        raise ValueError("descriptors.parameter_range must be [low, high]")
    real_dtype = _real_dtype(cfg)
    device = str(_require(cfg, "device", "root"))
    for spec in photonic_grid_specs(cfg):
        yield sample_photonic_instance(spec, parameter_range, real_dtype, device)


def evaluate_photonic_instance(
    batch: PhotonicBatch, settings: dict
) -> tuple[dict, np.ndarray]:
    """Compute the photonic descriptors of one sampled grid point.

    Parameters
    ----------
    batch : PhotonicBatch
        Sampled Fock states of the grid point.
    settings : dict
        Descriptor settings (``n_bins``, ``haar_reference``, ``frame_potential_moments``).

    Returns
    -------
    tuple of (dict, numpy.ndarray)
        The metric record and the normalised fidelity histogram.
    """
    from .descriptors import (
        expressibility,
        frame_potentials,
        pair_fidelities,
        welch_bounds,
    )

    spec = batch.spec
    dimension = fock_dimension(spec.n_modes, spec.n_photons)
    fidelities = pair_fidelities(batch.states).cpu().numpy()
    expr, histogram = expressibility(
        fidelities, dimension, settings["n_bins"], settings["haar_reference"]
    )
    moments = settings["frame_potential_moments"]
    q_mode = (
        mode_entangling_capability(batch.states, spec.n_modes, spec.n_photons)
        .cpu()
        .numpy()
    )
    purity = one_body_purity(batch.states, spec.n_modes, spec.n_photons).cpu().numpy()
    bunching = (
        bunching_probability(batch.states, spec.n_modes, spec.n_photons).cpu().numpy()
    )
    norms = (batch.states.abs() ** 2).sum(dim=1).cpu().numpy()
    record = {
        "circuit": spec.template,
        "n_modes": spec.n_modes,
        "n_photons": spec.n_photons,
        "layers": spec.layers,
        "n_pairs": spec.n_pairs,
        "seed": spec.seed,
        "fock_dimension": dimension,
        "input_state": spread_input_state(spec.n_modes, spec.n_photons),
        "expressibility": expr,
        "frame_potentials": frame_potentials(fidelities, moments),
        "welch_bounds": welch_bounds(dimension, moments),
        "mean_fidelity": float(np.mean(fidelities)),
        "mode_entangling_capability": float(np.mean(q_mode)),
        "mode_entangling_capability_sample_std": float(np.std(q_mode, ddof=1)),
        "one_body_purity": float(np.mean(purity)),
        "one_body_purity_min": float(np.min(purity)),
        "one_body_purity_max": float(np.max(purity)),
        "bunching_probability": float(np.mean(bunching)),
        "max_norm_error": float(np.max(np.abs(norms - 1.0))),
    }
    if batch.n_parameters is not None:
        record["n_parameters"] = batch.n_parameters
        record["n_two_mode_elements"] = batch.n_two_mode_elements
    return record, histogram
