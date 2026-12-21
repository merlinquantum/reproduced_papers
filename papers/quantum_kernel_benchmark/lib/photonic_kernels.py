"""Photonic counterparts of the paper's kernels, simulated with MerLin.

MerLin adaptation, not part of the paper. A data point ``x`` with ``d``
features is encoded in ``d + 1`` optical modes holding ``n``
indistinguishable photons:

    U(x) = V_L P(x) V_{L-1} ... V_1 P(x) V_0,    |psi(x)> = U(x) |s>

where ``P(x)`` puts the phase ``x_k`` on mode ``k < d`` (MerLin angle
encoding, period 2 pi) and no phase on the reference mode ``d``, the ``V_l``
are fixed interferometers over all ``d + 1`` modes and ``|s>`` is a
collision-free input Fock state. ``L`` is the number of re-uploading layers,
the counterpart of the paper's ``n_layers``.

Why the reference mode: with a phase on every mode, adding the same constant
to all features multiplies ``U(x)`` by a global phase, so every kernel below
would be blind to the component of ``x`` along ``(1, ..., 1)``.

Kernels (``lib.kernels`` turns the representations below into Gram matrices):

* FQK: ``|<psi(x')|psi(x)>|^2``. With threshold detectors this is the
  probability of the click pattern ``s`` after ``U(x')^dagger U(x)``: ``n``
  clicks with ``n`` photons exclude bunching, so no post-selection is needed.
* PQK: measured features of ``|psi(x)>`` and a classical outer kernel.
  Threshold detectors: ``C1``: ``P(n_k >= 1)`` per mode; ``C12``: ``C1``
  plus the coincidence clicks ``P(n_k >= 1, n_l >= 1)`` for ``k < l``.
  Photon-number-resolving (PNR) detectors: ``N1``: ``<n_k>`` per mode;
  ``N12``: ``N1`` plus ``<n_k n_l>`` for ``k < l``. ``<n_k>`` is a
  first-order quantity, equal for distinguishable photons, so ``N1`` is the
  no-interference control. ``<n_k^2>`` is left out because photon-number
  conservation, ``sum_l <n_k n_l> = n <n_k>``, fixes it from ``N12``.
  ``C2`` and ``N2`` keep only the two-mode features; with ``C1`` / ``N1`` and
  ``C12`` / ``N12`` they are the photonic counterparts of the paper's
  one-body, two-body and one-plus-two-body operators (Eqs. 10, 12, 14) in the
  PQK design study (E6).

States are amplitudes over the full Fock space (``ComputationSpace.FOCK``):
the click probabilities and photon-number moments need the bunched
outcomes too. MerLin's
``FidelityKernel`` (0.4.2) is not used: it composes ``U(x1) U^dagger(x2)``
instead of its documented ``U^dagger(x2) U(x1)``, i.e. it returns the kernel
of the adjoint circuit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

PHOTONIC_ARCHITECTURES = ("PhotonicMesh", "PhotonicBeamSplitter")
PHOTONIC_DETECTORS = ("threshold", "pnr")
# PQK features: (detector, one-body features, two-mode features). Threshold
# detectors see clicks (n_k >= 1); PNR detectors see the photon numbers n_k.
PHOTONIC_MEASUREMENTS = {
    "C1": ("threshold", True, False),
    "C2": ("threshold", False, True),
    "C12": ("threshold", True, True),
    "N1": ("pnr", True, False),
    "N2": ("pnr", False, True),
    "N12": ("pnr", True, True),
}
# One photon gives a single-particle (classical wave) kernel; the adaptation
# needs multi-photon interference.
MIN_PHOTONS = 2
# Modes without an encoded phase, appended after the d feature modes.
REFERENCE_MODES = 1


def photonic_mode_count(num_features: int) -> int:
    """Return the number of modes for ``num_features`` encoded features (``d + 1``)."""
    return num_features + REFERENCE_MODES


def spaced_input_state(num_modes: int, num_photons: int) -> tuple[int, ...]:
    """Return the collision-free input state with photons spread over the modes.

    Photon ``i`` sits in mode ``floor(i * num_modes / num_photons)``, so the
    photons are distinct and spread over the whole register.

    Parameters
    ----------
    num_modes : int
        Number of optical modes.
    num_photons : int
        Number of photons, ``2 <= num_photons <= num_modes``.

    Returns
    -------
    tuple of int
        Occupation number of every mode (0 or 1).

    Raises
    ------
    ValueError
        If the photon number is below 2 or exceeds the number of modes.
    """
    if num_photons < MIN_PHOTONS:
        raise ValueError(f"Photonic kernels need at least {MIN_PHOTONS} photons.")
    if num_photons > num_modes:
        raise ValueError(
            f"A collision-free input needs num_photons <= num_modes, got "
            f"{num_photons} photons in {num_modes} modes."
        )
    state = [0] * num_modes
    for photon in range(num_photons):
        state[(photon * num_modes) // num_photons] = 1
    return tuple(state)


def interferometer_seed(parameter_seed: int, interferometer_index: int) -> int:
    """Derive the seed of one fixed random interferometer.

    Parameters
    ----------
    parameter_seed : int
        Circuit-parameter seed of the run (``seeds.parameter`` plus offset).
    interferometer_index : int
        Position of the interferometer in the circuit, 0-based.

    Returns
    -------
    int
        Seed for MerLin's ``add_entangling_layer``.
    """
    sequence = np.random.SeedSequence([parameter_seed, interferometer_index])
    return int(sequence.generate_state(1)[0])


@dataclass(frozen=True, eq=False)
class PhotonicEncoding:
    """A photonic encoding circuit with its MerLin layer.

    Attributes
    ----------
    name : str
        One of ``PHOTONIC_ARCHITECTURES``.
    num_modes, num_photons, num_features, num_layers : int
        Circuit size (``num_modes == photonic_mode_count(num_features)``).
    input_state : tuple of int
        Input Fock state ``s``.
    layer : torch.nn.Module
        ``merlin.QuantumLayer`` returning amplitudes over the Fock space.
    occupations : torch.Tensor
        Photon number of every mode in every output Fock state, shape
        ``(num_fock_states, num_modes)``, in the order of the layer outputs.
    feature_bounds : None
        Phases need no clipping (same interface as ``EncodingCircuit``).
    """

    name: str
    num_modes: int
    num_photons: int
    num_features: int
    num_layers: int
    input_state: tuple[int, ...]
    layer: torch.nn.Module
    occupations: torch.Tensor
    feature_bounds: tuple[float, float] | None = field(default=None)


def _add_interferometer(builder, name: str, seed: int) -> None:
    """Append one fixed interferometer ``V_l`` of the named architecture."""
    if name == "PhotonicMesh":
        # Universal rectangular (Clements) mesh: m(m-1)/2 MZIs in m columns,
        # each MZI with two fixed random phases (the counterpart of the
        # paper's randomly drawn, untrained circuit parameters).
        builder.add_entangling_layer(trainable=False, seed=seed)
    elif name == "PhotonicBeamSplitter":
        # Two staircase passes of fixed 50:50 beam splitters on the
        # neighbouring pairs (0,1), (1,2), ..., (m-2,m-1); no phase shifters
        # and no random parameters, so the encoded features are the only
        # phases in the circuit.
        builder.add_superpositions(depth=2)
    else:
        raise ValueError(f"Unknown photonic architecture '{name}'.")


def photonic_circuit_builder(
    name: str, num_features: int, num_layers: int, parameter_seed: int
):
    """Return the MerLin ``CircuitBuilder`` of ``U(x)`` (see the module docstring).

    Parameters
    ----------
    name : str
        One of ``PHOTONIC_ARCHITECTURES``.
    num_features : int
        Number of encoded features ``d``; the circuit has
        ``photonic_mode_count(d)`` modes, the phases act on modes ``0 .. d-1``.
    num_layers : int
        Number of re-uploading layers ``L >= 1``.
    parameter_seed : int
        Seed of the fixed random interferometers (``PhotonicMesh``).

    Returns
    -------
    merlin.CircuitBuilder
        Builder with input prefixes ``px0`` .. ``px{L-1}``.
    """
    import merlin as ml

    if name not in PHOTONIC_ARCHITECTURES:
        raise ValueError(f"Unknown photonic architecture '{name}'.")
    if num_layers < 1:
        raise ValueError(f"num_layers must be at least 1, got {num_layers}.")
    builder = ml.CircuitBuilder(n_modes=photonic_mode_count(num_features))
    feature_modes = list(range(num_features))
    for layer_index in range(num_layers):
        _add_interferometer(
            builder, name, interferometer_seed(parameter_seed, layer_index)
        )
        builder.add_angle_encoding(
            modes=feature_modes, name=f"px{layer_index}", scale=1.0
        )
    _add_interferometer(builder, name, interferometer_seed(parameter_seed, num_layers))
    return builder


def build_photonic_encoding(
    name: str,
    num_modes: int,
    num_photons: int,
    num_features: int,
    num_layers: int,
    parameter_seed: int,
) -> PhotonicEncoding:
    """Build the MerLin layer of one photonic encoding.

    Parameters
    ----------
    name : str
        One of ``PHOTONIC_ARCHITECTURES``.
    num_modes : int
        Number of modes; must equal ``photonic_mode_count(num_features)``
        (one phase per feature plus the reference mode).
    num_photons : int
        Number of photons, see :func:`spaced_input_state`.
    num_features : int
        Number of data features.
    num_layers : int
        Number of re-uploading layers ``L >= 1``.
    parameter_seed : int
        Seed of the fixed random interferometers (``PhotonicMesh``).

    Returns
    -------
    PhotonicEncoding
        Encoding with its layer on the CPU, float64 / complex128.

    Raises
    ------
    ValueError
        If the architecture is unknown, the size is inconsistent, or the
        built layer has trainable parameters.
    """
    import merlin as ml

    if num_modes != photonic_mode_count(num_features):
        raise ValueError(
            f"Photonic encodings put one phase per feature on its own mode plus "
            f"{REFERENCE_MODES} reference mode: num_modes ({num_modes}) must be "
            f"{photonic_mode_count(num_features)} for {num_features} features."
        )
    input_state = spaced_input_state(num_modes, num_photons)
    builder = photonic_circuit_builder(name, num_features, num_layers, parameter_seed)
    layer = ml.QuantumLayer(
        input_size=num_features * num_layers,
        builder=builder,
        input_state=list(input_state),
        n_photons=num_photons,
        measurement_strategy=ml.MeasurementStrategy.amplitudes(
            ml.ComputationSpace.FOCK
        ),
        dtype=torch.float64,
    )
    trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    if trainable:
        raise ValueError(
            f"The photonic encoding must have fixed interferometers, but MerLin "
            f"created {trainable} trainable parameters."
        )
    occupations = torch.tensor(layer.output_keys, dtype=torch.float64)
    if occupations.shape[1] != num_modes or not torch.all(
        occupations.sum(dim=1) == num_photons
    ):
        raise ValueError("Unexpected MerLin output keys for the Fock space.")
    return PhotonicEncoding(
        name=name,
        num_modes=num_modes,
        num_photons=num_photons,
        num_features=num_features,
        num_layers=num_layers,
        input_state=input_state,
        layer=layer,
        occupations=occupations,
    )


def photonic_states(
    encoding: PhotonicEncoding, features: np.ndarray, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Return the output states ``U(x)|s>`` for every row of ``features``.

    Parameters
    ----------
    encoding : PhotonicEncoding
        Encoding to simulate.
    features : numpy.ndarray
        Phases (scaled features), shape ``(batch, num_features)``.
    device : torch.device or str
        Simulation device. Default value is "cpu".

    Returns
    -------
    torch.Tensor
        Amplitudes over the Fock space, shape ``(batch, num_fock_states)``,
        complex128, on ``device``.
    """
    phases = torch.as_tensor(np.asarray(features), dtype=torch.float64, device=device)
    if phases.ndim != 2 or phases.shape[1] != encoding.num_features:
        raise ValueError(
            f"Expected features of shape (batch, {encoding.num_features}), got "
            f"{tuple(phases.shape)}."
        )
    # Every re-uploading layer encodes the same features; the MerLin layer
    # takes the encodings of layers 0..L-1 one after the other.
    phases = phases.repeat(1, encoding.num_layers)
    encoding.layer.to(device)
    with torch.no_grad():
        states = encoding.layer(phases)
    return states


def photonic_features(
    states: torch.Tensor, encoding: PhotonicEncoding, measurement: str
) -> np.ndarray:
    """Return the detector expectation values used as projected features.

    Parameters
    ----------
    states : torch.Tensor
        Output of :func:`photonic_states`, shape ``(batch, num_fock_states)``.
    encoding : PhotonicEncoding
        Encoding that produced the states.
    measurement : str
        Key of ``PHOTONIC_MEASUREMENTS``.

    Returns
    -------
    numpy.ndarray
        Shape ``(batch, n_features)``: the ``num_modes`` one-body values
        (``C1``, ``C12``, ``N1``, ``N12``), then the two-mode values for pairs
        ``k < l`` in lexicographic order (``C2``, ``C12``, ``N2``, ``N12``).
        Threshold (``C*``): ``P(n_k >= 1)`` and ``P(n_k >= 1, n_l >= 1)``.
        PNR (``N*``): ``<n_k>`` and ``<n_k n_l>``.

    Raises
    ------
    ValueError
        If ``measurement`` is not a photonic measurement.
    """
    if measurement not in PHOTONIC_MEASUREMENTS:
        raise ValueError(f"Unknown photonic measurement '{measurement}'.")
    detector, one_body, two_body = PHOTONIC_MEASUREMENTS[measurement]
    probabilities = states.real**2 + states.imag**2
    # Per Fock state: what the detector reports for each mode.
    if detector == "threshold":
        observed = encoding.occupations > 0
    else:
        observed = encoding.occupations
    observed = observed.to(dtype=probabilities.dtype, device=states.device)
    blocks = []
    if one_body:
        blocks.append(probabilities @ observed)
    if two_body:
        first, second = torch.triu_indices(
            encoding.num_modes, encoding.num_modes, offset=1
        )
        blocks.append(probabilities @ (observed[:, first] * observed[:, second]))
    return torch.cat(blocks, dim=1).cpu().numpy()
