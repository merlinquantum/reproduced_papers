"""Fidelity and projected quantum kernels (paper Sec. 2.2 and 3.3).

A kernel here is evaluated in two steps so that the expensive statevector
simulation runs once per set of encoded data points:

1. :func:`embed` maps encoded features to a representation: the statevectors
   (FQK), the Pauli expectation values (PQK) or the features themselves
   (classical baseline).
2. :func:`gram_matrix` turns two representations into a Gram matrix.

Photonic encodings (MerLin adaptation, ``lib.photonic_kernels``) plug into
the same two steps: Fock-space amplitudes for FQK, threshold-click
probabilities or photon-number moments for PQK.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.gaussian_process.kernels import Matern, RationalQuadratic
from sklearn.metrics.pairwise import euclidean_distances

from .circuits import EncodingCircuit
from .photonic_kernels import (
    PHOTONIC_MEASUREMENTS,
    PhotonicEncoding,
    photonic_features,
    photonic_states,
)
from .statevector import fidelity_matrix, pauli_expectations, simulate

KERNEL_FAMILIES = ("FQK", "PQK", "classical")
OUTER_KERNELS = ("gaussian", "matern", "rationalquadratic")
# Hyperparameters of each outer kernel (paper Eq. 8, A2, A3).
OUTER_KERNEL_PARAMETERS = {
    "gaussian": ("gamma",),
    "matern": ("length_scale",),
    "rationalquadratic": ("alpha", "length_scale"),
}
# Measurement operators of paper Eqs. (10), (12), (14) as
# (one-body Pauli letters, two-body Pauli letters). Each listed Pauli string
# contributes one feature per qubit (one-body) or per qubit pair (two-body).
MEASUREMENTS = {
    "X1": ("X", ""),
    "Z1": ("Z", ""),
    "XZ1": ("XZ", ""),
    "XYZ1": ("XYZ", ""),
    "X2": ("", "X"),
    "Z2": ("", "Z"),
    "XZ2": ("", "XZ"),
    "XYZ2": ("", "XYZ"),
    "XYZ12": ("XYZ", "XYZ"),
}
# Paper Eq. (8), the default PQK: 1-RDM with respect to all Paulis.
DEFAULT_MEASUREMENT = "XYZ1"


@dataclass(frozen=True)
class KernelSpec:
    """Structural choices of a kernel (everything Optuna does not tune).

    Attributes
    ----------
    family : str
        "FQK", "PQK" or "classical".
    outer_kernel : str or None
        Outer kernel name for "PQK" and "classical"; None for "FQK".
    measurement : str or None
        Key of ``MEASUREMENTS`` (gate-based encodings) or of
        ``PHOTONIC_MEASUREMENTS`` (photonic encodings) for "PQK"; None
        otherwise.
    """

    family: str
    outer_kernel: str | None = None
    measurement: str | None = None

    def __post_init__(self):
        if self.family not in KERNEL_FAMILIES:
            raise ValueError(f"Unknown kernel family '{self.family}'.")
        if self.family == "FQK":
            if self.outer_kernel is not None or self.measurement is not None:
                raise ValueError("FQK takes no outer kernel or measurement.")
            return
        if self.outer_kernel not in OUTER_KERNELS:
            raise ValueError(f"Unknown outer kernel '{self.outer_kernel}'.")
        if self.family == "PQK" and (
            self.measurement not in MEASUREMENTS
            and self.measurement not in PHOTONIC_MEASUREMENTS
        ):
            raise ValueError(f"Unknown measurement '{self.measurement}'.")
        if self.family == "classical" and self.measurement is not None:
            raise ValueError("The classical kernel takes no measurement.")


def outer_kernel_matrix(
    name: str, parameters: dict, vectors_a: np.ndarray, vectors_b: np.ndarray
) -> np.ndarray:
    """Evaluate a classical kernel between two sets of real vectors.

    Parameters
    ----------
    name : str
        "gaussian" (``exp(-gamma |a - b|^2)``, paper Eq. 8), "matern"
        (nu = 3/2, paper Eq. A2) or "rationalquadratic" (paper Eq. A3).
    parameters : dict
        Kernel hyperparameters, see ``OUTER_KERNEL_PARAMETERS``.
    vectors_a : numpy.ndarray
        Shape ``(n_a, n_features)``.
    vectors_b : numpy.ndarray
        Shape ``(n_b, n_features)``.

    Returns
    -------
    numpy.ndarray
        Gram matrix of shape ``(n_a, n_b)``.
    """
    if name == "gaussian":
        squared = euclidean_distances(vectors_a, vectors_b, squared=True)
        return np.exp(-parameters["gamma"] * squared)
    if name == "matern":
        kernel = Matern(length_scale=parameters["length_scale"], nu=1.5)
        return kernel(vectors_a, vectors_b)
    if name == "rationalquadratic":
        kernel = RationalQuadratic(
            alpha=parameters["alpha"], length_scale=parameters["length_scale"]
        )
        return kernel(vectors_a, vectors_b)
    raise ValueError(f"Unknown outer kernel '{name}'.")


def embed(
    spec: KernelSpec,
    encoding: EncodingCircuit | PhotonicEncoding | None,
    features: np.ndarray,
    device: torch.device | str = "cpu",
):
    """Map encoded features to the representation the kernel acts on.

    Parameters
    ----------
    spec : KernelSpec
        Kernel definition.
    encoding : EncodingCircuit, PhotonicEncoding or None
        Data encoding circuit; None only for the classical family.
    features : numpy.ndarray
        Scaled features, shape ``(n, num_features)``.
    device : torch.device or str
        Simulation device. Default value is "cpu".

    Returns
    -------
    torch.Tensor or numpy.ndarray
        FQK: statevectors ``(n, 2**num_qubits)`` (photonic: Fock-space
        amplitudes) on ``device``. PQK: Pauli expectation values (photonic:
        click probabilities or photon-number moments) ``(n, n_observables)``
        as a NumPy array.
        classical: ``features`` unchanged.

    Raises
    ------
    ValueError
        If the measurement does not belong to the encoding's modality.
    """
    if spec.family == "classical":
        return np.asarray(features, dtype=np.float64)
    if encoding is None:
        raise ValueError("Quantum kernels need an encoding circuit.")
    if isinstance(encoding, PhotonicEncoding):
        states = photonic_states(encoding, features, device)
        if spec.family == "FQK":
            return states
        if spec.measurement not in PHOTONIC_MEASUREMENTS:
            raise ValueError(
                f"Photonic encodings take photonic measurements "
                f"{tuple(PHOTONIC_MEASUREMENTS)}, not '{spec.measurement}'."
            )
        return photonic_features(states, encoding, spec.measurement)
    if spec.family == "PQK" and spec.measurement not in MEASUREMENTS:
        raise ValueError(
            f"Gate-based encodings take Pauli measurements, not '{spec.measurement}'."
        )
    states = simulate(encoding.compiled, features, encoding.parameters, device)
    if spec.family == "FQK":
        return states
    one_body, two_body = MEASUREMENTS[spec.measurement]
    return pauli_expectations(states, one_body, two_body).cpu().numpy()


def gram_matrix(
    spec: KernelSpec, kernel_parameters: dict, embedded_a, embedded_b
) -> np.ndarray:
    """Return the Gram matrix between two embedded data sets.

    Parameters
    ----------
    spec : KernelSpec
        Kernel definition.
    kernel_parameters : dict
        Outer-kernel hyperparameters (ignored for FQK).
    embedded_a, embedded_b : torch.Tensor or numpy.ndarray
        Outputs of :func:`embed` for the two data sets.

    Returns
    -------
    numpy.ndarray
        Real matrix of shape ``(n_a, n_b)``, float64.
    """
    if spec.family == "FQK":
        return fidelity_matrix(embedded_a, embedded_b).cpu().numpy()
    return outer_kernel_matrix(
        spec.outer_kernel, kernel_parameters, embedded_a, embedded_b
    )
