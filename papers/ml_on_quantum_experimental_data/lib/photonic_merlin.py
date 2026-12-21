"""MerLin photonic adaptation of the S1 free-fermion experiment (E1-E3 data).

This module is a Phase 04 *adaptation*, not part of the paper reproduction. It
replaces the paper's superconducting-qubit data source (Givens circuits on
ibm_sherbrooke) with a linear-optical one and keeps everything downstream
(KRR, splits, metrics) unchanged.

Mapping
-------
- The paper prepares the half-filled ground state of ``H_hop(x)`` with 36 Givens
  rotations ``G(theta)`` acting on ``|1^6 0^6>`` (Fig. 2b, SI 3.5). Each ``G`` is a
  real 2x2 rotation of adjacent modes, i.e. one beam splitter
  ``perceval.BS.Ry(2 theta)``. The photonic circuit is the same network on 12
  optical modes with 6 single photons injected in modes 0-5.
- For a Fock input with single photons in modes ``k in occ`` and a linear
  interferometer ``U``, ``<a_i^dag a_j> = sum_{k in occ} U_ik U_jk*`` regardless
  of exchange statistics or photon distinguishability. With ``U = R = G_1 ... G_K``
  this is exactly the fermionic ``C = Q Q^T``, so the photonic experiment
  measures the same observable as the paper.
- Off-diagonal entries use the paper's "parity measurement via recompiling"
  generalised to all pairs: one fixed passive unitary per round-robin matching
  (``fermions.measurement_settings``) mixes each pair 50:50 before detection,
  and ``C_ij = (n_i - n_j) / 2``. 12 settings per data point, as in the qubit
  pipeline.

Photonic assumptions (recorded per run via :func:`hardware_fields`)
-------------------------------------------------------------------
- Photon-number-resolving detectors -> ``ComputationSpace.FOCK``. Threshold
  detectors would undercount bunched outcomes and bias ``<n_i>``.
- Lossless chip. Uniform loss followed by 6-photon post-selection leaves the
  post-selected distribution unchanged (only the rate drops), so it is not
  simulated. Partial distinguishability does not change one-body expectations
  (tested in ``tests/test_photonic_merlin.py``).
- The remaining error is coherent: each programmed Givens angle carries an
  independent Gaussian error ``N(0, angle_error)`` (rad), redrawn per data point
  and measurement setting (one chip reprogramming each). Measurement unitaries
  are exact.
- ``shots`` detection events per setting are sampled from the exact MerLin
  distribution (multinomial), as the paper's 20,000 shots per circuit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import merlin as ml
import numpy as np
import perceval as pcvl
import torch

from . import fermions

N_MODES = fermions.N_MODES
N_PHOTONS = fermions.N_PARTICLES
INPUT_STATE = [1] * N_PHOTONS + [0] * (N_MODES - N_PHOTONS)
COMPUTATION_SPACE = ml.ComputationSpace.FOCK


def givens_mode_sequence() -> list[int]:
    """Lower mode of each Givens rotation, in the decomposition's order ``G_1 .. G_K``.

    The sequence depends only on ``(N_MODES, N_PHOTONS)``, not on the couplings.
    """
    reference = fermions.ground_state_orbitals(np.ones(N_MODES - 1))
    return [rotation.mode for rotation in fermions.givens_decomposition(reference)]


def givens_angles(couplings: np.ndarray) -> np.ndarray:
    """Givens angles ``(B, K)`` in decomposition order for a batch of couplings."""
    sequence = givens_mode_sequence()
    angles = []
    for x in np.atleast_2d(couplings):
        rotations = fermions.givens_decomposition(fermions.ground_state_orbitals(x))
        if [r.mode for r in rotations] != sequence:
            raise RuntimeError("Givens mode sequence changed between inputs")
        angles.append([r.theta for r in rotations])
    return np.array(angles)


def build_circuit(basis: np.ndarray) -> pcvl.Circuit:
    """Givens network (``G_K`` first, ``G_1`` last) followed by the measurement basis.

    Input parameters are named ``g000, g001, ...`` in *circuit order*. MerLin
    feeds input columns in order of appearance, so callers must pass the
    angles reversed (see :func:`circuit_inputs`).
    """
    sequence = givens_mode_sequence()
    circuit = pcvl.Circuit(N_MODES)
    for position, mode in enumerate(reversed(sequence)):
        circuit.add(mode, pcvl.BS.Ry(theta=pcvl.P(f"g{position:03d}")))
    circuit.add(0, pcvl.Unitary(pcvl.Matrix(basis)))
    return circuit


def circuit_inputs(angles: np.ndarray) -> torch.Tensor:
    """Map decomposition-order angles ``(B, K)`` to the layer's input tensor.

    ``BS.Ry(phi)`` implements a rotation by ``phi / 2``, hence the factor 2.
    """
    return torch.tensor(np.ascontiguousarray(2.0 * angles[:, ::-1]))


@cache
def measurement_layers() -> tuple[ml.QuantumLayer, ...]:
    """One frozen ``QuantumLayer`` per measurement setting (12 for 12 modes)."""
    layers = []
    for basis in fermions.measurement_settings(N_MODES):
        layer = ml.QuantumLayer(
            circuit=build_circuit(basis),
            input_parameters=["g"],
            input_state=INPUT_STATE,
            n_photons=N_PHOTONS,
            measurement_strategy=ml.MeasurementStrategy.probs(
                computation_space=COMPUTATION_SPACE
            ),
            dtype=torch.float64,
        )
        layer.eval()
        layers.append(layer)
    return tuple(layers)


@cache
def outcome_occupations() -> np.ndarray:
    """Photon counts per mode for every Fock outcome, shape ``(n_outcomes, N_MODES)``."""
    keys = measurement_layers()[0].output_keys
    occupations = np.array([list(key) for key in keys], dtype=float)
    expected = math.comb(N_MODES + N_PHOTONS - 1, N_PHOTONS)
    if occupations.shape != (expected, N_MODES):
        raise RuntimeError(f"unexpected Fock outcome table {occupations.shape}")
    return occupations


def outcome_probabilities(angles: np.ndarray, setting: int) -> np.ndarray:
    """Exact MerLin output distribution ``(B, n_outcomes)`` for one setting."""
    with torch.no_grad():
        probs = measurement_layers()[setting](circuit_inputs(angles))
    return probs.numpy()


@dataclass
class PhotonicMeasurement:
    """Raw and mitigated correlation matrices for a batch of inputs."""

    raw: np.ndarray
    mitigated: np.ndarray
    postselection_rate: np.ndarray


def measure_correlation_batch(
    couplings: np.ndarray,
    angle_error: float,
    shots: int,
    rng: np.random.Generator,
) -> PhotonicMeasurement:
    """Simulate the photonic measurement of ``C`` for a batch of hopping inputs.

    Parameters
    ----------
    couplings : numpy.ndarray
        Hopping inputs ``x``, shape ``(B, N_MODES - 1)``.
    angle_error : float
        Standard deviation (rad) of the coherent Givens-angle error.
    shots : int
        Detection events per measurement setting; ``0`` returns exact
        expectations of the (possibly mis-programmed) circuit.
    rng : numpy.random.Generator
        Source of angle errors and shot noise.

    Returns
    -------
    PhotonicMeasurement
        ``raw`` from shot averages, ``mitigated`` after McWeeny purification.
        Post-selection keeps every event in the lossless model (rate 1).
    """
    angles = givens_angles(couplings)
    occupations = outcome_occupations()
    per_setting = []
    for setting in range(len(measurement_layers())):
        noisy = angles + rng.normal(0.0, angle_error, angles.shape)
        probs = np.clip(outcome_probabilities(noisy, setting), 0.0, None)
        probs /= probs.sum(axis=1, keepdims=True)
        if shots > 0:
            counts = np.stack([rng.multinomial(shots, p) for p in probs])
            per_setting.append(counts @ occupations / shots)
        else:
            per_setting.append(probs @ occupations)
    raw = np.stack(
        [
            fermions.correlation_from_occupations(
                [occ[index] for occ in per_setting], N_MODES
            )
            for index in range(len(angles))
        ]
    )
    mitigated = np.stack([fermions.mcweeny_purify(matrix) for matrix in raw])
    return PhotonicMeasurement(
        raw=raw, mitigated=mitigated, postselection_rate=np.ones(len(angles))
    )


def hardware_fields(angle_error: float, shots: int) -> dict:
    """Hardware-aware reporting fields (Phase 04 contract) for one configuration."""
    return {
        "platform": "photonic_merlin",
        "computation_space": "FOCK",
        "detector_model": "photon-number-resolving",
        "photon_number": N_PHOTONS,
        "n_modes": N_MODES,
        "input_state": INPUT_STATE,
        "encoding": "36 Givens angles as BS.Ry phases (fixed per data point, not trained)",
        "measurement_strategy": "MeasurementStrategy.probs(FOCK) per setting; 12 settings (identity + 11 round-robin 50:50 pair mixers)",
        "postselection": "none needed (lossless model; uniform loss + 6-photon post-selection is equivalent)",
        "simulator": f"MerLin {ml.__version__} exact probabilities + numpy multinomial sampling",
        "shots_per_setting": int(shots),
        "angle_error_rad": float(angle_error),
        "gradients": "none (photonic circuit generates data; KRR is closed-form)",
    }
