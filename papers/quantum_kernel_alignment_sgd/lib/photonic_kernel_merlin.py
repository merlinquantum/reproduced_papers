"""MerLin adaptation: a photonic covariant kernel (not the paper's method).

Each qubit of the original feature map becomes one pair of optical modes that
holds two photons. On pair ``k`` the circuit is::

    |1, 1>  --  BS.Ry(a)  --  PS(z_k), PS(-z_k)  --  BS.Rx(2 x_k)  --

whose 2x2 matrix is ``Rx(-2 x_k) Rz(-2 z_k) Ry(a)``: the single-qubit part of
the original circuit, acting on modes instead of on a qubit. The kernel entry
is the probability that every pair returns to ``|1, 1>`` after
``U^dag(y, b) U(x, a)``, which is the product over pairs of
``|<1,1| U_k^dag(y, b) U_k(x, a) |1,1>|^2``.

The reference state ``|1, 1>^n`` replaces the graph state. A Pauli X on a qubit
is a swap of the two modes of its pair and a Pauli Z is a pi phase on one mode;
``|1, 1>`` is unchanged by both, up to a sign. The reference state is therefore
invariant under the stabilizer subgroup that defines the two classes of the
covariant dataset, without entanglement between pairs.

The beam-splitter angle is ``a = (ry_angle - pi/2) / 2`` where ``ry_angle =
theta + pi/2 - structure`` is the angle the original feature map receives. The
kernel is then aligned at ``theta = structure + k pi`` and most misaligned
halfway between, as the original kernel. Unlike the original kernel it repeats
only every ``2 pi``: at odd ``k`` the reference state of a pair is ``|1, 1>``
after a balanced beam splitter, ``(|2, 0> - |0, 2>) / sqrt(2)``, which is
Pauli-invariant too but gives different kernel values.
"""

from __future__ import annotations

import math

import merlin as ml
import numpy as np
import perceval as pcvl
import torch

from .kernels import FidelityKernel

PAIR_INPUT_STATE = (1, 1)
# Order of the four circuit parameters of one pair; the layer assigns its input
# columns to the parameters sorted by name.
PAIR_PARAMETER_NAMES = (
    "in_1_reference_angle",
    "in_2_phase_mode_0",
    "in_3_phase_mode_1",
    "in_4_data_beam_splitter",
)


def build_pair_circuit() -> pcvl.Circuit:
    """Return the 2-mode circuit of one pair, ``Rx(-2x) Rz(-2z) Ry(a)``.

    Returns
    -------
    perceval.Circuit
        Circuit with the four parameters of `PAIR_PARAMETER_NAMES`.
    """
    reference, phase_0, phase_1, data = (pcvl.P(name) for name in PAIR_PARAMETER_NAMES)
    circuit = pcvl.Circuit(2, name="covariant_pair")
    circuit.add(0, pcvl.BS.Ry(theta=reference))
    circuit.add(0, pcvl.PS(phase_0))
    circuit.add(1, pcvl.PS(phase_1))
    circuit.add(0, pcvl.BS.Rx(theta=data))
    return circuit


def beam_splitter_angles(ry_angles: torch.Tensor) -> torch.Tensor:
    """Map the original ``Ry`` angle to the reference beam-splitter angle.

    Parameters
    ----------
    ry_angles : torch.Tensor
        ``theta + pi/2 - structure`` of each sample.

    Returns
    -------
    torch.Tensor
        ``(theta - structure) / 2``: zero when the kernel is aligned.
    """
    return (ry_angles - math.pi / 2) / 2


def pair_circuit_inputs(features: torch.Tensor, ry_angles: torch.Tensor):
    """Return the circuit parameters of every pair of every sample.

    Parameters
    ----------
    features : torch.Tensor
        Real tensor of shape ``(batch, 2 * num_pairs)``; columns ``2k`` and
        ``2k + 1`` are the ``x`` and ``z`` angles of pair ``k``.
    ry_angles : torch.Tensor
        Real tensor of shape ``(batch,)``.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(batch * num_pairs, 4)`` in the order of
        `PAIR_PARAMETER_NAMES`, sample-major.
    """
    batch = features.shape[0]
    x_angles = features[:, 0::2]
    z_angles = features[:, 1::2]
    reference = beam_splitter_angles(ry_angles)[:, None].expand_as(x_angles)
    # Rz(-2z) = diag(e^{iz}, e^{-iz}); perceval's BS.Rx(t) has cos(t/2) on the
    # diagonal and i sin(t/2) off it, so Rx(-2x) is BS.Rx(2x).
    inputs = torch.stack((reference, z_angles, -z_angles, 2 * x_angles), dim=-1)
    return inputs.reshape(batch * x_angles.shape[1], 4)


class PhotonicCovariantFeatureMap:
    """Two photons in each of ``num_pairs`` mode pairs, simulated with MerLin.

    One `merlin.QuantumLayer` on 2 modes and 2 photons is evaluated for every
    pair of every sample. It has no trainable parameter: the reference angle is
    an input, because the pseudo-kernel uses a different angle on each side.

    Parameters
    ----------
    num_pairs : int
        Number of mode pairs; samples carry ``2 * num_pairs`` features.
    device : torch.device or str
        Device of the simulation.
    real_dtype : torch.dtype
        ``torch.float64`` or ``torch.float32``.

    Attributes
    ----------
    layer : merlin.QuantumLayer
        Pair simulator returning the amplitudes of ``(2,0), (1,1), (0,2)``.
    """

    # Bunched outputs of a pair are populated between the two halves of the
    # fidelity circuit, so the pair is simulated in the full Fock space.
    computation_space = ml.ComputationSpace.FOCK

    def __init__(self, num_pairs: int, device, real_dtype):
        if num_pairs < 1:
            raise ValueError(f"num_pairs must be positive, got {num_pairs}")
        self.num_pairs = num_pairs
        self.num_modes = 2 * num_pairs
        self.num_photons = 2 * num_pairs
        self.device = torch.device(device)
        self.real_dtype = real_dtype
        self.layer = ml.QuantumLayer(
            input_size=len(PAIR_PARAMETER_NAMES),
            circuit=build_pair_circuit(),
            input_state=list(PAIR_INPUT_STATE),
            n_photons=sum(PAIR_INPUT_STATE),
            input_parameters=["in"],
            trainable_parameters=[],
            measurement_strategy=ml.MeasurementStrategy.amplitudes(
                computation_space=self.computation_space
            ),
            dtype=real_dtype,
            device=self.device,
        )
        self.layer.eval()

    def pair_states(
        self, features: torch.Tensor, ry_angles: torch.Tensor
    ) -> torch.Tensor:
        """Return the two-photon state of every pair of every sample.

        Parameters
        ----------
        features : torch.Tensor
            Real tensor of shape ``(batch, 2 * num_pairs)``.
        ry_angles : torch.Tensor
            Real tensor of shape ``(batch,)``.

        Returns
        -------
        torch.Tensor
            Complex tensor of shape ``(batch, num_pairs, 3)``; the full state
            of a sample is the tensor product over its pairs.
        """
        features = features.to(self.device, self.real_dtype)
        ry_angles = ry_angles.to(self.device, self.real_dtype)
        batch = features.shape[0]
        if features.shape != (batch, 2 * self.num_pairs):
            raise ValueError(
                f"Expected features of shape (batch, {2 * self.num_pairs}), "
                f"got {tuple(features.shape)}"
            )
        with torch.no_grad():
            amplitudes = self.layer(pair_circuit_inputs(features, ry_angles))
        return amplitudes.reshape(batch, self.num_pairs, -1)

    def hardware_description(self, shots) -> dict:
        """Return the hardware-aware fields of this setup for ``metrics.json``.

        Parameters
        ----------
        shots : int or None
            Shots per kernel entry; ``None`` for exact probabilities.

        Returns
        -------
        dict
            Fields required by the photonic reporting contract.
        """
        return {
            "computation_space": self.computation_space.name,
            "detector_model": (
                "coincidence of one click on every mode (threshold detectors "
                "are sufficient for this outcome without loss)"
            ),
            "photon_number": self.num_photons,
            "number_of_modes": self.num_modes,
            "input_state": list(PAIR_INPUT_STATE) * self.num_pairs,
            "encoding": (
                "per mode pair k: BS.Ry((theta - structure) / 2), PS(z_k) and "
                "PS(-z_k), BS.Rx(2 x_k); no scaling of the features"
            ),
            "measurement_strategy": (
                "MeasurementStrategy.amplitudes(FOCK) per pair; kernel entry = "
                "product over pairs of |overlap|^2 = probability of "
                "[1, 1, ..., 1] after U^dag(y) U(x)"
            ),
            "postselection": "none",
            "simulator": "MerLin QuantumLayer (SLOS), noiseless, CPU",
            "shot_count": shots,
            "gradients": (
                "set by theta_gradient.estimator, on kernel values: SPSA, or "
                "the photonic parameter-shift rule; no autograd"
            ),
        }


class PhotonicFidelityKernel(FidelityKernel):
    """Pseudo-kernel of the photonic covariant feature map.

    Shares the shot model and the evaluation counters of `FidelityKernel`; one
    shot is one joint detection over all pairs.

    Parameters
    ----------
    feature_map : PhotonicCovariantFeatureMap
        Pair simulator.
    shots : int or None
        Shots per kernel entry, or ``None`` for exact probabilities.
    fidelity_decay : float
        Must be ``1.0``: the depolarizing model of the qubit kernel has no
        photonic counterpart here.
    shot_rng : numpy.random.Generator or None
        Generator for the shot sampling. Required when ``shots`` is set.

    Raises
    ------
    ValueError
        If ``fidelity_decay`` is not ``1.0``.
    """

    def __init__(
        self, feature_map: PhotonicCovariantFeatureMap, shots, fidelity_decay, shot_rng
    ):
        if fidelity_decay != 1.0:
            raise ValueError(
                "The photonic kernel has no fidelity_decay model; set "
                f"kernel.fidelity_decay to 1.0 (got {fidelity_decay})"
            )
        super().__init__(feature_map, shots, fidelity_decay, shot_rng)

    def pair_fidelities(
        self, left_features, left_angles, right_features, right_angles
    ) -> np.ndarray:
        """Return the exact two-photon overlap probability of every pair.

        Parameters
        ----------
        left_features, right_features : numpy.ndarray
            Arrays of shape ``(L, 2 * num_pairs)`` and ``(R, 2 * num_pairs)``.
        left_angles, right_angles : numpy.ndarray
            ``Ry`` angles of shape ``(L,)`` and ``(R,)``.

        Returns
        -------
        numpy.ndarray
            ``|<1,1| U_k^dag(y, b) U_k(x, a) |1,1>|^2``, shape
            ``(L, R, num_pairs)``. A kernel entry is the product over the last
            axis.
        """
        left_states = self._pair_states(left_features, left_angles)
        right_states = self._pair_states(right_features, right_angles)
        pair_overlaps = torch.einsum("lpd,rpd->lrp", left_states.conj(), right_states)
        return (pair_overlaps.abs() ** 2).to(torch.float64).cpu().numpy()

    def _fidelities(
        self, left_features, left_angles, right_features, right_angles
    ) -> np.ndarray:
        return self.pair_fidelities(
            left_features, left_angles, right_features, right_angles
        ).prod(axis=-1)

    def _pair_states(self, features: np.ndarray, angles: np.ndarray) -> torch.Tensor:
        return self.feature_map.pair_states(
            torch.as_tensor(np.atleast_2d(features)),
            torch.as_tensor(np.atleast_1d(angles)),
        )
