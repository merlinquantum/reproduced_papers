"""MerLin adaptation of quantum data re-uploading with dual-rail photons.

This is an *adaptation* of the paper's model (arXiv:2509.18530), not part of its
reproduction. It keeps the sequential structure (a signal register that meets one
fresh copy of the input per layer, only the signal read out) and the paper's
polynomial structure, and drops the gate-level details that linear optics cannot
realize deterministically (see ``LOG.md``, Phase 4 Adaptation Plan).

Mapping
-------
* Every qubit is one photon in two modes (dual rail): qubit ``k`` lives in modes
  ``(2k, 2k + 1)``; the logical value is the occupied rail.
* Qubit 0 is the signal, starting in ``|0>`` (rail 0). Qubits ``1 .. L`` carry the
  ``L`` copies of the pure input state. That is ``L + 1`` photons in
  ``2 (L + 1)`` modes, the unfolded picture of the paper's Sec. 4.
* Layer ``l`` is a trainable MZI mesh on modes ``2l - 2 .. 2l + 1``: the signal
  rails ``(2l - 2, 2l - 1)`` and the rails of copy ``l``. After the layer the signal
  is, by definition, on rails ``(2l, 2l + 1)``; this relabeling is absorbed by the
  universal mesh, and it lets every layer act on a contiguous mode range.
* The circuit runs in ``ComputationSpace.FOCK``; the dual-rail outcomes (one
  photon per rail pair of every qubit) are then picked out *without*
  renormalizing. MerLin's ``DUAL_RAIL`` space renormalizes after postselection,
  which turns the output into a ratio of polynomials and loses the paper's
  degree-at-most-L structure.
* Readout ``f = a * p1 + b * p0 + c`` with ``p1`` / ``p0`` the raw, success-weighted
  probabilities that the signal photon is in rail 1 / rail 0 (copies are traced out
  by summing over their outcomes) and trainable ``a, b, c``.
"""

from __future__ import annotations

import itertools

import merlin as ml
import torch
from merlin.core import EncodingSpace, StateVector
from torch import nn

PURE_STATE_TOLERANCE = 1e-4


def pure_state_amplitudes(density: torch.Tensor) -> torch.Tensor:
    """Return state amplitudes of pure single-qubit density matrices.

    The global phase of each amplitude vector is arbitrary; it multiplies a whole
    photon's state and cannot change any detection probability.

    Parameters
    ----------
    density : torch.Tensor
        Density matrices of shape ``(N, 2, 2)``.

    Returns
    -------
    torch.Tensor
        Unit amplitude vectors of shape ``(N, 2)`` (complex).

    Raises
    ------
    ValueError
        If any state is mixed, because one photon cannot carry a mixed qubit.
    """
    eigenvalues, eigenvectors = torch.linalg.eigh(density)
    if (eigenvalues[:, -1] < 1.0 - PURE_STATE_TOLERANCE).any():
        raise ValueError(
            "The dual-rail MerLin model accepts pure input states only; a mixed "
            "state would need purification photons."
        )
    return eigenvectors[:, :, -1]


class DualRailMerlinModel(nn.Module):
    """Sequential dual-rail re-uploading model built with MerLin.

    Parameters
    ----------
    layers : int
        Number of layers ``L`` (equal to the number of input copies).
    dtype : torch.dtype
        Real dtype of the trainable parameters and the simulation.
    """

    def __init__(self, layers: int, dtype: torch.dtype):
        super().__init__()
        if layers < 1:
            raise ValueError(f"layers must be at least 1, got {layers}.")
        self.layers = layers
        self.n_photons = layers + 1
        self.n_modes = 2 * self.n_photons
        builder = ml.CircuitBuilder(n_modes=self.n_modes)
        for layer in range(1, layers + 1):
            builder.add_entangling_layer(modes=[2 * layer - 2, 2 * layer + 1])
        self.circuit = ml.QuantumLayer(
            builder=builder,
            n_photons=self.n_photons,
            measurement_strategy=ml.MeasurementStrategy.probs(
                computation_space=ml.ComputationSpace.FOCK
            ),
            dtype=dtype,
        )
        self.readout = nn.Parameter(torch.randn(3, dtype=dtype))
        self._dual_rail_columns, self._signal_is_one = self._dual_rail_outcomes()

    def _dual_rail_outcomes(self) -> tuple[list[int], torch.Tensor]:
        """Locate the dual-rail outcomes among the circuit's Fock outputs."""
        index = {tuple(key): i for i, key in enumerate(self.circuit.output_keys)}
        columns, signal_bits = [], []
        for bits in itertools.product([0, 1], repeat=self.n_photons):
            key = [0] * self.n_modes
            for qubit, bit in enumerate(bits):
                key[2 * qubit + bit] = 1
            columns.append(index[tuple(key)])
            signal_bits.append(bits[-1])  # the signal ends on the last rail pair
        return columns, torch.tensor(signal_bits, dtype=torch.bool)

    def joint_amplitudes(self, input_states: torch.Tensor) -> torch.Tensor:
        """Build the product amplitudes of the signal and ``L`` copies.

        Parameters
        ----------
        input_states : torch.Tensor
            Pure-state density matrices of shape ``(N, 2, 2)``.

        Returns
        -------
        torch.Tensor
            Amplitudes of shape ``(N, 2 ** (L + 1))`` with qubit 0 (the signal,
            in ``|0>``) as the most significant bit.
        """
        copy = pure_state_amplitudes(input_states).to(torch.complex64)
        joint = torch.zeros(copy.shape[0], 2, dtype=torch.complex64, device=copy.device)
        joint[:, 0] = 1.0
        for _ in range(self.layers):
            joint = torch.einsum("ni,nj->nij", joint, copy).reshape(copy.shape[0], -1)
        return joint

    def outcome_probabilities(self, input_states: torch.Tensor) -> torch.Tensor:
        """Return the raw dual-rail outcome probabilities (not renormalized).

        Parameters
        ----------
        input_states : torch.Tensor
            Pure-state density matrices of shape ``(N, 2, 2)``.

        Returns
        -------
        torch.Tensor
            Probabilities of shape ``(N, 2 ** (L + 1))`` over the dual-rail
            outcomes; their sum per sample is the postselection success
            probability.
        """
        state = StateVector.from_tensor(
            self.joint_amplitudes(input_states),
            encoding=EncodingSpace.DUAL_RAIL,
            n_modes=self.n_modes,
            n_photons=self.n_photons,
        )
        return self.circuit(state)[:, self._dual_rail_columns]

    def success_probability(self, input_states: torch.Tensor) -> torch.Tensor:
        """Return the probability that every rail pair holds exactly one photon.

        Parameters
        ----------
        input_states : torch.Tensor
            Pure-state density matrices of shape ``(N, 2, 2)``.

        Returns
        -------
        torch.Tensor
            Success probabilities of shape ``(N,)``.
        """
        return self.outcome_probabilities(input_states).sum(dim=-1)

    def forward(self, input_states: torch.Tensor) -> torch.Tensor:
        """Evaluate ``f = a * p1 + b * p0 + c`` on a batch of input states.

        Parameters
        ----------
        input_states : torch.Tensor
            Pure-state density matrices of shape ``(N, 2, 2)``.

        Returns
        -------
        torch.Tensor
            Real outputs of shape ``(N,)``.
        """
        probabilities = self.outcome_probabilities(input_states)
        signal_is_one = self._signal_is_one.to(probabilities.device)
        p_one = probabilities[:, signal_is_one].sum(dim=-1)
        p_zero = probabilities[:, ~signal_is_one].sum(dim=-1)
        return self.readout[0] * p_one + self.readout[1] * p_zero + self.readout[2]

    def parameter_count(self) -> int:
        """Return the number of trainable real parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def photonic_record(self) -> dict:
        """Return the hardware-aware description of this model.

        Returns
        -------
        dict
            Computation space, detector model, photons, modes, input state,
            encoding, measurement, postselection and simulator fields.
        """
        return {
            "computation_space": "FOCK (dual-rail outcomes selected from the "
            "output, not renormalized)",
            "detector_model": "ideal photon-number resolving, postselected on one "
            "photon per rail pair (equivalent to threshold detection on the "
            "postselected outcomes)",
            "photon_number": self.n_photons,
            "modes": self.n_modes,
            "input_state": "signal photon in rail 0; copy photons in the "
            "dual-rail superposition of the sample (pure states only)",
            "encoding": "amplitude (dual-rail StateVector), no phase-shifter encoding",
            "measurement_strategy": "MeasurementStrategy.probs(FOCK), signal rails "
            "read after summing over copy outcomes",
            "postselection": "one photon per rail pair of every qubit; outcomes "
            "not renormalized, success probability is part of the signal",
            "simulator": "MerLin CPU analytic simulation, indistinguishable "
            "lossless photons, no noise",
            "shots": "n/a (exact probabilities)",
            "gradients": "exact (autograd through the simulation)",
        }
