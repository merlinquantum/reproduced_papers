"""MerLin photonic adaptation of the multi-qubit QCS / QS sensors (Phase 4, mapping M3).

This is an **adaptation**, not part of the original reproduction. It keeps the
scientific role of the paper's Fig. 3 comparison (trainable coherent processing
interleaved with ``L`` sensing uses, versus a single sensing use with trainable
probe and measurement, at equal ``N = L * S``) on a native photonic platform:

    |input_state> -> U_0 -> prod_{l=1..L} [ PS(2 u) on sensing modes -> U_l ] -> PNR detection

* ``U_l`` are trainable universal MZI meshes (``CircuitBuilder.add_entangling_layer``).
* Sensing: a phase shifter of ``2 u_{k mod d}`` on sensing mode ``k`` (default modes
  0 and 2 for a 2D signal), the same rotation angle per sensing use as the qubit gate
  ``exp(i u sx)``. ``add_angle_encoding(scale=...)`` is ignored by merlin 0.4.1 for
  single-mode encodings, so the factor 2 is applied to the input here.
* ``L = 1`` is the conventional sensor: trainable probe mesh, one sensing pass,
  trainable measurement mesh, read out ``S = N`` times.
* Readout: ``S`` multinomial shots from the exact outcome distribution with the
  straight-through gradient of :class:`lib.qubit_sensors.MultinomialSampler`, then
  the same 2-hidden-layer ReLU MLP as the qubit sensors.

Outcome ordering is MerLin's ``QuantumLayer.output_keys`` (Fock occupation tuples).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .qubit_sensors import MultinomialSampler

_SPACES = ("fock", "unbunched")


class MerlinSensor(nn.Module):
    """Photonic QCS (``num_layers > 1``) or QS (``num_layers == 1``) with an MLP readout.

    Parameters
    ----------
    num_modes : int
        Optical modes ``m``.
    input_state : list of int
        Fock occupation of the input modes; its sum is the photon number.
    sensing_modes : list of int
        Modes that carry the signal phase; mode ``sensing_modes[k]`` senses
        ``u[:, k mod input_dim]``.
    num_layers : int
        Sensing uses per shot ``L``.
    num_shots : int
        Shots ``S`` per inference.
    input_dim : int
        Signal dimension ``d``.
    num_classes : int
        Output classes.
    computation_space : str
        ``"fock"`` (photon-number-resolving detection, no postselection) or
        ``"unbunched"`` (collision-free subspace).
    hidden_width : int
        MLP hidden width. Default value is 10.
    exact_probabilities : bool
        Feed exact probabilities instead of ``S``-shot frequencies. Default value is False.
    generator : numpy.random.Generator | None
        Source of the initial mesh phases. Default value is None.
    """

    def __init__(
        self,
        num_modes: int,
        input_state: list[int],
        sensing_modes: list[int],
        num_layers: int,
        num_shots: int,
        input_dim: int,
        num_classes: int,
        computation_space: str,
        hidden_width: int = 10,
        exact_probabilities: bool = False,
        generator: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        import merlin as ml

        if computation_space not in _SPACES:
            raise ValueError(f"computation_space must be one of {_SPACES}")
        if len(input_state) != num_modes:
            raise ValueError("input_state must list one occupation per mode")
        if sum(input_state) < 2:
            raise ValueError(
                "The photonic adaptation needs at least two photons (photonic policy)"
            )
        if not all(0 <= mode < num_modes for mode in sensing_modes):
            raise ValueError("sensing_modes must be valid mode indices")
        rng = generator if generator is not None else np.random.default_rng()
        self.num_layers = num_layers
        self.num_shots = num_shots
        self.input_dim = input_dim
        self.sensing_modes = list(sensing_modes)
        self.exact_probabilities = exact_probabilities
        self.computation_space = computation_space

        builder = ml.CircuitBuilder(n_modes=num_modes)
        for layer in range(num_layers):
            builder.add_entangling_layer(name=f"U{layer}")
            builder.add_angle_encoding(modes=self.sensing_modes, name=f"sense{layer}_")
        builder.add_entangling_layer(name=f"U{num_layers}")
        space = (
            ml.ComputationSpace.FOCK
            if computation_space == "fock"
            else ml.ComputationSpace.UNBUNCHED
        )
        self.quantum = ml.QuantumLayer(
            input_size=len(self.sensing_modes) * num_layers,
            builder=builder,
            input_state=list(input_state),
            n_photons=sum(input_state),
            measurement_strategy=ml.MeasurementStrategy.probs(computation_space=space),
            dtype=torch.float64,
        )
        # merlin 0.4.1 draws the mesh phases from the global torch RNG (the
        # ``seed`` argument of ``add_entangling_layer`` does not set them), so draw
        # them here from ``generator``, uniform in [0, 2 pi) like the qubit angles.
        with torch.no_grad():
            for parameter in self.quantum.parameters():
                parameter.copy_(
                    torch.tensor(
                        2 * np.pi * rng.random(parameter.shape), dtype=parameter.dtype
                    )
                )
        num_outcomes = len(self.quantum.output_keys)
        self.post_processor = nn.Sequential(
            nn.Linear(num_outcomes, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, num_classes),
        ).double()

    def encoded_phases(self, u: torch.Tensor) -> torch.Tensor:
        """Phase-shifter values ``(batch, L * len(sensing_modes))`` in MerLin's call order."""
        per_use = 2 * u[:, [k % self.input_dim for k in range(len(self.sensing_modes))]]
        return per_use.repeat(1, self.num_layers)

    def joint_probabilities(self, u: torch.Tensor) -> torch.Tensor:
        """Outcome probabilities over ``self.quantum.output_keys``."""
        return self.quantum(self.encoded_phases(u))

    def readout(self, u: torch.Tensor) -> torch.Tensor:
        """Finite-shot frequencies (or exact probabilities) fed to the post-processor."""
        probs = self.joint_probabilities(u)
        if self.exact_probabilities:
            return probs
        return MultinomialSampler.apply(probs, self.num_shots)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Return class logits of shape ``(batch, num_classes)``."""
        return self.post_processor(self.readout(u))


def build_merlin_sensor(
    model_cfg: dict, input_dim: int, num_classes: int, generator: np.random.Generator
) -> MerlinSensor:
    """Build :class:`MerlinSensor` from a ``model`` section with ``sensor = "merlin"``.

    Required keys: ``num_modes``, ``input_state``, ``sensing_modes``, ``num_layers``,
    ``num_shots``, ``computation_space``.
    """
    return MerlinSensor(
        num_modes=int(model_cfg["num_modes"]),
        input_state=[int(v) for v in model_cfg["input_state"]],
        sensing_modes=[int(v) for v in model_cfg["sensing_modes"]],
        num_layers=int(model_cfg["num_layers"]),
        num_shots=int(model_cfg["num_shots"]),
        input_dim=input_dim,
        num_classes=num_classes,
        computation_space=str(model_cfg["computation_space"]),
        hidden_width=int(model_cfg.get("hidden_width", 10)),
        exact_probabilities=bool(model_cfg.get("exact_probabilities", False)),
        generator=generator,
    )
