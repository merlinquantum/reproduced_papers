"""MerLin adaptation of the vowel metric-learning embedding (paper Fig. 4b).

Phase 04 adaptation, not the original reproduction: the same ``BQNN_simulation``
circuit as :class:`lib.metric_learning.QuantumMetricModel`, written as a
``perceval.Circuit`` and simulated by ``merlin.QuantumLayer``.

Circuit (6 modes, modes 0-indexed):

* trainable Clements mesh, 15 MZIs on :func:`lib.photonics.clements_mode_pairs`;
* one trainable phase shifter per mode (``output_phase``);
* data block of 10 MZIs on pairs (0,1), (2,3), (4,5), (1,2), (3,4), twice; in each
  group of five the first three MZIs carry data phases and the last two are trainable.

Each MZI is ``PS(phi) BS PS(theta) BS`` with Perceval's default ``BS()`` on the upper
mode, which equals the authors' matrix
``i e^{i theta/2} [[e^{i phi} sin(theta/2), cos(theta/2)], [e^{i phi} cos(theta/2),
-sin(theta/2)]]``.

MerLin binds input parameters in the order they first appear in the circuit, so the
12 data phases ``x * k + b`` (features 0-2 / 6-8 external, 3-5 / 9-11 internal, as in
the original) are reordered before the layer call; see ``INPUT_ORDER``.

Measurement:

* ``noise is None``: ``ComputationSpace.UNBUNCHED`` probabilities (threshold detectors,
  collision-free outcomes), exactly the original post-selected embedding;
* ``noise`` set: ``ComputationSpace.FOCK`` probabilities with a ``perceval.NoiseModel``
  (photon distinguishability), then explicit post-selection of collision-free outcomes
  with all ``n`` photons detected (n-fold coincidences). MerLin requires the FOCK
  space for source noise.

The embedding is ``normalize(sqrt(p))`` over the kept outcomes, as in the original.
"""

from __future__ import annotations

import math

import merlin as ml
import perceval as pcvl
import torch
import torch.nn.functional as F
from torch import nn

from .metric_learning import N_FEATURES, N_MODES
from .photonics import REAL_DTYPE, clements_mode_pairs

_DATA_BLOCK_PAIRS = [(0, 1), (2, 3), (4, 5), (1, 2), (3, 4)] * 2

# Feature index of each data phase in circuit order: per data MZI, phi then theta.
INPUT_ORDER = [
    feature
    for block in (0, 6)
    for mzi in range(3)
    for feature in (block + mzi, block + 3 + mzi)
]


def _add_mzi(circuit: pcvl.Circuit, upper_mode: int, theta, phi) -> None:
    circuit.add(upper_mode, pcvl.PS(phi))
    circuit.add(upper_mode, pcvl.BS())
    circuit.add(upper_mode, pcvl.PS(theta))
    circuit.add(upper_mode, pcvl.BS())


def build_circuit() -> pcvl.Circuit:
    """Perceval circuit of the authors' ``BQNN_simulation`` ansatz.

    Parameter names: ``mt``/``mp`` mesh internal/external phases, ``o`` output phases,
    ``tt``/``tp`` trainable data-block MZIs, ``x`` data phases. Indices are zero-padded
    so circuit order and name order agree.
    """
    circuit = pcvl.Circuit(N_MODES)
    for k, (upper, _) in enumerate(clements_mode_pairs(N_MODES)):
        _add_mzi(circuit, upper, pcvl.P(f"mt{k:02d}"), pcvl.P(f"mp{k:02d}"))
    for mode in range(N_MODES):
        circuit.add(mode, pcvl.PS(pcvl.P(f"o{mode}")))
    trainable_index = 0
    for position, (upper, _) in enumerate(_DATA_BLOCK_PAIRS):
        within_group = position % 5
        if within_group < 3:
            base = 0 if position < 5 else 6
            _add_mzi(
                circuit,
                upper,
                pcvl.P(f"x{base + 3 + within_group:02d}"),
                pcvl.P(f"x{base + within_group:02d}"),
            )
        else:
            _add_mzi(
                circuit,
                upper,
                pcvl.P(f"tt{trainable_index}"),
                pcvl.P(f"tp{trainable_index}"),
            )
            trainable_index += 1
    return circuit


class MerlinMetricModel(nn.Module):
    """MerLin version of the ``BQNN_simulation`` metric-learning embedding.

    Parameters
    ----------
    input_occupation : tuple of int
        Fock input, e.g. ``(1, 1, 0, 0, 0, 0)``.
    indistinguishability : float or None
        Photon indistinguishability of a ``perceval.NoiseModel`` (1.0 = ideal). None
        uses the noiseless UNBUNCHED space. Default value is None.

    Notes
    -----
    Parameters are drawn with ``torch.randn`` in float32 in the authors' order
    (mesh 30, output phases 6, data-block phi 4, theta 4, k 12, b 12) and cast to
    float64, exactly as :class:`lib.metric_learning.QuantumMetricModel`, so a run seeded
    like the original starts from the same point. The ``QuantumLayer`` is built inside
    ``torch.random.fork_rng`` so MerLin's own initialization does not advance the global
    RNG that drives the minibatch stream.
    """

    def __init__(
        self,
        input_occupation: tuple[int, ...],
        indistinguishability: float | None = None,
    ) -> None:
        super().__init__()
        if len(input_occupation) != N_MODES or any(
            v not in (0, 1) for v in input_occupation
        ):
            raise ValueError(
                f"input_occupation must be a collision-free length-{N_MODES} vector, got {input_occupation}"
            )
        self.input_occupation = tuple(int(v) for v in input_occupation)
        self.n_photons = sum(self.input_occupation)
        self.indistinguishability = indistinguishability

        mesh = torch.randn(30)
        output_phase = torch.randn(N_MODES)
        param_phi = torch.randn(4)
        param_theta = torch.randn(4)
        self.input_k = nn.Parameter(torch.randn(N_FEATURES).to(REAL_DTYPE))
        self.input_b = nn.Parameter(torch.randn(N_FEATURES).to(REAL_DTYPE))

        if indistinguishability is None:
            space = ml.ComputationSpace.UNBUNCHED
            noise = None
        else:
            space = ml.ComputationSpace.FOCK
            noise = pcvl.NoiseModel(indistinguishability=float(indistinguishability))
        with torch.random.fork_rng():
            self.layer = ml.QuantumLayer(
                circuit=build_circuit(),
                trainable_parameters=["mt", "mp", "o", "tt", "tp"],
                input_parameters=["x"],
                input_state=list(self.input_occupation),
                n_photons=self.n_photons,
                measurement_strategy=ml.MeasurementStrategy.probs(
                    computation_space=space
                ),
                noise=noise,
                dtype=REAL_DTYPE,
            )
        self.computation_space = space
        with torch.no_grad():
            # Original layout: mesh params[0:15] are external (phi), [15:30] internal.
            self.layer.mp.copy_(mesh[0:15].to(REAL_DTYPE))
            self.layer.mt.copy_(mesh[15:30].to(REAL_DTYPE))
            self.layer.o.copy_(output_phase.to(REAL_DTYPE))
            self.layer.tp.copy_(param_phi.to(REAL_DTYPE))
            self.layer.tt.copy_(param_theta.to(REAL_DTYPE))

        keys = [tuple(int(v) for v in key) for key in self.layer.output_keys]
        kept = [
            index
            for index, key in enumerate(keys)
            if sum(key) == self.n_photons and max(key) <= 1
        ]
        if len(kept) != math.comb(N_MODES, self.n_photons):
            raise RuntimeError(
                f"expected {math.comb(N_MODES, self.n_photons)} collision-free outcomes, found {len(kept)}"
            )
        self.output_keys = [keys[i] for i in kept]
        self.register_buffer("kept_outcomes", torch.as_tensor(kept, dtype=torch.long))

    @property
    def embedding_dimension(self) -> int:
        """Number of kept (collision-free, n-photon) outcomes, ``C(6, n)``."""
        return int(self.kept_outcomes.numel())

    def probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Layer output probabilities over all of the layer's outcomes."""
        scaled = x * self.input_k + self.input_b
        return self.layer(scaled[:, INPUT_ORDER])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unit-norm ``sqrt(p)`` embeddings over the kept outcomes, shape ``(B, C(6, n))``."""
        kept = self.probabilities(x)[:, self.kept_outcomes]
        # clamp: guard against tiny negative round-off in the simulated probabilities.
        return F.normalize(kept.clamp_min(0.0).sqrt(), p=2, dim=1)
