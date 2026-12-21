"""Quantum autoencoder costs (Eqs. 18-20 and 23-24) with exact and finite-shot evaluation.

For each ensemble member the simulator returns the distribution of
``Z = number of trash qubits measured in |0>``. Both costs are functions of
that distribution only:

- global ``C_G' = 1 - Tr[|0><0|_B rho_B^out] = 1 - sum_mu p_mu P_mu(Z = n_B)``
- local ``C_L' = 1 - (1/n_B) sum_j Tr[|0><0|_j rho_B^out] = 1 - sum_mu p_mu E_mu[Z] / n_B``

Finite-shot estimation measures every trash qubit of ``rho_in`` once per
shot: draw the input member with probability ``p_mu`` (multinomial over
shots), then draw ``Z`` from ``P_mu``. The global estimate is the fraction of
shots with all trash qubits in ``|0>``; the local estimate is the mean
fraction of trash qubits in ``|0>``. This has exactly the distribution of
measuring full bitstrings and post-processing them, without sampling the
bitstrings themselves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ansatz import apply_ryc, ryc_operations, ryc_parameter_count
from .data import EnsembleMember
from .simulators import make_simulator

COST_NAMES = ("global", "local")


@dataclass
class AutoencoderModel:
    """RY-CZ ansatz (Fig. 4) acting on the two-state ensemble.

    Attributes
    ----------
    n_a, n_b : int
        Kept and trash qubit counts; qubits ``0..n_a-1`` are A.
    n_layers : int
        Number of ansatz layers ``L``.
    ensemble : list[EnsembleMember]
        Input states and weights.
    backend : str
        ``"statevector"`` or ``"mps"`` (resolved, not ``"auto"``).
    """

    n_a: int
    n_b: int
    n_layers: int
    ensemble: list[EnsembleMember]
    backend: str

    def __post_init__(self) -> None:
        self.n_qubits = self.n_a + self.n_b
        self.operations = ryc_operations(self.n_qubits, self.n_layers)
        self.n_parameters = ryc_parameter_count(self.n_qubits, self.n_layers)
        self.trash_qubits = list(range(self.n_a, self.n_qubits))

    def zero_count_distributions(self, parameters: np.ndarray) -> np.ndarray:
        """Exact ``P_mu(Z = z)`` for every ensemble member, shape ``(members, n_b + 1)``."""
        if parameters.shape != (self.n_parameters,):
            raise ValueError(
                f"Expected {self.n_parameters} parameters, got shape {parameters.shape}"
            )
        rows = []
        for member in self.ensemble:
            simulator = make_simulator(self.backend, member.bits, np.float64)
            apply_ryc(simulator, self.operations, parameters)
            rows.append(simulator.zero_count_distribution(self.trash_qubits))
        return np.asarray(rows)

    @property
    def probabilities(self) -> np.ndarray:
        """Ensemble weights ``p_mu``."""
        return np.array([member.probability for member in self.ensemble])

    def exact_costs(self, parameters: np.ndarray) -> dict[str, float]:
        """Exact ``{"global": C_G', "local": C_L'}``."""
        return costs_from_distributions(
            self.zero_count_distributions(parameters), self.probabilities, self.n_b
        )

    def estimate_cost(
        self, parameters: np.ndarray, cost: str, shots: int, rng: np.random.Generator
    ) -> float:
        """Finite-shot estimate of one cost with ``shots`` measurements of ``rho_in``."""
        distributions = self.zero_count_distributions(parameters)
        return sample_cost_estimate(
            distributions, self.probabilities, self.n_b, cost, shots, rng
        )


def costs_from_distributions(
    distributions: np.ndarray, probabilities: np.ndarray, n_b: int
) -> dict[str, float]:
    """Exact global and local costs from zero-count distributions."""
    counts = np.arange(n_b + 1)
    all_zero = float(probabilities @ distributions[:, n_b])
    mean_zero_fraction = float(probabilities @ (distributions @ counts)) / n_b
    return {"global": 1.0 - all_zero, "local": 1.0 - mean_zero_fraction}


def sample_cost_estimate(
    distributions: np.ndarray,
    probabilities: np.ndarray,
    n_b: int,
    cost: str,
    shots: int,
    rng: np.random.Generator,
) -> float:
    """Draw a finite-shot estimate of ``cost`` (``"global"`` or ``"local"``).

    Raises
    ------
    ValueError
        If ``cost`` is unknown, ``shots < 1`` or a distribution is not normalised.
    """
    if cost not in COST_NAMES:
        raise ValueError(f"Unknown cost {cost!r}; use one of {COST_NAMES}")
    if shots < 1:
        raise ValueError(f"shots must be positive, got {shots}")
    normalised = np.clip(distributions, 0.0, None)
    sums = normalised.sum(axis=1)
    if np.any(np.abs(sums - 1.0) > 1e-9):
        raise ValueError(f"Zero-count distributions are not normalised: sums {sums}")
    normalised = normalised / sums[:, None]
    shots_per_member = rng.multinomial(shots, probabilities / probabilities.sum())
    zero_count_histogram = np.zeros(n_b + 1, dtype=np.int64)
    for member_shots, distribution in zip(shots_per_member, normalised):
        if member_shots:
            zero_count_histogram += rng.multinomial(member_shots, distribution)
    if cost == "global":
        return 1.0 - zero_count_histogram[n_b] / shots
    return 1.0 - float(zero_count_histogram @ np.arange(n_b + 1)) / (shots * n_b)


def parameter_shift_cost_gradients(
    model: AutoencoderModel, parameters: np.ndarray, parameter_index: int
) -> dict[str, float]:
    """Exact ``dC_G'/dtheta_i`` and ``dC_L'/dtheta_i`` by the RY shift rule.

    Both gradients come from the same two shifted circuits (paired). The
    global gradient is computed from ``P(Z = n_B)`` directly to keep relative
    precision when ``C_G'`` is within 1e-16 of 1.
    """
    shifted = {}
    for sign in (+1, -1):
        theta = parameters.copy()
        theta[parameter_index] += sign * np.pi / 2.0
        distributions = model.zero_count_distributions(theta)
        shifted[sign] = distributions
    probabilities = model.probabilities
    counts = np.arange(model.n_b + 1)
    all_zero = {s: probabilities @ shifted[s][:, model.n_b] for s in shifted}
    zero_fraction = {
        s: probabilities @ (shifted[s] @ counts) / model.n_b for s in shifted
    }
    return {
        "global": float(-0.5 * (all_zero[+1] - all_zero[-1])),
        "local": float(-0.5 * (zero_fraction[+1] - zero_fraction[-1])),
    }
