"""Extension: photonic parameter-shift rule for the photonic covariant kernel.

Not part of the reproduced paper, which estimates the derivative with SPSA.
The rule is the one of Pappalardo et al., "Photonic parameter-shift rule:
Enabling gradient computation for photonic quantum computers" (Phys. Rev. A
111, 032429; arXiv:2410.02726): an expectation value of a linear-optical
circuit with ``n`` photons is a trigonometric polynomial of degree at most
``n`` in each phase, so its derivative is a combination of ``2n`` shifted
evaluations,

    f'(phi) = sum_{p=1..2n} c_p f(phi + 2 pi p / (2n + 1)).

Here the trainable angle sits in one beam splitter ``BS.Ry(a)`` per mode pair,
``a = (theta - structure) / 2``, and ``BS.Ry(a)`` is a fixed beam splitter, a
phase shifter of phase ``a`` on one mode and the inverse beam splitter. The
pairs are independent, so only the two photons of a pair cross its phase
shifter: ``n = 2`` and the rule needs 4 shifts per pair. The same ``theta``
enters every pair, hence

    dK/dtheta = (1/2) sum_k sum_p c_p K(a_k -> a_k + shift_p).

For the input ``|1, 1>`` the pair overlap only contains the frequencies 0 and
2 in ``a``, and two shifts of ``+-pi/4`` are enough (the reduced rule).

One shifted evaluation is one circuit, with the beam-splitter angle of a
single pair of the query sample moved; it is counted as one kernel evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .data import DataSplit
from .kernels import ry_angles
from .pegasos import PegasosQKA, PegasosSettings
from .photonic_kernel_merlin import PAIR_INPUT_STATE, PhotonicFidelityKernel


@dataclass(frozen=True)
class ShiftRule:
    """Shifts of the beam-splitter angle of one pair and their coefficients.

    Attributes
    ----------
    shifts : numpy.ndarray
        Shifts of ``a = (theta - structure) / 2``, shape ``(S,)``.
    coefficients : numpy.ndarray
        Weights such that ``dF/da = sum_p coefficients[p] F(a + shifts[p])``.
    """

    shifts: np.ndarray
    coefficients: np.ndarray


def general_shift_rule(num_photons: int) -> ShiftRule:
    """Return the ``2n``-shift rule of arXiv:2410.02726 for ``n`` photons.

    Parameters
    ----------
    num_photons : int
        Number of photons that can cross the shifted phase shifter.

    Returns
    -------
    ShiftRule
        Shifts ``2 pi p / (2n + 1)`` for ``p = 1..2n`` and their coefficients.
    """
    size = 2 * num_photons + 1
    frequencies = np.concatenate(
        ([0], np.arange(1, num_photons + 1), -np.arange(num_photons, 0, -1))
    )
    # f(phi + 2 pi p / N) carries e^{+2 pi i k p / N} on frequency k, and the
    # derivative multiplies frequency k by i k. The coefficients therefore obey
    # sum_p c_p e^{+2 pi i k p / N} = i k: the forward DFT of i k, divided by N.
    coefficients = np.fft.fft(1j * frequencies) / size
    if not np.allclose(coefficients.imag, 0.0) or abs(coefficients[0]) > 1e-12:
        raise RuntimeError("Shift-rule coefficients are not real with c_0 = 0")
    return ShiftRule(
        shifts=2 * math.pi * np.arange(1, size) / size,
        coefficients=coefficients.real[1:],
    )


SHIFT_RULES = {
    "photonic_shift_general": general_shift_rule(sum(PAIR_INPUT_STATE)),
    # Valid for the |1, 1> input only: F(a) = c_0 + c_2 cos(2a + phase), so
    # F'(a) = F(a + pi/4) - F(a - pi/4).
    "photonic_shift_reduced": ShiftRule(
        shifts=np.array([math.pi / 4, -math.pi / 4]),
        coefficients=np.array([1.0, -1.0]),
    ),
}


def shifted_kernel_entries(
    kernel: PhotonicFidelityKernel,
    rule: ShiftRule,
    query_features: np.ndarray,
    query_ry_angle: float,
    support_features: np.ndarray,
    support_ry_angles: np.ndarray,
) -> np.ndarray:
    """Return the exact kernel entries of every shifted circuit.

    Parameters
    ----------
    kernel : PhotonicFidelityKernel
        Photonic pseudo-kernel.
    rule : ShiftRule
        Shift rule.
    query_features : numpy.ndarray
        Features of the sample that carries the differentiated ``theta``,
        shape ``(2 * num_pairs,)``.
    query_ry_angle : float
        ``theta + pi/2 - structure`` of that sample.
    support_features : numpy.ndarray
        Features of the other samples, shape ``(R, 2 * num_pairs)``.
    support_ry_angles : numpy.ndarray
        Their ``Ry`` angles, shape ``(R,)``.

    Returns
    -------
    numpy.ndarray
        Probabilities of shape ``(S, R, num_pairs)``: entry ``[p, r, k]`` is
        the kernel between the query and sample ``r`` with shift ``p`` applied
        to pair ``k`` of the query only.
    """
    unshifted = kernel.pair_fidelities(
        query_features, query_ry_angle, support_features, support_ry_angles
    )[0]
    num_pairs = unshifted.shape[1]
    other_pairs = np.stack(
        [np.delete(unshifted, pair, axis=1).prod(axis=1) for pair in range(num_pairs)],
        axis=1,
    )
    entries = []
    for shift in rule.shifts:
        # a = (ry_angle - pi/2) / 2, so a shift of a is twice that shift of the
        # Ry angle. Shifting every pair at once gives, in column k, the factor
        # of pair k alone, because the pairs are independent.
        shifted = kernel.pair_fidelities(
            query_features,
            query_ry_angle + 2 * shift,
            support_features,
            support_ry_angles,
        )[0]
        entries.append(shifted * other_pairs)
    return np.stack(entries)


def estimate_theta_derivative(
    rule: ShiftRule,
    shifted_entries: np.ndarray,
    shots_per_circuit: int | None,
    shot_rng: np.random.Generator | None,
) -> np.ndarray:
    """Combine shifted kernel entries into ``dK/dtheta``.

    Parameters
    ----------
    rule : ShiftRule
        Shift rule that produced ``shifted_entries``.
    shifted_entries : numpy.ndarray
        Exact probabilities of shape ``(..., S, R, num_pairs)``.
    shots_per_circuit : int | None
        Shots of each shifted circuit; each probability is then replaced by a
        binomial frequency. ``None`` uses the exact probabilities.
    shot_rng : numpy.random.Generator | None
        Generator of the shot sampling. Required when ``shots_per_circuit`` is
        set.

    Returns
    -------
    numpy.ndarray
        Derivatives of shape ``(..., R)``.
    """
    if shots_per_circuit is not None:
        if shot_rng is None:
            raise ValueError("A shot generator is required when shots are set")
        shifted_entries = (
            shot_rng.binomial(shots_per_circuit, np.clip(shifted_entries, 0.0, 1.0))
            / shots_per_circuit
        )
    # The factor 1/2 is da/dtheta.
    return 0.5 * np.einsum("p,...prk->...r", rule.coefficients, shifted_entries)


class ShiftRulePegasosQKA(PegasosQKA):
    """Pegasos QKA whose ``theta`` step uses the photonic parameter-shift rule.

    Everything but the derivative estimator is the paper's algorithm: the same
    margin condition, objective and learning rate.

    Parameters
    ----------
    kernel : PhotonicFidelityKernel
        Photonic pseudo-kernel.
    settings : PegasosSettings
        Algorithm settings; ``spsa_perturbation`` is unused.
    spsa_rng : numpy.random.Generator
        Generator of the warm-start shuffle.
    rule : ShiftRule
        Shift rule.
    shots_per_circuit : int | None
        Shots of each shifted circuit, or ``None`` for exact probabilities.
    gradient_shot_rng : numpy.random.Generator | None
        Generator of the shot sampling of the shifted circuits.
    """

    def __init__(
        self,
        kernel: PhotonicFidelityKernel,
        settings: PegasosSettings,
        spsa_rng,
        rule: ShiftRule,
        shots_per_circuit: int | None,
        gradient_shot_rng: np.random.Generator | None,
    ):
        super().__init__(kernel, settings, spsa_rng)
        self.rule = rule
        self.shots_per_circuit = shots_per_circuit
        self._gradient_shot_rng = gradient_shot_rng

    def _updated_theta(
        self, features: np.ndarray, query_structure: np.ndarray, factor: float
    ) -> float:
        current_theta = self.theta
        support = self._support_indices()
        if len(support) == 0:
            return current_theta
        entries = shifted_kernel_entries(
            self.kernel,
            self.rule,
            features,
            float(ry_angles(current_theta, query_structure)[0]),
            np.asarray(self._features)[support],
            ry_angles(
                np.asarray(self._thetas)[support],
                np.asarray(self._structures)[support],
            ),
        )
        self.kernel.evaluations["training"] += entries.size
        derivatives = estimate_theta_derivative(
            self.rule, entries, self.shots_per_circuit, self._gradient_shot_rng
        )
        # The kernel offset is constant in theta and drops out.
        gradient = -factor * float(
            np.sum(np.asarray(self._labels)[support] * derivatives)
        )
        return current_theta - self.settings.spsa_learning_rate * gradient


@dataclass(frozen=True)
class GradientErrorSettings:
    """Settings of the gradient-error measurement.

    Attributes
    ----------
    num_entries : int
        Number of kernel entries (pairs of training rows) per seed.
    repetitions : int
        Independent shot samples of every entry.
    total_shots : list of int
        Shot budgets of one derivative estimate. A rule spreads a budget
        evenly over its ``S * num_pairs`` circuits, a finite difference over
        its 2 circuits, both rounded down.
    finite_difference_half_widths : list of float
        Half-widths ``h`` of the central differences
        ``(K(theta + h) - K(theta - h)) / (2 h)``; 0.1 is the paper's SPSA.
    max_misalignment : float
        ``theta - structure`` of both samples is uniform in
        ``[-max_misalignment, max_misalignment]``.
    """

    num_entries: int
    repetitions: int
    total_shots: list[int]
    finite_difference_half_widths: list[float]
    max_misalignment: float


def measure_gradient_error(
    kernel: PhotonicFidelityKernel,
    train_split: DataSplit,
    settings: GradientErrorSettings,
    rng: np.random.Generator,
) -> dict:
    """Measure the error of ``dK/dtheta`` estimators at equal total shots.

    Parameters
    ----------
    kernel : PhotonicFidelityKernel
        Photonic pseudo-kernel; only its exact probabilities are used.
    train_split : DataSplit
        Rows from which the kernel entries are drawn.
    settings : GradientErrorSettings
        Measurement settings.
    rng : numpy.random.Generator
        Generator of the entries and of the shot samples.

    Returns
    -------
    dict
        ``rms_exact_derivative``; for each budget ``B`` and estimator ``E``,
        ``rms_error_<E>_shots_<B>`` (root mean square of estimate minus exact
        derivative over entries and repetitions) and
        ``shots_per_circuit_<E>_shots_<B>``; ``rms_bias_<E>`` of every finite
        difference; and ``max_rule_disagreement``, the largest difference
        between the exact derivatives of the two shift rules.
    """
    num_pairs = kernel.feature_map.num_pairs
    exact = np.empty(settings.num_entries)
    rule_entries = {name: [] for name in SHIFT_RULES}
    difference_entries = {
        half_width: [] for half_width in settings.finite_difference_half_widths
    }
    max_rule_disagreement = 0.0
    for entry in range(settings.num_entries):
        query_row, support_row = rng.choice(len(train_split), size=2, replace=False)
        query_angle, support_angle = math.pi / 2 + rng.uniform(
            -settings.max_misalignment, settings.max_misalignment, size=2
        )
        arguments = (
            train_split.features[query_row],
            float(query_angle),
            train_split.features[[support_row]],
            np.asarray([support_angle]),
        )
        derivatives = {}
        for name, rule in SHIFT_RULES.items():
            entries = shifted_kernel_entries(kernel, rule, *arguments)
            rule_entries[name].append(entries)
            derivatives[name] = estimate_theta_derivative(rule, entries, None, None)[0]
        exact[entry] = derivatives["photonic_shift_general"]
        max_rule_disagreement = max(
            max_rule_disagreement,
            abs(
                derivatives["photonic_shift_general"]
                - derivatives["photonic_shift_reduced"]
            ),
        )
        for half_width, values in difference_entries.items():
            values.append(
                [
                    kernel.pair_fidelities(
                        arguments[0], query_angle + sign * half_width, *arguments[2:]
                    ).prod()
                    for sign in (1, -1)
                ]
            )

    def root_mean_square(values: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(values))))

    result = {
        "rms_exact_derivative": root_mean_square(exact),
        "max_rule_disagreement": float(max_rule_disagreement),
    }
    for half_width, values in difference_entries.items():
        values = np.asarray(values)
        bias = (values[:, 0] - values[:, 1]) / (2 * half_width) - exact
        result[f"rms_bias_finite_difference_{half_width}"] = root_mean_square(bias)
    for budget in settings.total_shots:
        for name, rule in SHIFT_RULES.items():
            entries = np.asarray(rule_entries[name])  # (entries, S, 1, pairs)
            shots = budget // (len(rule.shifts) * num_pairs)
            if shots < 1:
                raise ValueError(
                    f"{budget} shots are fewer than the circuits of {name}"
                )
            repeated = np.broadcast_to(entries, (settings.repetitions, *entries.shape))
            estimates = estimate_theta_derivative(rule, repeated, shots, rng)[..., 0]
            result[f"rms_error_{name}_shots_{budget}"] = root_mean_square(
                estimates - exact
            )
            result[f"shots_per_circuit_{name}_shots_{budget}"] = shots
        for half_width, values in difference_entries.items():
            values = np.asarray(values)  # (entries, 2)
            shots = budget // 2
            samples = (
                rng.binomial(
                    shots,
                    np.clip(values, 0.0, 1.0),
                    size=(settings.repetitions, *values.shape),
                )
                / shots
            )
            estimates = (samples[..., 0] - samples[..., 1]) / (2 * half_width)
            name = f"finite_difference_{half_width}"
            result[f"rms_error_{name}_shots_{budget}"] = root_mean_square(
                estimates - exact
            )
            result[f"shots_per_circuit_{name}_shots_{budget}"] = shots
    return result
