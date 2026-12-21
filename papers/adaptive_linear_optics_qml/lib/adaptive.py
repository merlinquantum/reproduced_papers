"""Adaptive linear optics model of Sec. 3.1 (Fig. 1, Eqs. 13-15).

Mode convention (0-based in code, 1-based in the paper): the k adaptively
measured modes are modes 0..k-1, measured in that order. The input state is
``|1^n 0^(m-n)>`` (single photons in the first n modes).

The adaptive interferometer for outcome p = (p_1, ..., p_k) is (Eq. 13)

    U^p = [1_k (+) U_k(p_1..p_k)] ... [1_1 (+) U_1(p_1)] U_0,

where U_j acts on the last m - j modes and is chosen after mode j has been
measured. The paper leaves the U_j unspecified ("general interferometers",
Sec. 3.2); here every stage unitary is Haar random and depends
deterministically on (seed, j, p_1..p_j).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import comb

import numpy as np
from scipy.stats import unitary_group

from .fock import FockState, apply_interferometer, drop_modes, project_mode

StageFactory = Callable[[int, tuple[int, ...], int], np.ndarray]


def haar_unitary(dimension: int, seed_entropy: list[int]) -> np.ndarray:
    """Draw a Haar-random unitary from a deterministic seed sequence.

    Parameters
    ----------
    dimension : int
        Matrix size.
    seed_entropy : list of int
        Entropy for ``numpy.random.SeedSequence``; equal entropy gives an
        equal matrix.

    Returns
    -------
    numpy.ndarray
        Complex ``dimension x dimension`` unitary (complex128).
    """
    if dimension == 0:
        return np.zeros((0, 0), dtype=np.complex128)
    if dimension == 1:
        rng = np.random.default_rng(np.random.SeedSequence(seed_entropy))
        return np.array([[np.exp(2j * np.pi * rng.random())]], dtype=np.complex128)
    rng = np.random.default_rng(np.random.SeedSequence(seed_entropy))
    return np.asarray(
        unitary_group.rvs(dimension, random_state=rng), dtype=np.complex128
    )


def input_occupation(num_modes: int, num_photons: int) -> tuple[int, ...]:
    """Return t = (1^n, 0^(m-n)), the paper's fixed input (Sec. 3.1)."""
    if not 0 <= num_photons <= num_modes:
        raise ValueError(f"Need 0 <= n <= m, got n={num_photons}, m={num_modes}")
    return (1,) * num_photons + (0,) * (num_modes - num_photons)


@dataclass
class AdaptiveInterferometer:
    """Family {U^p} of Eq. 14 with Haar-random (or user-supplied) stages.

    Parameters
    ----------
    num_modes : int
        Number of modes m.
    num_photons : int
        Number of input single photons n (input ``|1^n 0^(m-n)>``).
    num_adaptive : int
        Number k of single-mode adaptive measurements (0 <= k < m).
    seed : int
        Seed that fixes U_0 and every outcome-dependent U_j.
    stage_factory : callable or None
        Optional ``f(j, prefix, dimension) -> unitary`` that replaces the Haar
        stages. It is used in tests (for example with identity stages).
        Default value is None (Haar stages).
    """

    num_modes: int
    num_photons: int
    num_adaptive: int
    seed: int
    stage_factory: StageFactory | None = None
    _cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if not 0 <= self.num_adaptive < self.num_modes:
            raise ValueError(
                f"Need 0 <= k < m, got k={self.num_adaptive}, m={self.num_modes}"
            )
        input_occupation(self.num_modes, self.num_photons)

    @property
    def input_state(self) -> tuple[int, ...]:
        """Input occupation t = (1^n, 0^(m-n))."""
        return input_occupation(self.num_modes, self.num_photons)

    def stage_unitary(self, stage: int, prefix: tuple[int, ...]) -> np.ndarray:
        """Return U_stage(p_1..p_stage): (m - stage) x (m - stage); U_0 is m x m.

        Parameters
        ----------
        stage : int
            Stage index j in 0..k.
        prefix : tuple of int
            Adaptive outcomes (p_1, ..., p_j); empty for stage 0.
        """
        if len(prefix) != stage:
            raise ValueError(f"Stage {stage} needs {stage} outcomes, got {prefix}")
        key = (stage, tuple(prefix))
        if key not in self._cache:
            dimension = self.num_modes - stage
            if self.stage_factory is not None:
                matrix = np.asarray(
                    self.stage_factory(stage, tuple(prefix), dimension),
                    dtype=np.complex128,
                )
            else:
                matrix = haar_unitary(dimension, [self.seed, stage, *prefix])
            if matrix.shape != (dimension, dimension):
                raise ValueError(f"Stage {stage} unitary has shape {matrix.shape}")
            self._cache[key] = matrix
        return self._cache[key]

    def embedded_stage(self, stage: int, prefix: tuple[int, ...]) -> np.ndarray:
        """Return the m x m matrix ``1_stage (+) U_stage(prefix)`` of Eq. 13."""
        embedded = np.eye(self.num_modes, dtype=np.complex128)
        embedded[stage:, stage:] = self.stage_unitary(stage, prefix)
        return embedded

    def unitary_for_outcome(self, outcome: tuple[int, ...]) -> np.ndarray:
        """Return U^p of Eq. 13 for the adaptive outcome p (length k)."""
        if len(outcome) != self.num_adaptive:
            raise ValueError(
                f"Outcome {outcome} must have length k={self.num_adaptive}"
            )
        total = self.stage_unitary(0, ())
        for stage in range(1, self.num_adaptive + 1):
            total = self.embedded_stage(stage, tuple(outcome[:stage])) @ total
        return total


def simulate_branches(
    device: AdaptiveInterferometer,
) -> dict[tuple[int, ...], FockState]:
    """Brute-force simulation of Fig. 1, branch by branch.

    The run applies U_0, measures mode 0, applies ``1_1 (+) U_1(p_1)``, and so
    on through ``1_k (+) U_k(p)``. Each surviving branch is kept as an
    unnormalised state, so ``<psi_p|psi_p> = Pr_adap[p]`` (Eqs. 32-33).

    Parameters
    ----------
    device : AdaptiveInterferometer
        The adaptive interferometer to simulate.

    Returns
    -------
    dict
        ``{p: |psi_p>}``, where ``|psi_p>`` is a sparse state over the m - k
        unmeasured modes. Outcomes with zero amplitude are omitted.
    """
    state: FockState = {device.input_state: 1.0 + 0.0j}
    branches: dict[tuple[int, ...], FockState] = {
        (): apply_interferometer(state, device.stage_unitary(0, ()))
    }
    for stage in range(1, device.num_adaptive + 1):
        measured_mode = stage - 1
        next_branches: dict[tuple[int, ...], FockState] = {}
        for prefix, branch_state in branches.items():
            photons_left = device.num_photons - sum(prefix)
            for count in range(photons_left + 1):
                projected = project_mode(branch_state, measured_mode, count)
                if not projected:
                    continue
                outcome_prefix = (*prefix, count)
                next_branches[outcome_prefix] = apply_interferometer(
                    projected, device.embedded_stage(stage, outcome_prefix)
                )
        branches = next_branches
    return {
        outcome: drop_modes(branch_state, device.num_adaptive)
        for outcome, branch_state in branches.items()
    }


def last_outcome_stage_factory(seed: int) -> StageFactory:
    """Haar stages where U_j depends on the latest outcome p_j only.

    This is a sub-family of Eq. 13 (any dependence on p_1..p_j is allowed
    there). It is the family that MerLin 0.4.1 ``FeedForwardBlock`` simulates
    correctly. U_0 uses the same seed entropy as the full-prefix family, and so
    does U_1, since its prefix is just (p_1,).
    """

    def factory(stage: int, prefix: tuple[int, ...], dimension: int) -> np.ndarray:
        entropy = [seed, stage] if stage == 0 else [seed, stage, prefix[-1]]
        return haar_unitary(dimension, entropy)

    return factory


ADAPTIVITY_FAMILIES = ("full_prefix", "last_outcome")


def make_device(
    num_modes: int, num_photons: int, num_adaptive: int, seed: int, family: str
) -> AdaptiveInterferometer:
    """Build a seeded adaptive interferometer of the given adaptivity family.

    Parameters
    ----------
    family : str
        ``"full_prefix"`` (U_j depends on p_1..p_j, the general Eq. 13 model) or
        ``"last_outcome"`` (U_j depends on p_j only).

    Raises
    ------
    ValueError
        If ``family`` is unknown.
    """
    if family == "full_prefix":
        return AdaptiveInterferometer(num_modes, num_photons, num_adaptive, seed)
    if family == "last_outcome":
        return AdaptiveInterferometer(
            num_modes,
            num_photons,
            num_adaptive,
            seed,
            stage_factory=last_outcome_stage_factory(seed),
        )
    raise ValueError(
        f"Unknown adaptivity family {family!r}; expected one of {ADAPTIVITY_FAMILIES}"
    )


def adaptive_outcome_count(num_photons: int, num_adaptive: int) -> int:
    """Number of possible adaptive outcomes, sum_r |Phi_{k,r}| = C(n+k, n) (Eq. 16)."""
    return comb(num_photons + num_adaptive, num_photons)
