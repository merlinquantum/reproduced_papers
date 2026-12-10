"""Inputs of the reproduction. The paper uses no external dataset.

The only "data" is the quantum-autoencoder input ensemble of Eqs. 21-22,
defined in closed form, so nothing is read from the shared data root
(``DATA_DIR`` / ``--data-root``). The shared runtime still resolves
``cfg["data_root"]``; it is recorded in run metadata but not used.

Ensemble (n_A kept qubits first, then n_B trash qubits; qubit 0 is A):

- ``|psi_1> = |0>_A (x) |0, 0, 0, ..., 0>_B`` with ``p_1 = 2/3``
- ``|psi_2> = |1>_A (x) |1, 1, 0, ..., 0>_B`` with ``p_2 = 1/3``
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ENSEMBLE_NAME = "cerezo2021_autoencoder_two_state_ensemble"


@dataclass(frozen=True)
class EnsembleMember:
    """One pure input state of the autoencoder ensemble.

    Attributes
    ----------
    probability : float
        Ensemble weight ``p_mu``.
    bits : tuple[int, ...]
        Computational basis state, qubit 0 first (A, then B).
    """

    probability: float
    bits: tuple[int, ...]


def autoencoder_ensemble(n_a: int, n_b: int) -> list[EnsembleMember]:
    """Build the two-state ensemble of Eqs. 21-22.

    Parameters
    ----------
    n_a : int
        Number of kept qubits; the paper uses ``n_A = 1``.
    n_b : int
        Number of trash qubits; ``|psi_2>`` needs ``n_B >= 2``.

    Raises
    ------
    ValueError
        If ``n_a != 1`` (the paper's states are defined for one A qubit) or
        ``n_b < 2``.
    """
    if n_a != 1:
        raise ValueError(f"The paper's ensemble (Eqs. 21-22) has n_A = 1, got {n_a}")
    if n_b < 2:
        raise ValueError(f"|psi_2> = |1>|1,1,0,...> needs n_B >= 2, got {n_b}")
    trash_zero = (0,) * n_b
    trash_two_ones = (1, 1) + (0,) * (n_b - 2)
    return [
        EnsembleMember(probability=2.0 / 3.0, bits=(0,) + trash_zero),
        EnsembleMember(probability=1.0 / 3.0, bits=(1,) + trash_two_ones),
    ]


def build_dataloader(cfg: dict, split: str) -> list[EnsembleMember]:
    """Return the autoencoder input ensemble for the configured sizes.

    The ensemble is iterated as a single "batch" per cost evaluation: the
    cost is linear in ``rho_in = sum_mu p_mu |psi_mu><psi_mu|``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``autoencoder.n_a`` and ``autoencoder.n_b``.
    split : str
        Only ``"train"`` exists: the task has no held-out data.

    Raises
    ------
    ValueError
        If ``split`` is not ``"train"``.
    KeyError
        If the ``autoencoder`` section or its size keys are missing.
    """
    if split != "train":
        raise ValueError(
            f"The autoencoder task has only a 'train' split, got {split!r}"
        )
    section = cfg["autoencoder"]
    ensemble = autoencoder_ensemble(int(section["n_a"]), int(section["n_b"]))
    total = sum(member.probability for member in ensemble)
    if not np.isclose(total, 1.0):
        raise ValueError(f"Ensemble probabilities sum to {total}, expected 1")
    return ensemble
