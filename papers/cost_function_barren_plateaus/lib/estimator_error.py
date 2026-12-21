"""Exact sampling error of the warm-up gradient-variance estimators (E1 diagnosis).

For ``theta^j ~ U[-pi, pi]`` the global-cost gradient of the warm-up ansatz is
``g = (1/2) sin(theta^1) prod_{j>1} cos^2(theta^j / 2)``. Its moments factorise:

- ``E[g^2] = (1/8) (3/8)^(n-1)`` (the paper's closed form),
- ``E[g^4] = (3/128) (35/128)^(n-1)``,

so the relative standard error of the sample second moment from ``N``
independent draws is ``sqrt((kappa - 1) / N)`` with
``kappa = E[g^4] / E[g^2]^2 = 1.5 (35/18)^(n-1)``. When it exceeds ~0.25 the
estimate is dominated by rare draws near theta = 0 and typically falls below
the mean: the narrow gorge of Prop. 1 seen through a finite sample.
"""

from __future__ import annotations

import math


def warmup_global_kurtosis(n_qubits: int) -> float:
    """``E[g^4] / E[g^2]^2`` of the warm-up global-cost gradient."""
    return 1.5 * (35.0 / 18.0) ** (n_qubits - 1)


def warmup_global_relative_standard_error(n_qubits: int, samples: int) -> float:
    """Relative standard error of the sampled ``Var[dC_G]`` with ``samples`` draws."""
    return math.sqrt((warmup_global_kurtosis(n_qubits) - 1.0) / samples)


def warmup_local_relative_standard_error(n_qubits: int, samples: int) -> float:
    """Relative standard error of the sampled ``Var[dC_L]``.

    The local gradient is ``g = -(1/(2n)) sin(theta^1)``, so
    ``kappa = E[sin^4] / E[sin^2]^2 = (3/8) / (1/4) = 1.5`` for every n.
    """
    del n_qubits
    return math.sqrt((1.5 - 1.0) / samples)
