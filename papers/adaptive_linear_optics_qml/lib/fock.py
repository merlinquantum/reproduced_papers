"""Independent Fock-space oracle for linear optics (no permanent formulas).

States are sparse dictionaries ``{occupation tuple: complex amplitude}``.

Convention (matches Eq. 10 of the paper, rows = output occupations, columns =
input occupations): the interferometer U maps each creation operator as

    a_j^dagger  ->  sum_i U[i, j] a_i^dagger,

so that ``<s| U_hat |t> = Per(U_{s,t}) / sqrt(s! t!)`` and the representation is
a homomorphism, ``hat(U V) = hat(U) hat(V)``. The oracle never evaluates a
permanent: it expands the product of linear forms in creation operators
directly, which makes it an independent check of Eqs. 26-38.

Note: Eq. 8 of the paper, read literally, maps ``a_i^dagger -> sum_k u_ik
a_k^dagger`` (row action). That reading gives ``Per(U_{t,s})`` instead of
Eq. 10. We follow Eq. 10, the formula all later results are built on; see
LOG.md, "Reproducibility Assessment".
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from math import factorial, prod, sqrt

import numpy as np

FockState = dict[tuple[int, ...], complex]


def fock_basis(num_modes: int, num_photons: int) -> list[tuple[int, ...]]:
    """List Phi_{m,n}: all occupations of ``num_modes`` modes with ``num_photons``.

    Parameters
    ----------
    num_modes : int
        Number of modes m (m >= 0).
    num_photons : int
        Total photon number n (n >= 0).

    Returns
    -------
    list of tuple of int
        Occupation tuples in lexicographically decreasing order.
    """
    return list(_compositions(num_photons, num_modes))


def _compositions(total: int, parts: int) -> Iterator[tuple[int, ...]]:
    if parts == 0:
        if total == 0:
            yield ()
        return
    if parts == 1:
        yield (total,)
        return
    for first in range(total, -1, -1):
        for rest in _compositions(total - first, parts - 1):
            yield (first, *rest)


def occupation_factorial(occupation: tuple[int, ...]) -> int:
    """Return s! = s_1! ... s_m! (Table 1 multi-index notation)."""
    return prod(factorial(count) for count in occupation)


def apply_interferometer(
    state: Mapping[tuple[int, ...], complex], unitary: np.ndarray
) -> FockState:
    """Apply the Fock-space action of an m x m interferometer to a state.

    Parameters
    ----------
    state : mapping
        Sparse state ``{occupation: amplitude}`` over m modes.
    unitary : numpy.ndarray
        Complex m x m matrix U, acting as ``a_j^dagger -> sum_i U[i, j] a_i^dagger``.

    Returns
    -------
    dict
        Output state, with amplitudes below 1e-15 in magnitude dropped.
    """
    num_modes = unitary.shape[0]
    output: defaultdict[tuple[int, ...], complex] = defaultdict(complex)
    for occupation, amplitude in state.items():
        if len(occupation) != num_modes:
            raise ValueError(
                f"Occupation {occupation} has {len(occupation)} modes; unitary has {num_modes}"
            )
        # Polynomial in creation operators: {exponent tuple: coefficient}.
        polynomial: dict[tuple[int, ...], complex] = {
            (0,) * num_modes: amplitude / sqrt(occupation_factorial(occupation))
        }
        for input_mode, count in enumerate(occupation):
            column = unitary[:, input_mode]
            nonzero_rows = np.flatnonzero(np.abs(column) > 0.0)
            for _ in range(count):
                expanded: defaultdict[tuple[int, ...], complex] = defaultdict(complex)
                for monomial, coefficient in polynomial.items():
                    for output_mode in nonzero_rows:
                        raised = list(monomial)
                        raised[output_mode] += 1
                        expanded[tuple(raised)] += coefficient * column[output_mode]
                polynomial = expanded
        for monomial, coefficient in polynomial.items():
            # (a^dagger)^e |0> = sqrt(e!) |e>
            output[monomial] += coefficient * sqrt(occupation_factorial(monomial))
    return {occ: amp for occ, amp in output.items() if abs(amp) > 1e-15}


def project_mode(
    state: Mapping[tuple[int, ...], complex], mode: int, count: int
) -> FockState:
    """Apply the unnormalised projector ``|count><count|`` on one mode.

    The projected mode keeps its slot in the occupation tuple, so later
    interferometers can still be written as m x m matrices that act as the
    identity on measured modes (the ``1_j`` blocks of Eq. 13).
    """
    return {occ: amp for occ, amp in state.items() if occ[mode] == count}


def drop_modes(state: Mapping[tuple[int, ...], complex], num_leading: int) -> FockState:
    """Remove the first ``num_leading`` modes from every occupation tuple.

    Used after the k adaptive measurements to obtain the state over the
    remaining m - k modes. The caller must have projected those modes first.
    """
    reduced: defaultdict[tuple[int, ...], complex] = defaultdict(complex)
    for occupation, amplitude in state.items():
        reduced[occupation[num_leading:]] += amplitude
    return dict(reduced)


def inner_product(
    bra: Mapping[tuple[int, ...], complex], ket: Mapping[tuple[int, ...], complex]
) -> complex:
    """Return ``<bra|ket>`` for sparse states (bra is conjugated)."""
    return complex(sum(np.conj(amp) * ket.get(occ, 0.0) for occ, amp in bra.items()))


def squared_norm(state: Mapping[tuple[int, ...], complex]) -> float:
    """Return ``<state|state>``."""
    return float(sum(abs(amp) ** 2 for amp in state.values()))
