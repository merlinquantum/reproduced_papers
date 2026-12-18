"""Small MPS utilities: conversion from quimb and Pauli-string expectations.

MPS convention: list of site tensors with shape ``(chi_left, 2, chi_right)``,
``chi_left = 1`` on the first site and ``chi_right = 1`` on the last.
"""

from __future__ import annotations

import numpy as np


def from_quimb(mps) -> list[np.ndarray]:
    """Convert a quimb ``MatrixProductState`` (default ``lrp`` order) to ``(l, p, r)`` arrays."""
    n_sites = mps.L
    tensors = []
    for site in range(n_sites):
        tensor = mps[site]
        phys = mps.site_ind(site)
        bonds = [ind for ind in tensor.inds if ind != phys]
        left = [b for b in bonds if site > 0 and b in mps[site - 1].inds]
        right = [b for b in bonds if site < n_sites - 1 and b in mps[site + 1].inds]
        order = left + [phys] + right
        data = tensor.transpose(*order).data
        if not left:
            data = data[None]
        if not right:
            data = data[..., None]
        tensors.append(np.asarray(data, dtype=complex))
    return tensors


def to_dense(tensors: list[np.ndarray]) -> np.ndarray:
    """Dense statevector (qubit 0 most significant). Only for small tests."""
    state = tensors[0]
    for tensor in tensors[1:]:
        state = np.tensordot(state, tensor, axes=([-1], [0]))
    return state.reshape(-1)


def operator_expectation(
    tensors: list[np.ndarray], operators: dict[int, np.ndarray]
) -> complex:
    """``<psi| prod_i O_i |psi> / <psi|psi>`` for single-site operators ``O_i``."""
    env = np.ones((1, 1), dtype=complex)
    norm_env = np.ones((1, 1), dtype=complex)
    for site, tensor in enumerate(tensors):
        op = operators.get(site)
        ket = tensor if op is None else np.einsum("ij,ljr->lir", op, tensor)
        env = np.einsum("ab,asc,bsd->cd", env, tensor.conj(), ket)
        norm_env = np.einsum("ab,asc,bsd->cd", norm_env, tensor.conj(), tensor)
    return complex(env[0, 0] / norm_env[0, 0])


def _transfer(env: np.ndarray, tensor: np.ndarray, op: np.ndarray | None) -> np.ndarray:
    """Advance a left environment ``env[bra, ket]`` by one site at O(chi^3) cost."""
    ket = (
        tensor
        if op is None
        else np.tensordot(op, tensor, axes=([1], [1])).transpose(1, 0, 2)
    )
    half = np.tensordot(env, ket, axes=([1], [0]))  # (bra_l, p, ket_r)
    return np.tensordot(tensor.conj(), half, axes=([0, 1], [0, 1]))  # (bra_r, ket_r)


def left_environments(tensors: list[np.ndarray]) -> list[np.ndarray]:
    """Identity-operator left environments ``L[k]`` covering sites ``0..k-1``."""
    envs = [np.ones((1, 1), dtype=complex)]
    for tensor in tensors[:-1]:
        envs.append(_transfer(envs[-1], tensor, None))
    return envs


def right_canonical_expectation(
    tensors: list[np.ndarray], envs: list[np.ndarray], operators: dict[int, np.ndarray]
) -> complex:
    """``<psi| prod_i O_i |psi>`` for a normalized right-canonical MPS.

    Right-canonical sites contract to the identity from the right, so only the
    span ``min(sites)..max(sites)`` is swept, starting from the cached left
    environment ``envs[min(sites)]`` (from :func:`left_environments`).
    """
    first, last = min(operators), max(operators)
    env = envs[first]
    for site in range(first, last + 1):
        env = _transfer(env, tensors[site], operators.get(site))
    return complex(np.trace(env))
