"""Photonic (MerLin) adaptation of the QGP projected kernel (PQGP).

This is an ADAPTATION, not part of the paper reproduction (LOG.md, Phase 4 plan).

QGP (Sec. II C, Fig. 2) uses one qubit per customer, a re-uploading feature map with
nearest-neighbour entanglers, a trainable local RY(theta) layer and the kernel
(1/|P|) sum_{(i,j) in P} Tr[rho_ij(x) rho_ij(x')] over adjacent pairs (Eq. 18). The photonic
counterpart keeps that kernel form with one *mode* per customer:

``fixed 50:50 beam-splitter ladder on (i, i+1) (the counterpart of the initial H layer)
-> phases pi x_i -> ladder -> phases pi x_i (re-upload) -> ladder -> trainable phases theta_i``,

with n photons spread over the modes (FOCK space). The first ladder is needed because a phase
on a Fock input state is only a global phase. rho_ij is the exact two-mode reduced
Fock-space state, obtained from MerLin ``amplitudes()`` by tracing out the other modes. It is
block-diagonal in the pair's photon number because the total photon number is conserved.
The trainable phases act locally on each mode, so they cancel in every Tr[rho rho'], as theta
does in the qubit QGP (tested).
"""

from __future__ import annotations

import itertools

import merlin as ml
import torch
from torch import nn

from .kqrc_merlin import spread_input_state
from .qgp import adjacent_pairs


class PhotonicProjectedKernel(nn.Module):
    """Two-mode reduced states of the photonic QGP feature map.

    Parameters
    ----------
    n_customers : int
        Modes (one per customer).
    n_photons : int
        Photons (>= 2), spread over the modes.
    angle_scale : float
        Data phase ``angle_scale * x``.
    generator : torch.Generator
        Initialises the trainable phases uniformly in [0, 2 pi).
    """

    def __init__(
        self,
        n_customers: int,
        n_photons: int,
        angle_scale: float,
        generator: torch.Generator,
    ):
        super().__init__()
        m = n_customers
        ladder = [(i, i + 1) for i in range(m - 1)]
        builder = ml.CircuitBuilder(n_modes=m)
        builder.add_superpositions(targets=ladder)
        builder.add_angle_encoding(name="px", scale=angle_scale)
        builder.add_superpositions(targets=ladder)
        builder.add_angle_encoding(name="px", scale=angle_scale)
        builder.add_superpositions(targets=ladder)
        builder.add_rotations(trainable=True, name="theta")
        self.layer = ml.QuantumLayer(
            input_size=2 * m,
            builder=builder,
            input_state=spread_input_state(m, n_photons),
            n_photons=n_photons,
            measurement_strategy=ml.MeasurementStrategy.amplitudes(
                computation_space=ml.ComputationSpace.FOCK
            ),
            dtype=torch.float64,
        )
        with torch.no_grad():
            for p in self.layer.parameters():
                p.copy_(
                    2
                    * torch.pi
                    * torch.rand(p.shape, generator=generator, dtype=p.dtype)
                )
        keys = [tuple(k) for k in self.layer.output_keys]
        self.pairs = adjacent_pairs(m)
        # Pair configurations (a, b) with a + b <= n, shared by every pair.
        self.pair_configs = [
            (a, b)
            for a, b in itertools.product(range(n_photons + 1), repeat=2)
            if a + b <= n_photons
        ]
        config_index = {c: i for i, c in enumerate(self.pair_configs)}
        self._scatter = []
        for i, j in self.pairs:
            rests = sorted(
                {tuple(k[q] for q in range(m) if q not in (i, j)) for k in keys}
            )
            rest_index = {r: idx for idx, r in enumerate(rests)}
            flat = [
                config_index[(k[i], k[j])] * len(rests)
                + rest_index[tuple(k[q] for q in range(m) if q not in (i, j))]
                for k in keys
            ]
            self._scatter.append((torch.tensor(flat), len(rests)))

    def amplitudes(self, X: torch.Tensor) -> torch.Tensor:
        """Fock amplitudes (N, K) for inputs X (N, m); the data enter twice (re-upload)."""
        X = torch.as_tensor(X, dtype=torch.float64)
        return self.layer(torch.cat([X, X], dim=-1))

    def rdms(self, X: torch.Tensor) -> torch.Tensor:
        """Two-mode reduced states for adjacent pairs, shape (N, |P|, d, d)."""
        psi = self.amplitudes(X)
        N, d = psi.shape[0], len(self.pair_configs)
        out = []
        for flat, n_rest in self._scatter:
            A = torch.zeros(N, d * n_rest, dtype=psi.dtype)
            A[:, flat] = psi
            A = A.reshape(N, d, n_rest)
            out.append(A @ A.conj().transpose(1, 2))
        return torch.stack(out, dim=1)


def projected_kernel(rdms_a: torch.Tensor, rdms_b: torch.Tensor) -> torch.Tensor:
    """(1/|P|) sum_p Tr[rho_p(a) rho_p(b)], shape (Na, Nb) (Eq. 18 with mode pairs)."""
    return torch.einsum("apij,bpji->ab", rdms_a, rdms_b).real / rdms_a.shape[1]
