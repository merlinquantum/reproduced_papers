"""Photonic (MerLin) adaptation of KQRC-RM: a measured-feedforward Fock-space reservoir.

This is an ADAPTATION, not part of the paper reproduction (LOG.md, Phase 4 plan).

KQRC-RM's memory between timesteps is the measured outcome (LOG.md structural finding 1),
so the photonic counterpart carries its memory the same way. Per customer stream:

* m modes and a fixed n-photon input state with photons spread over the modes;
* at step t the circuit is
  ``frozen mesh A -> feedforward phases pi * c_{t-1} / n (+ coupling phase on mode 0)
  -> frozen mesh B -> data phases (phi + s x_t) on even modes
  -> frozen mesh C -> data phases again (re-upload) -> frozen mesh D``,
  followed by photon-number-resolving (PNR) detection in the FOCK space;
* ``c_{t-1}`` is the PNR count vector measured at the previous step, so the reservoir is a
  Markov chain over Fock patterns, exactly as KQRC-RM is a Markov chain over bitstrings;
* with ``coupling="chain"`` the count of the last mode of stream s - 1 drives an extra
  phase on mode 0 of stream s at the next step (the counterpart of the inter-stream CNOT);
* features: shot-averaged photon number per mode divided by n, shape (T, S, m), which
  enter the same RBF-KRR readout as KQRC-RM's ancilla marginals.

Two phase facts shape the circuit. A phase applied directly to a Fock input state is a global
phase, so every phase layer follows a mixing mesh (mesh A comes first). A data phase applied
equally to *every* mode is also a global phase at fixed photon number, hence the even-mode
encoding.

Simulation: one batched MerLin forward gives every transition probability
P_s[t, previous pattern, coupling count, next pattern] exactly. Shot trajectories are then
sampled from these tables.
"""

from __future__ import annotations

import merlin as ml
import numpy as np
import torch


def spread_input_state(n_modes: int, n_photons: int) -> list[int]:
    """Deterministic input with photons spread over the modes (one per occupied mode).

    Raises
    ------
    ValueError
        If fewer than 2 photons (a single photon is a trivial linear-optics baseline) or
        more photons than modes are requested.
    """
    if n_photons < 2:
        raise ValueError("the photonic reservoir needs at least 2 photons")
    if n_photons > n_modes:
        raise ValueError("spread input state needs n_photons <= n_modes")
    state = [0] * n_modes
    for i in range(n_photons):
        state[(i * n_modes) // n_photons] = 1
    return state


class FeedforwardReservoirLayer:
    """Frozen MerLin circuit of one stream plus its Fock-pattern bookkeeping.

    Parameters
    ----------
    n_modes, n_photons : int
        Modes and photons per stream.
    mesh_seed : int
        Seed of the four frozen random MZI meshes (``add_entangling_layer(trainable=False)``).
    device : str
        Torch device of the simulation.
    """

    def __init__(self, n_modes: int, n_photons: int, mesh_seed: int, device: str):
        self.n_modes, self.n_photons = n_modes, n_photons
        self.data_modes = list(range(0, n_modes, 2))
        builder = ml.CircuitBuilder(n_modes=n_modes)
        builder.add_entangling_layer(trainable=False, seed=mesh_seed)
        builder.add_angle_encoding(name="px", scale=torch.pi)  # feedback counts / n
        builder.add_angle_encoding(modes=[0], name="px", scale=torch.pi)  # coupling / n
        builder.add_entangling_layer(trainable=False, seed=mesh_seed + 1)
        builder.add_angle_encoding(modes=self.data_modes, name="px", scale=1.0)
        builder.add_entangling_layer(trainable=False, seed=mesh_seed + 2)
        builder.add_angle_encoding(modes=self.data_modes, name="px", scale=1.0)
        builder.add_entangling_layer(trainable=False, seed=mesh_seed + 3)
        self.input_state = spread_input_state(n_modes, n_photons)
        self.layer = ml.QuantumLayer(
            input_size=n_modes + 1 + 2 * len(self.data_modes),
            builder=builder,
            input_state=self.input_state,
            n_photons=n_photons,
            measurement_strategy=ml.MeasurementStrategy.probs(
                computation_space=ml.ComputationSpace.FOCK
            ),
            device=torch.device(device),
            dtype=torch.float64,
        )
        self.layer.eval()
        # Output Fock patterns, (K, m); the same list indexes the previous pattern.
        self.patterns = torch.tensor(
            [list(k) for k in self.layer.output_keys],
            dtype=torch.float64,
            device=device,
        )
        if not torch.all(self.patterns.sum(1) == n_photons):
            raise RuntimeError("FOCK outputs must conserve the photon number")
        self.initial_index = int(
            torch.nonzero(
                (self.patterns == torch.tensor(self.input_state, device=device)).all(1)
            )[0, 0]
        )

    def transition_tables(
        self, data_angles: torch.Tensor, n_coupling_values: int
    ) -> torch.Tensor:
        """Exact P[t, previous pattern, coupling count, next pattern] for angles (T,).

        ``data_angles[t] = phi + scale * x_t``; ``n_coupling_values`` is n + 1 with
        chain coupling and 1 without.
        """
        T, K, B = data_angles.shape[0], self.patterns.shape[0], n_coupling_values
        device, m = self.patterns.device, self.n_modes
        feedback = (self.patterns / self.n_photons)[None, :, None, :].expand(T, K, B, m)
        coupling = (
            torch.arange(B, dtype=torch.float64, device=device) / self.n_photons
        )[None, None, :, None].expand(T, K, B, 1)
        data = data_angles.to(device, torch.float64)[:, None, None, None].expand(
            T, K, B, 2 * len(self.data_modes)
        )
        inputs = torch.cat([feedback, coupling, data], dim=-1).reshape(T * K * B, -1)
        with torch.no_grad():
            probs = self.layer(inputs)
        probs = probs.clamp_min(0.0)
        probs = probs / probs.sum(-1, keepdim=True)
        return probs.reshape(T, K, B, K)


class FeedforwardPhotonicReservoir:
    """Shot-based multi-stream photonic feedforward reservoir (PKQRC).

    Parameters
    ----------
    n_streams, n_modes, n_photons : int
        Customers, modes per stream and photons per stream.
    phi, angle_scale : float
        Data phase ``phi + angle_scale * x``.
    coupling : str
        ``"chain"`` (stream s-1 last-mode count -> stream s mode-0 phase) or ``"none"``.
    shots : int
        Trajectories (repeated experiments) per run.
    generator : torch.Generator
        Sampling generator on ``device``.
    mesh_seed : int
        Seed of the frozen meshes (shared by all streams, as KQRC-RM uses one circuit).
    device : str
        Torch device.
    """

    def __init__(
        self,
        n_streams: int,
        n_modes: int,
        n_photons: int,
        phi: float,
        angle_scale: float,
        coupling: str,
        shots: int,
        generator: torch.Generator,
        mesh_seed: int,
        device: str,
    ):
        if coupling not in ("chain", "none"):
            raise ValueError("coupling must be 'chain' or 'none'")
        self.n_streams, self.phi, self.angle_scale = n_streams, phi, angle_scale
        self.coupling, self.shots, self.generator = coupling, shots, generator
        self.stream = FeedforwardReservoirLayer(n_modes, n_photons, mesh_seed, device)

    def tables(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        """Transition tables of every stream for the scaled inputs (T, S)."""
        B = self.stream.n_photons + 1 if self.coupling == "chain" else 1
        return [
            self.stream.transition_tables(self.phi + self.angle_scale * inputs[:, s], B)
            for s in range(self.n_streams)
        ]

    def run(self, inputs) -> np.ndarray:
        """Shot-averaged photon number per mode / n, shape (T, S, m), as numpy float64."""
        x = torch.as_tensor(inputs, dtype=torch.float64)
        tables = self.tables(x)
        patterns, n = self.stream.patterns, self.stream.n_photons
        device = patterns.device
        T, S = x.shape
        state = torch.full(
            (self.shots, S), self.stream.initial_index, dtype=torch.long, device=device
        )
        out = torch.empty((T, S, self.stream.n_modes), dtype=torch.float64)
        for t in range(T):
            new_state = torch.empty_like(state)
            for s in range(S):
                if self.coupling == "chain" and s > 0:
                    b = patterns[state[:, s - 1], -1].long()
                else:
                    b = torch.zeros(self.shots, dtype=torch.long, device=device)
                probs = tables[s][t, state[:, s], b]
                new_state[:, s] = torch.multinomial(
                    probs, 1, generator=self.generator
                ).squeeze(1)
            state = new_state
            out[t] = (patterns[state].mean(0) / n).cpu()
        return out.numpy()


def exact_single_stream_marginals(
    stream: FeedforwardReservoirLayer, data_angles: torch.Tensor
) -> torch.Tensor:
    """Exact E[counts]/n per step for one uncoupled stream (Markov-chain propagation)."""
    table = stream.transition_tables(data_angles, 1)[:, :, 0, :]
    dist = torch.zeros(
        stream.patterns.shape[0], dtype=torch.float64, device=table.device
    )
    dist[stream.initial_index] = 1.0
    out = []
    for t in range(table.shape[0]):
        dist = dist @ table[t]
        out.append(dist @ stream.patterns / stream.n_photons)
    return torch.stack(out)
