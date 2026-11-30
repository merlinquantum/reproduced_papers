"""MerLin photonic adaptation (Phase 04): dual-rail inputs, product adversaries
and passive interferometer classifiers.

This is an adaptation, not part of the reproduction. Mapping (LOG.md, Phase 4
Adaptation Plan):

- Logical qubit ``k`` is one photon in modes ``(2k, 2k + 1)``; ``|0>`` is the
  photon in mode ``2k``. ``n`` photons occupy ``m = 2n`` modes.
- Input ``cos x |0> + e^{i phi} sin x |1>`` is prepared from ``|1, 0>`` by
  ``BS.Ry(2x)`` on the pair, then ``PS(phi)`` on mode ``2k + 1``. Perceval's
  ``BS.Ry(theta)`` is ``[[cos theta/2, -sin theta/2], [sin theta/2, cos theta/2]]``.
- The product adversary on qubit ``k`` is a U(2) on its pair (up to a global
  phase): ``PS(a)`` on ``2k``, ``BS.Ry(b)``, ``PS(c)`` on ``2k`` (analogue of U3).
- The classifier is a brickwork of general U(2) blocks on neighbouring modes,
  ``depth`` layers; even layers act inside the pairs, odd layers across them.
  Block on modes ``(t, t + 1)``: ``PS(a)`` on ``t``, ``PS(d)`` on ``t + 1``,
  ``BS.Ry(b)``, ``PS(c)`` on ``t``.
- The label is ``y = P(click on mode 0) - P(click on mode 1)`` with threshold
  detectors, the analogue of ``<Z_0>``. MerLin computes the FOCK distribution
  and clicks are marginalised from it, so bunched outcomes are counted as a
  threshold detector would count them. No postselection.
"""

from __future__ import annotations

import itertools
import logging
import math

import merlin as ml
import numpy as np
import perceval as pcvl
import torch
from torch import nn

from . import adversary as adv
from .operators import renyi_entropies_bits, schmidt_probabilities

logger = logging.getLogger(__name__)

INPUT_THETA_PREFIX = "int"
INPUT_PHI_PREFIX = "inp"
ADVERSARY_PREFIX = "adv"
MESH_PREFIX = "mesh"
ADVERSARY_ANGLES_PER_PAIR = 3
MESH_ANGLES_PER_BLOCK = 4


def mesh_block_modes(n_modes: int, depth: int) -> list[int]:
    """Top mode of every two-mode block, in circuit order, for a brickwork mesh."""
    return [top for layer in range(depth) for top in range(layer % 2, n_modes - 1, 2)]


def build_dual_rail_circuit(n_photons: int, depth: int) -> pcvl.Circuit:
    """Perceval circuit: input preparation, product adversary, classifier mesh.

    Parameter names are zero-padded so that MerLin's column order for each
    input prefix equals the insertion order used by the helper functions.

    Raises
    ------
    ValueError
        If ``n_photons < 1`` or ``depth < 1``.
    """
    if n_photons < 1 or depth < 1:
        raise ValueError(f"n_photons and depth must be >= 1, got {n_photons}, {depth}")
    n_modes = 2 * n_photons
    circuit = pcvl.Circuit(n_modes)
    for pair in range(n_photons):
        circuit.add(
            2 * pair, pcvl.BS.Ry(theta=pcvl.P(f"{INPUT_THETA_PREFIX}{pair:02d}"))
        )
        circuit.add(2 * pair + 1, pcvl.PS(phi=pcvl.P(f"{INPUT_PHI_PREFIX}{pair:02d}")))
    for pair in range(n_photons):
        circuit.add(2 * pair, pcvl.PS(phi=pcvl.P(f"{ADVERSARY_PREFIX}{pair:02d}0")))
        circuit.add(
            2 * pair, pcvl.BS.Ry(theta=pcvl.P(f"{ADVERSARY_PREFIX}{pair:02d}1"))
        )
        circuit.add(2 * pair, pcvl.PS(phi=pcvl.P(f"{ADVERSARY_PREFIX}{pair:02d}2")))
    for block, top in enumerate(mesh_block_modes(n_modes, depth)):
        name = f"{MESH_PREFIX}{block:05d}"
        circuit.add(top, pcvl.PS(phi=pcvl.P(f"{name}0")))
        circuit.add(top + 1, pcvl.PS(phi=pcvl.P(f"{name}1")))
        circuit.add(top, pcvl.BS.Ry(theta=pcvl.P(f"{name}2")))
        circuit.add(top, pcvl.PS(phi=pcvl.P(f"{name}3")))
    return circuit


def click_difference_weights(output_keys: list[tuple[int, ...]]) -> torch.Tensor:
    """Weights ``[n_0 > 0] - [n_1 > 0]`` per Fock outcome (threshold detectors)."""
    return torch.tensor(
        [float(key[0] > 0) - float(key[1] > 0) for key in output_keys],
        dtype=torch.float64,
    )


class DualRailPhotonicCircuit(nn.Module):
    """MerLin layer computing ``y`` for batched inputs, adversaries and meshes.

    All angles are layer *inputs*, so one forward pass evaluates many random
    meshes and adversaries at once, and gradients reach adversary angles and
    (for :class:`PhotonicMeshClassifier`) mesh angles through autograd.

    Parameters
    ----------
    n_photons : int
        Photons, equal to dual-rail logical qubits.
    depth : int
        Brickwork layers of the classifier mesh.
    """

    def __init__(self, n_photons: int, depth: int) -> None:
        super().__init__()
        self.n_photons = n_photons
        self.n_modes = 2 * n_photons
        self.depth = depth
        self.n_blocks = len(mesh_block_modes(self.n_modes, depth))
        self.input_state = [1, 0] * n_photons
        self.layer = ml.QuantumLayer(
            circuit=build_dual_rail_circuit(n_photons, depth),
            input_state=self.input_state,
            n_photons=n_photons,
            input_parameters=[
                INPUT_THETA_PREFIX,
                INPUT_PHI_PREFIX,
                ADVERSARY_PREFIX,
                MESH_PREFIX,
            ],
            trainable_parameters=[],
            measurement_strategy=ml.MeasurementStrategy.probs(
                computation_space=ml.ComputationSpace.FOCK
            ),
            dtype=torch.float64,
        )
        self.register_buffer(
            "observable", click_difference_weights(list(self.layer.output_keys))
        )

    @property
    def mesh_size(self) -> int:
        return MESH_ANGLES_PER_BLOCK * self.n_blocks

    def forward(
        self,
        theta: torch.Tensor,
        phi: torch.Tensor,
        adversary: torch.Tensor,
        mesh: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``y`` with the common leading shape of the inputs.

        Parameters
        ----------
        theta, phi : torch.Tensor
            ``(..., n)`` preparation angles (``theta = 2x``).
        adversary : torch.Tensor
            ``(..., 3n)`` adversary angles; zeros are the identity.
        mesh : torch.Tensor
            ``(..., 4 * n_blocks)`` mesh angles.
        """
        leading = torch.broadcast_shapes(
            theta.shape[:-1], phi.shape[:-1], adversary.shape[:-1], mesh.shape[:-1]
        )
        flat = [
            tensor.expand(*leading, tensor.shape[-1]).reshape(-1, tensor.shape[-1])
            for tensor in (theta, phi, adversary, mesh)
        ]
        probabilities = self.layer(*flat)
        return (probabilities @ self.observable).reshape(leading)


def dual_rail_angles(
    single_qubit_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preparation angles ``(theta, phi)`` of ``(N, n, 2)`` qubit states (global phase dropped)."""
    amplitude_0 = single_qubit_states[..., 0]
    amplitude_1 = single_qubit_states[..., 1]
    theta = 2 * torch.atan2(amplitude_1.abs(), amplitude_0.abs())
    phi = torch.remainder(
        torch.angle(amplitude_1) - torch.angle(amplitude_0), 2 * math.pi
    )
    return theta.to(torch.float64), phi.to(torch.float64)


def _haar_ry_angle(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    # |U_00|^2 = cos^2(b/2) is uniform on [0, 1] for Haar U(2).
    uniform = torch.rand(shape, generator=generator, dtype=torch.float64)
    return 2 * torch.arccos(torch.sqrt(uniform))


def haar_block_params(
    count: int, n_blocks: int, generator: torch.Generator
) -> torch.Tensor:
    """Angles of Haar-random U(2) mesh blocks, shape ``(count, 4 * n_blocks)``."""
    phases = (
        2
        * math.pi
        * torch.rand(count, n_blocks, 3, generator=generator, dtype=torch.float64)
    )
    ry = _haar_ry_angle((count, n_blocks), generator)
    blocks = torch.stack([phases[..., 0], phases[..., 1], ry, phases[..., 2]], -1)
    return blocks.reshape(count, MESH_ANGLES_PER_BLOCK * n_blocks)


def haar_adversary_params(
    count: int, n_photons: int, generator: torch.Generator
) -> torch.Tensor:
    """Haar-random (up to global phase) per-pair U(2) angles, shape ``(count, 3n)``."""
    phases = (
        2
        * math.pi
        * torch.rand(count, n_photons, 2, generator=generator, dtype=torch.float64)
    )
    ry = _haar_ry_angle((count, n_photons), generator)
    angles = torch.stack([phases[..., 0], ry, phases[..., 1]], -1)
    return angles.reshape(count, ADVERSARY_ANGLES_PER_PAIR * n_photons)


def validate_adversary_settings(settings: adv.AdversaryTrainingConfig) -> None:
    """The photonic adversary supports the U3-analogue angles without a budget.

    Raises
    ------
    ValueError
        If another parametrisation or a rotation budget is requested.
    """
    if settings.parametrisation != "u3" or settings.max_rotation is not None:
        raise ValueError(
            "photonic adversaries support parametrisation 'u3' with max_rotation null only"
        )
    if settings.init != "identity":
        raise ValueError("photonic adversaries support init 'identity' only")


def train_photonic_adversary(
    circuit: DualRailPhotonicCircuit,
    mesh: torch.Tensor,
    train_theta: torch.Tensor,
    train_phi: torch.Tensor,
    settings: adv.AdversaryTrainingConfig,
    generator: torch.Generator,
    label: str,
) -> tuple[torch.Tensor, list[float]]:
    """Train one product adversary per mesh, mirroring :func:`adv.train_product_adversary`.

    Parameters
    ----------
    circuit : DualRailPhotonicCircuit
        Photonic layer.
    mesh : torch.Tensor
        ``(E, 4 * n_blocks)`` fixed mesh angles, one row per adversary.
    train_theta, train_phi : torch.Tensor
        ``(N, n)`` preparation angles of the training inputs.
    settings : AdversaryTrainingConfig
        Optimiser settings (identity start, ``u3``, no budget).
    generator : torch.Generator
        Seeded CPU generator for the batch order.
    label : str
        Context string for log lines.

    Returns
    -------
    tuple
        Trained angles ``(E, 3n)`` and the mean loss per logged checkpoint.
    """
    validate_adversary_settings(settings)
    ensemble = mesh.shape[0]
    n_photons = circuit.n_photons
    params = torch.zeros(
        ensemble,
        ADVERSARY_ANGLES_PER_PAIR * n_photons,
        dtype=torch.float64,
        device=train_theta.device,
        requires_grad=True,
    )
    identity = torch.zeros_like(params).detach()
    optimizer = torch.optim.Adam([params], lr=settings.learning_rate)
    n_samples = train_theta.shape[0]
    total_steps = math.ceil(n_samples / settings.batch_size) * settings.epochs
    mesh_per_member = mesh[:, None, :]
    loss_history: list[float] = []
    step = 0
    for epoch in range(settings.epochs):
        if settings.batch_order == "shared":
            order = torch.randperm(n_samples, generator=generator)
        else:
            order = torch.stack(
                [
                    torch.randperm(n_samples, generator=generator)
                    for _ in range(ensemble)
                ]
            )
        order = order.to(train_theta.device)
        for start in range(0, n_samples, settings.batch_size):
            index = order[..., start : start + settings.batch_size]
            theta = train_theta[index]
            phi = train_phi[index]
            if theta.dim() == 2:
                theta = theta.expand(ensemble, -1, -1)
                phi = phi.expand(ensemble, -1, -1)
            with torch.no_grad():
                clean_sign = torch.sign(
                    circuit(theta, phi, identity[:, None, :], mesh_per_member)
                )
            attacked = circuit(theta, phi, params[:, None, :], mesh_per_member)
            loss_per_member = adv.flip_cross_entropy(attacked, clean_sign)
            optimizer.zero_grad()
            loss_per_member.sum().backward()
            optimizer.step()
            step += 1
            mean_loss = float(loss_per_member.detach().mean())
            if step % settings.log_every == 0 or step == total_steps:
                loss_history.append(mean_loss)
                logger.info(
                    "TRAIN_STEP_COMPLETED | %s | step=%d/%d | epoch=%d | flip_cross_entropy=%.6f",
                    label,
                    step,
                    total_steps,
                    epoch + 1,
                    mean_loss,
                )
    return params.detach(), loss_history


def photonic_attack_metrics(
    circuit: DualRailPhotonicCircuit,
    mesh: torch.Tensor,
    theta: torch.Tensor,
    phi: torch.Tensor,
    labels: torch.Tensor | None,
    adversary_params_list: list[torch.Tensor],
    chunk: int,
) -> dict[str, list[torch.Tensor] | torch.Tensor]:
    """Attack readings per ensemble member for several adversaries.

    Returns
    -------
    dict
        ``"sign_flip"`` and ``"flip_probability"``: one ``(E,)`` tensor per
        adversary (same definitions as :func:`adv.attack_metrics`);
        ``"correct_to_wrong"`` likewise when ``labels`` is given;
        ``"clean_abs_median"``: ``(E,)`` median ``|y|`` of the clean outputs.
    """
    ensemble = mesh.shape[0]
    mesh_per_member = mesh[:, None, :]
    identity = torch.zeros(
        ensemble,
        1,
        ADVERSARY_ANGLES_PER_PAIR * circuit.n_photons,
        dtype=torch.float64,
        device=mesh.device,
    )
    count = len(adversary_params_list)
    flipped = [torch.zeros(ensemble, dtype=torch.float64) for _ in range(count)]
    flip_probability = [
        torch.zeros(ensemble, dtype=torch.float64) for _ in range(count)
    ]
    broken = [torch.zeros(ensemble, dtype=torch.float64) for _ in range(count)]
    n_correct = torch.zeros(ensemble, dtype=torch.float64)
    clean_abs: list[torch.Tensor] = []
    total = theta.shape[0]
    with torch.no_grad():
        for start in range(0, total, chunk):
            batch_theta = theta[start : start + chunk][None]
            batch_phi = phi[start : start + chunk][None]
            clean = circuit(batch_theta, batch_phi, identity, mesh_per_member)
            clean_sign = torch.sign(clean)
            clean_abs.append(clean.abs().cpu())
            if labels is not None:
                correct = clean_sign == labels[start : start + chunk][None]
                n_correct += correct.double().sum(-1).cpu()
            for index, params in enumerate(adversary_params_list):
                attacked = circuit(
                    batch_theta, batch_phi, params[:, None, :], mesh_per_member
                )
                flips = torch.sign(attacked) != clean_sign
                flipped[index] += flips.double().sum(-1).cpu()
                flip_probability[index] += (
                    ((1 - clean_sign * attacked) / 2).sum(-1).cpu()
                )
                if labels is not None:
                    broken[index] += (flips & correct).double().sum(-1).cpu()
    result: dict[str, list[torch.Tensor] | torch.Tensor] = {
        "sign_flip": [value / total for value in flipped],
        "flip_probability": [value / total for value in flip_probability],
        "clean_abs_median": torch.cat(clean_abs, -1).median(-1).values,
    }
    if labels is not None:
        result["correct_to_wrong"] = [
            value / n_correct.clamp_min(1.0) for value in broken
        ]
    return result


class PhotonicMeshClassifier(nn.Module):
    """Trainable passive-mesh classifier on dual-rail angle-encoded features.

    Parameters
    ----------
    n_photons : int
        Photons (= PCA features).
    depth : int
        Brickwork layers.
    generator : torch.Generator
        Seeded generator for the Haar-random block start.
    """

    def __init__(self, n_photons: int, depth: int, generator: torch.Generator) -> None:
        super().__init__()
        self.circuit = DualRailPhotonicCircuit(n_photons, depth)
        self.mesh = nn.Parameter(
            haar_block_params(1, self.circuit.n_blocks, generator)[0]
        )

    def parameter_count(self) -> int:
        return self.mesh.numel()

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        """``y`` for features ``(B, n)`` encoded as ``cos x |0> + sin x |1>``."""
        theta = 2 * angles
        zeros = torch.zeros_like(theta)
        identity = torch.zeros(
            *angles.shape[:-1],
            ADVERSARY_ANGLES_PER_PAIR * self.circuit.n_photons,
            dtype=angles.dtype,
            device=angles.device,
        )
        return self.circuit(theta, zeros, identity, self.mesh)


# --------------------------------------------------------------------- Fock-space LOE


def u2_block(a: float, d: float, b: float, c: float) -> np.ndarray:
    """Mesh block ``diag(e^{ic}, 1) Ry(b) diag(e^{ia}, e^{id})`` (Perceval convention)."""
    ry = np.array(
        [[math.cos(b / 2), -math.sin(b / 2)], [math.sin(b / 2), math.cos(b / 2)]]
    )
    return (
        np.diag([np.exp(1j * c), 1.0]) @ ry @ np.diag([np.exp(1j * a), np.exp(1j * d)])
    )


def mesh_unitary(mesh: np.ndarray, n_modes: int, depth: int) -> np.ndarray:
    """Single-photon ``m x m`` unitary of the classifier mesh."""
    unitary = np.eye(n_modes, dtype=complex)
    for block, top in enumerate(mesh_block_modes(n_modes, depth)):
        angles = mesh[
            MESH_ANGLES_PER_BLOCK * block : MESH_ANGLES_PER_BLOCK * (block + 1)
        ]
        embedded = np.eye(n_modes, dtype=complex)
        embedded[top : top + 2, top : top + 2] = u2_block(*angles)
        unitary = embedded @ unitary
    return unitary


def fock_basis(n_modes: int, n_photons: int) -> list[tuple[int, ...]]:
    """All occupation tuples with ``n_photons`` photons in ``n_modes`` modes."""
    basis = []
    for cut in itertools.combinations(range(n_photons + n_modes - 1), n_modes - 1):
        edges = (-1, *cut, n_photons + n_modes - 1)
        basis.append(tuple(edges[i + 1] - edges[i] - 1 for i in range(n_modes)))
    return basis


def fock_unitary(unitary: np.ndarray, basis: list[tuple[int, ...]]) -> np.ndarray:
    """``<t| U_F |s> = Perm(U[t, s]) / sqrt(prod t! prod s!)`` on the photon sector."""
    mode_lists = np.array(
        [
            [mode for mode, count in enumerate(state) for _ in range(count)]
            for state in basis
        ]
    )
    norms = np.array([math.prod(math.factorial(c) for c in state) for state in basis])
    n_photons = mode_lists.shape[1]
    rows = mode_lists[:, None, :]
    permanent = np.zeros((len(basis), len(basis)), dtype=complex)
    for permutation in itertools.permutations(range(n_photons)):
        columns = mode_lists[None, :, list(permutation)]
        permanent += np.prod(unitary[rows, columns], axis=-1)
    return permanent / np.sqrt(np.outer(norms, norms))


def swap01_operator(basis: list[tuple[int, ...]]) -> np.ndarray:
    """Fock-space operator exchanging modes 0 and 1 (flips ``y``: ``S O S = -O``)."""
    index = {state: position for position, state in enumerate(basis)}
    operator = np.zeros((len(basis), len(basis)))
    for position, state in enumerate(basis):
        swapped = (state[1], state[0], *state[2:])
        operator[index[swapped], position] = 1.0
    return operator


def sector_operator_entropies(
    operator: np.ndarray, basis: list[tuple[int, ...]], cut_modes: int
) -> dict[str, float]:
    """``S1``/``S2`` (bits) of an operator on the photon sector across a mode cut.

    The operator is embedded in ``A (x) B`` with ``A`` the first ``cut_modes``
    modes; operator entries become the normalised Choi matrix
    ``T[(a, a'), (b, b')] = O[(a, b), (a', b')]`` as in E7.
    """
    left_states = sorted({state[:cut_modes] for state in basis})
    right_states = sorted({state[cut_modes:] for state in basis})
    left = {state: position for position, state in enumerate(left_states)}
    right = {state: position for position, state in enumerate(right_states)}
    left_index = np.array([left[state[:cut_modes]] for state in basis])
    right_index = np.array([right[state[cut_modes:]] for state in basis])
    tensor = np.zeros(
        (len(left_states), len(left_states), len(right_states), len(right_states)),
        dtype=complex,
    )
    tensor[
        left_index[:, None],
        left_index[None, :],
        right_index[:, None],
        right_index[None, :],
    ] = operator
    matrix = torch.from_numpy(
        tensor.reshape(len(left_states) ** 2, len(right_states) ** 2)
    )
    matrix = matrix / torch.linalg.matrix_norm(matrix)
    entropies = renyi_entropies_bits(schmidt_probabilities(matrix[None]))
    return {name: float(value[0]) for name, value in entropies.items()}
