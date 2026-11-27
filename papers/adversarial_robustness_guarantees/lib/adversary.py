"""Universal adversaries restricted to products of single-qubit unitaries.

Fig. 2c-d and Methods (MPS section): the adversary is a bond-dimension-one MPO,
i.e. ``W = W_1 (x) ... (x) W_n`` with ``W_i = U(theta, phi, lambda)``
(Eq. 106). It is trained with Adam on the cross-entropy of the event "the
label is flipped", batch 32, one epoch, then scored on held-out states by the
universal attack success fraction: the fraction of test states whose
predicted sign changes.

Interpretation choices (see LOG.md, Reproducibility Assessment):
* the flip target is the model's own clean prediction ``sgn y(x)``; the
  paper's "random labels" do not enter a universal flip attack;
* the probability of measuring the flipped label is
  ``p_flip = (1 - sgn(y(x)) y(W x)) / 2`` for ``Z`` measured on qubit 0.

Fig. 2d gap-diagnosis options (Phase 03, LOG.md): the single-qubit gates can
instead be parametrised by a rotation vector ``r`` (``W_i = exp(-i r.sigma / 2)``,
Bloch rotation angle ``|r|``) whose length is projected onto ``|r| <= max_rotation``
after every optimiser step (a per-qubit attack budget), and each ensemble
member can draw its own mini-batch order.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch

from .circuits import Circuit, apply_circuit, apply_circuit_adjoint, fixed_circuit_z0
from .statevector import (
    PAULI_I,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    apply_single_qubit_gate,
    complex_dtype_for,
    product_state,
    u3_matrix,
    z0_expectation,
)

logger = logging.getLogger(__name__)


@dataclass
class AdversaryTrainingConfig:
    """Adversary optimisation settings (Methods: Adam, batch 32, one epoch).

    Attributes
    ----------
    learning_rate : float
        Adam learning rate (not stated in the paper).
    batch_size : int
        Mini-batch size.
    epochs : int
        Passes over the training states.
    init : str
        ``"identity"`` (all angles zero) or ``"random"`` (angles uniform in ``[0, 2 pi)``).
    log_every : int
        INFO progress cadence in optimiser steps; every step is logged at DEBUG.
    eval_chunk : int
        Test states per evaluation chunk (memory control).
    parametrisation : str
        ``"u3"`` (Eq. 106 angles) or ``"rotation_vector"``.
    max_rotation : float | None
        Bloch rotation-angle budget per qubit (``rotation_vector`` only);
        ``None`` means unbounded.
    batch_order : str
        ``"shared"``: one shuffle for all ensemble members (every run before
        the Phase 03 budget test). ``"per_adversary"``: an independent shuffle
        per member, so identity-initialised adversaries no longer coincide.
    """

    learning_rate: float
    batch_size: int
    epochs: int
    init: str
    log_every: int
    eval_chunk: int
    parametrisation: str
    max_rotation: float | None
    batch_order: str

    def __post_init__(self) -> None:
        if self.parametrisation not in PARAMETRISATIONS:
            raise ValueError(
                f"Unknown adversary parametrisation '{self.parametrisation}'; expected one of {PARAMETRISATIONS}"
            )
        if self.batch_order not in BATCH_ORDERS:
            raise ValueError(
                f"Unknown adversary batch_order '{self.batch_order}'; expected one of {BATCH_ORDERS}"
            )
        if self.max_rotation is not None and self.parametrisation != "rotation_vector":
            raise ValueError(
                "adversary max_rotation requires parametrisation 'rotation_vector'"
            )


PARAMETRISATIONS = ("u3", "rotation_vector")
BATCH_ORDERS = ("shared", "per_adversary")


def rotation_vector_matrix(vectors: torch.Tensor) -> torch.Tensor:
    """``exp(-i r.sigma / 2)`` for real ``(..., 3)`` rotation vectors, shape ``(..., 2, 2)``.

    Uses ``cos(|r|/2) I - i sin(|r|/2)/|r| (r.sigma)``; the tiny offset in
    ``|r|`` keeps the gradient finite at ``r = 0`` (identity start).
    """
    angle = torch.sqrt((vectors**2).sum(-1) + 1e-30)
    half_sinc = torch.sin(angle / 2) / angle
    paulis = torch.stack([PAULI_X, PAULI_Y, PAULI_Z]).to(
        device=vectors.device, dtype=complex_dtype_for(vectors.dtype)
    )
    generator = torch.einsum("...k,kij->...ij", vectors.to(paulis.dtype), paulis)
    identity = PAULI_I.to(paulis)
    return (
        torch.cos(angle / 2)[..., None, None].to(paulis.dtype) * identity
        - 1j * half_sinc[..., None, None].to(paulis.dtype) * generator
    )


def adversary_gates(params: torch.Tensor, parametrisation: str) -> torch.Tensor:
    """Single-qubit attack gates ``(..., 2, 2)`` from ``(..., 3)`` parameters."""
    if parametrisation == "u3":
        return u3_matrix(params)
    if parametrisation == "rotation_vector":
        return rotation_vector_matrix(params)
    raise ValueError(f"Unknown adversary parametrisation '{parametrisation}'")


def project_to_budget(params: torch.Tensor, max_rotation: float) -> None:
    """In place: shrink rotation vectors longer than ``max_rotation`` onto the budget sphere."""
    with torch.no_grad():
        lengths = params.norm(dim=-1, keepdim=True)
        params.mul_(torch.clamp(max_rotation / lengths.clamp_min(1e-30), max=1.0))


def attacked_product_states(
    single_qubit_states: torch.Tensor,
    adversary_params: torch.Tensor,
    parametrisation: str = "u3",
) -> torch.Tensor:
    """Apply per-qubit attacks to product inputs and build full states.

    Parameters
    ----------
    single_qubit_states : torch.Tensor
        ``(B, n, 2)`` complex inputs shared by all ensemble members, or
        ``(E, B, n, 2)`` with one batch per member.
    adversary_params : torch.Tensor
        ``(E, n, 3)`` real gate parameters.
    parametrisation : str
        ``"u3"`` or ``"rotation_vector"``. Default value is ``"u3"``.

    Returns
    -------
    torch.Tensor
        ``(E, B, 2**n)`` attacked states.
    """
    gates = adversary_gates(adversary_params, parametrisation)  # (E, n, 2, 2)
    if single_qubit_states.dim() == 3:
        single_qubit_states = single_qubit_states.expand(gates.shape[0], -1, -1, -1)
    attacked = torch.einsum(
        "enij,ebnj->ebni", gates, single_qubit_states.to(gates.dtype)
    )
    return product_state(attacked)


def clean_predictions(
    single_qubit_states: torch.Tensor, circuit: Circuit, n_qubits: int, ensemble: int
) -> torch.Tensor:
    """``y(x)`` for unattacked product inputs ``(B, n, 2)`` or ``(E, B, n, 2)``, shape ``(E, B)``."""
    states = product_state(single_qubit_states)
    if states.dim() == 2:
        states = states.expand(ensemble, -1, -1)
    with torch.no_grad():
        return z0_expectation(apply_circuit(states, circuit, n_qubits), n_qubits)


def flip_cross_entropy(
    attacked_prediction: torch.Tensor, clean_sign: torch.Tensor
) -> torch.Tensor:
    """Mean ``-log p_flip`` with ``p_flip = (1 - sgn(y) y') / 2``; shape ``(E,)``."""
    flip_probability = (1 - clean_sign * attacked_prediction) / 2
    return -torch.log(flip_probability.clamp_min(1e-12)).mean(-1)


def success_fractions(
    single_qubit_states: torch.Tensor,
    circuit: Circuit,
    n_qubits: int,
    adversary_params_list: list[torch.Tensor],
    chunk: int,
    parametrisations: list[str] | None = None,
) -> list[torch.Tensor]:
    """Flip fractions of several attacks on the same states, sharing the clean pass.

    Returns
    -------
    list of torch.Tensor
        One ``(E,)`` tensor per entry of ``adversary_params_list``.

    ``parametrisations`` gives one gate parametrisation per entry; ``None``
    means ``"u3"`` for all. Default value is ``None``.
    """
    if parametrisations is None:
        parametrisations = ["u3"] * len(adversary_params_list)
    ensemble = adversary_params_list[0].shape[0]
    flipped = [
        torch.zeros(ensemble, dtype=torch.float64) for _ in adversary_params_list
    ]
    total = single_qubit_states.shape[0]
    with torch.no_grad():
        for start in range(0, total, chunk):
            batch = single_qubit_states[start : start + chunk]
            clean_signs = torch.sign(
                clean_predictions(batch, circuit, n_qubits, ensemble)
            )
            for counts, params, parametrisation in zip(
                flipped, adversary_params_list, parametrisations, strict=True
            ):
                attacked = z0_expectation(
                    apply_circuit(
                        attacked_product_states(batch, params, parametrisation),
                        circuit,
                        n_qubits,
                    ),
                    n_qubits,
                )
                counts += (torch.sign(attacked) != clean_signs).double().sum(-1).cpu()
    return [counts / total for counts in flipped]


def success_fraction(
    single_qubit_states: torch.Tensor,
    circuit: Circuit,
    n_qubits: int,
    adversary_params: torch.Tensor,
    chunk: int,
    parametrisation: str = "u3",
) -> torch.Tensor:
    """Fraction of states whose predicted sign flips under the attack, shape ``(E,)``."""
    return success_fractions(
        single_qubit_states,
        circuit,
        n_qubits,
        [adversary_params],
        chunk,
        [parametrisation],
    )[0]


def attack_metrics(
    single_qubit_states: torch.Tensor,
    labels: torch.Tensor,
    circuit: Circuit,
    n_qubits: int,
    adversary_params: torch.Tensor,
    chunk: int,
    parametrisation: str,
) -> dict[str, torch.Tensor]:
    """Three readings of attack success on labelled inputs, each of shape ``(E,)``.

    ``sign_flip``
        Fraction of inputs whose predicted sign changes (the main metric).
    ``flip_probability``
        Mean single-shot probability ``(1 - sgn(y) y') / 2`` of measuring the
        flipped label, the quantity the adversary's loss is built from.
    ``correct_to_wrong``
        Among correctly classified inputs, the fraction misclassified after
        the attack.
    """
    ensemble = adversary_params.shape[0]
    flips = torch.zeros(ensemble, dtype=torch.float64)
    flip_probability = torch.zeros(ensemble, dtype=torch.float64)
    broken = torch.zeros(ensemble, dtype=torch.float64)
    n_correct = torch.zeros(ensemble, dtype=torch.float64)
    total = single_qubit_states.shape[0]
    with torch.no_grad():
        for start in range(0, total, chunk):
            batch = single_qubit_states[start : start + chunk]
            batch_labels = labels[start : start + chunk].to(batch.device)
            clean_sign = torch.sign(
                clean_predictions(batch, circuit, n_qubits, ensemble)
            )
            attacked = z0_expectation(
                apply_circuit(
                    attacked_product_states(batch, adversary_params, parametrisation),
                    circuit,
                    n_qubits,
                ),
                n_qubits,
            )
            flips += (torch.sign(attacked) != clean_sign).double().sum(-1).cpu()
            flip_probability += ((1 - clean_sign * attacked) / 2).double().sum(-1).cpu()
            correct = clean_sign == batch_labels
            n_correct += correct.double().sum(-1).cpu()
            broken += (
                ((torch.sign(attacked) != batch_labels) & correct)
                .double()
                .sum(-1)
                .cpu()
            )
    return {
        "sign_flip": flips / total,
        "flip_probability": flip_probability / total,
        "correct_to_wrong": broken / n_correct.clamp_min(1.0),
    }


def initial_adversary(
    ensemble: int, n_qubits: int, init: str, generator: torch.Generator
) -> torch.Tensor:
    """Initial U3 angles, shape ``(E, n, 3)``.

    Raises
    ------
    ValueError
        If ``init`` is unknown.
    """
    if init == "identity":
        return torch.zeros(ensemble, n_qubits, 3, dtype=torch.float64)
    if init == "random":
        return (
            2
            * math.pi
            * torch.rand(
                ensemble, n_qubits, 3, generator=generator, dtype=torch.float64
            )
        )
    raise ValueError(f"Unknown adversary init '{init}'")


def train_product_adversary(
    circuit: Circuit,
    n_qubits: int,
    ensemble: int,
    train_states: torch.Tensor,
    settings: AdversaryTrainingConfig,
    generator: torch.Generator,
    label: str,
) -> tuple[torch.Tensor, list[float]]:
    """Train one product adversary per ensemble member against a fixed circuit.

    Parameters
    ----------
    circuit : Circuit
        Fixed classifier circuit with ensemble axis ``E``.
    n_qubits : int
        Number of qubits.
    ensemble : int
        ``E``.
    train_states : torch.Tensor
        ``(N, n, 2)`` product inputs.
    settings : AdversaryTrainingConfig
        Optimiser settings.
    generator : torch.Generator
        Seeded generator for initialisation and shuffling.
    label : str
        Context string for log lines, e.g. ``"n=8 depth=10"``.

    Returns
    -------
    tuple
        Trained angles ``(E, n, 3)`` and the mean loss per logged checkpoint.
    """
    # Angles are drawn on the CPU (seeded) and moved to the states' device.
    params = (
        initial_adversary(ensemble, n_qubits, settings.init, generator)
        .to(train_states.device)
        .requires_grad_(True)
    )
    if settings.max_rotation is not None:
        project_to_budget(params, settings.max_rotation)
    optimizer = torch.optim.Adam([params], lr=settings.learning_rate)
    n_samples = train_states.shape[0]
    steps_per_epoch = math.ceil(n_samples / settings.batch_size)
    total_steps = steps_per_epoch * settings.epochs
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
        order = order.to(train_states.device)
        for start in range(0, n_samples, settings.batch_size):
            # (B, n, 2) shared, or (E, B, n, 2) with one batch per adversary.
            batch = train_states[order[..., start : start + settings.batch_size]]
            clean_sign = torch.sign(
                clean_predictions(batch, circuit, n_qubits, ensemble)
            )
            attacked = fixed_circuit_z0(
                attacked_product_states(batch, params, settings.parametrisation),
                circuit,
                n_qubits,
            )
            loss_per_member = flip_cross_entropy(attacked, clean_sign)
            optimizer.zero_grad()
            loss_per_member.sum().backward()
            optimizer.step()
            if settings.max_rotation is not None:
                project_to_budget(params, settings.max_rotation)
            step += 1
            mean_loss = float(loss_per_member.detach().mean())
            logger.debug(
                "adversary step %d/%d | %s | loss=%.6f",
                step,
                total_steps,
                label,
                mean_loss,
            )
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


def apply_pauli_string(
    states: torch.Tensor, pauli_indices: torch.Tensor, n_qubits: int
) -> torch.Tensor:
    """Apply the Pauli string ``P`` (indices 0..3 for I, X, Y, Z per qubit) to ``(E, B, d)`` states."""
    paulis = torch.stack([PAULI_I, PAULI_X, PAULI_Y, PAULI_Z]).to(states)
    ensemble = states.shape[0]
    for qubit in range(n_qubits):
        index = int(pauli_indices[qubit])
        if index:
            states = apply_single_qubit_gate(
                states, paulis[index].expand(ensemble, 2, 2), qubit, n_qubits
            )
    return states


def apply_universal_attack(
    states: torch.Tensor, circuit: Circuit, n_qubits: int
) -> torch.Tensor:
    """Apply ``W_univ = U^dag X_0 U`` (Eq. 16) without forming it densely."""
    ensemble = states.shape[0]
    evolved = apply_circuit(states, circuit, n_qubits)
    evolved = apply_single_qubit_gate(
        evolved, PAULI_X.to(states).expand(ensemble, 2, 2), 0, n_qubits
    )
    return apply_circuit_adjoint(evolved, circuit, n_qubits)


def apply_approximate_attack(
    states: torch.Tensor,
    circuit: Circuit,
    n_qubits: int,
    pauli_indices: torch.Tensor,
    rotation_angles: torch.Tensor,
) -> torch.Tensor:
    """Apply ``W_approx = e^{-itP} W_univ e^{itP}`` (Eq. 21) to ``(E, B, d)`` states.

    ``rotation_angles`` has shape ``(E,)``: one ``t`` per ensemble member, so
    each member can sit at the same normalised distance from its own ``W_univ``.
    """
    cos = torch.cos(rotation_angles)[:, None, None].to(states.dtype)
    sin = torch.sin(rotation_angles)[:, None, None].to(states.dtype)
    rotated = cos * states + 1j * sin * apply_pauli_string(
        states, pauli_indices, n_qubits
    )
    attacked = apply_universal_attack(rotated, circuit, n_qubits)
    return cos * attacked - 1j * sin * apply_pauli_string(
        attacked, pauli_indices, n_qubits
    )


def anticommuting_norm_fraction(
    circuit: Circuit,
    n_qubits: int,
    pauli_indices: torch.Tensor,
    probe_states: torch.Tensor,
) -> torch.Tensor:
    """Estimate ``||W_a||_F^2 / d`` with ``W_a = (W_univ - P W_univ P) / 2``.

    For ``W_approx = e^{-itP} W e^{itP}`` one has exactly
    ``||W_approx - W||_F = 2 |sin t| ||W_a||_F`` (W, P unitary, P Hermitian), so
    the normalised distance of Eq. 20 is ``2 |sin t| sqrt(||W_a||^2 / d)``.
    ``||W_a||^2 / d = (1 - Re tr(W^dag P W P) / d) / 2`` is estimated with the
    Haar ``probe_states`` (Hutchinson estimator, relative error about
    ``1 / sqrt(S d)``; exact when ``probe_states`` is a full basis).

    Returns
    -------
    torch.Tensor
        Shape ``(E,)``.
    """
    p_states = apply_pauli_string(probe_states, pauli_indices, n_qubits)
    w_p = apply_universal_attack(p_states, circuit, n_qubits)
    p_w_p = apply_pauli_string(w_p, pauli_indices, n_qubits)
    w_states = apply_universal_attack(probe_states, circuit, n_qubits)
    overlap = (w_states.conj() * p_w_p).sum(-1).real.mean(-1)
    return (1 - overlap) / 2


def approximate_attack_predictions(
    states: torch.Tensor,
    circuit: Circuit,
    n_qubits: int,
    pauli_indices: torch.Tensor,
    rotation_angles: torch.Tensor,
) -> torch.Tensor:
    """Predictions ``y(W_approx(t) psi)`` for many angles ``t`` with five circuit passes.

    With ``a = U psi``, ``b = U P psi``, ``V = U P U^dag`` and ``W = U^dag X_0 U``,
    ``U e^{-itP} W e^{itP} psi`` expands exactly to
    ``cos^2 t X_0 a + i cos t sin t (X_0 b - V X_0 a) + sin^2 t V X_0 b``
    (``P^2 = I``), so the circuit is applied only to compute ``a``, ``b``,
    ``V X_0 a`` and ``V X_0 b``; every angle is then a linear combination.
    Equivalent to :func:`apply_approximate_attack` followed by the circuit and
    ``Z_0`` (checked in ``tests/test_simulation.py``).

    Parameters
    ----------
    states : torch.Tensor
        ``(E, B, d)`` input states.
    circuit : Circuit
        Classifier circuit with ensemble axis ``E``.
    n_qubits : int
        Number of qubits.
    pauli_indices : torch.Tensor
        ``(n,)`` Pauli string ``P`` (0..3 for I, X, Y, Z per qubit).
    rotation_angles : torch.Tensor
        ``(K, E)`` angles ``t``; one row per normalised distance.

    Returns
    -------
    torch.Tensor
        ``(K, E, B)`` real predictions.
    """
    ensemble = states.shape[0]
    flip = PAULI_X.to(states).expand(ensemble, 2, 2)

    def through_v(vectors: torch.Tensor) -> torch.Tensor:
        rewound = apply_circuit_adjoint(vectors, circuit, n_qubits)
        return apply_circuit(
            apply_pauli_string(rewound, pauli_indices, n_qubits), circuit, n_qubits
        )

    evolved = apply_circuit(states, circuit, n_qubits)
    evolved_pauli = apply_circuit(
        apply_pauli_string(states, pauli_indices, n_qubits), circuit, n_qubits
    )
    flipped = apply_single_qubit_gate(evolved, flip, 0, n_qubits)
    flipped_pauli = apply_single_qubit_gate(evolved_pauli, flip, 0, n_qubits)
    cross = flipped_pauli - through_v(flipped)
    far = through_v(flipped_pauli)
    predictions = []
    for angles in rotation_angles:
        cos = torch.cos(angles)[:, None, None].to(states.dtype)
        sin = torch.sin(angles)[:, None, None].to(states.dtype)
        attacked = cos**2 * flipped + 1j * cos * sin * cross + sin**2 * far
        predictions.append(z0_expectation(attacked, n_qubits))
    return torch.stack(predictions)
