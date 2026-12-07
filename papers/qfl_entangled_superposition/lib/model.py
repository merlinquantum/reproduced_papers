"""Slimmable quantum neural networks: eSQNN (CU gates) and Vanilla SQNN.

Both architectures have ``L`` layers of 12 trainable parameters each on 4
qubits (36 in total, matching Table I). Sub-model ``l`` is the encoder followed
by layers ``1..l`` (paper Sec. III), and its prediction is read out after layer
``l`` (Fig. 2, outputs 1-3).

* ``"cu"`` (eSQNN): each layer is a ring of four controlled-universal gates,
  ``CU(control=i, target=(i+1) mod 4)`` with a 3-parameter single-qubit
  unitary. 4 gates x 3 parameters = 12 per layer. The paper does not state how
  its 36 parameters are arranged; this arrangement is inferred from the count
  and the Fig. 2 CU-gate inset (RX, RY, RZ).
* ``"rotation_cnot"`` (Vanilla SQNN / Vanilla QFL): per-qubit rotations
  (3 parameters per qubit, 12 per layer) followed by a fixed CNOT ring.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .simulator import (
    NUM_QUBITS,
    PIXEL_MAPPINGS,
    apply_cnot,
    apply_controlled,
    apply_single_qubit,
    complex_dtype_for,
    encode_images,
    entanglement_entropy,
    state_fidelity,
    two_qubit_basis_probabilities,
    universal_single_qubit_matrix,
    z_expectations,
)

ARCHITECTURES = ("cu", "rotation_cnot")
INITIALISATIONS = ("uniform", "normal")
READOUTS = ("z_per_qubit", "two_qubit_projectors")
PARAMETERS_PER_QUBIT = 3


class SlimmableQNN:
    """Stateless slimmable PQC; trainable parameters are passed explicitly.

    Parameters
    ----------
    architecture : str
        ``"cu"`` or ``"rotation_cnot"``.
    num_layers : int
        Number of depth levels ``L`` (3 in the paper).
    observable_scale : float
        Observable hyperparameter ``a`` of Eq. 8 (2 in Table I).
    dtype : torch.dtype
        Real simulation dtype, ``torch.float32`` or ``torch.float64``.
    init : str
        ``"uniform"`` or ``"normal"`` (see ``initial_parameters``). Default value
        is "uniform".
    init_scale : float
        Upper bound (uniform) or standard deviation (normal) of the initial
        angles. Default value is ``2*pi``.
    pixel_mapping : str
        Pixel-to-qubit grouping of the encoder, ``"rows"`` or ``"quadrants"``
        (see ``simulator.pixels_per_qubit``). Default value is "rows".
    readout : str
        Class observables ``V_c`` of Eq. 8: ``"z_per_qubit"`` (``V_c = Z_c``) or
        ``"two_qubit_projectors"`` (``V_c = |c><c|`` on qubits 0 and 1). The paper
        does not state them. Default value is "z_per_qubit".

    Raises
    ------
    ValueError
        If an option is unknown or ``num_layers`` is below 1.
    """

    has_quantum_state = True

    def __init__(
        self,
        architecture: str,
        num_layers: int,
        observable_scale: float,
        dtype: torch.dtype = torch.float32,
        init: str = "uniform",
        init_scale: float = 2 * math.pi,
        pixel_mapping: str = "rows",
        readout: str = "z_per_qubit",
    ):
        if architecture not in ARCHITECTURES:
            raise ValueError(
                f"Unknown architecture '{architecture}'; use {ARCHITECTURES}"
            )
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if init not in INITIALISATIONS:
            raise ValueError(f"Unknown init '{init}'; use {INITIALISATIONS}")
        if pixel_mapping not in PIXEL_MAPPINGS:
            raise ValueError(
                f"Unknown pixel_mapping '{pixel_mapping}'; use {PIXEL_MAPPINGS}"
            )
        if readout not in READOUTS:
            raise ValueError(f"Unknown readout '{readout}'; use {READOUTS}")
        self.pixel_mapping = pixel_mapping
        self.readout = readout
        self.init = init
        self.init_scale = init_scale
        self.architecture = architecture
        self.num_layers = num_layers
        self.observable_scale = observable_scale
        self.dtype = dtype
        self.complex_dtype = complex_dtype_for(dtype)

    @property
    def parameter_shape(self) -> tuple[int, int, int]:
        """Shape ``(L, 4, 3)`` of the parameter tensor; row ``l`` is layer ``l+1``."""
        return (self.num_layers, NUM_QUBITS, PARAMETERS_PER_QUBIT)

    def initial_parameters(self, generator: torch.Generator) -> torch.Tensor:
        """Draw initial parameters; the paper states no initialisation.

        ``init="uniform"`` draws from ``[0, init_scale)`` (``2*pi`` covers every
        rotation angle). ``init="normal"`` draws from ``N(0, init_scale**2)``: a
        small scale keeps each CU gate close to the identity, so deeper layers
        start as small perturbations of shallower ones (high inter-depth
        fidelity). ``init_scale=0`` with ``"normal"`` starts every layer at the
        identity.
        """
        if self.init == "uniform":
            values = torch.rand(
                self.parameter_shape, generator=generator, dtype=self.dtype
            )
        else:
            values = torch.randn(
                self.parameter_shape, generator=generator, dtype=self.dtype
            )
        return values * self.init_scale

    def _apply_layer(
        self, state: torch.Tensor, layer_parameters: torch.Tensor
    ) -> torch.Tensor:
        gates = universal_single_qubit_matrix(layer_parameters, self.complex_dtype)
        if self.architecture == "cu":
            for control in range(NUM_QUBITS):
                target = (control + 1) % NUM_QUBITS
                state = apply_controlled(state, gates[control], control, target)
            return state
        for qubit in range(NUM_QUBITS):
            state = apply_single_qubit(state, gates[qubit], qubit)
        for control in range(NUM_QUBITS):
            state = apply_cnot(state, control, (control + 1) % NUM_QUBITS)
        return state

    def states_per_depth(
        self, parameters: torch.Tensor, images: torch.Tensor
    ) -> list[torch.Tensor]:
        """Return the states after layers ``1..L`` for a batch of images."""
        state = encode_images(
            images.to(self.dtype), self.complex_dtype, self.pixel_mapping
        )
        states = []
        for layer in range(self.num_layers):
            state = self._apply_layer(state, parameters[layer])
            states.append(state)
        return states

    def logits_from_states(self, states: list[torch.Tensor]) -> list[torch.Tensor]:
        """Return ``a * <V_c>`` (the log of paper Eq. 8's ``y``) for each depth."""
        observables = (
            z_expectations
            if self.readout == "z_per_qubit"
            else two_qubit_basis_probabilities
        )
        return [self.observable_scale * observables(state) for state in states]

    def entanglement_entropy(self, state: torch.Tensor) -> torch.Tensor:
        """Half-cut entropy of the 4-qubit state (see ``simulator.entanglement_entropy``)."""
        return entanglement_entropy(state)


def local_loss(
    model: SlimmableQNN,
    parameters: torch.Tensor,
    images: torch.Tensor,
    labels: torch.Tensor,
    balance_lambda: float,
    distillation: str,
    teacher_detached: bool = True,
    full_depth_only: bool = False,
    lambda_on: str = "distillation",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Local eSQNN loss summed over depths (paper Eqs. 10-13).

    For depth ``l`` the loss is ``lambda * CE_l + (1 - lambda) * D_l`` where
    ``D_l`` is ``1 - F(psi_L, psi_l)`` (``"fidelity"``, IPFD),
    ``KL(p_L || p_l)`` (``"kl"``, IPKD) or 0 (``"none"``); the full-depth model
    has ``D_L = 0``. With ``"none"`` the loss is the plain sum of cross-entropies
    and ``lambda`` is ignored.

    Parameters
    ----------
    model : SlimmableQNN
        Model definition.
    parameters : torch.Tensor
        Trainable parameters of shape ``(L, 4, 3)``.
    images, labels : torch.Tensor
        Batch of 4x4 images and integer labels.
    balance_lambda : float
        Weight ``lambda`` of the cross-entropy term.
    distillation : str
        ``"fidelity"``, ``"kl"`` or ``"none"``.
    teacher_detached : bool
        Whether the full-depth output is treated as a constant target. The paper
        does not say; slimmable-network inplace distillation detaches it.
        Default value is True.
    full_depth_only : bool
        Train only the full-depth model with plain cross-entropy, as the Vanilla
        QFL baseline does (no sub-models). Default value is False.
    lambda_on : str
        Which term ``balance_lambda`` multiplies. ``"cross_entropy"`` follows
        Eq. 12 as printed (``lambda * CE + (1 - lambda) * D``); ``"distillation"``
        follows the text of Sec. VI-B, where ``lambda = 0`` is "only label
        training" and ``lambda = 1`` is "only IPFD" (``(1 - lambda) * CE +
        lambda * D``). The paper's Eq. 12 and Sec. VI-B disagree. Default value
        is "distillation".

    Returns
    -------
    tuple
        Scalar loss and a dict of detached diagnostics.

    Raises
    ------
    ValueError
        If ``distillation`` is not one of the supported names, or is
        ``"fidelity"`` for a model without a quantum state.
    """
    if distillation not in ("fidelity", "kl", "none"):
        raise ValueError(f"Unknown distillation '{distillation}'")
    if lambda_on not in ("cross_entropy", "distillation"):
        raise ValueError(f"Unknown lambda_on '{lambda_on}'")
    if distillation == "fidelity" and not model.has_quantum_state:
        raise ValueError(
            "IPFD needs a quantum state; use distillation 'kl' or 'none' for this model"
        )
    cross_entropy_weight = (
        balance_lambda if lambda_on == "cross_entropy" else 1.0 - balance_lambda
    )
    distillation_weight = 1.0 - cross_entropy_weight
    states = model.states_per_depth(parameters, images)
    logits = model.logits_from_states(states)
    teacher_state, teacher_logits = states[-1], logits[-1]
    if teacher_detached:
        teacher_state, teacher_logits = teacher_state.detach(), teacher_logits.detach()

    total = parameters.new_zeros(())
    diagnostics = {
        "cross_entropy_full": float(F.cross_entropy(logits[-1], labels).detach())
    }
    for depth in range(model.num_layers):
        is_full_depth = depth == model.num_layers - 1
        if full_depth_only and not is_full_depth:
            continue
        cross_entropy = F.cross_entropy(logits[depth], labels)
        if distillation == "none" or full_depth_only:
            total = total + cross_entropy
            continue
        if is_full_depth:
            distance = parameters.new_zeros(())
        elif distillation == "fidelity":
            distance = 1.0 - state_fidelity(teacher_state, states[depth]).mean()
        else:
            distance = F.kl_div(
                F.log_softmax(logits[depth], dim=1),
                F.softmax(teacher_logits, dim=1),
                reduction="batchmean",
            )
        total = (
            total
            + cross_entropy_weight * cross_entropy
            + distillation_weight * distance
        )
        diagnostics[f"distance_depth_{depth + 1}"] = float(distance.detach())
    return total, diagnostics


@torch.no_grad()
def evaluate_depths(
    model: SlimmableQNN,
    parameters: torch.Tensor,
    images: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 2048,
) -> dict[str, list[float]]:
    """Top-1 accuracy, fidelity to the full-depth state and entropy per depth.

    Parameters
    ----------
    model : SlimmableQNN
        Model definition.
    parameters : torch.Tensor
        Trainable parameters.
    images, labels : torch.Tensor
        Evaluation data.
    chunk_size : int
        Samples per forward pass. Default value is 2048.

    Returns
    -------
    dict
        Lists indexed by depth ``1..L``: ``accuracy``, ``fidelity_to_full``,
        ``entanglement_entropy``, ``kl_to_full`` (KL(p_L || p_l), the IPKD distance).
        ``fidelity_to_full`` and ``entanglement_entropy`` are ``None`` for a
        model without a quantum state (the classical baseline).
    """
    quantum = model.has_quantum_state
    depth_count = model.num_layers
    correct = torch.zeros(depth_count)
    fidelity = torch.zeros(depth_count)
    entropy = torch.zeros(depth_count)
    kl_divergence = torch.zeros(depth_count)
    for start in range(0, labels.shape[0], chunk_size):
        batch_images = images[start : start + chunk_size]
        batch_labels = labels[start : start + chunk_size]
        states = model.states_per_depth(parameters, batch_images)
        logits = model.logits_from_states(states)
        for depth in range(depth_count):
            correct[depth] += (logits[depth].argmax(dim=1) == batch_labels).sum().item()
            if quantum:
                fidelity[depth] += (
                    state_fidelity(states[-1], states[depth]).sum().item()
                )
                entropy[depth] += model.entanglement_entropy(states[depth]).sum().item()
            kl_divergence[depth] += F.kl_div(
                F.log_softmax(logits[depth], dim=1),
                F.softmax(logits[-1], dim=1),
                reduction="sum",
            ).item()
    count = labels.shape[0]
    return {
        "accuracy": (correct / count).tolist(),
        "fidelity_to_full": (fidelity / count).tolist() if quantum else None,
        "entanglement_entropy": (entropy / count).tolist() if quantum else None,
        "kl_to_full": (kl_divergence / count).tolist(),
    }
