"""MerLin adaptation of the boson-sampling fidelity kernel (Phase 4).

The paper's kernel (Eq. 10) is ``K(x_i, x_j) = |<phi| U^dagger(x_i) U(x_j) |phi>|^2``
with input ``|phi> = |1^n 0^{m-n}>`` and ``U`` the rectangular TBU mesh of
``lib/mesh.py``. MerLin's :class:`merlin.FidelityKernel` evaluates instead
``|<phi| V(x_1) V^dagger(x_2) |phi>|^2`` for a feature-map circuit ``V``, so the
feature map here is the *inverse* mesh ``V(x) = U(x)^dagger``:

- layers are applied in reverse order;
- each TBU ``T(theta, phi) = Ry(2 theta) diag(e^{i phi}, 1)`` (Eq. 12) becomes
  ``T^dagger = diag(e^{-i phi}, 1) Ry(-2 theta)``, i.e. in circuit order a
  ``BS.Ry(-2 theta)`` followed by ``PS(-phi)`` on the upper mode
  (Perceval ``BS.Ry(a) = [[cos a/2, -sin a/2], [sin a/2, cos a/2]]``).

Every circuit phase is one input parameter ``px_<position>``, numbered in the
order the components appear in the circuit, and is fed directly with the angle
computed from the embedding network (``theta = pi/2 s``, ``phi = 2 pi s``), so the
encoding stays differentiable and identical to the reference mesh.

Detection: FOCK computation space with threshold detectors on every mode. A
click pattern on the first ``n`` modes can only come from the Fock state
``|1^n 0^{m-n}>``, so the ideal kernel equals the exact coincidence probability.
With photon loss (``transmittance``, ``brightness``) the kernel is the
probability of the full ``n``-click pattern, without postselection.

Imperfections use Perceval's ``NoiseModel`` through ``pcvl.Experiment.noise``
(MerLin-native); see ``MERLIN_NOISE_FIELDS``.
"""

from __future__ import annotations

import math
from functools import cache

import perceval as pcvl
import torch
from merlin import ComputationSpace, FeatureMap, FidelityKernel

from .mesh import layer_couplings, n_tbu

INPUT_PREFIX = "px"

# Perceval NoiseModel fields this adaptation accepts (MerLin 0.4 supports all).
MERLIN_NOISE_FIELDS = (
    "brightness",
    "transmittance",
    "indistinguishability",
    "g2",
    "phase_error",
    "phase_imprecision",
)


def _parameter_name(position: int) -> str:
    return f"{INPUT_PREFIX}_{position:05d}"


@cache
def inverse_mesh_layout(n_modes: int, depth: int) -> tuple[tuple[int, float], ...]:
    """Map every circuit phase of the inverse mesh to the embedding.

    Returns
    -------
    tuple of (int, float)
        Entry ``p`` is ``(embedding_index, scale)``: circuit parameter
        ``px_<p>`` takes the value ``scale * s[embedding_index]``.
    """
    layers = layer_couplings(n_modes, depth)
    first_tbu = [0]
    for tops in layers[:-1]:
        first_tbu.append(first_tbu[-1] + len(tops))
    layout = []
    for layer_index in reversed(range(len(layers))):
        for offset, _top in enumerate(layers[layer_index]):
            tbu = first_tbu[layer_index] + offset
            # BS.Ry(-2 theta) with theta = pi/2 s[2k]  ->  -pi s[2k]
            layout.append((2 * tbu, -math.pi))
            # PS(-phi) with phi = 2 pi s[2k+1]        ->  -2 pi s[2k+1]
            layout.append((2 * tbu + 1, -2.0 * math.pi))
    if len(layout) != 2 * n_tbu(n_modes, depth):
        raise RuntimeError("Inverse-mesh layout does not cover every TBU phase")
    return tuple(layout)


def inverse_mesh_circuit(n_modes: int, depth: int) -> pcvl.Circuit:
    """Perceval circuit of ``U(theta, phi)^dagger`` with one parameter per phase."""
    layers = layer_couplings(n_modes, depth)
    circuit = pcvl.Circuit(n_modes, name="inverse_tbu_mesh")
    position = 0
    for layer_index in reversed(range(len(layers))):
        for top in layers[layer_index]:
            circuit.add(top, pcvl.BS.Ry(theta=pcvl.P(_parameter_name(position))))
            circuit.add(top, pcvl.PS(pcvl.P(_parameter_name(position + 1))))
            position += 2
    return circuit


def circuit_phases(embedding: torch.Tensor, n_modes: int, depth: int) -> torch.Tensor:
    """Circuit phase values (in ``px`` order) for embeddings of shape ``(..., d)``."""
    layout = inverse_mesh_layout(n_modes, depth)
    index = torch.tensor([source for source, _ in layout], device=embedding.device)
    scale = torch.tensor(
        [factor for _, factor in layout],
        device=embedding.device,
        dtype=embedding.dtype,
    )
    return embedding.index_select(-1, index) * scale


def noise_model(merlin_noise: tuple[tuple[str, float], ...]) -> pcvl.NoiseModel | None:
    """Perceval ``NoiseModel`` for a sorted ``(field, value)`` tuple, or ``None``."""
    if not merlin_noise:
        return None
    unknown = [name for name, _ in merlin_noise if name not in MERLIN_NOISE_FIELDS]
    if unknown:
        raise ValueError(
            f"Unknown MerLin noise fields {unknown}; allowed: {MERLIN_NOISE_FIELDS}"
        )
    return pcvl.NoiseModel(**dict(merlin_noise))


@cache
def fidelity_kernel(
    n_modes: int,
    depth: int,
    n_photons: int,
    dtype: torch.dtype,
    device: str,
    merlin_noise: tuple[tuple[str, float], ...] = (),
) -> FidelityKernel:
    """Build (once per setting) the MerLin fidelity kernel of the inverse mesh.

    Parameters
    ----------
    n_modes, depth, n_photons : int
        Mesh size ``m``, layers ``l`` and photon number ``n``.
    dtype : torch.dtype
        Real dtype of the MerLin backend (``torch.float32`` or ``torch.float64``).
    device : str
        Torch device string.
    merlin_noise : tuple of (str, float)
        Sorted Perceval ``NoiseModel`` fields. Default value is ``()`` (ideal).

    Returns
    -------
    merlin.FidelityKernel
        Kernel in FOCK space with threshold detectors and ``force_psd=False``.
    """
    experiment = pcvl.Experiment(inverse_mesh_circuit(n_modes, depth))
    for mode in range(n_modes):
        experiment.add(mode, pcvl.Detector.threshold())
    model = noise_model(merlin_noise)
    if model is not None:
        experiment.noise = model
    torch_device = torch.device(device)
    feature_map = FeatureMap(
        experiment=experiment,
        input_size=2 * n_tbu(n_modes, depth),
        input_parameters=INPUT_PREFIX,
        dtype=dtype,
        device=torch_device,
    )
    kernel = FidelityKernel(
        feature_map,
        input_state=[1] * n_photons + [0] * (n_modes - n_photons),
        computation_space=ComputationSpace.FOCK,
        force_psd=False,
        device=torch_device,
        dtype=dtype,
    )
    _use_batched_unitaries(kernel)
    return kernel


def _use_batched_unitaries(kernel: FidelityKernel) -> None:
    """Build each block's unitaries in one batched MerLin converter call.

    ``FidelityKernel`` (MerLin 0.4.2) builds one unitary per datapoint in a Python
    loop (about 11 ms each on an L4), which made a 280 x 280 block take 6 s forward
    and 21 s with backward. ``CircuitConverter.to_tensor`` accepts a
    ``(batch, n_params)`` input, so the same unitaries are built in a single call;
    SLOS, detectors and noise stay in MerLin. ``phase_error`` is drawn per sample
    (``torch.empty_like`` on the batched phases), as in the serial loop.

    # TODO: remove when FidelityKernel batches unitary construction itself.
    """
    layer = kernel._quantum_layer
    if layer.thetas:
        raise RuntimeError("Batched unitaries assume a feature map without trainables")
    converter = layer.computation_process.converter

    def compute_unitary_batch(
        x_batch: torch.Tensor, *, apply_phase_error: bool = False
    ) -> torch.Tensor:
        phases = x_batch.to(dtype=layer.dtype, device=layer.device)
        unitaries = converter.to_tensor(
            phases, batch_size=phases.shape[0], apply_phase_error=apply_phase_error
        )
        return unitaries.reshape(phases.shape[0], *unitaries.shape[-2:])

    layer._compute_unitary_batch = compute_unitary_batch


def merlin_kernel_block(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    n_modes: int,
    depth: int,
    n_photons: int,
    merlin_noise: tuple[tuple[str, float], ...] = (),
) -> torch.Tensor:
    """MerLin fidelity kernel between two blocks of network outputs.

    Parameters
    ----------
    left, right : torch.Tensor
        Network outputs in [0, 1], shapes ``(a, d)`` and ``(b, d)``.
    n_modes, depth, n_photons : int
        Mesh size, layers and photons.
    merlin_noise : tuple of (str, float)
        Sorted Perceval ``NoiseModel`` fields. Default value is ``()``.

    Returns
    -------
    torch.Tensor
        Shape ``(a, b)``; entry ``(i, j)`` is ``K(x_i, x_j)`` (differentiable with
        respect to both inputs).
    """
    kernel = fidelity_kernel(
        n_modes, depth, n_photons, left.dtype, str(left.device), merlin_noise
    )
    return kernel(
        circuit_phases(left, n_modes, depth), circuit_phases(right, n_modes, depth)
    )


__all__ = [
    "MERLIN_NOISE_FIELDS",
    "circuit_phases",
    "fidelity_kernel",
    "inverse_mesh_circuit",
    "inverse_mesh_layout",
    "merlin_kernel_block",
    "noise_model",
]
