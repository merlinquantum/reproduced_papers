"""Photonic block-unitary adapter in MerLin (Phase 4 adaptation, not the paper's method).

MerLin adaptation of the Cayley Unitary Adapter (CUA, paper eq. 5). The paper
amplitude-encodes each 4-dim activation slice into 2 qubits, applies a learned
4 x 4 orthogonal Cayley matrix and rebuilds the slice from the measured
probabilities as ``y_k = sqrt(p_k) sgn(x_k) ||x||``. Its case for quantum
hardware is a scaling argument: a circuit gives a compressed parameterisation
of a large unitary (paper, "Quantum scaling argument").

The photonic counterpart used here keeps the adapter role and the readout and
replaces the block family:

* a block of ``d = C(m + n - 1, n)`` activations is amplitude-encoded into
  ``n`` photons in ``m`` modes, one amplitude per Fock basis state (ideal state
  preparation is assumed, see LOG.md "Phase 4 Adaptation Plan");
* a trainable ``m``-mode MZI mesh (``CircuitBuilder.add_entangling_layer``,
  ``m (m - 1)`` phases) acts on it; multi-photon interference turns these
  phases into a unitary on the ``d``-dim Fock space;
* photon-number-resolving detection (``ComputationSpace.FOCK``) gives all ``d``
  outcome probabilities, which sum to one, so the readout is norm-preserving;
* the eq.-5 readout restores sign and norm.

All mesh phases equal to pi give the identity map, so the adapter starts as the
frozen backbone, like the paper's ``K = 0`` initialisation.

The layout is explicit: ``adapter.photonic_blocks`` lists groups
``{"n_photons", "n_modes", "count"}`` whose Fock dimensions must add up to the
projection's input dimension exactly (no padding, no hidden repair).

Evaluation rows (``evaluation.photonic_variants``) can add interferometer phase
imprecision (Perceval ``NoiseModel(phase_imprecision=...)``) and finite-shot
photon counting (a multinomial over the Fock outcomes, drawn with the exact
binomial-chain sampler of ``lib/adapters.py`` from MerLin's probabilities);
both are evaluation-only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import merlin as ml
import perceval as pcvl
import torch
from torch import nn

from .adapters import sample_shot_histogram

# Every phase of MerLin's MZI mesh set to pi gives the identity unitary
# (checked in tests/test_photonic_adapter_merlin.py).
IDENTITY_PHASE = math.pi


@dataclass(frozen=True)
class PhotonicBlockSpec:
    """One group of identical photonic blocks.

    Attributes
    ----------
    n_photons : int
        Photons per block (>= 2 for a photonic result; 1 only in ablations).
    n_modes : int
        Modes of the block's interferometer.
    count : int
        Number of consecutive blocks with this shape.
    """

    n_photons: int
    n_modes: int
    count: int

    @property
    def dim(self) -> int:
        """Fock-space dimension ``C(m + n - 1, n)`` = activations per block."""
        return math.comb(self.n_modes + self.n_photons - 1, self.n_photons)


@dataclass(frozen=True)
class PhotonicEvaluation:
    """Evaluation-time photonic settings.

    Attributes
    ----------
    shots : int
        Photon-detection samples per block and token; 0 = exact probabilities.
    phase_imprecision : float
        Standard deviation (rad) of the Perceval phase-imprecision noise on
        every phase shifter; 0 = ideal interferometer.
    """

    shots: int
    phase_imprecision: float


def parse_block_specs(groups: list[dict]) -> list[PhotonicBlockSpec]:
    """Convert ``adapter.photonic_blocks`` entries into block specs.

    Parameters
    ----------
    groups : list of dict
        Entries with integer ``n_photons``, ``n_modes`` and ``count``.

    Returns
    -------
    list of PhotonicBlockSpec
        One spec per group, in order.

    Raises
    ------
    ValueError
        If a group is empty or has fewer than 2 modes or 1 photon.
    """
    specs = []
    for group in groups:
        spec = PhotonicBlockSpec(
            n_photons=int(group["n_photons"]),
            n_modes=int(group["n_modes"]),
            count=int(group["count"]),
        )
        if spec.count < 1 or spec.n_modes < 2 or spec.n_photons < 1:
            raise ValueError(f"invalid photonic block group {group!r}")
        specs.append(spec)
    if not specs:
        raise ValueError("adapter.photonic_blocks must list at least one group")
    return specs


def _block_layer(
    spec: PhotonicBlockSpec, dtype: torch.dtype, noise: pcvl.NoiseModel | None
) -> ml.QuantumLayer:
    builder = ml.CircuitBuilder(n_modes=spec.n_modes)
    builder.add_entangling_layer()
    return ml.QuantumLayer(
        builder=builder,
        n_photons=spec.n_photons,
        dtype=dtype,
        noise=noise,
        measurement_strategy=ml.MeasurementStrategy.probs(
            computation_space=ml.ComputationSpace.FOCK
        ),
    )


class PhotonicBlockDiagonal(nn.Module):
    """Block-diagonal photonic unitary with the eq.-5 sign readout.

    Parameters
    ----------
    dim : int
        Input dimension of the target projection.
    block_specs : list of PhotonicBlockSpec
        Block layout; the block dimensions must add up to ``dim``.
    readout : str
        Must be ``"sign"`` (eq. 5); the photonic readout only measures
        probabilities.
    param_dtype : torch.dtype
        Real dtype of the mesh phases (float64 gives complex128 amplitudes).

    Raises
    ------
    ValueError
        If the layout does not cover ``dim`` exactly or the readout is not
        ``"sign"``.
    """

    def __init__(
        self,
        dim: int,
        block_specs: list[PhotonicBlockSpec],
        readout: str,
        param_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if readout != "sign":
            raise ValueError(
                f"the photonic adapter supports readout 'sign' only, got {readout!r}"
            )
        block_dims = [spec.dim for spec in block_specs for _ in range(spec.count)]
        if sum(block_dims) != dim:
            raise ValueError(
                f"photonic blocks cover {sum(block_dims)} dims, the projection has {dim}"
            )
        self.dim = dim
        self.param_dtype = param_dtype
        self.block_specs = list(block_specs)
        self.block_dims = block_dims
        self.layers = nn.ModuleList(
            _block_layer(spec, param_dtype, None)
            for spec in block_specs
            for _ in range(spec.count)
        )
        for layer, expected in zip(self.layers, block_dims, strict=True):
            if layer.output_size != expected:
                raise ValueError(
                    f"MerLin layer has {layer.output_size} outcomes, expected {expected}"
                )
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.fill_(IDENTITY_PHASE)
        self.evaluation: PhotonicEvaluation | None = None
        self._noisy_layers: list[ml.QuantumLayer] | None = None
        self.shot_generators: list[torch.Generator] | None = None

    def set_evaluation(self, evaluation: PhotonicEvaluation | None) -> None:
        """Switch the evaluation-time noise / sampling settings.

        Parameters
        ----------
        evaluation : PhotonicEvaluation or None
            Settings to apply, or None for exact noiseless probabilities.
        """
        self.evaluation = evaluation
        self._noisy_layers = None
        if evaluation is None or evaluation.phase_imprecision <= 0:
            return
        noise = pcvl.NoiseModel(phase_imprecision=evaluation.phase_imprecision)
        device = next(self.parameters()).device
        noisy_layers = []
        index = 0
        for spec in self.block_specs:
            for _ in range(spec.count):
                noisy = _block_layer(spec, self.param_dtype, noise).to(device)
                trained = self.layers[index].state_dict()
                missing, unexpected = noisy.load_state_dict(trained, strict=False)
                if unexpected or any(key in trained for key in missing):
                    raise RuntimeError(
                        f"could not copy block {index} phases into its noisy twin"
                    )
                noisy.eval()
                noisy_layers.append(noisy)
                index += 1
        self._noisy_layers = noisy_layers

    def block_probabilities(self, amplitudes: list[torch.Tensor]) -> list[torch.Tensor]:
        """Outcome probabilities of every block for normalised amplitudes.

        Parameters
        ----------
        amplitudes : list of torch.Tensor
            Per block, real unit-norm amplitudes ``(tokens, block_dim)``.

        Returns
        -------
        list of torch.Tensor
            Per block, probabilities ``(tokens, block_dim)`` in the same Fock
            basis order as the input amplitudes.
        """
        complex_dtype = (
            torch.complex128 if self.param_dtype == torch.float64 else torch.complex64
        )
        layers = self._noisy_layers if self._noisy_layers is not None else self.layers
        shots = self.evaluation.shots if self.evaluation is not None else 0
        outputs = []
        for index, (layer, block) in enumerate(zip(layers, amplitudes, strict=True)):
            probabilities = layer(block.to(complex_dtype))
            if shots > 0:
                # PNR photon counting = a multinomial over the Fock outcomes.
                # The exact binomial-chain sampler replaces QuantumLayer(shots=)
                # (same statistics, about 6,000x faster; LOG.md Phase 4 amendment).
                counts = sample_shot_histogram(
                    probabilities.clamp_min(0.0),
                    shots,
                    self.shot_generators[index] if self.shot_generators else None,
                )
                probabilities = counts / shots
            outputs.append(probabilities)
        return outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(self.param_dtype)
        flat = x.reshape(-1, self.dim)
        slices = torch.split(flat, self.block_dims, dim=-1)
        norms = [block.norm(dim=-1, keepdim=True) for block in slices]
        # An all-zero slice has no state to prepare; any normalised state works
        # because its output is multiplied by ||x_n|| = 0.
        amplitudes = [
            torch.where(
                norm > 0,
                block / norm.clamp_min(1e-30),
                torch.full_like(block, 1.0 / math.sqrt(block.shape[-1])),
            )
            for block, norm in zip(slices, norms, strict=True)
        ]
        if self.evaluation is not None:
            with torch.no_grad():
                probabilities = self.block_probabilities(amplitudes)
        else:
            probabilities = self.block_probabilities(amplitudes)
        magnitudes = [
            # The paper clips probabilities to [1e-12, 1] before the square root.
            p.to(self.param_dtype).clamp(1e-12, 1.0).sqrt() * norm
            for p, norm in zip(probabilities, norms, strict=True)
        ]
        out = torch.cat(magnitudes, dim=-1) * torch.sign(flat)
        return out.reshape(x.shape).to(input_dtype)


def set_photonic_evaluation(
    model: nn.Module, evaluation: PhotonicEvaluation | None, seed: int
) -> int:
    """Apply photonic evaluation settings to every photonic adapter in ``model``.

    Parameters
    ----------
    model : torch.nn.Module
        Model with :class:`PhotonicBlockDiagonal` transforms.
    evaluation : PhotonicEvaluation or None
        Settings, or None to restore exact noiseless probabilities.
    seed : int
        Seed of the global torch RNG used by MerLin's sampling and phase noise.

    Returns
    -------
    int
        Number of photonic transforms updated.
    """
    transforms = [m for m in model.modules() if isinstance(m, PhotonicBlockDiagonal)]
    if evaluation is not None:
        # MerLin's phase-imprecision draws use the global torch RNG.
        torch.manual_seed(seed)
    block_offset = 0
    for transform in transforms:
        transform.set_evaluation(evaluation)
        if evaluation is None or evaluation.shots <= 0:
            transform.shot_generators = None
        else:
            device = next(transform.parameters()).device
            transform.shot_generators = [
                torch.Generator(device=device).manual_seed(seed + block_offset + index)
                for index in range(len(transform.layers))
            ]
        block_offset += len(transform.layers)
    return len(transforms)
