"""MerLin photonic adaptation of the paper's VQC and its quantum natural gradient.

This is an ADAPTATION, not the paper's circuit. The scientific role preserved is
the one FQNGD relies on: a parametrised quantum state ``|psi(theta, x)>`` whose
parameters are trained by (federated) natural gradient on the Fubini-Study
metric (paper Eqs. 6-10). The gate model's ``RX/RY/RZ`` layers and tensor-product
encoding are replaced by a linear-optical interferometer:

``entangling mesh -> angle encoding (one phase per mode, scale pi*x) -> entangling mesh``

acting on ``n_photons`` photons in ``n_modes`` modes, measured in the UNBUNCHED
computation space (threshold detection).

Conventions
-----------
* ``theta`` is the flat vector of all trainable mesh phases, shape ``(P,)``.
* Class probabilities: the ``C(n_modes, n_photons)`` outcome probabilities are
  folded into ``num_classes`` equal contiguous groups of the lexicographic
  ordering (MerLin ``LexGrouping``); logits are ``readout_scale * group_probability``.
* The metric is the exact, FULL ``P x P`` quantum geometric tensor of the output
  state (real part), averaged over the batch. A phase mesh has no natural
  block-diagonal structure, unlike the paper's per-layer rotation families, so
  the block-diagonal approximation of the paper is not used here.
"""

from __future__ import annotations

import math

import merlin as ml
import torch
from torch.func import jacfwd


def merlin_version() -> str:
    """MerLin version string for reports."""
    return f"merlin {ml.__version__}"


class MerlinVQC:
    """Photonic VQC with an exact quantum geometric tensor.

    Parameters
    ----------
    n_modes : int
        Optical modes; also the number of input features (one phase per mode).
    n_photons : int
        Photons injected, at least 2 for a scientific adaptation.
    num_classes : int
        Number of classes; must divide ``C(n_modes, n_photons)``.
    readout_scale : float
        Factor from group probability to cross-entropy logit.
    dtype : torch.dtype
        Real dtype (``float32`` or ``float64``).
    device : str
        Torch device string.
    encoding_scale : float
        Multiplier of the angle encoding. Default value is ``pi``.
    metric_batch_size : int | None
        Samples drawn (without replacement, seeded) from each client batch to
        estimate the metric; ``None`` uses the whole batch. The metric is the
        cost driver of the forward-mode Jacobian. Default value is None.
    metric_seed : int
        Seed of the subsampling generator. Default value is 0.
    """

    def __init__(
        self,
        n_modes: int,
        n_photons: int,
        num_classes: int,
        readout_scale: float,
        dtype: torch.dtype,
        device: str,
        encoding_scale: float = math.pi,
        metric_batch_size: int | None = None,
        metric_seed: int = 0,
    ) -> None:
        if n_photons < 2:
            raise ValueError("A MerLin adaptation needs at least two photons")
        self.n_modes, self.n_photons = n_modes, n_photons
        self.num_classes, self.readout_scale = num_classes, readout_scale
        self.real_dtype, self.device = dtype, device
        builder = ml.CircuitBuilder(n_modes=n_modes)
        builder.add_entangling_layer()
        builder.add_angle_encoding(scale=encoding_scale)
        builder.add_entangling_layer()
        # Deterministic input state spreading photons over the modes (cookbook 0.5).
        spacing = n_modes / n_photons
        positions = sorted({int(i * spacing) for i in range(n_photons)})
        if len(positions) != n_photons:
            raise ValueError("Cannot spread the photons over distinct modes")
        self.input_state = [1 if mode in positions else 0 for mode in range(n_modes)]
        self.layer = ml.QuantumLayer(
            input_size=n_modes,
            builder=builder,
            input_state=self.input_state,
            n_photons=n_photons,
            measurement_strategy=ml.MeasurementStrategy.amplitudes(
                computation_space=ml.ComputationSpace.UNBUNCHED
            ),
            dtype=dtype,
            device=device,
        )
        if len(self.layer.thetas) != 1:
            raise RuntimeError("Expected one trainable parameter tensor in the mesh")
        self.num_parameters = int(self.layer.thetas[0].numel())
        self.output_size = int(self.layer.output_size)
        if self.output_size % num_classes != 0:
            raise ValueError(
                f"output_size {self.output_size} is not divisible by {num_classes} classes"
            )
        self.group_size = self.output_size // num_classes
        self.metric_circuits_per_step = None  # exact simulator QGT; no hardware count
        self.metric_batch_size = metric_batch_size
        self._metric_generator = torch.Generator().manual_seed(metric_seed)

    def hardware_report(self) -> dict:
        """Hardware-aware fields required to report a MerLin result (Phase 4)."""
        return {
            "computation_space": "UNBUNCHED",
            "detector_model": "threshold (UNBUNCHED outcomes)",
            "photon_number": self.n_photons,
            "number_of_modes": self.n_modes,
            "input_state": self.input_state,
            "encoding": "angle encoding, one phase per mode, scale pi (feature x in [0,1])",
            "measurement_strategy": "MeasurementStrategy.amplitudes(UNBUNCHED); probabilities |amp|^2 "
            "folded into class groups (contiguous lexicographic blocks)",
            "postselection": "none",
            "simulator_or_qpu": f"MerLin analytic CPU simulator ({merlin_version()})",
            "shot_count": "n/a (analytic probabilities, shots=0)",
            "gradients": "exact (autograd through the simulator); metric: exact QGT via forward-mode Jacobian",
            "trainable_parameters": self.num_parameters,
        }

    def initial_parameters(
        self, kind: str, scale: float, generator: torch.Generator
    ) -> torch.Tensor:
        """Draw the initial mesh phases (same ``kind`` names as the gate model)."""
        shape = (self.num_parameters,)
        if kind == "uniform_2pi":
            theta = torch.rand(shape, generator=generator, dtype=torch.float64) * (
                2 * math.pi
            )
        elif kind == "normal":
            theta = torch.randn(shape, generator=generator, dtype=torch.float64) * scale
        else:
            raise ValueError(f"Unknown model.init '{kind}'")
        return theta.to(device=self.device, dtype=self.real_dtype)

    def _amplitudes(self, theta: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        # MerLin reads its trainable phases from the plain list ``layer.thetas``;
        # substituting ``theta`` keeps the whole map differentiable in ``theta``.
        self.layer.thetas[0] = theta
        return self.layer(features.to(self.real_dtype))

    def forward(
        self, theta: torch.Tensor, features: torch.Tensor, record_states: bool = False
    ):
        """Logits ``(N, num_classes)`` and, when requested, the metric context.

        Returns
        -------
        tuple
            ``(logits, context)``; ``context`` is ``(theta, features)`` when
            ``record_states`` else ``None``. The metric is recomputed from it.
        """
        amplitudes = self._amplitudes(theta, features)
        probabilities = amplitudes.abs().pow(2)
        grouped = probabilities.reshape(-1, self.num_classes, self.group_size).sum(-1)
        logits = self.readout_scale * grouped
        return logits, ((theta.detach(), features) if record_states else None)

    def metric_blocks(self, context, metric_scale: float) -> torch.Tensor:
        """Batch-averaged exact quantum geometric tensor, shape ``(P, P)``.

        ``g_ij = Re[<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>]``.
        """
        theta, features = context
        if (
            self.metric_batch_size is not None
            and features.shape[0] > self.metric_batch_size
        ):
            chosen = torch.randperm(
                features.shape[0], generator=self._metric_generator
            )[: self.metric_batch_size]
            features = features[chosen.to(features.device)]
        features = features.to(self.real_dtype)

        def real_state(parameter: torch.Tensor) -> torch.Tensor:
            return torch.view_as_real(self._amplitudes(parameter, features))

        with torch.no_grad():
            state = real_state(theta)
            jacobian = jacfwd(real_state)(theta)  # (N, K, 2, P)
        count = state.shape[0]
        psi_real, psi_imag = state[..., 0], state[..., 1]  # (N, K)
        d_real, d_imag = jacobian[:, :, 0, :], jacobian[:, :, 1, :]  # (N, K, P)
        parameters = d_real.shape[-1]
        # Re<d_i psi|d_j psi> summed over samples and outcomes as one real matmul.
        flat_real = d_real.reshape(-1, parameters)
        flat_imag = d_imag.reshape(-1, parameters)
        overlap = flat_real.T @ flat_real + flat_imag.T @ flat_imag
        # <psi|d_j psi> per sample, then Re[conj(p_i) p_j] = pr_i pr_j + pi_i pi_j.
        projection_real = torch.einsum("nk,nkj->nj", psi_real, d_real) + torch.einsum(
            "nk,nkj->nj", psi_imag, d_imag
        )
        projection_imag = torch.einsum("nk,nkj->nj", psi_real, d_imag) - torch.einsum(
            "nk,nkj->nj", psi_imag, d_real
        )
        correction = (
            projection_real.T @ projection_real + projection_imag.T @ projection_imag
        )
        return metric_scale * (overlap - correction) / count

    def natural_gradient(
        self, gradient: torch.Tensor, metric: torch.Tensor, damping: float
    ) -> torch.Tensor:
        """Solve ``(g + damping I) v = gradient``."""
        identity = torch.eye(metric.shape[0], dtype=metric.dtype, device=metric.device)
        return torch.linalg.solve(metric + damping * identity, gradient)
