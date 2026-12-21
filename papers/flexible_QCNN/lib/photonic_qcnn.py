"""Photonic QCNN (MerLin adaptation, Phase 4) for the flexible-stride QCNN study.

This is an *adaptation*, not part of the reproduction of arXiv 2412.00645. It
reimplements, against the installed MerLin API, the photonic QCNN layers of
the user-supplied photonic QCNN code (the arXiv 2504.20989 layer family:
one-hot amplitude encoding, MZI convolution, pooling by measurement and
re-injection, dense interferometer). See LOG.md, "Phase 4 Adaptation Plan".

State convention (two photons, density-matrix simulation). A ``d x d`` image
``x`` with unit Frobenius norm is encoded as

    |psi> = sum_{i,j} x[i, j] |e_i>_X |e_j>_Y,

one photon in the ``d``-mode X register (image row ``i``) and one in the
``d``-mode Y register (image column ``j``); ``|e_i>`` puts the photon in mode
``i``. The density matrix ``rho = |psi><psi|`` is indexed by ``i * d + j``.
Convolution and pooling act on each register separately, so this one-photon-
per-register basis is closed under them. The dense stage applies one
interferometer to all ``2 d'`` modes, where the two photons interfere; its
output basis is the two-photon collision-free (``UNBUNCHED``) Fock basis,
which models threshold detectors with postselection on two clicks.
"""

from __future__ import annotations

import math

import torch
from merlin import CircuitConverter, ComputationSpace
from merlin import build_slos_distribution_computegraph as build_slos_graph
from perceval import P
from perceval.components import BS, PS, Circuit, GenericInterferometer
from torch import Tensor, nn

# MerLin converts Perceval circuits to unitaries in this complex dtype; all
# photonic tensors in this module use it (float32 real parts).
COMPLEX_DTYPE = torch.complex64
REAL_DTYPE = torch.float32


def _mzi(param_offset: int):
    """Return the MZI cell factory used by every generic interferometer.

    Cell ``idx`` is PS(phi_{2 idx + offset}) - BS - PS(phi_{2 idx + 1 + offset}) - BS,
    the same cell as the source photonic QCNN code.
    """

    def build(idx: int) -> Circuit:
        return (
            Circuit(2)
            // PS(P(f"phi{2 * idx + param_offset}"))
            // BS()
            // PS(P(f"phi{2 * idx + 1 + param_offset}"))
            // BS()
        )

    return build


def _converter(circuit: Circuit) -> CircuitConverter:
    # In MerLin >= 0.5 the third positional argument is memristive metadata, so
    # the dtype must be passed by keyword.
    return CircuitConverter(circuit, ["phi"], dtype=COMPLEX_DTYPE)


def generic_interferometer_parameter_count(modes: int) -> int:
    """Phases in a rectangular generic interferometer of MZI cells: m (m - 1)."""
    return modes * (modes - 1)


class OneHotEncoder(nn.Module):
    """Amplitude-encode square images as two-photon one-hot density matrices.

    Input ``(batch, 1, d, d)`` or ``(batch, d, d)`` real images; output
    ``(batch, d**2, d**2)`` complex density matrices. Images are divided by
    their Frobenius norm here, so an amplitude-normalised input is unchanged.
    """

    def forward(self, images: Tensor) -> Tensor:
        if images.dim() == 4:
            if images.shape[1] != 1:
                raise ValueError(
                    f"Expected one channel, got shape {tuple(images.shape)}"
                )
            images = images[:, 0]
        if images.dim() != 3 or images.shape[1] != images.shape[2]:
            raise ValueError(f"Expected square images, got shape {tuple(images.shape)}")
        flat = images.reshape(images.shape[0], -1).to(REAL_DTYPE)
        norms = flat.norm(dim=1, keepdim=True)
        if torch.any(norms <= 0):
            raise ValueError("An all-zero image cannot be amplitude-encoded.")
        amplitudes = (flat / norms).to(COMPLEX_DTYPE)
        return amplitudes.unsqueeze(2) @ amplitudes.conj().unsqueeze(1)


class QConv2d(nn.Module):
    """MZI convolution: a k-mode filter slid across each register at a stride.

    One generic interferometer of ``kernel_size`` modes is placed at mode
    offsets ``0, stride, 2 stride, ...`` of each register. All windows of a
    register reuse the same Perceval parameters, so the filter weights are
    shared across positions, as in a classical convolution. The X and Y
    registers have separate filters. The register size is unchanged (the
    layer is a unitary ``U_X (x) U_Y``).

    Parameters
    ----------
    image_side : int
        Register size d (image side).
    kernel_size : int
        Modes spanned by the filter interferometer.
    stride : int
        Mode offset between consecutive filter windows.
    """

    def __init__(self, image_side: int, kernel_size: int, stride: int):
        super().__init__()
        if not 2 <= kernel_size <= image_side:
            raise ValueError(
                f"kernel_size must be in [2, {image_side}], got {kernel_size}"
            )
        if not 1 <= stride <= image_side:
            raise ValueError(f"stride must be in [1, {image_side}], got {stride}")
        self.image_side = image_side
        self.kernel_size = kernel_size
        self.stride = stride
        n_windows = (image_side - kernel_size) // stride + 1
        graphs = []
        offset = 0
        for name in ("x", "y"):
            window = GenericInterferometer(kernel_size, _mzi(offset))
            offset += len(window.get_parameters())
            register = Circuit(image_side, name=f"Conv {name.upper()}")
            for position in range(n_windows):
                register.add(stride * position, window)
            graphs.append(_converter(register))
        self._graph_x, self._graph_y = graphs
        n_params = generic_interferometer_parameter_count(kernel_size)
        self.phi_x = nn.Parameter(2 * math.pi * torch.rand(n_params))
        self.phi_y = nn.Parameter(2 * math.pi * torch.rand(n_params))

    def unitary(self) -> Tensor:
        """The ``d**2 x d**2`` unitary ``U_X (x) U_Y`` in the ``i * d + j`` basis."""
        u_x = self._graph_x.to_tensor(self.phi_x)
        u_y = self._graph_y.to_tensor(self.phi_y)
        return torch.kron(u_x, u_y)

    def forward(self, rho: Tensor) -> Tensor:
        u = self.unitary().to(rho.device)
        return u @ rho @ u.conj().T


class QPooling(nn.Module):
    """Pool each register by ``kernel_size`` through measurement and re-injection.

    Within every window of ``k`` modes, modes ``1..k-1`` are measured and a
    detected photon is re-injected into the window's first mode, which becomes
    mode ``i // k`` of the reduced register. A density-matrix element survives
    only when the measured modes agree on both sides (``i == m`` unless the
    photon sits on a window's first mode) and the two sides fall in the same
    window position (``i % k == m % k``); surviving elements are summed into
    the reduced indices. This is the source code's pooling map, written for a
    single channel. The trace is preserved.

    Parameters
    ----------
    image_side : int
        Register size d before pooling; must be divisible by ``kernel_size``.
    kernel_size : int
        Window size k; the pooling stride equals k.
    """

    def __init__(self, image_side: int, kernel_size: int):
        super().__init__()
        if kernel_size < 2 or image_side % kernel_size:
            raise ValueError(
                f"image_side {image_side} must be divisible by kernel_size {kernel_size} >= 2"
            )
        d, k = image_side, kernel_size
        self.image_side, self.kernel_size = d, k
        self.output_side = d // k
        index = torch.arange(d * d)
        row, col = index // d, index % d
        i, m = torch.meshgrid(row, row, indexing="ij")
        j, n = torch.meshgrid(col, col, indexing="ij")
        same_position = (i % k == m % k) & (j % k == n % k)
        x_agrees = (i % k == 0) | (i == m)
        y_agrees = (j % k == 0) | (j == n)
        mask = same_position & x_agrees & y_agrees
        rows, cols = torch.nonzero(mask, as_tuple=True)
        new_d = d // k
        self.register_buffer("_rows", rows, persistent=False)
        self.register_buffer("_cols", cols, persistent=False)
        self.register_buffer(
            "_new_rows", (i[mask] // k) * new_d + j[mask] // k, persistent=False
        )
        self.register_buffer(
            "_new_cols", (m[mask] // k) * new_d + n[mask] // k, persistent=False
        )

    def forward(self, rho: Tensor) -> Tensor:
        batch = rho.shape[0]
        new_dim = self.output_side**2
        values = rho[:, self._rows, self._cols]
        pooled = torch.zeros(
            batch, new_dim, new_dim, dtype=rho.dtype, device=rho.device
        )
        flat_index = self._new_rows * new_dim + self._new_cols
        pooled.view(batch, -1).index_add_(1, flat_index, values)
        return pooled


class QDense(nn.Module):
    """Universal interferometer on all ``2 d`` modes, read out without bunching.

    The two photons enter as ``|e_i>_X |e_j>_Y`` (X register on modes
    ``0..d-1``, Y on ``d..2d-1``). SLOS gives, for each input basis state, the
    amplitudes over the collision-free two-photon outputs
    (``ComputationSpace.UNBUNCHED``). Stacking them gives the map ``A`` and the
    output (unnormalised) density matrix ``A rho A^dagger``; its trace is the
    probability that the two photons exit in distinct modes.

    Parameters
    ----------
    image_side : int
        Register size d entering the dense stage.
    """

    def __init__(self, image_side: int):
        super().__init__()
        d = image_side
        self.image_side = d
        self.modes = 2 * d
        circuit = Circuit(self.modes)
        circuit.add(0, GenericInterferometer(self.modes, _mzi(0)))
        self._graph = _converter(circuit)
        self._slos = build_slos_graph(
            m=self.modes,
            n_photons=2,
            computation_space=ComputationSpace.UNBUNCHED,
            dtype=REAL_DTYPE,
        )
        self.input_states = [
            tuple(int(mode == row) for mode in range(d))
            + tuple(int(mode == col) for mode in range(d))
            for row in range(d)
            for col in range(d)
        ]
        self.output_size = math.comb(self.modes, 2)
        self.phi = nn.Parameter(
            2 * math.pi * torch.rand(generic_interferometer_parameter_count(self.modes))
        )

    def transfer_matrix(self) -> Tensor:
        """``(n_outputs, d**2)`` map from one-hot inputs to unbunched amplitudes."""
        unitary = self._graph.to_tensor(self.phi)
        columns = [
            self._slos.compute(unitary, state)[1][0] for state in self.input_states
        ]
        return torch.stack(columns, dim=1)

    def output_keys(self) -> list[tuple[int, ...]]:
        """Fock occupation tuple of every output index, in MerLin's order."""
        unitary = self._graph.to_tensor(self.phi.detach())
        keys, _ = self._slos.compute(unitary, self.input_states[0])
        return [tuple(int(v) for v in key) for key in keys]

    def forward(self, rho: Tensor) -> Tensor:
        transfer = self.transfer_matrix().to(rho.device)
        return transfer @ rho @ transfer.conj().T


class PhotonicQCNN(nn.Module):
    """Encoder -> QConv2d -> QPooling -> QDense -> postselected readout.

    The class score is the probability of the first ``num_classes`` dense
    outcomes (MerLin's lexicographic key order), renormalised over those
    outcomes; ``forward`` returns their logarithms, usable as logits with
    ``torch.nn.functional.cross_entropy``. This follows the source code's
    readout, which scores class ``c`` by the probability of outcome ``c``.

    Parameters
    ----------
    image_side : int
        Input image side d (the X and Y registers have d modes each).
    kernel_size : int
        Convolution filter size in modes.
    conv_stride : int
        Convolution stride in modes.
    pool_size : int
        Pooling window (and stride).
    num_classes : int
        Number of classes; must not exceed the dense output size.
    """

    def __init__(
        self,
        image_side: int,
        kernel_size: int,
        conv_stride: int,
        pool_size: int,
        num_classes: int,
    ):
        super().__init__()
        self.encoder = OneHotEncoder()
        self.conv = QConv2d(image_side, kernel_size, conv_stride)
        self.pool = QPooling(image_side, pool_size)
        self.dense = QDense(self.pool.output_side)
        if num_classes > self.dense.output_size:
            raise ValueError(
                f"num_classes {num_classes} exceeds the {self.dense.output_size} "
                "dense outcomes"
            )
        self.num_classes = num_classes
        # Mean two-click acceptance probability of the last forward batch.
        self.last_acceptance: float | None = None

    def output_probabilities(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(postselected outcome probabilities, acceptance)`` per image."""
        rho = self.dense(self.pool(self.conv(self.encoder(images))))
        diagonal = torch.diagonal(rho, dim1=1, dim2=2).real.clamp_min(0.0)
        acceptance = diagonal.sum(dim=1)
        return diagonal / acceptance.unsqueeze(1), acceptance

    def forward(self, images: Tensor) -> Tensor:
        probabilities, acceptance = self.output_probabilities(images)
        self.last_acceptance = float(acceptance.mean().detach())
        class_probabilities = probabilities[:, : self.num_classes]
        class_probabilities = class_probabilities / class_probabilities.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-30)
        return class_probabilities.clamp_min(1e-30).log()

    def resources(self) -> dict:
        """Photonic resources of this model, for the hardware-aware report."""
        d = self.conv.image_side
        return {
            "photons": 2,
            "input_modes": 2 * d,
            "dense_modes": self.dense.modes,
            "dense_outcomes": self.dense.output_size,
            "conv_parameters": 2
            * generic_interferometer_parameter_count(self.conv.kernel_size),
            "dense_parameters": generic_interferometer_parameter_count(
                self.dense.modes
            ),
        }


def photonic_parameter_count(image_side: int, kernel_size: int, pool_size: int) -> int:
    """Trainable phases of ``PhotonicQCNN``: 2 k (k - 1) + m (m - 1), m = 2 d / p."""
    dense_modes = 2 * (image_side // pool_size)
    return 2 * generic_interferometer_parameter_count(
        kernel_size
    ) + generic_interferometer_parameter_count(dense_modes)
