"""Qubit quantum-sensor models for static signals (paper Sec. III, App. B).

Port of the authors' ``NQS_MQ_QSP_Model`` (``QubitSensorsStatic/auxQutipModels.py``,
Zenodo 10.5281/zenodo.15692099, CC-BY-4.0). Without entanglers
(``ent_gates=False``, ``ent_prep=False``, the setting frozen in
``clusterTrainMQQSP.py``) the qubits evolve independently. The Fig. 3 "2-qubit
QNN" QCS uses ``ent_gates=True`` and ``ent_prep=True`` (notebook
``QCSA_Qubits_Static_Zenodo.ipynb``, cell 29): see "Entangling unitaries" below.

Circuit per qubit ``q`` (paper Eq. 1, written in the authors' Hadamard frame)::

    |0> -> H -> prod_{l=1..L} [ Rz(theta[l,q]) . S(u_{q mod d} + zeta[l,q]) ] -> Rz(theta[L,q]) -> H

with ``H = exp(-i pi/2 (sz + sx)/sqrt(2))``, ``Rz(t) = exp(-i t sz / 2)`` and the
sensing/QSP gate ``S(a) = cos(a) I + i sin(a) sx = exp(+i a sx)``. The sensed phase
``u`` therefore enters as a rotation angle ``2u`` in every one of the ``L`` sensing
periods. The intermediate ``Rz`` is applied in every layer when ``apply_int_z`` is
true (authors' default) and only before the first sensing gate otherwise.

Without entangling gates the ``M`` qubits evolve independently, so the
``2^M`` computational-basis probabilities are the Kronecker product of the
single-qubit marginals. Qubit 0 is the most significant bit, matching QuTiP's
``tensor`` ordering in the authors' code.

Entangling unitaries (``entangling_gates`` / ``entangling_preparation``). The
authors' full-register circuit is::

    |0..0> -> H^M -> [U_prep] -> prod_l ( prod_q Rz(theta[l,q]) S(u_q + zeta[l,q]) ) [U_l]
           -> prod_q Rz(theta[L,q]) -> [U_L] -> H^M

with ``U = exp(-i (C + C^dag)/2)`` and ``C = sum_{n,m} c_nm |n><m|`` over the
computational basis, ``c_nm ~ N(0, 1) + 0.1 i N(0, 1)``. The authors build ``U``
in QuTiP and convert it back with ``torch.tensor(SU.full())``, which detaches it
from autograd, so their entanglers stay at their random initial value and only
``theta`` and ``zeta`` train. ``entangler_trainable = False`` reproduces that;
``True`` trains ``c`` as well (the paper's description of trainable computing
operations).

The conventional Ramsey quantum sensor (QS) is the same circuit with ``L = 1``
and the fixed angles ``theta[0] = pi/2``, ``theta[1] = 3 pi/2`` and a fixed
``zeta``. The authors use two values: ``zeta = -3 pi/8`` for the Fig. 2 QS
(notebook cell 9), which gives the paper's ``P(0) = 1 - sin^2(u - 3 pi/8)``, and
``zeta = 3 pi/4`` in the MLP-trained ``nqs_train=False`` branch of
``trainMQQSPPar`` (used for the 2-qubit tasks), which gives ``P(0) = cos^2(u - pi/4)``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

_HALF_PI_OVER_SQRT2 = math.pi / 2 / math.sqrt(2)


class MultinomialSampler(torch.autograd.Function):
    """Finite-shot readout with a straight-through gradient (authors' sampler).

    Forward: draw ``num_shots`` outcomes from ``probs`` and return empirical
    frequencies. Backward: pass the incoming gradient through unchanged, i.e.
    treat ``d(frequencies)/d(probs)`` as the identity.
    """

    @staticmethod
    def forward(ctx, probs: torch.Tensor, num_shots: int) -> torch.Tensor:  # noqa: D102
        outcomes = torch.multinomial(probs, num_samples=num_shots, replacement=True)
        counts = nn.functional.one_hot(outcomes, probs.shape[-1]).sum(dim=-2)
        return counts.to(probs.dtype) / num_shots

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # noqa: D102
        return grad_output, None


def _hadamard_like(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    # exp(-i a n.sigma) = cos(a) I - i sin(a) n.sigma with a = pi/2, n = (1, 0, 1)/sqrt(2)
    sz = torch.tensor([[1, 0], [0, -1]], dtype=dtype, device=device)
    sx = torch.tensor([[0, 1], [1, 0]], dtype=dtype, device=device)
    return -1j * (sz + sx) / math.sqrt(2)


def _rz(angle: torch.Tensor) -> torch.Tensor:
    """Diagonal of ``exp(-i angle sz / 2)``, shape ``(..., 2)``."""
    phase = torch.exp(-0.5j * angle)
    return torch.stack([phase, phase.conj()], dim=-1)


def _apply_sensing(state: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Apply ``cos(a) I + i sin(a) sx`` to a batch of single-qubit states."""
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    first = cos_a * state[..., 0] + 1j * sin_a * state[..., 1]
    second = 1j * sin_a * state[..., 0] + cos_a * state[..., 1]
    return torch.stack([first, second], dim=-1)


class QSPSensor(nn.Module):
    """Product of single-qubit QSP sensors followed by finite-shot readout and an MLP.

    Parameters
    ----------
    num_qubits : int
        Number of sensor qubits ``M``.
    num_layers : int
        Sensing operations per shot ``L``.
    num_shots : int
        Shots ``S`` per inference; ``N = L * S``.
    input_dim : int
        Dimension ``d`` of the signal; qubit ``q`` senses ``u[:, q mod d]``.
    num_classes : int
        Output classes ``C``.
    trainable_quantum : bool
        Train ``theta`` and ``zeta``. If false, the fixed Ramsey angles are used
        (requires ``num_layers == 1``). Default value is True.
    apply_int_z : bool
        Apply ``Rz(theta[l])`` before every sensing gate. Default value is True.
    hidden_width : int
        Width of the two hidden ReLU layers of the post-processor (authors: 10).
        Default value is 10.
    exact_probabilities : bool
        Return exact probabilities instead of finite-shot frequencies
        (infinite-shot limit). Default value is False.
    generator : numpy.random.Generator | None
        Source of the uniform ``[0, 2 pi)`` initial angles. Default value is None.
    ramsey_zeta : float | None
        Fixed ``zeta`` of the Ramsey QS; required when ``trainable_quantum`` is
        false. Default value is None.
    entangling_gates : bool
        Apply a general ``2^M``-dimensional unitary after every layer and after
        the final ``Rz`` (authors' ``ent_gates``). Default value is False.
    entangling_preparation : bool
        Apply a general unitary after the initial Hadamards (authors'
        ``ent_prep``). Default value is False.
    entangler_trainable : bool
        Train the entangler coefficients. False reproduces the authors' detached
        (fixed random) entanglers. Default value is False.
    """

    def __init__(
        self,
        num_qubits: int,
        num_layers: int,
        num_shots: int,
        input_dim: int,
        num_classes: int,
        trainable_quantum: bool = True,
        apply_int_z: bool = True,
        hidden_width: int = 10,
        exact_probabilities: bool = False,
        generator: np.random.Generator | None = None,
        ramsey_zeta: float | None = None,
        entangling_gates: bool = False,
        entangling_preparation: bool = False,
        entangler_trainable: bool = False,
    ) -> None:
        super().__init__()
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.num_shots = num_shots
        self.input_dim = input_dim
        self.apply_int_z = apply_int_z
        self.exact_probabilities = exact_probabilities

        if trainable_quantum:
            rng = generator if generator is not None else np.random.default_rng()
            theta = 2 * np.pi * rng.random((num_layers + 1, num_qubits))
            zeta = 2 * np.pi * rng.random((num_layers, num_qubits))
            self.theta = nn.Parameter(torch.tensor(theta, dtype=torch.float64))
            self.zeta = nn.Parameter(torch.tensor(zeta, dtype=torch.float64))
        else:
            if num_layers != 1:
                raise ValueError(
                    "The fixed Ramsey sensor is defined for num_layers == 1"
                )
            if ramsey_zeta is None:
                raise ValueError("The fixed Ramsey sensor needs ramsey_zeta")
            theta = np.zeros((2, num_qubits))
            theta[0, :] = np.pi / 2
            theta[1, :] = 3 * np.pi / 2
            zeta = np.full((1, num_qubits), ramsey_zeta)
            self.register_buffer("theta", torch.tensor(theta, dtype=torch.float64))
            self.register_buffer("zeta", torch.tensor(zeta, dtype=torch.float64))

        self.entangling_gates = entangling_gates
        self.entangling_preparation = entangling_preparation
        if entangling_gates or entangling_preparation:
            if not trainable_quantum:
                raise ValueError("Entanglers are defined for the trained QCS only")
            rng = generator if generator is not None else np.random.default_rng()
            dim = 2**num_qubits
            # Drawn after theta/zeta, so the angle initialization does not depend
            # on whether entanglers are used.
            for name, count, enabled in (
                ("entangler_coefficients", num_layers + 1, entangling_gates),
                ("preparation_coefficients", 1, entangling_preparation),
            ):
                if not enabled:
                    continue
                values = rng.standard_normal(
                    (count, dim, dim)
                ) + 0.1j * rng.standard_normal((count, dim, dim))
                tensor = torch.tensor(values, dtype=torch.complex128)
                if entangler_trainable:
                    setattr(self, name, nn.Parameter(tensor))
                else:
                    self.register_buffer(name, tensor)

        self.post_processor = nn.Sequential(
            nn.Linear(2**num_qubits, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, num_classes),
        ).double()

    def qubit_probabilities(self, u: torch.Tensor) -> torch.Tensor:
        """Single-qubit outcome probabilities.

        Parameters
        ----------
        u : torch.Tensor
            Signals of shape ``(batch, input_dim)`` in radians.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, num_qubits, 2)``: ``P(bit = 0), P(bit = 1)`` per qubit.
        """
        if self.entangling_gates or self.entangling_preparation:
            raise ValueError(
                "Single-qubit marginals do not describe an entangled sensor"
            )
        batch = u.shape[0]
        complex_dtype = torch.complex128
        hadamard = _hadamard_like(complex_dtype, u.device)
        state = torch.zeros(
            batch, self.num_qubits, 2, dtype=complex_dtype, device=u.device
        )
        state[..., 0] = 1.0
        state = state @ hadamard.T
        qubit_inputs = u[:, [q % self.input_dim for q in range(self.num_qubits)]]
        for layer in range(self.num_layers):
            if self.apply_int_z or layer == 0:
                state = state * _rz(self.theta[layer])
            state = _apply_sensing(state, qubit_inputs + self.zeta[layer])
        state = state * _rz(self.theta[-1])
        state = state @ hadamard.T
        return state.abs() ** 2

    def _apply_qubit_gate(
        self, state: torch.Tensor, gate: torch.Tensor, qubit: int
    ) -> torch.Tensor:
        """Apply a ``(2, 2)`` or batched ``(B, 2, 2)`` gate to ``qubit`` of ``(B, 2^M)`` states."""
        batch = state.shape[0]
        view = state.reshape(batch, 2**qubit, 2, 2 ** (self.num_qubits - qubit - 1))
        pattern = "ij,bajc->baic" if gate.dim() == 2 else "bij,bajc->baic"
        return torch.einsum(pattern, gate, view).reshape(batch, -1)

    @staticmethod
    def _general_unitaries(coefficients: torch.Tensor) -> torch.Tensor:
        hermitian = (coefficients + coefficients.conj().transpose(-1, -2)) / 2
        return torch.linalg.matrix_exp(-1j * hermitian)

    def _entangled_probabilities(self, u: torch.Tensor) -> torch.Tensor:
        """Full ``2^M`` state-vector simulation with entanglers (module docstring)."""
        batch, dim = u.shape[0], 2**self.num_qubits
        hadamard = _hadamard_like(torch.complex128, u.device)
        state = torch.zeros(batch, dim, dtype=torch.complex128, device=u.device)
        state[:, 0] = 1.0
        for qubit in range(self.num_qubits):
            state = self._apply_qubit_gate(state, hadamard, qubit)
        if self.entangling_preparation:
            state = state @ self._general_unitaries(self.preparation_coefficients)[0].T
        if self.entangling_gates:
            entanglers = self._general_unitaries(self.entangler_coefficients)
        qubit_inputs = u[:, [q % self.input_dim for q in range(self.num_qubits)]]
        for layer in range(self.num_layers):
            for qubit in range(self.num_qubits):
                if self.apply_int_z or layer == 0:
                    state = self._apply_qubit_gate(
                        state, torch.diag(_rz(self.theta[layer, qubit])), qubit
                    )
                angle = qubit_inputs[:, qubit] + self.zeta[layer, qubit]
                cos_a, sin_a = torch.cos(angle), torch.sin(angle)
                sensing = torch.stack(
                    [
                        torch.stack([cos_a, 1j * sin_a], dim=-1),
                        torch.stack([1j * sin_a, cos_a], dim=-1),
                    ],
                    dim=-2,
                ).to(torch.complex128)
                state = self._apply_qubit_gate(state, sensing, qubit)
            if self.entangling_gates:
                state = state @ entanglers[layer].T
        for qubit in range(self.num_qubits):
            state = self._apply_qubit_gate(
                state, torch.diag(_rz(self.theta[-1, qubit])), qubit
            )
        if self.entangling_gates:
            state = state @ entanglers[-1].T
        for qubit in range(self.num_qubits):
            state = self._apply_qubit_gate(state, hadamard, qubit)
        return state.abs() ** 2

    def joint_probabilities(self, u: torch.Tensor) -> torch.Tensor:
        """Probabilities of the ``2^M`` bitstrings, qubit 0 most significant."""
        if self.entangling_gates or self.entangling_preparation:
            return self._entangled_probabilities(u)
        marginals = self.qubit_probabilities(u)
        joint = marginals[:, 0, :]
        for qubit in range(1, self.num_qubits):
            joint = (joint[:, :, None] * marginals[:, qubit, None, :]).reshape(
                u.shape[0], -1
            )
        return joint

    def readout(self, u: torch.Tensor) -> torch.Tensor:
        """Finite-shot frequencies (or exact probabilities) fed to the post-processor."""
        probs = self.joint_probabilities(u)
        if self.exact_probabilities:
            return probs
        return MultinomialSampler.apply(probs, self.num_shots)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Return class logits of shape ``(batch, num_classes)``."""
        return self.post_processor(self.readout(u))


def _hadamard_generator(num_qubits: int) -> torch.Tensor:
    """Hermitian ``G`` with ``exp(-i G) = H^{(x)M}``, the authors' ``get_unitaryPars_Had``."""
    sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
    sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    single = _HALF_PI_OVER_SQRT2 * (sz + sx)
    eye = torch.eye(2, dtype=torch.complex128)
    total = torch.zeros(2**num_qubits, 2**num_qubits, dtype=torch.complex128)
    for qubit in range(num_qubits):
        term = torch.ones(1, 1, dtype=torch.complex128)
        for other in range(num_qubits):
            term = torch.kron(term, single if other == qubit else eye)
        total = total + term
    return total


class GeneralUnitaryQS(nn.Module):
    """Conventional QS with trainable entangling probe and measurement unitaries (``L = 1``).

    Paper Sec. III C / Fig. 3 baseline: ``|0..0> -> U_probe -> sensing -> U_meas ->``
    computational-basis readout, followed by the same MLP as the QCS. The unitaries
    are ``exp(-i (A + A^dagger) / 2)`` with complex ``A`` initialized at the
    generator of ``H^{(x)M}``, as in the authors' ``NQS_GenUnitary_Model``. Unlike
    that model, the matrix exponential is taken inside autograd, so ``A`` is trained.

    The sensing gate on qubit ``q`` is ``exp(-i (f / 2) (u_q + phi_q) sz)``. With the
    paper's convention ``exp(-i u sz)`` the factor is ``f = 2`` (same angle as the QSP
    sensor); the authors' ``NQS_GenUnitary_Model`` uses ``f = 1``.

    Parameters
    ----------
    num_qubits, num_shots, input_dim, num_classes : int
        As in :class:`QSPSensor` (``L = 1``).
    angle_factor : float
        Sensing angle factor ``f``. Default value is 2.0.
    hidden_width : int
        Post-processor width. Default value is 10.
    exact_probabilities : bool
        Infinite-shot readout. Default value is False.
    generator : numpy.random.Generator | None
        Source of the initial phase offsets. Default value is None.
    """

    def __init__(
        self,
        num_qubits: int,
        num_shots: int,
        input_dim: int,
        num_classes: int,
        angle_factor: float = 2.0,
        hidden_width: int = 10,
        exact_probabilities: bool = False,
        generator: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        self.num_qubits = num_qubits
        self.num_layers = 1
        self.num_shots = num_shots
        self.input_dim = input_dim
        self.angle_factor = angle_factor
        self.exact_probabilities = exact_probabilities
        rng = generator if generator is not None else np.random.default_rng()
        hadamard_generator = _hadamard_generator(num_qubits)
        self.probe_generator = nn.Parameter(hadamard_generator.clone())
        self.measurement_generator = nn.Parameter(hadamard_generator.clone())
        self.phase_offset = nn.Parameter(
            torch.tensor(2 * np.pi * rng.random(num_qubits), dtype=torch.float64)
        )
        self.post_processor = nn.Sequential(
            nn.Linear(2**num_qubits, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, num_classes),
        ).double()
        # bit value of qubit q in every basis state, qubit 0 most significant
        indices = torch.arange(2**num_qubits)
        bits = torch.stack(
            [(indices >> (num_qubits - 1 - q)) & 1 for q in range(num_qubits)], dim=1
        )
        self.register_buffer("z_eigenvalues", (1 - 2 * bits).to(torch.float64))

    @staticmethod
    def _unitary(generator_matrix: torch.Tensor) -> torch.Tensor:
        hermitian = (generator_matrix + generator_matrix.conj().T) / 2
        return torch.linalg.matrix_exp(-1j * hermitian)

    def joint_probabilities(self, u: torch.Tensor) -> torch.Tensor:
        """Probabilities of the ``2^M`` bitstrings, qubit 0 most significant."""
        dim = 2**self.num_qubits
        initial = torch.zeros(dim, dtype=torch.complex128, device=u.device)
        initial[0] = 1.0
        probe_state = self._unitary(self.probe_generator) @ initial
        qubit_inputs = u[:, [q % self.input_dim for q in range(self.num_qubits)]]
        # exp(-i (f/2) phi sz) on every qubit is diagonal: phase -(f/2) sum_q z_q phi_q
        phases = (
            -(self.angle_factor / 2)
            * (qubit_inputs + self.phase_offset)
            @ self.z_eigenvalues.T
        )
        sensed = torch.exp(1j * phases) * probe_state
        final = sensed @ self._unitary(self.measurement_generator).T
        return final.abs() ** 2

    def readout(self, u: torch.Tensor) -> torch.Tensor:
        """Finite-shot frequencies (or exact probabilities) fed to the post-processor."""
        probs = self.joint_probabilities(u)
        if self.exact_probabilities:
            return probs
        return MultinomialSampler.apply(probs, self.num_shots)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Return class logits of shape ``(batch, num_classes)``."""
        return self.post_processor(self.readout(u))


def build_sensor(
    model_cfg: dict, input_dim: int, num_classes: int, generator: np.random.Generator
) -> nn.Module:
    """Build a sensor model from the ``model`` config section.

    Parameters
    ----------
    model_cfg : dict
        Keys ``sensor``, ``num_qubits``, ``num_layers``, ``num_shots`` and optional
        ``apply_int_z``, ``hidden_width``, ``exact_probabilities``. ``qcs`` requires
        ``entangling_gates``, ``entangling_preparation`` and ``entangler_trainable``;
        ``qs_general`` requires ``angle_factor``; ``qs_ramsey`` requires
        ``ramsey_zeta``. ``sensor`` is ``"qcs"`` (trained QSP
        sensor), ``"qs_ramsey"`` (fixed Ramsey QS, ``L = 1``) or ``"qs_general"``
        (trainable entangling probe/measurement QS, ``L = 1``); ``"merlin"`` builds
        the Phase 4 photonic adaptation (:mod:`lib.merlin_sensors`).
    input_dim : int
        Signal dimension.
    num_classes : int
        Number of classes.
    generator : numpy.random.Generator
        RNG for the initial angles.

    Returns
    -------
    torch.nn.Module
        :class:`QSPSensor` or :class:`GeneralUnitaryQS`.

    Raises
    ------
    ValueError
        If the sensor type is unknown or a QS is configured with ``num_layers != 1``.
    """
    sensor_type = model_cfg["sensor"]
    if sensor_type == "merlin":
        # Phase 4 photonic adaptation; imported lazily so the qubit models do not
        # depend on MerLin.
        from .merlin_sensors import build_merlin_sensor

        return build_merlin_sensor(model_cfg, input_dim, num_classes, generator)
    hidden_width = int(model_cfg.get("hidden_width", 10))
    exact = bool(model_cfg.get("exact_probabilities", False))
    if sensor_type == "qs_general":
        if int(model_cfg["num_layers"]) != 1:
            raise ValueError(
                "qs_general is a conventional sensor: num_layers must be 1"
            )
        return GeneralUnitaryQS(
            num_qubits=int(model_cfg["num_qubits"]),
            num_shots=int(model_cfg["num_shots"]),
            input_dim=input_dim,
            num_classes=num_classes,
            angle_factor=float(model_cfg["angle_factor"]),
            hidden_width=hidden_width,
            exact_probabilities=exact,
            generator=generator,
        )
    if sensor_type not in {"qcs", "qs_ramsey"}:
        raise ValueError(f"Unknown sensor type: {sensor_type}")
    return QSPSensor(
        num_qubits=int(model_cfg["num_qubits"]),
        num_layers=int(model_cfg["num_layers"]),
        num_shots=int(model_cfg["num_shots"]),
        input_dim=input_dim,
        num_classes=num_classes,
        trainable_quantum=sensor_type == "qcs",
        apply_int_z=bool(model_cfg.get("apply_int_z", True)),
        hidden_width=hidden_width,
        exact_probabilities=exact,
        generator=generator,
        ramsey_zeta=float(model_cfg["ramsey_zeta"])
        if sensor_type == "qs_ramsey"
        else None,
        entangling_gates=bool(model_cfg["entangling_gates"])
        if sensor_type == "qcs"
        else False,
        entangling_preparation=bool(model_cfg["entangling_preparation"])
        if sensor_type == "qcs"
        else False,
        entangler_trainable=bool(model_cfg["entangler_trainable"])
        if sensor_type == "qcs"
        else False,
    )
