"""Variational learning of a black-box unitary with n-photon Fock states (paper Fig. 3).

Conventions follow the authors' ``unitary_learning/*.py``: the trainable mesh
``U(theta)`` is applied *after* the target ``V`` and trained until
``W = U(theta) V`` maps every training Fock state back to itself, i.e. ``U(theta)``
learns ``V^{-1}`` up to output phases and mode permutations (the paper text states the
equivalent ``U(theta) = V``).

Mesh: 10 MZIs on 5 modes in the rectangular order (1,2),(3,4),(2,3),(4,5),...
(1-indexed). Parameter vector layout as in the code: ``params[:K]`` are the external
phases ``phi`` and ``params[K:]`` the internal phases ``theta``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .optimizers import SPSA
from .photonics import (
    COMPLEX_DTYPE,
    REAL_DTYPE,
    clements_mode_pairs,
    fock_amplitudes,
    fock_basis,
    haar_unitary,
    mzi_mesh_unitary,
)

logger = logging.getLogger(__name__)

# Training inputs of the hardware runs (0-indexed modes of the 5x5 block). The n = 1
# runs injected the signal photon into chip ports 3..6 with a herald in port 1, which
# maps to 5x5 modes 1..4; the L = 3 run's ports are not recorded and are assumed to be
# the first three of these.
HARDWARE_TRAINING_MODES = {
    (1, 3): [[1], [2], [3]],
    (1, 4): [[1], [2], [3], [4]],
    (2, 2): [[1, 2], [3, 4]],
}


def rolled_training_inputs(
    n_modes: int, n_photons: int, n_states: int
) -> list[tuple[int, ...]]:
    """Training Fock states of ``unitary_learning/train_simulation.py``.

    The ``l``-th state is ``|1..1 0..0>`` cyclically shifted by ``l * n`` modes.
    """
    base = np.zeros(n_modes, dtype=int)
    base[:n_photons] = 1
    return [
        tuple(int(v) for v in np.roll(base, k * n_photons)) for k in range(n_states)
    ]


def hardware_training_inputs(
    n_modes: int, n_photons: int, n_states: int
) -> list[tuple[int, ...]]:
    """Training Fock states of the hardware runs (Fig. 3b).

    Raises
    ------
    ValueError
        If the paper has no hardware run for this ``(n, L)``.
    """
    key = (n_photons, n_states)
    if key not in HARDWARE_TRAINING_MODES:
        raise ValueError(f"no hardware training set for n={n_photons}, L={n_states}")
    states = []
    for modes in HARDWARE_TRAINING_MODES[key]:
        occupation = [0] * n_modes
        for mode in modes:
            occupation[mode] = 1
        states.append(tuple(occupation))
    return states


def training_inputs(cfg_task: dict) -> list[tuple[int, ...]]:
    """Resolve ``task.training_inputs`` ("rolled", "hardware" or an explicit list)."""
    spec = cfg_task["training_inputs"]
    n_modes, n_photons, n_states = (
        cfg_task["n_modes"],
        cfg_task["n_photons"],
        cfg_task["n_states"],
    )
    if spec == "rolled":
        return rolled_training_inputs(n_modes, n_photons, n_states)
    if spec == "hardware":
        return hardware_training_inputs(n_modes, n_photons, n_states)
    states = [tuple(int(v) for v in state) for state in spec]
    if len(states) != n_states or any(
        sum(s) != n_photons or len(s) != n_modes for s in states
    ):
        raise ValueError(f"explicit training_inputs inconsistent with n, m, L: {spec}")
    return states


def closeness_eq8(composite: np.ndarray) -> float:
    """Matrix closeness of paper Eq. 8 for ``W = U(theta) V``.

    ``C_M = min_{F, P} [1 - (1/m) Re tr(F P W)]``. The optimal phases turn each term
    into a modulus, so ``C_M = 1 - max_sigma (1/m) sum_i |W_{sigma(i), i}|``, solved
    exactly as an assignment problem.
    """
    magnitudes = np.abs(composite)
    rows, cols = linear_sum_assignment(-magnitudes)
    return float(1.0 - magnitudes[rows, cols].sum() / composite.shape[0])


def closeness_identity_permutation(composite: np.ndarray) -> float:
    """Closeness plotted by the authors' ``fig3/fig3b.py``: ``1 - sum_i |W_ii| / m``."""
    return float(1.0 - np.trace(np.abs(composite)) / composite.shape[0])


@dataclass
class UnitaryLearningProblem:
    """Target, ansatz and training data of one unitary-learning run."""

    n_modes: int
    target: torch.Tensor
    mode_pairs: list[tuple[int, int]]
    inputs: list[tuple[int, ...]]
    loss_name: str

    def __post_init__(self) -> None:
        n_photons = sum(self.inputs[0])
        self.output_basis = fock_basis(self.n_modes, n_photons, bunching=True)
        basis = np.asarray(self.output_basis)
        # Hamming weights of the authors' simulation loss: |z - s| / n per output z.
        self.hamming_weights = [
            torch.as_tensor(
                np.abs(basis - np.asarray(s)).sum(axis=1) / n_photons, dtype=REAL_DTYPE
            )
            for s in self.inputs
        ]
        self.input_index = [self.output_basis.index(tuple(s)) for s in self.inputs]

    def composite(self, params: torch.Tensor) -> torch.Tensor:
        """``W = U(theta) V`` for the code's ``[phi..., theta...]`` layout."""
        k = len(self.mode_pairs)
        trainable = mzi_mesh_unitary(
            self.n_modes, self.mode_pairs, params[k:], params[:k]
        )
        return trainable @ self.target

    def loss(self, params: torch.Tensor) -> torch.Tensor:
        """Training loss summed over the training states, as in the code.

        ``"hamming"``: ``sum_l sum_z |z - s_l|/n p_l(z)`` (simulation script).
        ``"infidelity"``: ``sum_l (1 - p_l(s_l))``; this is the hardware scripts' loss
        (unit weight on every wrong outcome) and the text's ``1 - |<phi|V^+ U|phi>|^2``
        up to the sum/mean normalization.
        """
        composite = self.composite(params)
        total = torch.zeros((), dtype=REAL_DTYPE)
        for state, weights, index in zip(
            self.inputs, self.hamming_weights, self.input_index
        ):
            probabilities = (
                fock_amplitudes(composite, state, self.output_basis).abs() ** 2
            )
            if self.loss_name == "hamming":
                total = total + (weights * probabilities).sum()
            elif self.loss_name == "infidelity":
                total = total + 1.0 - probabilities[index]
            else:
                raise ValueError(f"unknown unitary-learning loss {self.loss_name!r}")
        return total


def build_problem(cfg_task: dict) -> UnitaryLearningProblem:
    """Build the target unitary, ansatz and training inputs from the task config."""
    n_modes = cfg_task["n_modes"]
    target = haar_unitary(n_modes, np.random.default_rng(cfg_task["target_seed"]))
    return UnitaryLearningProblem(
        n_modes=n_modes,
        target=torch.as_tensor(target, dtype=COMPLEX_DTYPE),
        mode_pairs=clements_mode_pairs(n_modes),
        inputs=training_inputs(cfg_task),
        loss_name=cfg_task["loss"],
    )


def evaluate(problem: UnitaryLearningProblem, params: torch.Tensor) -> dict[str, float]:
    """Training loss and both closeness metrics at ``params``."""
    with torch.no_grad():
        composite = problem.composite(params).numpy()
        return {
            "train_loss": float(problem.loss(params)),
            "closeness_eq8": closeness_eq8(composite),
            "closeness_identity_permutation": closeness_identity_permutation(composite),
        }


def train(problem: UnitaryLearningProblem, cfg_training: dict, init_seed: int) -> dict:
    """Train the mesh with SPSA (hardware protocol) or Adam (simulation script).

    Returns
    -------
    dict
        Per-iteration ``history`` arrays, the final and best-loss parameters, and their
        evaluations. "Best" is the minimum noiseless training loss, as the hardware
        scripts keep ``params_min``.
    """
    generator = torch.Generator().manual_seed(init_seed)
    n_params = 2 * len(problem.mode_pairs)
    params = torch.randn(n_params, generator=generator, dtype=REAL_DTYPE)
    iterations = cfg_training["iterations"]
    optimizer_name = cfg_training["optimizer"]
    history = {
        "train_loss": [],
        "closeness_eq8": [],
        "closeness_identity_permutation": [],
    }

    initial = evaluate(problem, params)
    for key in history:
        history[key].append(initial[key])
    best = {"iteration": 0, "params": params.clone(), **initial}

    if optimizer_name == "spsa":
        spsa = SPSA(
            [params],
            a=cfg_training["spsa_a"],
            c=cfg_training["spsa_c"],
            generator=generator,
            alpha=cfg_training["spsa_alpha"],
            gamma=cfg_training["spsa_gamma"],
        )

        def step() -> float:
            spsa.step(lambda: problem.loss(params))
            return spsa.gains()[0]

    elif optimizer_name == "adam":
        params.requires_grad_(True)
        adam = torch.optim.Adam([params], lr=cfg_training["lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            adam,
            factor=cfg_training["plateau_factor"],
            patience=cfg_training["plateau_patience"],
        )

        def step() -> float:
            adam.zero_grad()
            loss = problem.loss(params)
            loss.backward()
            adam.step()
            scheduler.step(loss.item())
            return adam.param_groups[0]["lr"]

    else:
        raise ValueError(f"unknown optimizer {optimizer_name!r}")

    logger.info(
        "TRAINING_STARTED | optimizer=%s | iterations=%d | n_params=%d | loss=%s",
        optimizer_name,
        iterations,
        n_params,
        problem.loss_name,
    )
    for iteration in range(1, iterations + 1):
        learning_rate = step()
        current = evaluate(problem, params.detach())
        for key in history:
            history[key].append(current[key])
        if current["train_loss"] < best["train_loss"]:
            best = {
                "iteration": iteration,
                "params": params.detach().clone(),
                **current,
            }
        logger.info(
            "TRAIN_ITERATION_COMPLETED | iteration=%d/%d | loss=%.6e | closeness_eq8=%.6f | lr=%.4g",
            iteration,
            iterations,
            current["train_loss"],
            current["closeness_eq8"],
            learning_rate,
        )
    return {
        "history": {key: np.asarray(values) for key, values in history.items()},
        "final_params": params.detach().clone(),
        "best": best,
    }


def second_round(
    problem: UnitaryLearningProblem,
    params: torch.Tensor,
    cfg_second: dict,
    seed: int,
) -> dict[str, float]:
    """Recover the mode permutation and output phases with one single-photon state.

    Follows ``train_simulation.py`` (Supp. Note 4): a random single-photon state
    ``P|e_0>`` reveals the permutation by matching sorted output probabilities, then
    Adam trains a diagonal phase layer ``D`` so that ``P^dagger D Pi W P |e_0> =
    |e_0>``. Full closeness is ``1 - |tr(D Pi W)| / m`` (authors' Fig. S3 metric).

    Returns
    -------
    dict
        ``permutation_found`` (bool as 0/1), ``closeness_full`` and the final phase
        loss. When the permutation cannot be matched within ``match_tolerance`` the
        run reports ``permutation_found = 0`` and ``closeness_full = nan``.
    """
    generator = np.random.default_rng(seed)
    composite = problem.composite(params).detach().numpy()
    prep = haar_unitary(problem.n_modes, generator)
    probs_before = np.abs(prep[:, 0]) ** 2
    probs_after = np.abs(composite @ prep[:, 0]) ** 2
    if not np.allclose(
        np.sort(probs_before), np.sort(probs_after), atol=cfg_second["match_tolerance"]
    ):
        return {
            "permutation_found": 0,
            "closeness_full": float("nan"),
            "phase_loss": float("nan"),
        }
    assignment = [int(np.argmin(np.abs(probs_before - p))) for p in probs_after]
    if sorted(assignment) != list(range(problem.n_modes)):
        return {
            "permutation_found": 0,
            "closeness_full": float("nan"),
            "phase_loss": float("nan"),
        }
    permutation = np.zeros((problem.n_modes, problem.n_modes), dtype=np.complex128)
    for source, destination in enumerate(assignment):
        permutation[destination, source] = 1
    permuted = torch.as_tensor(permutation @ composite, dtype=COMPLEX_DTYPE)
    prep_t = torch.as_tensor(prep, dtype=COMPLEX_DTYPE)
    phases = torch.as_tensor(
        generator.standard_normal(problem.n_modes), dtype=REAL_DTYPE
    ).requires_grad_(True)
    adam = torch.optim.Adam([phases], lr=cfg_second["lr"])
    loss = torch.zeros(())
    for _ in range(cfg_second["iterations"]):
        adam.zero_grad()
        column = prep_t.conj().T @ (
            torch.diag(torch.exp(1j * phases)) @ permuted @ prep_t[:, 0]
        )
        loss = (column.abs() ** 2)[1:].sum()
        loss.backward()
        adam.step()
    final = (torch.diag(torch.exp(1j * phases.detach())) @ permuted).numpy()
    return {
        "permutation_found": 1,
        "closeness_full": float(1.0 - np.abs(np.trace(final)) / problem.n_modes),
        "phase_loss": float(loss.detach()),
    }
