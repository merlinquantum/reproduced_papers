"""MerLin adaptation (Phase 4): global and local photonic costs on a depth-limited mesh.

This module is the photonic counterpart of the paper's alternating layered
ansatz with a global cost ``C_G = 1 - |<0|V|0>|^2`` and a local cost
``C_L = 1 - (1/n) sum_j <0|V^dag (|0><0|_j x 1) V|0>`` (Eqs. 6-7). It is an
adaptation, not part of the original reproduction (see LOG.md, "Phase 4
photonic assessment").

Mapping (LOG.md mapping A):

- n photons in ``m = 2n`` optical modes, input and target occupation
  ``[1, 0, 1, 0, ...]`` (photons on the even modes).
- Circuit: a rectangular (brick-wall) mesh of 2-mode cells ``BS(theta) // PS(phi)``
  with ``depth`` columns. Odd columns pair modes (0,1)(2,3)...; even columns
  pair (1,2)(3,4)... A photon reaches at most ``depth`` modes on either side,
  which is the light cone that Theorem 2 relies on. ``depth = m`` is the full
  (universal) rectangle.
- Ideal threshold detectors. ``C_G = 1 - P(click pattern == target)``; for n
  photons the target click set (n distinct modes) is hit only by the Fock
  state with one photon in each target mode. ``C_L = 1 - (1/n) sum_{j in target}
  P(click_j)``. Then ``C_L <= C_G <= n C_L`` exactly (the paper's faithfulness
  relation): ``P(all click) <= min_j P(click_j)`` and the union bound.
- ``computation_space="fock"`` gives the physical distribution with every
  outcome. ``"unbunched"`` is MerLin's collision-free space, which equals the
  Fock distribution conditioned on no bunching, i.e. threshold detection
  postselected on n clicks (verified in tests/test_photonic_merlin.py).

MerLin and Perceval are imported lazily so the qubit experiments run without
them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

PHASE_PREFIX = "phi"
COMPUTATION_SPACES = ("fock", "unbunched")
# Probability vectors from float64 simulation sum to 1 within ~1e-15; anything
# further off signals a broken layer, not rounding.
PROBABILITY_SUM_TOLERANCE = 1e-9


def alternating_input_state(n_photons: int) -> list[int]:
    """Return the input (and target) occupation ``[1, 0] * n_photons``.

    Parameters
    ----------
    n_photons : int
        Number of photons, at least 2 (single-photon circuits are classical
        single-particle interferometry and are not a valid adaptation).

    Returns
    -------
    list of int
        Occupation of ``2 * n_photons`` modes with photons on even modes.

    Raises
    ------
    ValueError
        If ``n_photons < 2``.
    """
    if n_photons < 2:
        raise ValueError(f"The adaptation needs at least 2 photons, got {n_photons}")
    return [1, 0] * n_photons


def resolve_depth(rule, n_modes: int) -> int:
    """Resolve a depth rule: an integer, or ``"m"`` for the full rectangle.

    Parameters
    ----------
    rule : int or str
        Number of mesh columns, or ``"m"`` for ``n_modes`` columns.
    n_modes : int
        Number of optical modes.

    Returns
    -------
    int
        Number of columns, clipped to ``n_modes`` (a rectangle never has more
        distinct columns than modes in Perceval's ``GenericInterferometer``).

    Raises
    ------
    ValueError
        For an unknown rule or a non-positive depth.
    """
    if rule == "m":
        return n_modes
    if isinstance(rule, str):
        raise ValueError(f"Unknown depth rule {rule!r}; use an integer or 'm'")
    depth = int(rule)
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    return min(depth, n_modes)


def brickwall_mesh(n_modes: int, depth: int):
    """Build the depth-limited rectangular mesh as a Perceval circuit.

    Parameters
    ----------
    n_modes : int
        Number of modes, at least 2.
    depth : int
        Number of columns of 2-mode cells, ``1 <= depth <= n_modes``.

    Returns
    -------
    perceval.components.GenericInterferometer
        Circuit whose parameters are ``phi_0 ... phi_{P-1}``. Cell ``i`` owns
        ``phi_{2i}`` (beam-splitter angle) and ``phi_{2i+1}`` (phase on its
        upper mode).

    Raises
    ------
    RuntimeError
        If Perceval's parameter order is not ``phi_0, phi_1, ...``. MerLin
        feeds its input tensor in this order, so any other order would
        silently attach gradients to the wrong cell.
    """
    import perceval as pcvl

    if n_modes < 2 or not 1 <= depth <= n_modes:
        raise ValueError(f"Invalid mesh: n_modes={n_modes}, depth={depth}")
    circuit = pcvl.GenericInterferometer(
        n_modes,
        lambda i: (
            pcvl.BS(theta=pcvl.P(f"{PHASE_PREFIX}_{2 * i}"))
            // (0, pcvl.PS(pcvl.P(f"{PHASE_PREFIX}_{2 * i + 1}")))
        ),
        shape=pcvl.InterferometerShape.RECTANGLE,
        depth=depth,
    )
    names = [parameter.name for parameter in circuit.get_parameters()]
    if names != [f"{PHASE_PREFIX}_{k}" for k in range(len(names))]:
        raise RuntimeError(f"Unexpected parameter order {names[:6]}...")
    return circuit


@dataclass(frozen=True)
class MeshCell:
    """One 2-mode cell of the mesh.

    Attributes
    ----------
    column : int
        Mesh column, 0-based (0 acts first on the input photons).
    first_mode : int
        Upper mode of the pair ``(first_mode, first_mode + 1)``.
    theta_index : int
        Input-tensor index of the beam-splitter angle.
    phase_index : int
        Input-tensor index of the phase shifter on ``first_mode``.
    """

    column: int
    first_mode: int
    theta_index: int
    phase_index: int


def mesh_cells(n_modes: int, depth: int) -> list[MeshCell]:
    """Return the cells of :func:`brickwall_mesh` with their column and modes.

    The column of each beam splitter is recovered from the circuit itself
    (one column after the latest cell already acting on either of its modes),
    so the layout follows Perceval's construction rather than an assumption.

    Parameters
    ----------
    n_modes : int
        Number of modes.
    depth : int
        Number of columns.

    Returns
    -------
    list of MeshCell
        Cells in parameter order.
    """
    import perceval as pcvl

    circuit = brickwall_mesh(n_modes, depth)
    mode_depth = [0] * n_modes
    cells = []
    pending_theta: tuple[int, int, int] | None = None
    for modes, component in circuit:
        if isinstance(component, pcvl.BS):
            first_mode = modes[0]
            column = max(mode_depth[first_mode], mode_depth[first_mode + 1])
            mode_depth[first_mode] = mode_depth[first_mode + 1] = column + 1
            (parameter,) = component.get_parameters()
            pending_theta = (column, first_mode, int(parameter.name.split("_")[1]))
        elif isinstance(component, pcvl.PS):
            (parameter,) = component.get_parameters()
            if pending_theta is None or modes[0] != pending_theta[1]:
                raise RuntimeError("Phase shifter not attached to the preceding cell")
            column, first_mode, theta_index = pending_theta
            cells.append(
                MeshCell(
                    column, first_mode, theta_index, int(parameter.name.split("_")[1])
                )
            )
            pending_theta = None
    if max(cell.column for cell in cells) != depth - 1:
        raise RuntimeError("Recovered column count does not match the requested depth")
    return cells


def central_cell(cells: list[MeshCell], column: int, n_modes: int) -> MeshCell:
    """Return the cell of ``column`` whose pair is closest to the mesh centre."""
    in_column = [cell for cell in cells if cell.column == column]
    if not in_column:
        raise ValueError(f"No cell in column {column}")
    centre = (n_modes - 2) / 2
    return min(
        in_column, key=lambda cell: (abs(cell.first_mode - centre), cell.first_mode)
    )


class PhotonicCostModel:
    """Exact and finite-shot photonic costs of one mesh, computed with MerLin.

    Parameters
    ----------
    n_photons : int
        Number of photons n; the mesh has ``2 n`` modes.
    depth : int
        Number of mesh columns.
    computation_space : str
        ``"fock"`` (physical, every outcome) or ``"unbunched"`` (postselected
        on collision-free outcomes, MerLin's default space).

    Attributes
    ----------
    n_modes, n_parameters : int
        Mesh size and number of phases.
    input_state : list of int
        Input and target occupation.
    cells : list of MeshCell
        Mesh layout.
    output_keys : list of tuple
        Fock occupation of each output entry.
    """

    def __init__(self, n_photons: int, depth: int, computation_space: str):
        import merlin as ml
        import perceval as pcvl

        if computation_space not in COMPUTATION_SPACES:
            raise ValueError(
                f"computation_space must be one of {COMPUTATION_SPACES}, got {computation_space!r}"
            )
        self.n_photons = n_photons
        self.n_modes = 2 * n_photons
        self.depth = depth
        self.computation_space = computation_space
        self.input_state = alternating_input_state(n_photons)
        circuit = brickwall_mesh(self.n_modes, depth)
        self.n_parameters = len(circuit.get_parameters())
        self.cells = mesh_cells(self.n_modes, depth)
        space = {
            "fock": ml.ComputationSpace.FOCK,
            "unbunched": ml.ComputationSpace.UNBUNCHED,
        }[computation_space]
        self.layer = ml.QuantumLayer(
            circuit=circuit,
            input_parameters=[PHASE_PREFIX],
            input_state=pcvl.BasicState(self.input_state),
            measurement_strategy=ml.MeasurementStrategy.probs(computation_space=space),
            dtype=torch.float64,
        )
        self.output_keys = [
            tuple(int(v) for v in key) for key in self.layer.output_keys
        ]
        occupation = torch.tensor(self.output_keys, dtype=torch.float64)
        target = torch.tensor(self.input_state, dtype=torch.float64)
        self.target_modes = [j for j, photons in enumerate(self.input_state) if photons]
        # Masks over output entries: global target hit, per-target-mode click,
        # per-target-mode photon number (diagnostic A''), collision-free outcome.
        self._target_hit = (occupation == target).all(dim=1).to(torch.float64)
        if float(self._target_hit.sum()) != 1.0:
            raise RuntimeError(
                "The target pattern must appear exactly once among the outputs"
            )
        self._target_clicks = (occupation[:, self.target_modes] > 0).to(torch.float64)
        self._target_photons = occupation[:, self.target_modes]
        self._collision_free = (occupation <= 1).all(dim=1).to(torch.float64)
        self._target_hit_numpy = self._target_hit.numpy()
        self._target_clicks_numpy = self._target_clicks.numpy()

    def probabilities(self, phases: torch.Tensor) -> torch.Tensor:
        """Output distribution for a batch of phase vectors, shape ``(batch, outcomes)``."""
        if phases.ndim != 2 or phases.shape[1] != self.n_parameters:
            raise ValueError(
                f"phases must have shape (batch, {self.n_parameters}), got {tuple(phases.shape)}"
            )
        probabilities = self.layer(phases)
        total = probabilities.detach().sum(dim=1)
        if torch.any((total - 1).abs() > PROBABILITY_SUM_TOLERANCE):
            raise FloatingPointError(f"Output probabilities sum to {total.tolist()}")
        return probabilities

    def costs(self, probabilities: torch.Tensor) -> dict[str, torch.Tensor]:
        """Costs of each row of a batch of output distributions.

        Returns
        -------
        dict of torch.Tensor
            ``global``, ``local`` (threshold clicks), ``mean_photon_local``
            (``1 - (1/n) sum_j <n_j>``, diagnostic only: zero also when two
            photons share a target mode, so it is not faithful) and
            ``collision_free_probability`` (1 in the unbunched space).
        """
        return {
            "global": 1.0 - probabilities @ self._target_hit,
            "local": 1.0 - (probabilities @ self._target_clicks).mean(dim=1),
            "mean_photon_local": 1.0
            - (probabilities @ self._target_photons).mean(dim=1),
            "collision_free_probability": probabilities @ self._collision_free,
        }

    def exact_costs(self, phases: np.ndarray) -> dict[str, float]:
        """Exact global and local costs at one phase vector."""
        with torch.no_grad():
            probabilities = self.probabilities(
                torch.as_tensor(phases, dtype=torch.float64)[None]
            )
            values = self.costs(probabilities)
        return {
            "global": float(values["global"][0]),
            "local": float(values["local"][0]),
        }

    def estimate_cost(
        self, phases: np.ndarray, cost: str, shots: int, rng: np.random.Generator
    ) -> float:
        """Finite-shot estimate of one cost from ``shots`` detection events.

        Each shot is one outcome drawn from the exact output distribution,
        read out with threshold detectors: the global estimate is the fraction
        of shots whose click pattern equals the target, the local estimate is
        the mean over target modes of the fraction of shots in which that mode
        clicked. Only valid in the Fock space (no postselection).
        """
        if self.computation_space != "fock":
            raise ValueError("Finite-shot training is defined for the fock space only")
        if cost not in ("global", "local"):
            raise ValueError(f"cost must be 'global' or 'local', got {cost!r}")
        with torch.no_grad():
            probabilities = (
                self.probabilities(torch.as_tensor(phases, dtype=torch.float64)[None])[
                    0
                ]
                .numpy()
                .clip(min=0.0)
            )
        counts = rng.multinomial(int(shots), probabilities / probabilities.sum())
        if cost == "global":
            return 1.0 - float(counts @ self._target_hit_numpy) / shots
        return 1.0 - float((counts @ self._target_clicks_numpy).mean()) / shots


def sample_cost_gradients(
    model: PhotonicCostModel, samples: int, batch_size: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Exact gradients of both costs at uniformly random phases.

    Every phase is drawn from U[0, 2 pi). Rows of a batch are independent
    circuits, so the gradient of the batch sum with respect to row ``i`` is the
    gradient of circuit ``i`` alone.

    Parameters
    ----------
    model : PhotonicCostModel
        Cost model of one (n, depth, space).
    samples : int
        Number of random circuits.
    batch_size : int
        Circuits per MerLin forward pass.
    rng : numpy.random.Generator
        Source of the random phases.

    Returns
    -------
    dict of numpy.ndarray
        ``global_gradients`` and ``local_gradients`` of shape
        ``(samples, n_parameters)``, and per-circuit ``global``, ``local``,
        ``mean_photon_local`` and ``collision_free_probability`` values.
    """
    gradients = {"global": [], "local": []}
    values = {
        "global": [],
        "local": [],
        "mean_photon_local": [],
        "collision_free_probability": [],
    }
    remaining = samples
    while remaining > 0:
        size = min(batch_size, remaining)
        phases = torch.as_tensor(
            rng.uniform(0.0, 2.0 * math.pi, size=(size, model.n_parameters)),
            dtype=torch.float64,
        ).requires_grad_(True)
        costs = model.costs(model.probabilities(phases))
        (global_gradient,) = torch.autograd.grad(
            costs["global"].sum(), phases, retain_graph=True
        )
        (local_gradient,) = torch.autograd.grad(costs["local"].sum(), phases)
        gradients["global"].append(global_gradient.numpy())
        gradients["local"].append(local_gradient.numpy())
        for key in values:
            values[key].append(costs[key].detach().numpy())
        remaining -= size
    return {
        "global_gradients": np.concatenate(gradients["global"]),
        "local_gradients": np.concatenate(gradients["local"]),
        **{key: np.concatenate(chunks) for key, chunks in values.items()},
    }


def bootstrap_relative_standard_error(
    values: np.ndarray, rng: np.random.Generator, n_bootstrap: int
) -> float:
    """Bootstrap standard deviation of the sample variance divided by the variance.

    This is the reliability measure predeclared in the Phase 4 plan: points
    above 0.5 are flagged and excluded from the scaling fits (as for E1).
    """
    values = np.asarray(values, dtype=float)
    variance = float(np.var(values, ddof=1))
    if variance == 0.0:
        return math.inf
    indices = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    return float(np.std(np.var(values[indices], axis=1, ddof=1)) / variance)
