"""CNOT entangling layouts for the QCBM (paper Sec. II A).

Layouts are lists of ``(control, target)`` qubit pairs. The paper builds the
layout as the Chow-Liu tree of the data: the maximum spanning tree of the
pairwise mutual information between bits. The control/target direction of each
bond is random in the paper (a Chow-Liu tree is undirected), so it is drawn from
the run's random generator.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from .data import basis_bits


def pairwise_mutual_information(
    distribution: np.ndarray, num_qubits: int
) -> np.ndarray:
    """Mutual information ``I(bit_i; bit_j)`` of a distribution over bit strings.

    Returns a symmetric ``(n, n)`` matrix with zero diagonal, in nats.
    """
    bits = basis_bits(num_qubits).astype(np.float64)
    marginal_one = bits.T @ distribution
    joint_11 = (bits * distribution[:, None]).T @ bits
    joint_10 = marginal_one[:, None] - joint_11
    joint_01 = marginal_one[None, :] - joint_11
    joint_00 = 1.0 - marginal_one[:, None] - marginal_one[None, :] + joint_11
    marginal_zero = 1.0 - marginal_one

    information = np.zeros((num_qubits, num_qubits))
    for joint, left, right in (
        (joint_00, marginal_zero[:, None], marginal_zero[None, :]),
        (joint_01, marginal_zero[:, None], marginal_one[None, :]),
        (joint_10, marginal_one[:, None], marginal_zero[None, :]),
        (joint_11, marginal_one[:, None], marginal_one[None, :]),
    ):
        positive = joint > 1e-15
        ratio = np.where(positive, joint / np.maximum(left * right, 1e-300), 1.0)
        information += np.where(positive, joint * np.log(ratio), 0.0)
    np.fill_diagonal(information, 0.0)
    return information


def _directed_pairs(
    edges: list[tuple[int, int]], rng: np.random.Generator
) -> list[tuple[int, int]]:
    """Assign a random control/target direction to each undirected bond."""
    flips = rng.random(len(edges)) < 0.5
    return [(b, a) if flip else (a, b) for (a, b), flip in zip(edges, flips)]


def _maximum_spanning_tree(weights: np.ndarray) -> list[tuple[int, int]]:
    graph = nx.Graph()
    num_nodes = weights.shape[0]
    graph.add_nodes_from(range(num_nodes))
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            graph.add_edge(i, j, weight=float(weights[i, j]))
    tree = nx.maximum_spanning_tree(graph, algorithm="kruskal")
    return sorted((min(a, b), max(a, b)) for a, b in tree.edges())


def chow_liu_pairs(
    distribution: np.ndarray, num_qubits: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    """Chow-Liu tree of the data as directed CNOT pairs (``n - 1`` bonds).

    Ties in the mutual information (common for Bars-and-Stripes) are broken by
    the deterministic edge order of Kruskal's algorithm, so the chosen edges are
    reproducible for a fixed code version; they are logged in ``structure.json``.
    """
    information = pairwise_mutual_information(distribution, num_qubits)
    return _directed_pairs(_maximum_spanning_tree(information), rng)


def random_tree_pairs(
    num_qubits: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    """Random spanning tree (maximum spanning tree of random weights), ``n - 1`` bonds."""
    weights = rng.random((num_qubits, num_qubits))
    weights = np.triu(weights, 1)
    weights = weights + weights.T
    return _directed_pairs(_maximum_spanning_tree(weights), rng)


def nearest_neighbor_pairs(
    dataset_name: str, num_qubits: int, rows: int | None, cols: int | None
) -> list[tuple[int, int]]:
    """Nearest-neighbor bonds: open 2D grid for Bars-and-Stripes, open chain otherwise.

    The grid has more bonds than a tree (12 for 3x3 versus 8), so the gate count
    differs from the tree layouts; record this when comparing.
    """
    if dataset_name == "bars_and_stripes":
        pairs = []
        for row in range(rows):
            for col in range(cols):
                index = row * cols + col
                if col + 1 < cols:
                    pairs.append((index, index + 1))
                if row + 1 < rows:
                    pairs.append((index, index + cols))
        return pairs
    return [(i, i + 1) for i in range(num_qubits - 1)]


def build_cnot_pairs(
    model_cfg: dict,
    dataset_cfg: dict,
    target_distribution: np.ndarray,
    num_qubits: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Dispatch on ``model.entangler``.

    Raises
    ------
    ValueError
        If the entangler name is unknown.
    """
    entangler = model_cfg["entangler"]
    if entangler == "chow_liu":
        return chow_liu_pairs(target_distribution, num_qubits, rng)
    if entangler == "random_tree":
        return random_tree_pairs(num_qubits, rng)
    if entangler == "nearest_neighbor":
        return nearest_neighbor_pairs(
            dataset_cfg["name"],
            num_qubits,
            dataset_cfg.get("rows"),
            dataset_cfg.get("cols"),
        )
    raise ValueError(f"Unknown entangler {entangler!r}")
