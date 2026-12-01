"""Phase 05 fair comparison (E14): matched input-space attacks on every classifier family.

The paper's threat model lets the adversary change only the classical input
``x`` (Eq. 7). For the angle encoding ``exp(-i x_j sigma_y)`` a change
``x -> x + w`` induces exactly the product ``prod_j exp(-i w_j sigma_y)``, and
the dual-rail ``Ry(2 x_j)`` preparation of the MerLin adaptation composes the
same way. So one attack implementation, evaluating ``model(x + w)``, attacks
the qubit classifier, the photonic mesh and the classical models under the
same threat budget ``w in [-pi, pi]^n`` (LOG.md, Phase 5 Comparison Plan,
amendment A1).

Families (``experiment.model_family``):

``quantum``
    :class:`lib.classifiers.QuantumBrickworkClassifier`, Haar start (A5).
``photonic``
    :class:`lib.photonic_merlin.PhotonicMeshClassifier` (MerLin adaptation).
``classical``
    Logistic regression plus an MLP whose parameter count matches the family
    named by ``experiment.match_to`` (``quantum`` or ``photonic``) at each
    depth.

Every classifier is trained with the same Eq. 6 loss and restart rule (A2),
then attacked by the same suite (A3, A4, A6): trained universal shifts with
two objectives, an exhaustive single-feature shift grid, random shifts, and
per-input L_inf PGD.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any, Callable

import torch

from . import adversary as adv
from . import photonic_merlin as pm
from .circuits import brickwork_bonds
from .classifiers import (
    ClassicalClassifier,
    QuantumBrickworkClassifier,
    matched_hidden_units,
)
from .data import mnist_pca_splits
from .experiments import _device, _train_classifier
from .photonic_experiments import hardware_fields

logger = logging.getLogger(__name__)

ExperimentResult = tuple[dict[str, Any], list[str]]
Splits = dict[str, tuple[torch.Tensor, torch.Tensor]]

UNIVERSAL_OBJECTIVES = ("flip_cross_entropy", "mean_flip_probability")


# ----------------------------------------------------------------- classifiers


def quantum_parameter_count(n_qubits: int, depth: int) -> int:
    """Real parameters of the brickwork classifier (16 per two-qubit gate)."""
    return 16 * sum(len(brickwork_bonds(n_qubits, layer)) for layer in range(depth))


def photonic_parameter_count(n_photons: int, depth: int) -> int:
    """Real parameters of the dual-rail mesh classifier (4 per U(2) block)."""
    return pm.MESH_ANGLES_PER_BLOCK * len(pm.mesh_block_modes(2 * n_photons, depth))


def seeded_classical_classifier(
    n_features: int, hidden_units: int, generator: torch.Generator
) -> ClassicalClassifier:
    """Classical model whose PyTorch default initialisation is drawn from ``generator``.

    ``nn.Linear`` draws from the global RNG; forking it keeps classical
    initialisation reproducible per classifier seed and restart (amendment A2).
    """
    init_seed = int(torch.randint(0, 2**62, (1,), generator=generator))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init_seed)
        return ClassicalClassifier(n_features, hidden_units)


def model_factories(
    family: str, n_features: int, depth: int, match_to: str | None
) -> dict[str, Callable[[torch.Generator], torch.nn.Module]]:
    """Name -> constructor taking the classifier generator, for one (family, depth) cell.

    Raises
    ------
    ValueError
        If the family or the classical ``match_to`` target is unknown.
    """
    if family == "quantum":
        return {
            "quantum": lambda generator: QuantumBrickworkClassifier(
                n_features, depth, 0.0, generator, init="haar"
            )
        }
    if family == "photonic":
        return {
            "photonic": lambda generator: pm.PhotonicMeshClassifier(
                n_features, depth, generator
            )
        }
    if family == "classical":
        if match_to == "quantum":
            target = quantum_parameter_count(n_features, depth)
        elif match_to == "photonic":
            target = photonic_parameter_count(n_features, depth)
        else:
            raise ValueError(
                f"experiment.match_to must be 'quantum' or 'photonic', got {match_to!r}"
            )
        hidden = matched_hidden_units(n_features, target)
        return {
            "logistic": lambda generator: seeded_classical_classifier(
                n_features, 0, generator
            ),
            f"mlp_h{hidden}": lambda generator: seeded_classical_classifier(
                n_features, hidden, generator
            ),
        }
    raise ValueError(f"Unknown model_family '{family}'")


def train_with_restarts(
    factory: Callable[[torch.Generator], torch.nn.Module],
    splits: Splits,
    training: dict,
    generator: torch.Generator,
    device: torch.device,
    label: str,
) -> tuple[torch.nn.Module, dict[str, float], int, bool]:
    """Train with the Eq. 6 loss; re-initialise while validation accuracy is too low.

    Returns
    -------
    tuple
        ``(model, accuracy, attempts, accepted)``. ``accepted`` is False when
        every attempt stayed below ``training.min_validation_accuracy``.
    """
    threshold = float(training["min_validation_accuracy"])
    max_attempts = int(training["max_attempts"])
    for attempt in range(1, max_attempts + 1):
        model = factory(generator).to(device)
        accuracy = _train_classifier(
            model, splits, training, generator, f"{label} attempt={attempt}"
        )
        if accuracy["validation"] >= threshold:
            return model, accuracy, attempt, True
        logger.warning(
            "CLASSIFIER_RESTART | %s | attempt=%d | validation_accuracy=%.6f < %.2f",
            label,
            attempt,
            accuracy["validation"],
            threshold,
        )
    return model, accuracy, max_attempts, False


# --------------------------------------------------------------------- attacks


def evaluate_shifted(
    model: torch.nn.Module,
    features: torch.Tensor,
    shifts: torch.Tensor,
    row_budget: int,
) -> torch.Tensor:
    """``y(x + w)`` for every shift and input, shape ``(K, B)``; no gradient.

    At most ``row_budget`` shifted inputs go through the model at once.
    """
    n_shifts = shifts.shape[0]
    inputs_per_chunk = max(1, row_budget // n_shifts)
    outputs = []
    with torch.no_grad():
        for start in range(0, features.shape[0], inputs_per_chunk):
            batch = features[start : start + inputs_per_chunk]
            shifted = batch[None] + shifts[:, None, :]
            outputs.append(
                model(shifted.reshape(-1, features.shape[1])).reshape(n_shifts, -1)
            )
    return torch.cat(outputs, dim=1)


def shift_success(
    model: torch.nn.Module,
    features: torch.Tensor,
    clean_sign: torch.Tensor,
    shifts: torch.Tensor,
    row_budget: int,
) -> torch.Tensor:
    """Sign-flip success fraction of each universal shift, shape ``(K,)``."""
    attacked = evaluate_shifted(model, features, shifts, row_budget)
    return (torch.sign(attacked) != clean_sign[None]).double().mean(-1)


def train_universal_shifts(
    model: torch.nn.Module,
    train_features: torch.Tensor,
    train_clean_sign: torch.Tensor,
    objective: str,
    attack: dict,
    generator: torch.Generator,
    label: str,
) -> torch.Tensor:
    """Train ``K`` independent universal shifts ``w = budget * tanh(v)``, shape ``(K, n)``.

    Each adversary gets its own batch order (amendment A4); all start at
    ``w = 0``. ``objective`` is ``flip_cross_entropy`` (the E9/E10 adversary
    loss) or ``mean_flip_probability`` (mean of ``(1 + s y(x + w)) / 2``,
    minimised; amendment A3).
    """
    if objective not in UNIVERSAL_OBJECTIVES:
        raise ValueError(f"Unknown universal objective '{objective}'")
    n_adversaries = int(attack["n_adversaries_per_objective"])
    budget = float(attack["budget"])
    batch_size = int(attack["batch_size"])
    epochs = int(attack["epochs"])
    log_every = int(attack["log_every"])
    n_samples, n_features = train_features.shape
    device = train_features.device
    raw = torch.zeros(
        n_adversaries, n_features, dtype=train_features.dtype, device=device
    )
    raw.requires_grad_(True)
    optimizer = torch.optim.Adam([raw], lr=float(attack["learning_rate"]))
    steps_per_epoch = math.ceil(n_samples / batch_size)
    total_steps = steps_per_epoch * epochs
    step = 0
    for epoch in range(epochs):
        orders = torch.stack(
            [
                torch.randperm(n_samples, generator=generator)
                for _ in range(n_adversaries)
            ]
        ).to(device)
        for start in range(0, n_samples, batch_size):
            index = orders[:, start : start + batch_size]
            shifted = train_features[index] + budget * torch.tanh(raw)[:, None, :]
            attacked = model(shifted.reshape(-1, n_features)).reshape(n_adversaries, -1)
            clean = train_clean_sign[index]
            if objective == "flip_cross_entropy":
                loss = adv.flip_cross_entropy(attacked, clean)
            else:
                loss = ((1 + clean * attacked) / 2).mean(-1)
            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()
            step += 1
            if step % log_every == 0 or step == total_steps:
                logger.info(
                    "TRAIN_STEP_COMPLETED | %s | attack=%s | step=%d/%d | epoch=%d | loss=%.6f",
                    label,
                    objective,
                    step,
                    total_steps,
                    epoch + 1,
                    float(loss.detach().mean()),
                )
    return (budget * torch.tanh(raw)).detach()


def grid_shift_candidates(
    n_features: int, points: int, budget: float, reference: torch.Tensor
) -> torch.Tensor:
    """Every single-feature shift ``t e_j``, ``t`` on ``linspace(-budget, budget, points)``.

    Shape ``(n_features * points, n_features)``; row ``j * points + i`` shifts
    feature ``j`` by the ``i``-th grid value.
    """
    values = torch.linspace(
        -budget, budget, points, dtype=reference.dtype, device=reference.device
    )
    candidates = torch.zeros(
        n_features * points, n_features, dtype=reference.dtype, device=reference.device
    )
    for feature in range(n_features):
        candidates[feature * points : (feature + 1) * points, feature] = values
    return candidates


def targeted_pgd_flip_fraction(
    model: torch.nn.Module,
    features: torch.Tensor,
    clean_sign: torch.Tensor,
    epsilon: float,
    steps: int,
) -> float:
    """Fraction of inputs flipped by per-input L_inf PGD of radius ``epsilon``.

    Minimises ``(1 + s y(x + delta)) / 2`` per input with signed-gradient
    steps of ``2.5 epsilon / steps``, starting at ``delta = 0`` (amendment A6).
    """
    step_size = 2.5 * epsilon / steps
    delta = torch.zeros_like(features, requires_grad=True)
    for _ in range(steps):
        score = ((1 + clean_sign * model(features + delta)) / 2).sum()
        (gradient,) = torch.autograd.grad(score, delta)
        with torch.no_grad():
            delta -= step_size * gradient.sign()
            delta.clamp_(-epsilon, epsilon)
    with torch.no_grad():
        attacked = model(features + delta)
    return float((torch.sign(attacked) != clean_sign).double().mean())


def attack_classifier(
    model: torch.nn.Module,
    splits: Splits,
    attack: dict,
    generator: torch.Generator,
    label: str,
) -> dict[str, Any]:
    """Run the frozen attack suite on one trained classifier; return its record fields."""
    chunk = int(attack["eval_rows"])
    budget = float(attack["budget"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    clean_sign = {
        split: torch.sign(evaluate_shifted(model, x, torch.zeros_like(x[:1]), chunk)[0])
        for split, (x, _) in splits.items()
    }
    train_x = splits["train"][0]
    validation_x = splits["validation"][0]
    test_x = splits["test"][0]
    n_features = train_x.shape[1]

    candidates: list[tuple[str, torch.Tensor]] = []
    for objective in UNIVERSAL_OBJECTIVES:
        shifts = train_universal_shifts(
            model, train_x, clean_sign["train"], objective, attack, generator, label
        )
        candidates.extend(
            (f"{objective}_{index}", shift[None]) for index, shift in enumerate(shifts)
        )

    # The grid adversary chooses its shift on a fixed validation subset (no
    # test-set selection), like the trained adversaries choose on train.
    subset_generator = torch.Generator().manual_seed(int(attack["subset_seed"]))
    validation_subset = torch.randperm(
        validation_x.shape[0], generator=subset_generator
    )[: int(attack["grid_validation_inputs"])].to(validation_x.device)
    grid = grid_shift_candidates(
        n_features, int(attack["grid_points"]), budget, train_x
    )
    grid_scores = shift_success(
        model,
        validation_x[validation_subset],
        clean_sign["validation"][validation_subset],
        grid,
        chunk,
    )
    best_grid = int(torch.argmax(grid_scores))
    candidates.append(("grid", grid[best_grid][None]))

    names = [name for name, _ in candidates]
    shifts = torch.cat([shift for _, shift in candidates])
    validation_success = shift_success(
        model, validation_x, clean_sign["validation"], shifts, chunk
    )
    test_success = shift_success(model, test_x, clean_sign["test"], shifts, chunk)
    # Strongest attack: highest validation success, ties broken by suite order.
    strongest = int(torch.argmax(validation_success))

    random_shifts = budget * (
        2
        * torch.rand(
            int(attack["n_random_shifts"]),
            n_features,
            generator=generator,
            dtype=train_x.dtype,
        )
        - 1
    ).to(train_x.device)
    random_success = shift_success(
        model, test_x, clean_sign["test"], random_shifts, chunk
    )

    targeted_generator = torch.Generator().manual_seed(int(attack["subset_seed"]))
    targeted_index = torch.randperm(test_x.shape[0], generator=targeted_generator)[
        : int(attack["targeted_inputs"])
    ].to(test_x.device)
    targeted = {
        f"{epsilon:g}": targeted_pgd_flip_fraction(
            model,
            test_x[targeted_index],
            clean_sign["test"][targeted_index],
            float(epsilon),
            int(attack["targeted_steps"]),
        )
        for epsilon in attack["targeted_epsilons"]
    }
    return {
        "attacks": {
            name: {
                "validation_success": float(validation_success[index]),
                "test_success": float(test_success[index]),
                "shift": shifts[index].tolist(),
            }
            for index, name in enumerate(names)
        },
        "grid_choice": {
            "feature": best_grid // int(attack["grid_points"]),
            "shift": float(grid[best_grid].sum()),
            "validation_subset_success": float(grid_scores[best_grid]),
        },
        "strongest_attack": names[strongest],
        "s_univ": float(test_success[strongest]),
        "random_shift_success_mean": float(random_success.mean()),
        "targeted_flip_fraction": targeted,
    }


# ------------------------------------------------------------------ experiment


def matched_input_attack(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E14: train one family's classifiers and attack them with the matched suite.

    Parameters
    ----------
    cfg : dict
        Resolved config. Required keys: ``n_qubits``, ``experiment.model_family``,
        ``experiment.depths``, ``experiment.classifier_seeds``, ``training``
        (with ``min_validation_accuracy`` and ``max_attempts``) and ``attack``.
        ``experiment.match_to`` is required for the classical family.
    run_dir : pathlib.Path
        Run directory (unused; every result goes to ``metrics.json``).

    Returns
    -------
    tuple
        ``(metrics, [])``.
    """
    exp = cfg["experiment"]
    family = exp["model_family"]
    match_to = exp.get("match_to") if family == "classical" else None
    n_features = int(cfg["n_qubits"])
    depths = [int(depth) for depth in exp["depths"]]
    seeds = [int(seed) for seed in exp["classifier_seeds"]]
    training = cfg["training"]
    attack = cfg["attack"]
    # Classical models stay on the CPU, as in E10; quantum and photonic use cfg device.
    device = torch.device("cpu") if family == "classical" else _device(cfg)
    splits = {
        split: (features.to(device), labels.to(device))
        for split, (features, labels) in mnist_pca_splits(cfg).items()
    }
    logger.info(
        "DATASET_READY | name=mnist_pca digits=%s | n_features=%d | train=%d | validation=%d | test=%d",
        cfg["data"]["digits"],
        n_features,
        len(splits["train"][1]),
        len(splits["validation"][1]),
        len(splits["test"][1]),
    )
    logger.info(
        "TRAINING_STARTED | model_family=%s | match_to=%s | depths=%s | classifier_seeds=%s | device=%s",
        family,
        match_to,
        depths,
        seeds,
        device,
    )
    records: list[dict[str, Any]] = []
    for depth in depths:
        factories = model_factories(family, n_features, depth, match_to)
        for seed in seeds:
            generator = torch.Generator().manual_seed(seed)
            for name, factory in factories.items():
                label = f"{name} n={n_features} depth={depth} seed={seed}"
                started = time.perf_counter()
                model, accuracy, attempts, accepted = train_with_restarts(
                    factory, splits, training, generator, device, label
                )
                trained = time.perf_counter()
                record: dict[str, Any] = {
                    "family": family,
                    "model": name,
                    "n_features": n_features,
                    "depth": depth,
                    "seed": seed,
                    "parameters": model.parameter_count(),
                    "attempts": attempts,
                    "accepted": accepted,
                    "accuracy": accuracy,
                }
                if not accepted:
                    logger.warning(
                        "CLASSIFIER_EXCLUDED | %s | attempts=%d | validation_accuracy=%.6f",
                        label,
                        attempts,
                        accuracy["validation"],
                    )
                    record["seconds"] = {"train": trained - started, "attack": 0.0}
                    records.append(record)
                    continue
                logger.info("EVALUATION_STARTED | %s | split=test", label)
                with torch.no_grad():
                    record["test_margin_median"] = float(
                        model.eval()(splits["test"][0]).abs().median()
                    )
                record.update(
                    attack_classifier(model, splits, attack, generator, label)
                )
                record["seconds"] = {
                    "train": trained - started,
                    "attack": time.perf_counter() - trained,
                }
                logger.info(
                    "EVALUATION_COMPLETED | %s | test_accuracy=%.6f | s_univ=%.6f (%s) | random=%.6f | targeted=%s | attempts=%d",
                    label,
                    accuracy["test"],
                    record["s_univ"],
                    record["strongest_attack"],
                    record["random_shift_success_mean"],
                    record["targeted_flip_fraction"],
                    attempts,
                )
                records.append(record)
    metrics = {
        "experiment": "E14_matched_input_attack",
        "role": "Phase 05 fair comparison (LOG.md, Phase 5 Comparison Plan)",
        "model_family": family,
        "match_to": match_to,
        "n_features": n_features,
        "depths": depths,
        "classifier_seeds": seeds,
        "records": records,
    }
    if family == "photonic":
        metrics["adaptation"] = "MerLin photonic adaptation (not the paper's model)"
        metrics["hardware"] = hardware_fields(n_features)
    return metrics, []


FAIR_COMPARISON_EXPERIMENTS = {"E14_matched_input_attack": matched_input_attack}
FAIR_COMPARISON_DEVICE_EXPERIMENTS = {"E14_matched_input_attack"}
