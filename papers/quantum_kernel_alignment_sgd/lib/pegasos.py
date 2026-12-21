"""Pegasos quantum kernel alignment (Algorithm 1 of arXiv:2304.09899).

The implementation follows the authors' released code
(``pegasos/pegasos_qka.py`` and ``pegasos/pegasos_qsvc.py``, v0.1.0) wherever
the paper is silent: the warm start, the ``+1`` kernel offset, the margin
condition ``y C / (t + 1) * value < 1`` and the SPSA step. Each such choice is
a setting, so the paper's plain Algorithm 1 is also runnable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.svm import SVC

from .data import CovariantStream, DataSplit
from .kernels import FidelityKernel, ry_angles

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PegasosSettings:
    """Settings of one Pegasos QKA run.

    Attributes
    ----------
    regularization_c : float
        ``C = 1 / lambda`` of the primal SVM objective.
    num_steps : int
        Number of Pegasos iterations after the warm start.
    window : int or None
        Only support vectors of the last ``window`` stored samples enter the
        weight vector (``steps_used`` in the released code, ``tau`` in
        Sec. 3.3). ``None`` keeps all of them.
    initial_theta : float
        Starting value of the kernel parameter.
    train_theta : bool
        ``False`` freezes ``theta`` (Pegasos QSVC with an unaligned kernel).
    spsa_learning_rate : float
        SPSA step size ``h``.
    spsa_perturbation : float
        SPSA finite-difference half-width ``c``.
    warm_start_size : int or None
        Number of samples of the dual-SVC warm start (released code: 10).
        ``None`` gives the cold start of Algorithm 1.
    kernel_offset : float
        Constant added to every kernel value; the released code uses 1 as an
        implicit bias term, the paper uses 0.
    evaluate_every : int or None
        Evaluate the test split every this many steps (and at the last step).
        ``None`` skips test evaluation.
    """

    regularization_c: float
    num_steps: int
    window: int | None
    initial_theta: float
    train_theta: bool
    spsa_learning_rate: float
    spsa_perturbation: float
    warm_start_size: int | None
    kernel_offset: float
    evaluate_every: int | None


class PegasosQKA:
    """State and update rule of the Pegasos QKA classifier.

    Parameters
    ----------
    kernel : FidelityKernel
        Pseudo-kernel evaluator.
    settings : PegasosSettings
        Algorithm settings.
    spsa_rng : numpy.random.Generator
        Generator of the SPSA sign and of the warm-start shuffle.
    """

    def __init__(self, kernel: FidelityKernel, settings: PegasosSettings, spsa_rng):
        self.kernel = kernel
        self.settings = settings
        self._spsa_rng = spsa_rng
        self._features: list[np.ndarray] = []
        self._labels: list[int] = []
        self._structures: list[float] = []
        self._alphas: list[int] = []
        # Bookkeeping copied from the released code: ``_thetas[i]`` is the
        # parameter attached to stored sample ``i``. After a cold start it is
        # the value before the update of step ``i``; after a warm start it is
        # the value after that update (the released code replaces the initial
        # entry by one entry per warm-start sample).
        self._thetas: list[float] = [settings.initial_theta]

    @property
    def theta(self) -> float:
        """Current kernel parameter."""
        return self._thetas[-1]

    @property
    def num_stored(self) -> int:
        """Number of stored samples, warm-start copies included."""
        return len(self._labels)

    def _support_indices(self) -> np.ndarray:
        alphas = np.asarray(self._alphas)
        support = np.flatnonzero(alphas == 1)
        window = self.settings.window
        if window is not None:
            support = support[support > len(alphas) - window - 1]
        return support

    def weighted_kernel_sum(self, features, structures, left_theta, purpose):
        """Return ``sum_s alpha_s y_s (k_{theta_s, theta}(x_s, x) + offset)``.

        Parameters
        ----------
        features : numpy.ndarray
            Query samples, shape ``(N, 2n)``.
        structures : numpy.ndarray
            Structure parameter of each query sample, shape ``(N,)``.
        left_theta : float
            Kernel parameter applied to the query samples.
        purpose : str
            ``"training"`` or ``"evaluation"`` (kernel-evaluation counter).

        Returns
        -------
        numpy.ndarray
            Weighted sums, shape ``(N,)``.
        """
        features = np.atleast_2d(features)
        support = self._support_indices()
        if len(support) == 0:
            return np.zeros(len(features))
        support_features = np.asarray(self._features)[support]
        support_structures = np.asarray(self._structures)[support]
        support_thetas = np.asarray(self._thetas)[support]
        kernel_values = self.kernel.evaluate(
            features,
            ry_angles(left_theta, structures),
            support_features,
            ry_angles(support_thetas, support_structures),
            purpose,
        )
        support_labels = np.asarray(self._labels)[support]
        return np.sum(
            support_labels * (kernel_values + self.settings.kernel_offset), axis=-1
        )

    def warm_start(self, stream: CovariantStream) -> None:
        """Initialize the support vectors from a dual SVC on a few samples.

        Reproduces ``PegasosQSVC._warm_start`` of the released code: draw
        samples until there are ``warm_start_size`` of them with both classes,
        solve the dual SVM with the kernel at the initial ``theta``, rescale
        the dual coefficients to mean one, round them, and store that many
        copies of each support vector with ``alpha = 1``.

        Parameters
        ----------
        stream : CovariantStream
            Sample source; the draws advance its drift counter.
        """
        features, labels, structures = [], [], []
        while len(labels) < self.settings.warm_start_size or len(set(labels)) < 2:
            sample_features, label, structure = stream.draw()
            features.append(sample_features)
            labels.append(label)
            structures.append(structure)
        features = np.asarray(features)
        labels = np.asarray(labels)
        structures = np.asarray(structures)

        gram = self.kernel.gram(
            features, ry_angles(self.settings.initial_theta, structures), "training"
        )
        dual_svc = SVC(kernel="precomputed", C=self.settings.regularization_c)
        dual_svc.fit(gram, labels)
        dual_weights = np.abs(dual_svc.dual_coef_).flatten()
        copies = np.round(dual_weights * len(dual_weights) / dual_weights.sum())
        stored_rows = np.repeat(dual_svc.support_, copies.astype(int))
        stored_rows = self._spsa_rng.permutation(stored_rows)

        self._features = [features[row] for row in stored_rows]
        self._labels = [int(labels[row]) for row in stored_rows]
        self._structures = [float(structures[row]) for row in stored_rows]
        self._alphas = [1] * len(stored_rows)
        self._thetas = [self.settings.initial_theta] * len(stored_rows)
        if not self._thetas:
            raise RuntimeError("Warm start produced no support vector")

    def step(self, features: np.ndarray, label: int, structure: float):
        """Run one Pegasos QKA iteration on a single sample.

        Parameters
        ----------
        features : numpy.ndarray
            Sample features, shape ``(2n,)``.
        label : int
            Sample label, -1 or +1.
        structure : float
            Structure parameter of the sample.

        Returns
        -------
        tuple of (float, bool)
            The weighted kernel sum before the update (its sign is the
            prediction for this sample) and whether the margin was violated.
        """
        settings = self.settings
        current_theta = self.theta
        self._features.append(features)
        self._labels.append(label)
        self._structures.append(structure)
        query_structure = np.asarray([structure])

        value = float(
            self.weighted_kernel_sum(
                features, query_structure, current_theta, "training"
            )[0]
        )
        # Pegasos step size 1 / (lambda t) with C = 1 / lambda; the released
        # code uses t + 1 where t counts stored samples.
        factor = label * settings.regularization_c / (self.num_stored + 1)
        margin_violated = factor * value < 1
        new_theta = current_theta
        if margin_violated and settings.train_theta:
            new_theta = self._updated_theta(features, query_structure, factor)
        self._alphas.append(1 if margin_violated else 0)
        self._thetas.append(new_theta)
        return value, bool(margin_violated)

    def _updated_theta(
        self, features: np.ndarray, query_structure: np.ndarray, factor: float
    ) -> float:
        """Return ``theta`` after one descent step on the newest sample.

        The objective is ``f(theta) = -factor * weighted_kernel_sum(theta)``.
        This is the paper's SPSA step; with a single parameter it is a central
        finite difference along a random sign. Subclasses replace the
        derivative estimator (``lib/photonic_shift_rule.py``).

        Parameters
        ----------
        features : numpy.ndarray
            Features of the newest sample, shape ``(2n,)``.
        query_structure : numpy.ndarray
            Structure parameter of that sample, shape ``(1,)``.
        factor : float
            ``y C / (t + 1)`` of the current step.

        Returns
        -------
        float
            Updated kernel parameter.
        """
        settings = self.settings
        current_theta = self.theta
        direction = float(self._spsa_rng.choice((-1.0, 1.0)))
        shift = settings.spsa_perturbation * direction
        objective_plus = -factor * float(
            self.weighted_kernel_sum(
                features, query_structure, current_theta + shift, "training"
            )[0]
        )
        objective_minus = -factor * float(
            self.weighted_kernel_sum(
                features, query_structure, current_theta - shift, "training"
            )[0]
        )
        gradient = (objective_plus - objective_minus) / (2 * settings.spsa_perturbation)
        return current_theta - settings.spsa_learning_rate * gradient * direction

    def predict(self, split: DataSplit, structure: float) -> np.ndarray:
        """Predict labels of a split with the current model.

        Parameters
        ----------
        split : DataSplit
            Samples to classify.
        structure : float
            Structure parameter assigned to every sample of the split.

        Returns
        -------
        numpy.ndarray
            Predicted labels in {-1, +1}.
        """
        values = self.weighted_kernel_sum(
            split.features, np.full(len(split), structure), self.theta, "evaluation"
        )
        return np.where(values > 0, 1, -1)


def run_pegasos_qka(
    model: PegasosQKA,
    stream: CovariantStream,
    evaluation_splits: dict[str, DataSplit],
    evaluation_structure: float | None,
    log_every_steps: int,
    run_label: str,
) -> dict[str, np.ndarray]:
    """Train one Pegasos QKA model and record its trajectory.

    Parameters
    ----------
    model : PegasosQKA
        Untrained classifier. Its class sets how the derivative with respect
        to ``theta`` is estimated; the counters of its kernel are read after
        every step.
    stream : CovariantStream
        Training sample source.
    evaluation_splits : dict of str to DataSplit
        Non-empty splits (``"test"``, ``"validation"``) scored every
        ``settings.evaluate_every`` steps.
    evaluation_structure : float | None
        Structure parameter assigned to evaluation samples. ``None`` assigns the
        structure of the training sample drawn at the same step, which scores
        held-out rows under the current drift.
    log_every_steps : int
        Progress is logged at ``INFO`` every this many steps.
    run_label : str
        Text identifying the variant and seed in log records.

    Returns
    -------
    dict of str to numpy.ndarray
        Per-step arrays ``theta`` (after the step), ``structure`` (the optimal
        theta of the drawn sample), ``correct`` (prediction before the update
        matches the label), ``margin_violated`` and
        ``training_kernel_evaluations`` (cumulative), plus ``evaluation_steps``
        and one ``<split>_accuracy`` array per evaluation split.
    """
    kernel = model.kernel
    settings = model.settings
    if settings.warm_start_size is not None:
        model.warm_start(stream)

    num_steps = settings.num_steps
    trajectory = {
        "theta": np.empty(num_steps),
        "structure": np.empty(num_steps),
        "correct": np.empty(num_steps, dtype=bool),
        "margin_violated": np.empty(num_steps, dtype=bool),
        "training_kernel_evaluations": np.empty(num_steps, dtype=np.int64),
    }
    evaluation_steps: list[int] = []
    accuracies: dict[str, list[float]] = {name: [] for name in evaluation_splits}

    for step_index in range(num_steps):
        features, label, structure = stream.draw()
        value, margin_violated = model.step(features, label, structure)
        predicted_label = 1 if value > 0 else -1
        trajectory["theta"][step_index] = model.theta
        trajectory["structure"][step_index] = structure
        trajectory["correct"][step_index] = predicted_label == label
        trajectory["margin_violated"][step_index] = margin_violated
        trajectory["training_kernel_evaluations"][step_index] = kernel.evaluations[
            "training"
        ]
        step_number = step_index + 1
        logger.debug(
            "TRAIN_STEP | %s | step=%d | theta=%.6f | correct=%s",
            run_label,
            step_number,
            model.theta,
            predicted_label == label,
        )

        is_last_step = step_number == num_steps
        if settings.evaluate_every is not None and (
            step_number % settings.evaluate_every == 0 or is_last_step
        ):
            evaluation_steps.append(step_number)
            for name, split in evaluation_splits.items():
                predictions = model.predict(
                    split,
                    structure if evaluation_structure is None else evaluation_structure,
                )
                accuracies[name].append(float(np.mean(predictions == split.labels)))
        if step_number % log_every_steps == 0 or is_last_step:
            recent = trajectory["correct"][
                max(0, step_number - log_every_steps) : step_number
            ]
            logger.info(
                "TRAIN_CHECKPOINT_COMPLETED | %s | step=%d/%d | theta=%.6f | "
                "structure=%.6f | recent_accuracy=%.4f | kernel_evaluations=%d",
                run_label,
                step_number,
                num_steps,
                model.theta,
                structure,
                float(np.mean(recent)),
                kernel.evaluations["training"],
            )

    trajectory["evaluation_steps"] = np.asarray(evaluation_steps, dtype=np.int64)
    for name, values in accuracies.items():
        trajectory[f"{name}_accuracy"] = np.asarray(values)
    return trajectory
