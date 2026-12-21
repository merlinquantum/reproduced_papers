"""Hyperparameter optimization of one kernel model (paper Sec. 3.3, App. E).

One *study* tunes one model (dataset x encoding circuit x kernel x kernel
method) with Optuna's TPE sampler. Following the paper and the authors'
QKMTuner (GitHub snapshot ``JanSchnabel/QKMTuner``, commit 18f134a):

* objective: ``min(mean, median)`` of the five-fold cross-validation scores,
  ROC-AUC for classification and negative MSE for regression;
* features are min-max scaled to ``[min_range, max_range]`` inside each fold,
  both bounds being tuned (``w_e = max_range - min_range``, paper Eq. 9);
* regression targets are min-max scaled to [0, 1] inside each fold; the fold
  score compares back-transformed predictions with the raw targets (what
  scikit-learn's ``TransformedTargetRegressor`` does in QKMTuner);
* final scores: the best trial is refitted on the full training set; the
  regression MSE is reported in the [0, 1]-scaled target space (paper
  Sec. 3.3), the classification ROC-AUC from decision values.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import torch
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

from .circuits import (
    ARCCOS_CIRCUITS,
    QUBITS_EQUAL_FEATURES_ONLY,
    EncodingCircuit,
    build_encoding_circuit,
)
from .data import Dataset
from .estimators import (
    GramMatrixNotPositiveDefiniteError,
    build_estimator,
    decision_scores,
    fit_estimator,
)
from .kernels import OUTER_KERNEL_PARAMETERS, KernelSpec, embed, gram_matrix
from .photonic_kernels import (
    MIN_PHOTONS,
    PHOTONIC_ARCHITECTURES,
    build_photonic_encoding,
)

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Hyperparameters that belong to the kernel method, per method.
METHOD_PARAMETERS = {"KRR": ("alpha",), "SVR": ("C", "epsilon"), "SVC": ("C",)}


@dataclass(frozen=True)
class StudySpec:
    """Everything that identifies one hyperparameter study.

    Attributes
    ----------
    dataset : Dataset
        Data of the study.
    circuit : str or None
        Encoding circuit name (gate-based or photonic); None for the
        classical baseline.
    num_layers : int or None
        Fixed number of layers; None if tuned (importance studies) or
        classical.
    num_qubits : int or None
        Fixed number of qubits (photonic: modes); None if tuned or classical.
    kernel : KernelSpec
        Kernel family, outer kernel and measurement.
    method : str
        "KRR", "SVR" or "SVC".
    tune_architecture : bool
        If True, ``num_layers`` and ``num_qubits`` are sampled by Optuna
        (paper Sec. 4.2, Figs. 5 and 6). Photonic circuits keep their
        ``num_qubits`` (modes) and sample ``num_layers`` and ``num_photons``.
    num_photons : int or None
        Photon number of a photonic encoding; None for gate-based and
        classical studies and for architecture-tuned photonic studies.
        Default value is None.
    """

    dataset: Dataset
    circuit: str | None
    num_layers: int | None
    num_qubits: int | None
    kernel: KernelSpec
    method: str
    tune_architecture: bool = False
    num_photons: int | None = None

    def __post_init__(self):
        photonic = self.circuit in PHOTONIC_ARCHITECTURES
        if not photonic and self.num_photons is not None:
            raise ValueError("num_photons is only defined for photonic circuits.")
        if photonic and self.tune_architecture:
            if self.num_photons is not None:
                raise ValueError(
                    "An architecture-tuned photonic study samples num_photons; "
                    "it must not be fixed."
                )
            if self.num_qubits is None:
                raise ValueError(
                    "An architecture-tuned photonic study keeps its mode count "
                    "(num_qubits)."
                )
        elif photonic and self.num_photons is None:
            raise ValueError(f"Photonic circuit '{self.circuit}' needs num_photons.")

    @property
    def study_id(self) -> str:
        """Readable unique identifier of the study.

        Gate-based studies keep their original identifier format;
        photonic ones read ``m<modes>_l<layers>_n<photons>``.
        """
        parts = [self.dataset.name, self.method, self.kernel.family]
        if self.kernel.outer_kernel:
            parts.append(self.kernel.outer_kernel)
        if self.kernel.measurement:
            parts.append(self.kernel.measurement)
        if self.circuit:
            parts.append(self.circuit)
            if self.tune_architecture:
                parts.append("arch-tuned")
            elif self.num_photons is not None:
                parts.append(
                    f"m{self.num_qubits}_l{self.num_layers}_n{self.num_photons}"
                )
            else:
                parts.append(f"q{self.num_qubits}_l{self.num_layers}")
        return "|".join(parts)


def _log_uniform(trial: optuna.Trial, name: str, bounds: list[float]) -> float:
    return trial.suggest_float(name, bounds[0], bounds[1], log=True)


def _sample_trial(trial: optuna.Trial, spec: StudySpec, hpo_cfg: dict) -> dict:
    """Sample every tuned quantity of one trial (ranges from ``hpo.ranges``)."""
    ranges = hpo_cfg["ranges"]
    sampled: dict[str, Any] = {}
    key = "feature_range_arccos" if spec.circuit in ARCCOS_CIRCUITS else "feature_range"
    sampled["min_range"] = trial.suggest_float("min_range", -ranges[key], 0.0)
    sampled["max_range"] = trial.suggest_float("max_range", 0.0, ranges[key])
    for name in METHOD_PARAMETERS[spec.method]:
        sampled[name] = _log_uniform(trial, name, ranges[name])
    if spec.kernel.outer_kernel is not None:
        for name in OUTER_KERNEL_PARAMETERS[spec.kernel.outer_kernel]:
            key = f"outer_{name}"
            sampled[key] = _log_uniform(trial, key, ranges[key])
    if spec.tune_architecture:
        architecture = hpo_cfg["architecture"]
        num_features = spec.dataset.num_features
        if spec.circuit in PHOTONIC_ARCHITECTURES:
            # Photonic counterpart of paper Sec. 4.2: the encoding needs d + 1
            # modes (one phase per feature mode plus the reference mode), so
            # the photon number takes the place of n_qubits as the size of
            # the state space. At most one photon per mode at the input.
            if "max_photons" not in architecture:
                raise ValueError(
                    "Architecture-tuned photonic studies need "
                    "hpo.architecture.max_photons."
                )
            largest = min(int(architecture["max_photons"]), spec.num_qubits)
            sampled["num_photons"] = trial.suggest_int(
                "num_photons", MIN_PHOTONS, largest
            )
        elif spec.circuit in QUBITS_EQUAL_FEATURES_ONLY:
            sampled["num_qubits"] = num_features
        else:
            # Paper Sec. 4.2: integer multiples of the number of features, up
            # to at most 15 qubits.
            largest = (architecture["max_qubits"] // num_features) * num_features
            sampled["num_qubits"] = trial.suggest_int(
                "num_qubits", num_features, largest, step=num_features
            )
        # QKMTuner samples the layer count on a log scale.
        sampled["num_layers"] = trial.suggest_int(
            "num_layers", 1, architecture["max_layers"], log=True
        )
    return sampled


def _encoding_for(spec: StudySpec, sampled: dict, parameter_seed: int, cache: dict):
    """Return the (cached) encoding of a trial (gate-based or photonic), or None if classical."""
    if spec.circuit is None:
        return None
    num_qubits = sampled.get("num_qubits", spec.num_qubits)
    num_layers = sampled.get("num_layers", spec.num_layers)
    num_photons = sampled.get("num_photons", spec.num_photons)
    key = (num_qubits, num_layers, num_photons)
    if key not in cache and spec.circuit in PHOTONIC_ARCHITECTURES:
        cache[key] = build_photonic_encoding(
            spec.circuit,
            num_qubits,
            num_photons,
            spec.dataset.num_features,
            num_layers,
            parameter_seed,
        )
    if key not in cache:
        cache[key] = build_encoding_circuit(
            spec.circuit,
            num_qubits,
            spec.dataset.num_features,
            num_layers,
            parameter_seed,
        )
    return cache[key]


def _scale_features(
    sampled: dict, encoding: EncodingCircuit | None, fit_on: np.ndarray, *others
):
    """Min-max scale features to the sampled range, fitted on ``fit_on``.

    Points outside the fitted range (validation or test data) can leave
    ``[min_range, max_range]``. For arccos encodings they are clipped to the
    circuit's feature bounds, because arccos is undefined outside [-1, 1];
    the paper does not say how it treats this case.
    """
    scaler = MinMaxScaler(feature_range=(sampled["min_range"], sampled["max_range"]))
    scaled = [scaler.fit_transform(fit_on)] + [scaler.transform(x) for x in others]
    if encoding is not None and encoding.feature_bounds is not None:
        scaled = [np.clip(x, *encoding.feature_bounds) for x in scaled]
    return scaled


def _kernel_parameters(spec: StudySpec, sampled: dict) -> dict:
    if spec.kernel.outer_kernel is None:
        return {}
    names = OUTER_KERNEL_PARAMETERS[spec.kernel.outer_kernel]
    return {name: sampled[f"outer_{name}"] for name in names}


def _fit_and_score(
    spec: StudySpec,
    sampled: dict,
    encoding: EncodingCircuit | None,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_eval: np.ndarray,
    hpo_cfg: dict,
    svc_seed: int,
    device,
):
    """Fit on one data set and return decision values on fit and eval points.

    Returns
    -------
    tuple
        ``(scores_fit, scores_eval, target_scaler, gram_fit, hit_iteration_cap)``.
        Regression scores are in the scaled target space.
    """
    scaled_fit, scaled_eval = _scale_features(sampled, encoding, x_fit, x_eval)
    # One simulation pass for fit and eval points together.
    embedded = embed(
        spec.kernel, encoding, np.vstack([scaled_fit, scaled_eval]), device
    )
    embedded_fit, embedded_eval = embedded[: len(x_fit)], embedded[len(x_fit) :]
    kernel_parameters = _kernel_parameters(spec, sampled)
    gram_fit = gram_matrix(spec.kernel, kernel_parameters, embedded_fit, embedded_fit)
    gram_eval = gram_matrix(spec.kernel, kernel_parameters, embedded_eval, embedded_fit)

    target_scaler = None
    targets = y_fit
    if spec.dataset.task == "regression":
        target_scaler = MinMaxScaler().fit(y_fit.reshape(-1, 1))
        targets = target_scaler.transform(y_fit.reshape(-1, 1)).ravel()
    estimator = build_estimator(
        spec.method,
        sampled,
        {"SVR": hpo_cfg["svr_max_iter"], "SVC": hpo_cfg["svc_max_iter"]},
        svc_seed,
    )
    hit_cap = fit_estimator(estimator, gram_fit, targets)
    scores_fit = decision_scores(estimator, spec.method, gram_fit)
    scores_eval = decision_scores(estimator, spec.method, gram_eval)
    return scores_fit, scores_eval, target_scaler, gram_fit, hit_cap


def _cross_validation_objective(
    spec: StudySpec,
    sampled: dict,
    encoding,
    folds,
    hpo_cfg: dict,
    svc_seed: int,
    device,
) -> tuple[float, int]:
    """Return ``min(mean, median)`` of the fold scores and the cap-hit count."""
    dataset = spec.dataset
    fold_scores, cap_hits = [], 0
    for train_index, validation_index in folds:
        _, scores, target_scaler, _, hit_cap = _fit_and_score(
            spec,
            sampled,
            encoding,
            dataset.x_train[train_index],
            dataset.y_train[train_index],
            dataset.x_train[validation_index],
            hpo_cfg,
            svc_seed,
            device,
        )
        cap_hits += int(hit_cap)
        y_validation = dataset.y_train[validation_index]
        if dataset.task == "classification":
            fold_scores.append(roc_auc_score(y_validation, scores))
        else:
            predictions = target_scaler.inverse_transform(scores.reshape(-1, 1)).ravel()
            fold_scores.append(-mean_squared_error(y_validation, predictions))
    return float(min(np.mean(fold_scores), np.median(fold_scores))), cap_hits


def _final_metrics(spec: StudySpec, sampled: dict, encoding, hpo_cfg, svc_seed, device):
    """Refit the best trial on the training set and score train and test."""
    dataset = spec.dataset
    scores_train, scores_test, target_scaler, gram_train, hit_cap = _fit_and_score(
        spec,
        sampled,
        encoding,
        dataset.x_train,
        dataset.y_train,
        dataset.x_test,
        hpo_cfg,
        svc_seed,
        device,
    )
    off_diagonal = gram_train[~np.eye(len(gram_train), dtype=bool)]
    metrics: dict[str, Any] = {
        "final_fit_hit_iteration_cap": bool(hit_cap),
        # Var of the off-diagonal Gram entries: flags ill-conditioned kernels
        # (all entries equal), the mechanism discussed around paper Fig. 9.
        "gram_train_offdiag_variance": float(np.var(off_diagonal)),
        "gram_train_offdiag_mean": float(np.mean(off_diagonal)),
    }
    if dataset.task == "classification":
        for split, targets, scores in (
            ("train", dataset.y_train, scores_train),
            ("test", dataset.y_test, scores_test),
        ):
            predicted = np.where(scores >= 0, 1, -1)
            metrics[f"roc_auc_{split}"] = float(roc_auc_score(targets, scores))
            # QKMTuner computes its reported ROC-AUC from hard predictions;
            # the paper text says "from prediction scores". Both are kept.
            metrics[f"roc_auc_from_labels_{split}"] = float(
                roc_auc_score(targets, predicted)
            )
            metrics[f"accuracy_{split}"] = float(accuracy_score(targets, predicted))
    else:
        for split, targets, scores in (
            ("train", dataset.y_train, scores_train),
            ("test", dataset.y_test, scores_test),
        ):
            scaled_targets = target_scaler.transform(targets.reshape(-1, 1)).ravel()
            raw_predictions = target_scaler.inverse_transform(
                scores.reshape(-1, 1)
            ).ravel()
            # Paper Sec. 3.3: MSE on targets scaled to [0, 1].
            metrics[f"mse_{split}"] = float(mean_squared_error(scaled_targets, scores))
            metrics[f"mse_raw_units_{split}"] = float(
                mean_squared_error(targets, raw_predictions)
            )
    return metrics, gram_train


def _parameter_importances(study: optuna.Study, seed: int) -> dict[str, float]:
    """Return fANOVA importances (paper Sec. 4.2, Hutter et al. 2014)."""
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(completed) < 2 or len({t.value for t in completed}) < 2:
        return {}
    evaluator = optuna.importance.FanovaImportanceEvaluator(seed=seed)
    importances = optuna.importance.get_param_importances(study, evaluator=evaluator)
    return {name: float(value) for name, value in importances.items()}


def run_study(
    spec: StudySpec,
    hpo_cfg: dict[str, Any],
    seeds: dict[str, int],
    device: torch.device | str,
    progress_label: str,
) -> tuple[dict[str, Any], np.ndarray]:
    """Tune one model and evaluate its best trial.

    Parameters
    ----------
    spec : StudySpec
        Model to tune.
    hpo_cfg : dict
        Required keys: ``n_trials``, ``cv_folds``, ``svr_max_iter``, ``svc_max_iter``, ``ranges``
        (search bounds) and, for architecture-tuned studies, ``architecture``.
    seeds : dict
        Resolved integer seeds: ``cv``, ``sampler``, ``parameter``, ``svc``.
    device : torch.device or str
        Simulation device.
    progress_label : str
        Prefix for the per-trial log lines (for example ``"study 3/36"``).

    Returns
    -------
    tuple
        ``(row, gram_train)``: a flat result dictionary (identifiers, best
        hyperparameters, cross-validation objective, train and test metrics,
        hyperparameter importances, and under ``trial_history`` the list of
        all trials with their state, objective value and parameters) and the
        training Gram matrix of the refitted best model.

    Raises
    ------
    RuntimeError
        If no trial completed.
    """
    dataset = spec.dataset
    n_trials = int(hpo_cfg["n_trials"])
    splitter_class = StratifiedKFold if dataset.task == "classification" else KFold
    splitter = splitter_class(
        n_splits=int(hpo_cfg["cv_folds"]), shuffle=True, random_state=seeds["cv"]
    )
    folds = list(splitter.split(dataset.x_train, dataset.y_train))
    circuit_cache: dict = {}
    cap_hits_by_trial: dict[int, int] = {}
    started = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        sampled = _sample_trial(trial, spec, hpo_cfg)
        encoding = _encoding_for(spec, sampled, seeds["parameter"], circuit_cache)
        try:
            value, cap_hits = _cross_validation_objective(
                spec, sampled, encoding, folds, hpo_cfg, seeds["svc"], device
            )
        except GramMatrixNotPositiveDefiniteError:
            # KRR could not be solved for this regularization: failed trial.
            return float("nan")
        cap_hits_by_trial[trial.number] = cap_hits
        return value

    def log_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        best = "nan"
        try:
            best = f"{study.best_value:.6g}"
        except ValueError:
            pass
        value = float("nan") if trial.value is None else trial.value
        logger.info(
            "TRAIN_TRIAL_COMPLETED | %s | study=%s | trial=%d/%d | objective=%.6g | "
            "best=%s",
            progress_label,
            spec.study_id,
            trial.number + 1,
            n_trials,
            value,
            best,
        )

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seeds["sampler"])
    )
    study.optimize(objective, n_trials=n_trials, callbacks=[log_trial])

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError(f"No trial completed for study {spec.study_id}.")
    best_trial = study.best_trial
    sampled = dict(best_trial.params)
    if spec.tune_architecture and spec.circuit in QUBITS_EQUAL_FEATURES_ONLY:
        sampled["num_qubits"] = dataset.num_features
    encoding = _encoding_for(spec, sampled, seeds["parameter"], circuit_cache)

    logger.info("EVALUATION_STARTED | %s | study=%s", progress_label, spec.study_id)
    metrics, gram_train = _final_metrics(
        spec, sampled, encoding, hpo_cfg, seeds["svc"], device
    )
    row: dict[str, Any] = {
        "study_id": spec.study_id,
        "dataset": dataset.name,
        "family": dataset.family,
        "variable": dataset.variable,
        "task": dataset.task,
        "num_features": dataset.num_features,
        "method": spec.method,
        "kernel": spec.kernel.family,
        "outer_kernel": spec.kernel.outer_kernel,
        "measurement": spec.kernel.measurement,
        "circuit": spec.circuit,
        "num_qubits": sampled.get("num_qubits", spec.num_qubits),
        "num_layers": sampled.get("num_layers", spec.num_layers),
        "num_photons": sampled.get("num_photons", spec.num_photons),
        "tune_architecture": spec.tune_architecture,
        "n_trials": n_trials,
        "n_trials_completed": len(completed),
        "n_trials_failed": n_trials - len(completed),
        "n_trials_hit_iteration_cap": sum(1 for v in cap_hits_by_trial.values() if v),
        "cv_objective": float(study.best_value),
        "best_trial_number": int(best_trial.number),
        # w_e of paper Eq. (9).
        "feature_width": sampled["max_range"] - sampled["min_range"],
        "wall_seconds": time.perf_counter() - started,
    }
    for name, value in best_trial.params.items():
        row[f"param_{name}"] = value
    row.update(metrics)
    for name, value in _parameter_importances(study, seeds["sampler"]).items():
        row[f"importance_{name}"] = value
    # Paper Fig. 5 reports one importance for w_e, while Optuna samples
    # min_range and max_range separately; the trial history allows
    # importances on such derived parameters afterwards. The runner removes
    # it from the row and stores it on its own.
    row["trial_history"] = [
        {
            "number": trial.number,
            "state": trial.state.name,
            "value": trial.value,
            "params": dict(trial.params),
        }
        for trial in study.trials
    ]
    primary = "roc_auc_test" if dataset.task == "classification" else "mse_test"
    logger.info(
        "EVALUATION_COMPLETED | %s | study=%s | cv_objective=%.6g | %s=%.6g | "
        "seconds=%.1f",
        progress_label,
        spec.study_id,
        row["cv_objective"],
        primary,
        row[primary],
        row["wall_seconds"],
    )
    if not math.isfinite(row[primary]):
        raise RuntimeError(f"Non-finite {primary} for study {spec.study_id}.")
    return row, gram_train
