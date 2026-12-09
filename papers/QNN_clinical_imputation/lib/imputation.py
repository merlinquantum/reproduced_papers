"""Imputation methods and downstream scoring (paper Sec. III C-E, Table II).

Classical imputers are fitted on the observed entries of the training split
and applied to the masked test split. Network methods follow the one-feature
protocol: the target feature is imputed by a regression network trained on
the training split, all other features keep the base imputer's values.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import torch
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from runtime_lib.dtypes import dtype_torch

from .data import Fold
from .training import fit_regressor

logger = logging.getLogger(__name__)

CLASSICAL_IMPUTERS = ("zero", "mean", "knn", "mice", "missforest", "deep_mice")


def build_classical_imputer(method: dict, seed: int):
    """Build a scikit-learn imputer for one classical method.

    Parameters
    ----------
    method : dict
        Method config with ``imputer`` (one of ``CLASSICAL_IMPUTERS``) and the
        options that imputer needs under ``options``.
    seed : int
        Random state of stochastic imputers.

    Returns
    -------
    sklearn.base.TransformerMixin
        Unfitted imputer with ``fit`` and ``transform``.
    """
    kind = method["imputer"]
    options = method["options"]
    if kind == "zero":
        return SimpleImputer(strategy="constant", fill_value=0.0)
    if kind == "mean":
        return SimpleImputer(strategy="mean")
    if kind == "knn":
        return KNNImputer(n_neighbors=options["n_neighbors"])
    if kind == "mice":
        return IterativeImputer(
            estimator=BayesianRidge(), max_iter=options["max_iter"], random_state=seed
        )
    if kind == "missforest":
        forest = RandomForestRegressor(
            n_estimators=options["n_estimators"],
            n_jobs=options["n_jobs"],
            random_state=seed,
        )
        return IterativeImputer(
            estimator=forest, max_iter=options["max_iter"], random_state=seed
        )
    if kind == "deep_mice":
        network = MLPRegressor(
            hidden_layer_sizes=tuple(options["hidden_layer_sizes"]),
            max_iter=options["network_epochs"],
            random_state=seed,
        )
        # The network needs standardised inputs and targets; the imputer
        # itself works in the original units.
        estimator = TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), network),
            transformer=StandardScaler(),
        )
        return IterativeImputer(
            estimator=estimator, max_iter=options["max_iter"], random_state=seed
        )
    raise ValueError(f"imputer must be one of {CLASSICAL_IMPUTERS}, got {kind!r}")


def downstream_auc(
    train_features: np.ndarray,
    train_outcome: np.ndarray,
    test_features: np.ndarray,
    test_outcome: np.ndarray,
    classifier_cfg: dict,
    seed: int,
) -> float:
    """Train the fixed downstream classifier and return its test AUC.

    The paper does not name the classifier; XGBoost with default parameters
    is taken from its ref. [27] (Kazdaghli et al.).

    Parameters
    ----------
    train_features, test_features : numpy.ndarray
        Imputed feature matrices.
    train_outcome, test_outcome : numpy.ndarray
        Binary labels.
    classifier_cfg : dict
        Keys ``name`` (``"xgboost"``) and ``n_jobs``.
    seed : int
        Random state of the classifier.

    Returns
    -------
    float
        Area under the ROC curve for label 1 on the test split.
    """
    if classifier_cfg["name"] != "xgboost":
        raise ValueError(
            f"unsupported downstream classifier: {classifier_cfg['name']!r}"
        )
    from xgboost import XGBClassifier

    classifier = XGBClassifier(random_state=seed, n_jobs=classifier_cfg["n_jobs"])
    classifier.fit(train_features, train_outcome)
    return float(
        roc_auc_score(test_outcome, classifier.predict_proba(test_features)[:, 1])
    )


def _masked_rmse(
    imputed: np.ndarray, complete: np.ndarray, masked: np.ndarray
) -> float:
    """Root mean squared error over the entries where ``masked`` is True."""
    if not masked.any():
        return float("nan")
    return float(np.sqrt(np.mean((imputed[masked] - complete[masked]) ** 2)))


def select_target_feature(
    train_features: np.ndarray,
    train_outcome: np.ndarray,
    target_cfg: dict,
    names: list[str],
    seed: int,
) -> int:
    """Pick the feature imputed by the network methods.

    Parameters
    ----------
    train_features : numpy.ndarray
        Base-imputed training features.
    train_outcome : numpy.ndarray
        Training labels.
    target_cfg : dict
        ``selection`` is ``"gini"`` (highest Gini importance of a random
        forest classifier fitted on the training split, paper Sec. III E) or
        ``"name"`` with the column given in ``name``.
    names : list[str]
        Feature names.
    seed : int
        Random state of the forest.

    Returns
    -------
    int
        Column index of the target feature.
    """
    if target_cfg["selection"] == "name":
        return names.index(target_cfg["name"])
    if target_cfg["selection"] != "gini":
        raise ValueError(f"unknown target selection: {target_cfg['selection']!r}")
    forest = RandomForestClassifier(
        n_estimators=target_cfg["n_estimators"],
        criterion="gini",
        n_jobs=target_cfg["n_jobs"],
        random_state=seed,
    )
    forest.fit(train_features, train_outcome)
    return int(np.argmax(forest.feature_importances_))


def _network_imputation(
    method: dict,
    fold: Fold,
    base_train: np.ndarray,
    base_test: np.ndarray,
    target: int,
    cfg: dict,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Impute the target feature with a regression network."""
    device = torch.device(cfg["device"])
    dtype = dtype_torch(cfg["dtype"])
    if dtype is None:
        raise ValueError(f"cfg['dtype'] must name a torch dtype, got {cfg['dtype']!r}")
    other = [column for column in range(base_train.shape[1]) if column != target]
    observed_rows = np.flatnonzero(~np.isnan(fold.train_masked[:, target]))

    # A fixed validation part of the observed training rows selects the
    # learning rate; the test split is never used for selection.
    rng = np.random.default_rng([seed, fold.index, 1])
    shuffled = rng.permutation(observed_rows)
    n_validation = int(round(method["training"]["validation_fraction"] * len(shuffled)))
    if not 0 < n_validation < len(shuffled):
        raise ValueError("validation_fraction leaves no training or no validation rows")
    validation_rows, fit_rows = shuffled[:n_validation], shuffled[n_validation:]

    input_mean = base_train[fit_rows][:, other].mean(axis=0)
    input_std = base_train[fit_rows][:, other].std(axis=0)
    target_mean = fold.train_masked[fit_rows, target].mean()
    target_std = fold.train_masked[fit_rows, target].std()

    def inputs_of(matrix: np.ndarray, rows: np.ndarray) -> torch.Tensor:
        scaled = (matrix[rows][:, other] - input_mean) / input_std
        return torch.as_tensor(scaled, dtype=dtype, device=device)

    def targets_of(rows: np.ndarray) -> torch.Tensor:
        scaled = (fold.train_masked[rows, target] - target_mean) / target_std
        return torch.as_tensor(scaled, dtype=dtype, device=device)

    tensors = {
        "train_x": inputs_of(base_train, fit_rows),
        "train_y": targets_of(fit_rows),
        "validation_x": inputs_of(base_train, validation_rows),
        "validation_y": targets_of(validation_rows),
    }
    label = f"method={method['name']} fold={fold.index}"
    model, report = fit_regressor(
        len(other), method["model"], method["training"], tensors, seed, label
    )
    report["target_std"] = float(target_std)
    report["fit_rows"] = int(len(fit_rows))
    report["validation_rows"] = int(len(validation_rows))

    model.eval()
    imputed_train, imputed_test = base_train.copy(), base_test.copy()
    with torch.no_grad():
        for imputed, masked in (
            (imputed_train, fold.train_masked),
            (imputed_test, fold.test_masked),
        ):
            missing_rows = np.flatnonzero(np.isnan(masked[:, target]))
            if len(missing_rows) == 0:
                continue
            prediction = model(inputs_of(imputed, missing_rows)).cpu().numpy()
            imputed[missing_rows, target] = prediction * target_std + target_mean
    return imputed_train, imputed_test, report


def evaluate_fold(fold: Fold, cfg: dict, seed: int) -> tuple[dict, dict]:
    """Run every configured method on one fold.

    Parameters
    ----------
    fold : Fold
        Train/test split with masks.
    cfg : dict
        Resolved configuration with ``methods``, ``one_feature``,
        ``downstream``, ``device`` and ``dtype``.
    seed : int
        Seed of the run.

    Returns
    -------
    tuple[dict, dict]
        Fold metrics (per method: AUC, RMSE of the target feature on masked
        test entries in original units, fit time) and the training curves of
        the network methods.
    """
    classifier_cfg = cfg["downstream"]
    methods = cfg["methods"]
    names = [method["name"] for method in methods]
    if len(set(names)) != len(names):
        raise ValueError(f"method names must be unique, got {names}")
    one_feature = cfg["one_feature"]
    base_name = one_feature["base_method"]
    network_methods = [method for method in methods if method["type"] == "network"]
    if network_methods and base_name not in names:
        raise ValueError(
            f"one_feature.base_method {base_name!r} is not a configured method"
        )

    imputations: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    seconds: dict[str, float] = {}
    for method in methods:
        if method["type"] == "reference":
            imputations[method["name"]] = (fold.train_complete, fold.test_complete)
            seconds[method["name"]] = 0.0
        elif method["type"] == "classical":
            started = time.perf_counter()
            imputer = build_classical_imputer(method, seed)
            imputed_train = imputer.fit_transform(fold.train_masked)
            imputed_test = imputer.transform(fold.test_masked)
            imputations[method["name"]] = (imputed_train, imputed_test)
            seconds[method["name"]] = time.perf_counter() - started
            logger.info(
                "IMPUTER_FITTED | method=%s | fold=%d | seconds=%.1f",
                method["name"],
                fold.index,
                seconds[method["name"]],
            )
        elif method["type"] != "network":
            raise ValueError(f"unknown method type: {method['type']!r}")

    target = None
    curves: dict[str, dict] = {}
    if base_name in imputations:
        base_train, base_test = imputations[base_name]
        target = select_target_feature(
            base_train,
            fold.train_outcome,
            one_feature["target"],
            fold.feature_names,
            seed,
        )
        logger.info(
            "TARGET_FEATURE_SELECTED | fold=%d | feature=%s",
            fold.index,
            fold.feature_names[target],
        )
        for method in network_methods:
            started = time.perf_counter()
            imputed_train, imputed_test, report = _network_imputation(
                method, fold, base_train, base_test, target, cfg, seed
            )
            imputations[method["name"]] = (imputed_train, imputed_test)
            seconds[method["name"]] = time.perf_counter() - started
            curves[method["name"]] = report

    results: dict[str, dict] = {}
    for name in names:
        imputed_train, imputed_test = imputations[name]
        auc = downstream_auc(
            imputed_train,
            fold.train_outcome,
            imputed_test,
            fold.test_outcome,
            classifier_cfg,
            seed,
        )
        entry = {"auc": auc, "seconds": seconds[name]}
        if target is not None:
            masked = np.isnan(fold.test_masked[:, target])
            entry["target_rmse"] = _masked_rmse(
                imputed_test[:, target], fold.test_complete[:, target], masked
            )
        results[name] = entry
        logger.info(
            "EVALUATION_COMPLETED | split=test | fold=%d | method=%s | auc=%.6f | target_rmse=%s",
            fold.index,
            name,
            auc,
            entry.get("target_rmse"),
        )
    fold_metrics = {
        "fold": fold.index,
        "target_feature": None if target is None else fold.feature_names[target],
        "train_rows": int(fold.train_complete.shape[0]),
        "test_rows": int(fold.test_complete.shape[0]),
        "methods": results,
    }
    return fold_metrics, curves
