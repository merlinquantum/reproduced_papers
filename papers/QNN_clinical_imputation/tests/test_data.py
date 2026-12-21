from __future__ import annotations

import json

import numpy as np
import torch
from common import PROJECT_DIR, load_runtime_ready_config
from lib import data, imputation

from runtime_lib.config import deep_update


def _smoke_config() -> dict:
    cfg = load_runtime_ready_config()
    overlay = json.loads(
        (PROJECT_DIR / "configs" / "smoke.json").read_text(encoding="utf-8")
    )
    return deep_update(cfg, overlay)


def test_one_batch_from_the_dataloader():
    cfg = _smoke_config()
    loader = data.build_dataloader(cfg, split="train")
    features, observed, outcome = next(iter(loader))
    assert features.shape == (64, 6)
    assert observed.shape == (64, 6)
    assert outcome.shape == (64,)
    assert torch.equal(torch.isnan(features), ~observed)


def test_folds_are_disjoint_and_masked_at_the_configured_rate():
    cfg = _smoke_config()
    table = data.load_table(cfg)
    folds = data.make_folds(table, cfg["dataset"], seed=3)
    assert len(folds) == 2
    assert sum(fold.test_complete.shape[0] for fold in folds) == table.features.shape[0]
    rates = [np.isnan(fold.train_masked).mean() for fold in folds]
    assert all(abs(rate - 0.3) < 0.05 for rate in rates)
    again = data.make_folds(table, cfg["dataset"], seed=3)
    assert np.array_equal(
        np.isnan(folds[0].train_masked), np.isnan(again[0].train_masked)
    )


def test_classical_imputer_is_fitted_on_training_split_only():
    cfg = _smoke_config()
    fold = data.make_folds(data.load_table(cfg), cfg["dataset"], seed=0)[0]
    imputer = imputation.build_classical_imputer(
        {"name": "mean", "type": "classical", "imputer": "mean", "options": {}}, seed=0
    )
    imputer.fit(fold.train_masked)
    imputed_test = imputer.transform(fold.test_masked)
    column = 0
    missing = np.isnan(fold.test_masked[:, column])
    assert np.allclose(
        imputed_test[missing, column], np.nanmean(fold.train_masked[:, column])
    )


def test_evaluate_fold_reports_every_method():
    cfg = _smoke_config()
    cfg["methods"] = [
        m for m in cfg["methods"] if m["name"] in ("actual", "missforest", "dense_8")
    ]
    fold = data.make_folds(data.load_table(cfg), cfg["dataset"], seed=0)[0]
    metrics, curves = imputation.evaluate_fold(fold, cfg, seed=0)
    assert set(metrics["methods"]) == {"actual", "missforest", "dense_8"}
    assert metrics["methods"]["actual"]["target_rmse"] == 0.0
    assert 0.0 <= metrics["methods"]["dense_8"]["auc"] <= 1.0
    assert metrics["target_feature"] in fold.feature_names
    assert set(curves) == {"dense_8"}
