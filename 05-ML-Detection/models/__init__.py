"""Modular Phase-5 ML model registry and unified public API.

Each of the 4 algorithms lives in its own dedicated module:
  - models/logistic_regression.py -> LogisticRegressionModel
  - models/random_forest.py       -> RandomForestModel
  - models/svm_rbf.py             -> SVMRBFModel
  - models/gradient_boosting.py   -> GradientBoostingModel
Shared zero-leakage tuning, weighting, and inspection helpers live in:
  - models/base.py
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import BaseEstimator

from models.base import (
    BaseMLModel,
    compute_class_weight_dict,
    compute_fold_permutation_importance,
    extract_feature_importance,
    make_group_splits,
    predict_with_scores,
)
from models.gradient_boosting import GradientBoostingModel
from models.logistic_regression import LogisticRegressionModel
from models.random_forest import RandomForestModel
from models.svm_rbf import SVMRBFModel

MODEL_REGISTRY: Dict[str, BaseMLModel] = {
    "logistic_regression": LogisticRegressionModel(),
    "random_forest": RandomForestModel(),
    "svm": SVMRBFModel(),
    "gradient_boosting": GradientBoostingModel(),
}

TUNING_GRIDS: Dict[str, List[Dict[str, Any]]] = {
    key: spec.tuning_grid for key, spec in MODEL_REGISTRY.items()
}


def get_model_spec(model_key: str) -> BaseMLModel:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown ML algorithm: {model_key}")
    return MODEL_REGISTRY[model_key]


def build_estimator(
    model_key: str,
    y_train: np.ndarray,
    train_groups: np.ndarray,
    X_train: np.ndarray,
    auth_weight: float = 1.0,
    params: Optional[Dict[str, Any]] = None,
    calibrate_svm: bool = True,
) -> BaseEstimator:
    """Create a fresh untrained estimator for `model_key`."""
    return get_model_spec(model_key).build(
        y_train=y_train,
        train_groups=train_groups,
        X_train=X_train,
        auth_weight=auth_weight,
        params=params,
        calibrate_svm=calibrate_svm,
    )


def fit_estimator(
    estimator: BaseEstimator,
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    auth_weight: float = 1.0,
) -> BaseEstimator:
    """Fit `estimator` strictly on training samples using the model's weighting strategy."""
    return get_model_spec(model_key).fit(
        estimator=estimator,
        X_train=X_train,
        y_train=y_train,
        auth_weight=auth_weight,
    )


def fit_with_optional_nested_tuning(
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_groups: np.ndarray,
    tune: bool = True,
    auth_weight: float = 1.0,
) -> Tuple[BaseEstimator, Dict[str, Any]]:
    """Fit on training cameras; if `tune=True`, pick best hyperparams via inner camera-disjoint CV."""
    return get_model_spec(model_key).fit_with_optional_nested_tuning(
        X_train=X_train,
        y_train=y_train,
        train_groups=train_groups,
        tune=tune,
        auth_weight=auth_weight,
    )


def export_model_internals(
    model_key: str,
    estimator: BaseEstimator,
    feature_names: Sequence[str],
    out_dir: Path,
    tag: str = "fold1",
) -> List[Path]:
    """Export human-readable trees (.txt & .png) for RF/GB and signed weights CSV for LR."""
    internals_dir = out_dir / "model_internals"
    internals_dir.mkdir(parents=True, exist_ok=True)
    return get_model_spec(model_key).export_internals(
        estimator=estimator,
        feature_names=feature_names,
        internals_dir=internals_dir,
        tag=tag,
    )


__all__ = [
    "BaseMLModel",
    "GradientBoostingModel",
    "LogisticRegressionModel",
    "MODEL_REGISTRY",
    "RandomForestModel",
    "SVMRBFModel",
    "TUNING_GRIDS",
    "build_estimator",
    "compute_class_weight_dict",
    "compute_fold_permutation_importance",
    "export_model_internals",
    "extract_feature_importance",
    "fit_estimator",
    "fit_with_optional_nested_tuning",
    "get_model_spec",
    "make_group_splits",
    "predict_with_scores",
]
