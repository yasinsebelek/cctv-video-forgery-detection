"""Shared utilities, base interface, zero-leakage nested tuning, and inspection helpers for Phase 5 ML models."""

import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cctv_mpl_cache"))
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from config import RANDOM_SEED


def compute_class_weight_dict(y_train: np.ndarray, auth_weight: float = 1.0) -> Dict[int, float]:
    """Compute balanced class weight dict scaled by `auth_weight` for authentic class (0)."""
    n0 = max(1, int((y_train == 0).sum()))
    n1 = max(1, int((y_train == 1).sum()))
    w0 = (float(n1) / float(n0)) * float(auth_weight)
    return {0: w0, 1: 1.0}


def make_group_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    max_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create strictly camera-disjoint inner folds where every train/val fold has both classes."""
    unique_cams = sorted(set(str(g) for g in groups))
    n_cams = len(unique_cams)
    n_splits = min(max_splits, max(2, n_cams // 2))
    gkf = GroupKFold(n_splits=n_splits)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        if len(set(y[tr_idx])) == 2 and len(set(y[va_idx])) == 2:
            tr_cams = set(groups[tr_idx])
            va_cams = set(groups[va_idx])
            assert tr_cams.isdisjoint(va_cams), "Inner CV camera leakage detected!"
            splits.append((tr_idx, va_idx))
    if len(splits) < 2:
        gkf2 = GroupKFold(n_splits=2)
        splits = list(gkf2.split(X, y, groups=groups))
    return splits


class BaseMLModel(ABC):
    """Abstract base class implemented by each of the 4 Phase-5 ML algorithms."""

    model_key: str
    display_name: str
    tuning_grid: List[Dict[str, Any]]

    def prepare_inner_search_params(self, cand: Dict[str, Any]) -> Dict[str, Any]:
        """Optional hook to adjust candidate params during inner nested CV search."""
        return dict(cand)

    @abstractmethod
    def build(
        self,
        y_train: np.ndarray,
        train_groups: np.ndarray,
        X_train: np.ndarray,
        auth_weight: float = 1.0,
        params: Optional[Dict[str, Any]] = None,
        calibrate_svm: bool = True,
    ) -> BaseEstimator:
        """Create a fresh untrained scikit-learn estimator."""

    def fit(
        self,
        estimator: BaseEstimator,
        X_train: np.ndarray,
        y_train: np.ndarray,
        auth_weight: float = 1.0,
    ) -> BaseEstimator:
        """Fit estimator strictly on training data (override when sample_weight is required)."""
        estimator.fit(X_train, y_train)
        return estimator

    def fit_with_optional_nested_tuning(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        train_groups: np.ndarray,
        tune: bool = True,
        auth_weight: float = 1.0,
    ) -> Tuple[BaseEstimator, Dict[str, Any]]:
        """Fit on training cameras; if `tune=True`, select hyperparams via inner camera-disjoint CV."""
        best_params: Dict[str, Any] = {}

        if tune and self.tuning_grid:
            inner_splits = make_group_splits(X_train, y_train, train_groups, max_splits=3)
            best_score = -1.0
            best_params = dict(self.tuning_grid[0])

            for cand in self.tuning_grid:
                search_cand = self.prepare_inner_search_params(cand)
                scores: List[float] = []
                for tr_idx, va_idx in inner_splits:
                    est_in = self.build(
                        y_train[tr_idx],
                        train_groups[tr_idx],
                        X_train[tr_idx],
                        auth_weight=auth_weight,
                        params=search_cand,
                        calibrate_svm=False,
                    )
                    self.fit(est_in, X_train[tr_idx], y_train[tr_idx], auth_weight=auth_weight)
                    va_pred = est_in.predict(X_train[va_idx])
                    scores.append(float(balanced_accuracy_score(y_train[va_idx], va_pred)))

                mean_sc = float(np.mean(scores))
                if mean_sc > best_score:
                    best_score = mean_sc
                    best_params = dict(cand)

        final_est = self.build(
            y_train,
            train_groups,
            X_train,
            auth_weight=auth_weight,
            params=best_params,
            calibrate_svm=True,
        )
        self.fit(final_est, X_train, y_train, auth_weight=auth_weight)
        return final_est, best_params

    def export_internals(
        self,
        estimator: BaseEstimator,
        feature_names: Sequence[str],
        internals_dir: Path,
        tag: str = "fold1",
    ) -> List[Path]:
        """Optional hook to export human-readable trees or feature weights."""
        return []


def predict_with_scores(estimator: BaseEstimator, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (y_pred, calibrated_forgery_probability) on unseen test samples."""
    y_pred = estimator.predict(X_test)
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X_test)[:, 1]
    elif hasattr(estimator, "decision_function"):
        raw = estimator.decision_function(X_test)
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
    else:
        probs = y_pred.astype(np.float64)
    return y_pred, probs


def extract_feature_importance(estimator: BaseEstimator) -> Optional[np.ndarray]:
    """Return normalized intrinsic importance (LR |coef_|, RF/GB feature_importances_)."""
    clf = estimator.named_steps["clf"] if isinstance(estimator, Pipeline) else estimator
    raw: Optional[np.ndarray] = None
    if hasattr(clf, "feature_importances_"):
        raw = np.abs(np.asarray(clf.feature_importances_, dtype=np.float64))
    elif hasattr(clf, "coef_"):
        raw = np.abs(np.asarray(clf.coef_, dtype=np.float64).ravel())
    if raw is None or raw.size == 0:
        return None
    total = float(raw.sum())
    return raw / total if total > 0.0 else raw


def compute_fold_permutation_importance(
    estimator: BaseEstimator,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_repeats: int = 8,
) -> np.ndarray:
    """Model-agnostic Permutation Importance (works on ALL 4 models including RBF SVM)."""
    res = permutation_importance(
        estimator,
        X_test,
        y_test,
        scoring="balanced_accuracy",
        n_repeats=n_repeats,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    return np.asarray(res.importances_mean, dtype=np.float64)
