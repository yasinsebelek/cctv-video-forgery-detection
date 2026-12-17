"""Model 3: Support Vector Machine (RBF Kernel + Camera-Disjoint Platt Sigmoid Calibration)."""

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import RANDOM_SEED
from models.base import BaseMLModel, compute_class_weight_dict, make_group_splits


class SVMRBFModel(BaseMLModel):
    """RBF-kernel SVM with zero-leakage camera-disjoint Platt sigmoid probability calibration."""

    model_key = "svm"
    display_name = "SVM (RBF)"
    tuning_grid: List[Dict[str, Any]] = [
        {"C": 0.1, "gamma": "scale"},
        {"C": 1.0, "gamma": "scale"},
        {"C": 5.0, "gamma": "scale"},
        {"C": 1.0, "gamma": 0.01},
        {"C": 5.0, "gamma": 0.01},
        {"C": 1.0, "gamma": 0.005},
    ]

    def build(
        self,
        y_train: np.ndarray,
        train_groups: np.ndarray,
        X_train: np.ndarray,
        auth_weight: float = 1.0,
        params: Optional[Dict[str, Any]] = None,
        calibrate_svm: bool = True,
    ) -> BaseEstimator:
        p = params or {}
        c_val = float(p.get("C", 1.0))
        gamma_val = p.get("gamma", "scale")
        cw = compute_class_weight_dict(y_train, auth_weight=auth_weight)

        if not calibrate_svm:
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            C=c_val,
                            gamma=gamma_val,
                            class_weight=cw,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            )

        cal_splits = make_group_splits(X_train, y_train, train_groups, max_splits=5)
        cal_svc = CalibratedClassifierCV(
            estimator=SVC(
                kernel="rbf",
                C=c_val,
                gamma=gamma_val,
                random_state=RANDOM_SEED,
            ),
            method="sigmoid",
            cv=cal_splits,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", cal_svc)])

    def fit(
        self,
        estimator: BaseEstimator,
        X_train: np.ndarray,
        y_train: np.ndarray,
        auth_weight: float = 1.0,
    ) -> BaseEstimator:
        if isinstance(estimator, Pipeline) and isinstance(estimator.named_steps.get("clf"), CalibratedClassifierCV):
            cw = compute_class_weight_dict(y_train, auth_weight=auth_weight)
            sw = np.where(y_train == 0, cw[0], cw[1])
            estimator.fit(X_train, y_train, clf__sample_weight=sw)
        else:
            estimator.fit(X_train, y_train)
        return estimator
