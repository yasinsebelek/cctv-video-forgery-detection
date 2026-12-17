"""Model 1: Logistic Regression (L2 Regularized Linear Classifier with StandardScaler)."""

import csv
import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import RANDOM_SEED
from models.base import BaseMLModel, compute_class_weight_dict

_LR_SUPPORTS_ALPHA: bool = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


class LogisticRegressionModel(BaseMLModel):
    """L2-regularized Logistic Regression over all 133 standardized forensic features."""

    model_key = "logistic_regression"
    display_name = "Logistic Regression"
    tuning_grid: List[Dict[str, Any]] = [
        {"C": 0.01},
        {"C": 0.1},
        {"C": 1.0},
        {"C": 10.0},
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
        cw = compute_class_weight_dict(y_train, auth_weight=auth_weight)

        lr_kwargs: Dict[str, Any] = {
            "class_weight": cw,
            "max_iter": 2000,
            "random_state": RANDOM_SEED,
        }
        if _LR_SUPPORTS_ALPHA:
            lr_kwargs["alpha"] = 1.0 / c_val
        else:
            lr_kwargs["C"] = c_val

        return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(**lr_kwargs))])

    def export_internals(
        self,
        estimator: BaseEstimator,
        feature_names: Sequence[str],
        internals_dir: Path,
        tag: str = "fold1",
    ) -> List[Path]:
        """Export signed linear feature weights (positive -> FORGED, negative -> AUTHENTIC) to CSV."""
        if not isinstance(estimator, Pipeline):
            return []

        clf = estimator.named_steps["clf"]
        coefs = np.asarray(clf.coef_, dtype=np.float64).ravel()
        intercept = float(np.asarray(clf.intercept_, dtype=np.float64).ravel()[0])
        csv_path = internals_dir / f"logistic_regression_weights_{tag}.csv"

        rows = sorted(
            [
                {
                    "feature": fname,
                    "weight": float(w),
                    "abs_weight": abs(float(w)),
                    "direction": "FORGED (+)" if w > 0 else ("AUTHENTIC (-)" if w < 0 else "NEUTRAL"),
                    "intercept": intercept,
                }
                for fname, w in zip(feature_names, coefs)
            ],
            key=lambda r: r["abs_weight"],
            reverse=True,
        )

        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["feature", "weight", "abs_weight", "direction", "intercept"])
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    {
                        "feature": r["feature"],
                        "weight": f"{r['weight']:.6f}",
                        "abs_weight": f"{r['abs_weight']:.6f}",
                        "direction": r["direction"],
                        "intercept": f"{r['intercept']:.6f}",
                    }
                )
        return [csv_path]
