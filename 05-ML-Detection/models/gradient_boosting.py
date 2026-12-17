"""Model 4: Gradient Boosting (Sequential Residual Decision Trees with Sample Weighting)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import export_text, plot_tree

from config import RANDOM_SEED
from models.base import BaseMLModel, compute_class_weight_dict


class GradientBoostingModel(BaseMLModel):
    """Cost-sensitive Gradient Boosting classifier with first-step tree export support."""

    model_key = "gradient_boosting"
    display_name = "Gradient Boosting"
    tuning_grid: List[Dict[str, Any]] = [
        {"max_depth": 2, "learning_rate": 0.03, "n_estimators": 100, "min_samples_leaf": 4},
        {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 120, "min_samples_leaf": 3},
        {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 100, "min_samples_leaf": 4},
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 150, "min_samples_leaf": 3},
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
        return GradientBoostingClassifier(
            n_estimators=int(p.get("n_estimators", 150)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_depth=int(p.get("max_depth", 3)),
            subsample=0.8,
            min_samples_leaf=int(p.get("min_samples_leaf", 3)),
            random_state=RANDOM_SEED,
        )

    def fit(
        self,
        estimator: BaseEstimator,
        X_train: np.ndarray,
        y_train: np.ndarray,
        auth_weight: float = 1.0,
    ) -> BaseEstimator:
        cw = compute_class_weight_dict(y_train, auth_weight=auth_weight)
        sw = np.where(y_train == 0, cw[0], cw[1])
        estimator.fit(X_train, y_train, sample_weight=sw)
        return estimator

    def export_internals(
        self,
        estimator: BaseEstimator,
        feature_names: Sequence[str],
        internals_dir: Path,
        tag: str = "fold1",
    ) -> List[Path]:
        """Export Step #0 boosting tree text rules and visualization."""
        if not hasattr(estimator, "estimators_"):
            return []

        tree = estimator.estimators_[0, 0]
        saved: List[Path] = []

        txt_path = internals_dir / f"gradient_boosting_tree0_{tag}.txt"
        txt_path.write_text(
            export_text(tree, feature_names=list(feature_names), decimals=4),
            encoding="utf-8",
        )
        saved.append(txt_path)

        png_path = internals_dir / f"gradient_boosting_tree0_{tag}.png"
        fig, ax = plt.subplots(figsize=(16, 7.5))
        plot_tree(
            tree,
            feature_names=list(feature_names),
            filled=True,
            rounded=True,
            fontsize=9,
            ax=ax,
        )
        ax.set_title("Gradient Boosting — Step #0 Decision Tree (Initial Correction)", fontsize=12, fontweight="bold")
        fig.savefig(str(png_path), dpi=180, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        saved.append(png_path)
        return saved
