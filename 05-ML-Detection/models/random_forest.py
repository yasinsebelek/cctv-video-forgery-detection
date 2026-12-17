"""Model 2: Random Forest (Bagged Decision Tree Ensemble over 133 Forensic Features)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import export_text, plot_tree

from config import RANDOM_SEED
from models.base import BaseMLModel, compute_class_weight_dict


class RandomForestModel(BaseMLModel):
    """Balanced Random Forest classifier with tree-inspection export support."""

    model_key = "random_forest"
    display_name = "Random Forest"
    tuning_grid: List[Dict[str, Any]] = [
        {"max_depth": 3, "min_samples_leaf": 4},
        {"max_depth": 4, "min_samples_leaf": 3},
        {"max_depth": 5, "min_samples_leaf": 2},
        {"max_depth": 6, "min_samples_leaf": 4},
        {"max_depth": 8, "min_samples_leaf": 2},
    ]

    def prepare_inner_search_params(self, cand: Dict[str, Any]) -> Dict[str, Any]:
        # Speed up inner nested CV search without changing tree statistics meaningfully
        search_cand = dict(cand)
        search_cand["n_estimators"] = 120
        return search_cand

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
        cw = compute_class_weight_dict(y_train, auth_weight=auth_weight)
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 300)),
            max_depth=int(p.get("max_depth", 8)),
            min_samples_leaf=int(p.get("min_samples_leaf", 2)),
            max_features="sqrt",
            class_weight=cw,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )

    def export_internals(
        self,
        estimator: BaseEstimator,
        feature_names: Sequence[str],
        internals_dir: Path,
        tag: str = "fold1",
    ) -> List[Path]:
        """Export Tree #0 text rules and visualization (top 3 levels)."""
        if not hasattr(estimator, "estimators_"):
            return []

        tree = estimator.estimators_[0]
        saved: List[Path] = []

        txt_path = internals_dir / f"random_forest_tree0_{tag}.txt"
        txt_path.write_text(
            export_text(tree, feature_names=list(feature_names), decimals=4),
            encoding="utf-8",
        )
        saved.append(txt_path)

        png_path = internals_dir / f"random_forest_tree0_{tag}.png"
        fig, ax = plt.subplots(figsize=(18, 9))
        plot_tree(
            tree,
            feature_names=list(feature_names),
            class_names=["Authentic", "Forged"],
            filled=True,
            rounded=True,
            max_depth=3,
            fontsize=9,
            ax=ax,
        )
        ax.set_title("Random Forest — Sample Decision Tree #0 (Top 3 Levels)", fontsize=12, fontweight="bold")
        fig.savefig(str(png_path), dpi=180, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        saved.append(png_path)
        return saved
