"""Configuration for Phase 5: Machine Learning Forgery Detection & Phase 4 Comparison."""

from pathlib import Path
from typing import Dict, List, Tuple

PHASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PHASE_DIR.parent
DATASET_DIR = PROJECT_ROOT / "Dataset"

# Inputs (single source of truth under Dataset/)
MASTER_FEATURES_CSV = DATASET_DIR / "features" / "all_features.csv"
PHASE4_EVAL_DIR = DATASET_DIR / "evaluation"
PHASE4_BENCHMARK_CSV = PHASE4_EVAL_DIR / "benchmark_summary.csv"
PHASE4_LEARNING_CURVE_CSV = PHASE4_EVAL_DIR / "02_adaptive_rule_tree" / "learning_curve.csv"

# Outputs (isolated under Dataset/evaluation/05_ml_detection/)
ML_EVAL_DIR = PHASE4_EVAL_DIR / "05_ml_detection"

# Non-feature metadata columns strictly excluded from X (only the 133 physical features enter ML)
METADATA_COLUMNS: Tuple[str, ...] = (
    "video_group",
    "filename",
    "label",
    "attack_type",
    "subtype",
    "width",
    "height",
    "fps",
    "actual_frames",
)

# Exact Phase 4 camera splits (100% identical camera-for-camera comparison)
BASE_7_TRAIN_CAMERAS: Tuple[str, ...] = (
    "video-1",
    "video-5",
    "video-9",
    "video-16",
    "video-17",
    "video-18",
    "video-24",
)

PROGRESSIVE_ADDITIONS: Tuple[str, ...] = (
    "video-2",
    "video-25",
    "video-19",
    "video-11",
    "video-20",
    "video-10",
)

GROUP_K_FOLDS: int = 5
RANDOM_SEED: int = 42

MODULE_PREFIX_NAMES: Dict[str, str] = {
    "fs_": "1. Frame Similarity (fs_*)",
    "ta_": "2. Temporal Analysis (ta_*)",
    "ma_": "3. Motion Analysis (ma_*)",
    "si_": "4. Static Interval (si_*)",
    "va_": "5. Variogram (va_*)",
    "ra_": "6. Residual (ra_*)",
    "cn_": "7. Camera Noise / PRNU (cn_*)",
}

MODEL_ORDER: List[str] = [
    "logistic_regression",
    "random_forest",
    "svm",
    "gradient_boosting",
]

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "svm": "SVM (RBF)",
    "gradient_boosting": "Gradient Boosting",
}

MODEL_ALIASES: Dict[str, str] = {
    "lr": "logistic_regression",
    "logistic_regression": "logistic_regression",
    "rf": "random_forest",
    "random_forest": "random_forest",
    "svm": "svm",
    "gb": "gradient_boosting",
    "gradient_boosting": "gradient_boosting",
}
