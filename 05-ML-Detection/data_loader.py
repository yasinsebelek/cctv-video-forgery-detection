"""Data loader and zero-leakage camera-disjoint split utilities matching Phase 4 bit-for-bit."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from config import MASTER_FEATURES_CSV, METADATA_COLUMNS


@dataclass
class DatasetBundle:
    """In-memory structured representation of the 133-feature dataset."""

    X: np.ndarray
    y: np.ndarray
    cameras: np.ndarray
    filenames: np.ndarray
    attack_types: np.ndarray
    subtypes: np.ndarray
    fps: np.ndarray
    feature_names: List[str]
    unique_cameras: List[str]


def extract_camera_number(name: str) -> int:
    """Extract numeric index from camera names like 'video-12' for natural sorting."""
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else 10**9


def natural_sort_cameras(cameras: Sequence[str]) -> List[str]:
    return sorted(set(cameras), key=lambda c: (extract_camera_number(c), c))


def load_dataset(csv_path: Path = MASTER_FEATURES_CSV) -> DatasetBundle:
    """Load Dataset/features/all_features.csv containing strictly the 133 forensic features."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Feature CSV file not found: {csv_path}\n"
            "Run Phase 3 first: (cd 03-Forgery-Detection && ./bin/forgery_detector --merge-only)"
        )

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV header is empty: {csv_path}")
        meta_set = set(METADATA_COLUMNS)
        feature_names = [col for col in reader.fieldnames if col not in meta_set]
        rows = list(reader)

    if not rows:
        raise ValueError(f"No rows found in CSV: {csv_path}")

    n = len(rows)
    d = len(feature_names)
    X = np.zeros((n, d), dtype=np.float64)
    y = np.zeros(n, dtype=np.int64)
    cameras: List[str] = []
    filenames: List[str] = []
    attack_types: List[str] = []
    subtypes: List[str] = []
    fps = np.zeros(n, dtype=np.float64)

    for i, r in enumerate(rows):
        cameras.append(r["video_group"])
        filenames.append(r["filename"])
        raw_lbl = r["label"].strip().lower()
        y[i] = 0 if raw_lbl in ("0", "authentic") else 1
        attack_types.append(r["attack_type"])
        subtypes.append(r["subtype"])
        try:
            fps[i] = float(r.get("fps", 0.0) or 0.0)
        except ValueError:
            fps[i] = 0.0

        for j, feat in enumerate(feature_names):
            val = float(r[feat])
            if not np.isfinite(val):
                val = 0.0
            X[i, j] = val

    return DatasetBundle(
        X=X,
        y=y,
        cameras=np.array(cameras, dtype=object),
        filenames=np.array(filenames, dtype=object),
        attack_types=np.array(attack_types, dtype=object),
        subtypes=np.array(subtypes, dtype=object),
        fps=fps,
        feature_names=feature_names,
        unique_cameras=natural_sort_cameras(cameras),
    )


def split_mask_by_cameras(bundle: DatasetBundle, train_cameras: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean (train_mask, test_mask) with a hard zero-leakage camera disjointness check."""
    train_set = set(train_cameras)
    train_mask = np.array([c in train_set for c in bundle.cameras], dtype=bool)
    test_mask = ~train_mask

    actual_train_cams = set(bundle.cameras[train_mask])
    actual_test_cams = set(bundle.cameras[test_mask])
    overlap = actual_train_cams.intersection(actual_test_cams)
    if overlap:
        raise AssertionError(f"DATA LEAKAGE ERROR: Overlapping cameras detected: {sorted(overlap)}")
    if not actual_train_cams or not actual_test_cams:
        raise ValueError("Training or test camera set cannot be empty!")

    return train_mask, test_mask


def make_phase4_group_kfolds(cameras: Sequence[str], k: int = 5) -> List[List[str]]:
    """Exact mirror of Phase 4 DatasetLoader::makeGroupKFolds (round-robin on natural-sorted cameras)."""
    ordered = natural_sort_cameras(cameras)
    k = max(2, min(k, len(ordered)))
    folds: List[List[str]] = [[] for _ in range(k)]
    for idx, cam in enumerate(ordered):
        folds[idx % k].append(cam)
    return folds


def load_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.is_file():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
