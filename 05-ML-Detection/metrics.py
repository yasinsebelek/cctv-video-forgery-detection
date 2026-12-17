"""Evaluation metrics identical to Phase 4 (plus ROC-AUC) and CSV writers."""

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass
class PredictionRecord:
    video_group: str
    filename: str
    attack_type: str
    subtype: str
    true_label: int
    pred_label: int
    forgery_prob: float


@dataclass
class EvalSummary:
    total: int = 0
    tn: int = 0
    fp: int = 0
    tp: int = 0
    fn: int = 0
    specificity: float = 0.0
    recall: float = 0.0
    balanced_accuracy: float = 0.0
    precision: float = 0.0
    f1_score: float = 0.0
    roc_auc: Optional[float] = None
    ff_correct: int = 0
    ff_total: int = 0
    tl_correct: int = 0
    tl_total: int = 0
    rf_correct: int = 0
    rf_total: int = 0
    fp_cameras: List[str] = field(default_factory=list)
    predictions: List[PredictionRecord] = field(default_factory=list)

    @property
    def ff_recall(self) -> float:
        return (100.0 * self.ff_correct / self.ff_total) if self.ff_total else 0.0

    @property
    def tl_recall(self) -> float:
        return (100.0 * self.tl_correct / self.tl_total) if self.tl_total else 0.0

    @property
    def rf_recall(self) -> float:
        return (100.0 * self.rf_correct / self.rf_total) if self.rf_total else 0.0


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    cameras: np.ndarray,
    filenames: np.ndarray,
    attack_types: np.ndarray,
    subtypes: np.ndarray,
) -> EvalSummary:
    """Compute exact Phase 4 metrics + ROC-AUC."""
    m = EvalSummary(total=int(len(y_true)))
    for i in range(len(y_true)):
        yt = int(y_true[i])
        yp = int(y_pred[i])
        pr = float(y_prob[i])
        cam = str(cameras[i])
        fn = str(filenames[i])
        at = str(attack_types[i])
        st = str(subtypes[i])

        m.predictions.append(PredictionRecord(cam, fn, at, st, yt, yp, pr))

        if yt == 0 and yp == 0:
            m.tn += 1
        elif yt == 0 and yp == 1:
            m.fp += 1
            m.fp_cameras.append(cam)
        elif yt == 1 and yp == 1:
            m.tp += 1
        else:
            m.fn += 1

        if yt == 1:
            if at == "frame_freezing":
                m.ff_total += 1
                if yp == 1:
                    m.ff_correct += 1
            elif at == "temporal_looping":
                m.tl_total += 1
                if yp == 1:
                    m.tl_correct += 1
            elif at == "region_freezing":
                m.rf_total += 1
                if yp == 1:
                    m.rf_correct += 1

    m.specificity = (100.0 * m.tn / (m.tn + m.fp)) if (m.tn + m.fp) else 0.0
    m.recall = (100.0 * m.tp / (m.tp + m.fn)) if (m.tp + m.fn) else 0.0
    m.balanced_accuracy = 0.5 * (m.specificity + m.recall)
    m.precision = (100.0 * m.tp / (m.tp + m.fp)) if (m.tp + m.fp) else 0.0
    m.f1_score = (
        (2.0 * m.precision * m.recall / (m.precision + m.recall))
        if (m.precision + m.recall) > 0.0
        else 0.0
    )
    if len(set(int(v) for v in y_true)) == 2:
        m.roc_auc = float(roc_auc_score(y_true, y_prob) * 100.0)
    else:
        m.roc_auc = None
    return m


def save_predictions_csv(path: Path, records: Sequence[PredictionRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "video_group",
                "filename",
                "attack_type",
                "subtype",
                "true_label",
                "pred_label",
                "forgery_prob",
                "correct",
            ]
        )
        for r in records:
            w.writerow(
                [
                    r.video_group,
                    r.filename,
                    r.attack_type,
                    r.subtype,
                    r.true_label,
                    r.pred_label,
                    f"{r.forgery_prob:.6f}",
                    int(r.true_label == r.pred_label),
                ]
            )


def save_dicts_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)
