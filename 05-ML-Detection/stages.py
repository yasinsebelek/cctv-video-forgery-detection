"""Exact 4-stage zero-leakage evaluation mirroring Phase 4 (04-Decision-Engine) bit-for-bit.

Stage 1: 7-Camera Train -> 18-Camera Locked Blind Test (same 7 cameras as Phase 4 Module 01)
Stage 2: Progressive Camera Growth 7 -> 8 -> 9 -> 10 -> 11 -> 12 -> 13 (same order as Phase 4 Module 02)
Stage 3: 25-Fold Leave-One-Camera-Out CV (24 Train -> 1 Locked Blind Test, same as Phase 4 Module 03)
Stage 4: 5-Fold Camera-Disjoint Group CV (20 Train -> 5 Locked Blind Test, same 5 groups as Phase 4 Module 04)
         + Model-agnostic Permutation Importance across ALL 4 models (including RBF SVM).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from config import (
    BASE_7_TRAIN_CAMERAS,
    GROUP_K_FOLDS,
    ML_EVAL_DIR,
    MODEL_DISPLAY_NAMES,
    MODULE_PREFIX_NAMES,
    PHASE4_BENCHMARK_CSV,
    PROGRESSIVE_ADDITIONS,
)
from data_loader import (
    DatasetBundle,
    load_csv_rows,
    make_phase4_group_kfolds,
    natural_sort_cameras,
    split_mask_by_cameras,
)
from metrics import EvalSummary, evaluate_predictions, save_dicts_csv, save_predictions_csv
from models import (
    compute_fold_permutation_importance,
    export_model_internals,
    extract_feature_importance,
    fit_with_optional_nested_tuning,
    predict_with_scores,
)


def _eval_split(
    bundle: DatasetBundle,
    model_key: str,
    train_cameras: Sequence[str],
    tune: bool = True,
    auth_weight: float = 1.0,
) -> Tuple[EvalSummary, EvalSummary, List[str], List[str], object, Dict[str, Any]]:
    """Train a brand-new estimator ONLY on train_cameras and evaluate on unseen test cameras."""
    train_mask, test_mask = split_mask_by_cameras(bundle, train_cameras)
    tr_cams = natural_sort_cameras(bundle.cameras[train_mask])
    te_cams = natural_sort_cameras(bundle.cameras[test_mask])

    est, best_params = fit_with_optional_nested_tuning(
        model_key=model_key,
        X_train=bundle.X[train_mask],
        y_train=bundle.y[train_mask],
        train_groups=bundle.cameras[train_mask],
        tune=tune,
        auth_weight=auth_weight,
    )

    tr_pred, tr_prob = predict_with_scores(est, bundle.X[train_mask])
    te_pred, te_prob = predict_with_scores(est, bundle.X[test_mask])

    tr_m = evaluate_predictions(
        bundle.y[train_mask],
        tr_pred,
        tr_prob,
        bundle.cameras[train_mask],
        bundle.filenames[train_mask],
        bundle.attack_types[train_mask],
        bundle.subtypes[train_mask],
    )
    te_m = evaluate_predictions(
        bundle.y[test_mask],
        te_pred,
        te_prob,
        bundle.cameras[test_mask],
        bundle.filenames[test_mask],
        bundle.attack_types[test_mask],
        bundle.subtypes[test_mask],
    )
    return tr_m, te_m, tr_cams, te_cams, est, best_params


def _summary_row(
    stage_name: str,
    model_key: str,
    protocol: str,
    m: EvalSummary,
) -> Dict[str, object]:
    return {
        "stage": stage_name,
        "system": MODEL_DISPLAY_NAMES.get(model_key, model_key),
        "model_key": model_key,
        "protocol": protocol,
        "total": m.total,
        "tn": m.tn,
        "fp": m.fp,
        "tp": m.tp,
        "fn": m.fn,
        "specificity": f"{m.specificity:.2f}",
        "recall": f"{m.recall:.2f}",
        "balanced_accuracy": f"{m.balanced_accuracy:.2f}",
        "precision": f"{m.precision:.2f}",
        "f1_score": f"{m.f1_score:.2f}",
        "roc_auc": f"{m.roc_auc:.2f}" if m.roc_auc is not None else "",
        "ff_recall": f"{m.ff_recall:.2f}",
        "tl_recall": f"{m.tl_recall:.2f}",
        "rf_recall": f"{m.rf_recall:.2f}",
        "fp_cameras": ";".join(m.fp_cameras),
    }


def _module_label(feature_name: str) -> str:
    for pref, label in MODULE_PREFIX_NAMES.items():
        if feature_name.startswith(pref):
            return label
    return "Other"


def run_stage1_baseline_7k(
    bundle: DatasetBundle,
    model_keys: Sequence[str],
    out_dir: Path = ML_EVAL_DIR,
    tune: bool = True,
    auth_weight: float = 1.0,
) -> Dict[str, EvalSummary]:
    """Stage 1: 7 Cameras Train -> 18 Cameras Locked Blind Test."""
    stage_dir = out_dir / "stage1_7k_to_18k"
    results: Dict[str, EvalSummary] = {}
    rows: List[Dict[str, object]] = []

    for mk in model_keys:
        tr_m, te_m, tr_cams, te_cams, _, best_params = _eval_split(
            bundle, mk, BASE_7_TRAIN_CAMERAS, tune=tune, auth_weight=auth_weight
        )
        results[mk] = te_m
        save_predictions_csv(stage_dir / f"{mk}_test_predictions.csv", te_m.predictions)
        rows.append(
            {
                **_summary_row("stage1_7k_to_18k", mk, "7k_train_18k_blind_test", te_m),
                "train_spec": f"{tr_m.specificity:.2f}",
                "train_rec": f"{tr_m.recall:.2f}",
                "train_bal_acc": f"{tr_m.balanced_accuracy:.2f}",
                "best_params": json.dumps(best_params, sort_keys=True),
                "train_cameras": ";".join(tr_cams),
                "test_cameras": ";".join(te_cams),
            }
        )

    save_dicts_csv(stage_dir / "summary.csv", list(rows[0].keys()), rows)
    return results


def run_stage2_progressive_7k_to_13k(
    bundle: DatasetBundle,
    model_keys: Sequence[str],
    out_dir: Path = ML_EVAL_DIR,
    tune: bool = True,
    auth_weight: float = 1.0,
) -> Tuple[Dict[str, List[Dict[str, object]]], Dict[str, EvalSummary]]:
    """Stage 2: Progressive camera growth 7 -> 8 -> 9 -> 10 -> 11 -> 12 -> 13."""
    stage_dir = out_dir / "stage2_progressive_7k_to_13k"
    curves: Dict[str, List[Dict[str, object]]] = {mk: [] for mk in model_keys}
    final_13k: Dict[str, EvalSummary] = {}
    all_rows: List[Dict[str, object]] = []

    for mk in model_keys:
        cur_train = list(BASE_7_TRAIN_CAMERAS)
        for step_idx in range(len(PROGRESSIVE_ADDITIONS) + 1):
            added = "base(7k)" if step_idx == 0 else f"+{PROGRESSIVE_ADDITIONS[step_idx - 1]}"
            if step_idx > 0:
                cur_train.append(PROGRESSIVE_ADDITIONS[step_idx - 1])

            tr_m, te_m, tr_cams, te_cams, _, best_params = _eval_split(
                bundle, mk, cur_train, tune=tune, auth_weight=auth_weight
            )
            row = {
                "model_key": mk,
                "system": MODEL_DISPLAY_NAMES[mk],
                "step": step_idx + 1,
                "added_camera": added,
                "train_cams": len(tr_cams),
                "train_videos": tr_m.total,
                "test_cams": len(te_cams),
                "test_videos": te_m.total,
                "train_spec": f"{tr_m.specificity:.2f}",
                "train_rec": f"{tr_m.recall:.2f}",
                "train_bal_acc": f"{tr_m.balanced_accuracy:.2f}",
                "test_tn": te_m.tn,
                "test_fp": te_m.fp,
                "test_tp": te_m.tp,
                "test_fn": te_m.fn,
                "test_spec": f"{te_m.specificity:.2f}",
                "test_rec": f"{te_m.recall:.2f}",
                "test_bal_acc": f"{te_m.balanced_accuracy:.2f}",
                "test_prec": f"{te_m.precision:.2f}",
                "test_f1": f"{te_m.f1_score:.2f}",
                "test_roc_auc": f"{te_m.roc_auc:.2f}" if te_m.roc_auc is not None else "",
                "test_ff_rec": f"{te_m.ff_recall:.2f}",
                "test_tl_rec": f"{te_m.tl_recall:.2f}",
                "test_rf_rec": f"{te_m.rf_recall:.2f}",
                "fp_cameras": ";".join(te_m.fp_cameras),
                "best_params": json.dumps(best_params, sort_keys=True),
                "train_cameras": ";".join(tr_cams),
                "test_cameras": ";".join(te_cams),
            }
            curves[mk].append(row)
            all_rows.append(row)

            if step_idx == len(PROGRESSIVE_ADDITIONS):
                final_13k[mk] = te_m
                save_predictions_csv(stage_dir / f"{mk}_13k_test_predictions.csv", te_m.predictions)

    save_dicts_csv(stage_dir / "learning_curves.csv", list(all_rows[0].keys()), all_rows)
    return curves, final_13k


def run_stage3_loco_25fold(
    bundle: DatasetBundle,
    model_keys: Sequence[str],
    out_dir: Path = ML_EVAL_DIR,
    tune: bool = True,
    auth_weight: float = 1.0,
) -> Tuple[Dict[str, EvalSummary], Dict[str, np.ndarray]]:
    """Stage 3: 25-Fold Leave-One-Camera-Out CV (24 cameras train -> 1 camera locked test)."""
    stage_dir = out_dir / "stage3_loco_25fold_cv"
    results: Dict[str, EvalSummary] = {}
    mean_importances: Dict[str, np.ndarray] = {}
    summary_rows: List[Dict[str, object]] = []

    for mk in model_keys:
        n = len(bundle.y)
        oof_pred = np.zeros(n, dtype=np.int64)
        oof_prob = np.zeros(n, dtype=np.float64)
        seen_mask = np.zeros(n, dtype=bool)
        fold_rows: List[Dict[str, object]] = []
        imp_list: List[np.ndarray] = []

        for fold_idx, holdout_cam in enumerate(bundle.unique_cameras, start=1):
            train_cams = [c for c in bundle.unique_cameras if c != holdout_cam]
            train_mask, test_mask = split_mask_by_cameras(bundle, train_cams)
            assert set(bundle.cameras[test_mask]) == {holdout_cam}, "LOCO holdout camera mismatch!"

            est, best_params = fit_with_optional_nested_tuning(
                model_key=mk,
                X_train=bundle.X[train_mask],
                y_train=bundle.y[train_mask],
                train_groups=bundle.cameras[train_mask],
                tune=tune,
                auth_weight=auth_weight,
            )
            y_pred, y_prob = predict_with_scores(est, bundle.X[test_mask])

            oof_pred[test_mask] = y_pred
            oof_prob[test_mask] = y_prob
            seen_mask[test_mask] = True

            imp = extract_feature_importance(est)
            if imp is not None:
                imp_list.append(imp)

            fm = evaluate_predictions(
                bundle.y[test_mask],
                y_pred,
                y_prob,
                bundle.cameras[test_mask],
                bundle.filenames[test_mask],
                bundle.attack_types[test_mask],
                bundle.subtypes[test_mask],
            )
            fold_rows.append(
                {
                    "fold": fold_idx,
                    "camera": holdout_cam,
                    "train_cams": len(train_cams),
                    "total_videos": fm.total,
                    "tn": fm.tn,
                    "fp": fm.fp,
                    "tp": fm.tp,
                    "fn": fm.fn,
                    "specificity": f"{fm.specificity:.2f}",
                    "recall": f"{fm.recall:.2f}",
                    "balanced_accuracy": f"{fm.balanced_accuracy:.2f}",
                    "ff_recall": f"{fm.ff_recall:.2f}",
                    "tl_recall": f"{fm.tl_recall:.2f}",
                    "rf_recall": f"{fm.rf_recall:.2f}",
                    "fp_status": "FP" if fm.fp > 0 else "OK",
                    "best_params": json.dumps(best_params, sort_keys=True),
                }
            )

        assert bool(seen_mask.all()), "LOCO-CV must cover all 321 videos!"

        overall = evaluate_predictions(
            bundle.y,
            oof_pred,
            oof_prob,
            bundle.cameras,
            bundle.filenames,
            bundle.attack_types,
            bundle.subtypes,
        )
        results[mk] = overall
        summary_rows.append(_summary_row("stage3_loco_25fold_cv", mk, "25fold_loco_cv", overall))
        save_dicts_csv(stage_dir / f"{mk}_per_camera.csv", list(fold_rows[0].keys()), fold_rows)
        save_predictions_csv(stage_dir / f"{mk}_oof_predictions.csv", overall.predictions)

        if imp_list:
            mean_importances[mk] = np.mean(np.vstack(imp_list), axis=0)

    save_dicts_csv(stage_dir / "summary.csv", list(summary_rows[0].keys()), summary_rows)

    if mean_importances:
        imp_rows: List[Dict[str, object]] = []
        avail_models = list(mean_importances.keys())
        for j, feat in enumerate(bundle.feature_names):
            vals = [float(mean_importances[m][j]) for m in avail_models]
            row: Dict[str, object] = {
                "feature": feat,
                "module": _module_label(feat),
                "mean_importance": f"{float(np.mean(vals)):.6f}",
            }
            for m in avail_models:
                row[f"{m}_importance"] = f"{float(mean_importances[m][j]):.6f}"
            imp_rows.append(row)
        imp_rows.sort(key=lambda r: float(r["mean_importance"]), reverse=True)
        save_dicts_csv(stage_dir / "learned_feature_importance.csv", list(imp_rows[0].keys()), imp_rows)

    return results, mean_importances


def run_stage4_group_5fold(
    bundle: DatasetBundle,
    model_keys: Sequence[str],
    out_dir: Path = ML_EVAL_DIR,
    tune: bool = True,
    auth_weight: float = 1.0,
    export_trees: bool = True,
) -> Tuple[Dict[str, EvalSummary], Dict[str, np.ndarray], List[Path]]:
    """Stage 4: 5-Fold Camera-Disjoint Group CV + Permutation Importance for ALL 4 models (incl. SVM)."""
    stage_dir = out_dir / "stage4_group_5fold_cv"
    folds = make_phase4_group_kfolds(bundle.unique_cameras, k=GROUP_K_FOLDS)
    results: Dict[str, EvalSummary] = {}
    perm_importances: Dict[str, np.ndarray] = {}
    summary_rows: List[Dict[str, object]] = []
    exported_internals: List[Path] = []

    for mk in model_keys:
        n = len(bundle.y)
        oof_pred = np.zeros(n, dtype=np.int64)
        oof_prob = np.zeros(n, dtype=np.float64)
        seen_mask = np.zeros(n, dtype=bool)
        fold_rows: List[Dict[str, object]] = []
        perm_list: List[np.ndarray] = []

        for fold_idx, test_cams in enumerate(folds, start=1):
            test_set = set(test_cams)
            train_cams = [c for c in bundle.unique_cameras if c not in test_set]
            train_mask, test_mask = split_mask_by_cameras(bundle, train_cams)

            est, best_params = fit_with_optional_nested_tuning(
                model_key=mk,
                X_train=bundle.X[train_mask],
                y_train=bundle.y[train_mask],
                train_groups=bundle.cameras[train_mask],
                tune=tune,
                auth_weight=auth_weight,
            )
            y_pred, y_prob = predict_with_scores(est, bundle.X[test_mask])

            oof_pred[test_mask] = y_pred
            oof_prob[test_mask] = y_prob
            seen_mask[test_mask] = True

            # Model-agnostic Permutation Importance on unseen 5-camera test fold (works for RBF SVM too!)
            perm_list.append(compute_fold_permutation_importance(est, bundle.X[test_mask], bundle.y[test_mask]))

            if export_trees and fold_idx == 1:
                exported_internals.extend(
                    export_model_internals(mk, est, bundle.feature_names, out_dir, tag="group5_fold1")
                )

            fm = evaluate_predictions(
                bundle.y[test_mask],
                y_pred,
                y_prob,
                bundle.cameras[test_mask],
                bundle.filenames[test_mask],
                bundle.attack_types[test_mask],
                bundle.subtypes[test_mask],
            )
            fold_rows.append(
                {
                    "fold": fold_idx,
                    "train_cams": len(train_cams),
                    "test_cams": len(test_cams),
                    "total_test_videos": fm.total,
                    "tn": fm.tn,
                    "fp": fm.fp,
                    "tp": fm.tp,
                    "fn": fm.fn,
                    "specificity": f"{fm.specificity:.2f}",
                    "recall": f"{fm.recall:.2f}",
                    "balanced_accuracy": f"{fm.balanced_accuracy:.2f}",
                    "precision": f"{fm.precision:.2f}",
                    "f1_score": f"{fm.f1_score:.2f}",
                    "roc_auc": f"{fm.roc_auc:.2f}" if fm.roc_auc is not None else "",
                    "ff_recall": f"{fm.ff_recall:.2f}",
                    "tl_recall": f"{fm.tl_recall:.2f}",
                    "rf_recall": f"{fm.rf_recall:.2f}",
                    "fp_cameras": ";".join(fm.fp_cameras),
                    "best_params": json.dumps(best_params, sort_keys=True),
                    "test_camera_list": ";".join(natural_sort_cameras(test_cams)),
                    "train_camera_list": ";".join(natural_sort_cameras(train_cams)),
                }
            )

        assert bool(seen_mask.all()), "5-Fold Group CV must cover all 321 videos!"

        overall = evaluate_predictions(
            bundle.y,
            oof_pred,
            oof_prob,
            bundle.cameras,
            bundle.filenames,
            bundle.attack_types,
            bundle.subtypes,
        )
        results[mk] = overall
        summary_rows.append(_summary_row("stage4_group_5fold_cv", mk, "5fold_group_cv", overall))
        save_dicts_csv(stage_dir / f"{mk}_per_fold.csv", list(fold_rows[0].keys()), fold_rows)
        save_predictions_csv(stage_dir / f"{mk}_oof_predictions.csv", overall.predictions)

        perm_importances[mk] = np.mean(np.vstack(perm_list), axis=0)

    save_dicts_csv(stage_dir / "summary.csv", list(summary_rows[0].keys()), summary_rows)

    # Save Permutation Importance CSV across ALL models (including SVM!)
    if perm_importances:
        p_rows: List[Dict[str, object]] = []
        avail = list(perm_importances.keys())
        for j, feat in enumerate(bundle.feature_names):
            vals = [float(perm_importances[m][j]) for m in avail]
            row: Dict[str, object] = {
                "feature": feat,
                "module": _module_label(feat),
                "mean_perm_drop": f"{float(np.mean(vals)):.6f}",
            }
            for m in avail:
                row[f"{m}_perm_drop"] = f"{float(perm_importances[m][j]):.6f}"
            p_rows.append(row)
        p_rows.sort(key=lambda r: float(r["mean_perm_drop"]), reverse=True)
        save_dicts_csv(stage_dir / "permutation_importance.csv", list(p_rows[0].keys()), p_rows)

    return results, perm_importances, exported_internals


def build_unified_comparison_csv(
    stage1: Dict[str, EvalSummary],
    stage2_13k: Dict[str, EvalSummary],
    stage3_loco: Dict[str, EvalSummary],
    stage4_group5: Dict[str, EvalSummary],
    model_keys: Sequence[str],
    out_dir: Path = ML_EVAL_DIR,
) -> Path:
    """Create a single side-by-side CSV comparing Phase 4 rule-based C++ vs all 4 ML algorithms."""
    rows: List[Dict[str, object]] = []

    p4_rows = load_csv_rows(PHASE4_BENCHMARK_CSV)
    stage_map = {
        ("01_baseline_rule_tree", "18k_blind_test"): ("stage1_7k_to_18k", "Phase 4 Rule (Baseline 7k)", "7k_train_18k_blind_test"),
        ("02_adaptive_rule_tree", "step01_7k_to_18k"): ("stage1_7k_to_18k", "Phase 4 Rule (Adaptive 7k)", "7k_train_18k_blind_test"),
        ("02_adaptive_rule_tree", "step07_13k_to_12k"): ("stage2_13k_to_12k", "Phase 4 Rule (Adaptive 13k)", "13k_train_12k_blind_test"),
        ("03_loco_25fold_cv", "25fold_loco_cv"): ("stage3_loco_25fold_cv", "Phase 4 Rule (C++ 8-Branch)", "25fold_loco_cv"),
        ("04_group_5fold_cv", "5fold_group_cv"): ("stage4_group_5fold_cv", "Phase 4 Rule (C++ 8-Branch)", "5fold_group_cv"),
    }

    p4_by_stage: Dict[str, List[Dict[str, object]]] = {}
    for r in p4_rows:
        key = (r.get("module", ""), r.get("protocol", ""))
        if key in stage_map:
            stg, disp, proto = stage_map[key]
            p4_by_stage.setdefault(stg, []).append(
                {
                    "stage": stg,
                    "system": disp,
                    "model_key": f"phase4_{r['module']}",
                    "protocol": proto,
                    "total": r["total_videos"],
                    "tn": r["tn"],
                    "fp": r["fp"],
                    "tp": r["tp"],
                    "fn": r["fn"],
                    "specificity": r["specificity"],
                    "recall": r["recall"],
                    "balanced_accuracy": r["balanced_accuracy"],
                    "precision": r["precision"],
                    "f1_score": r["f1_score"],
                    "roc_auc": "",
                    "ff_recall": r["ff_recall"],
                    "tl_recall": r["tl_recall"],
                    "rf_recall": r["rf_recall"],
                    "fp_cameras": r.get("fp_cameras", ""),
                }
            )

    def append_stage(stg_id: str, proto: str, ml_dict: Dict[str, EvalSummary]) -> None:
        for pr in p4_by_stage.get(stg_id, []):
            rows.append(pr)
        for mk in model_keys:
            if mk in ml_dict:
                rows.append(_summary_row(stg_id, mk, proto, ml_dict[mk]))

    append_stage("stage1_7k_to_18k", "7k_train_18k_blind_test", stage1)
    append_stage("stage2_13k_to_12k", "13k_train_12k_blind_test", stage2_13k)
    append_stage("stage3_loco_25fold_cv", "25fold_loco_cv", stage3_loco)
    append_stage("stage4_group_5fold_cv", "5fold_group_cv", stage4_group5)

    out_csv = out_dir / "phase4_vs_ml_summary.csv"
    save_dicts_csv(out_csv, list(rows[0].keys()), rows)
    return out_csv
