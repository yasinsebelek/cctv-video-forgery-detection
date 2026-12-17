"""Entry point for Phase 5: Machine Learning Forgery Detection (4 Algorithms × 4 Phase-4 Stages).

Runs Logistic Regression, Random Forest, Calibrated SVM (RBF), and Gradient Boosting on ALL 133
physical features extracted by Phase 3, using the EXACT same zero-leakage camera splits as Phase 4:
  - Stage 1: 7 Cameras Train -> 18 Cameras Locked Blind Test
  - Stage 2: Progressive Growth 7 -> 8 -> 9 -> 10 -> 11 -> 12 -> 13 Cameras
  - Stage 3: 25-Fold Leave-One-Camera-Out CV (24 Train -> 1 Locked Blind Test)
  - Stage 4: 5-Fold Camera-Disjoint Group CV (20 Train -> 5 Locked Blind Test) + Permutation Importance
"""

import argparse
from pathlib import Path
from typing import Dict, List

from config import (
    BASE_7_TRAIN_CAMERAS,
    MASTER_FEATURES_CSV,
    ML_EVAL_DIR,
    MODEL_ALIASES,
    MODEL_DISPLAY_NAMES,
    MODEL_ORDER,
    PHASE4_BENCHMARK_CSV,
)
from data_loader import load_csv_rows, load_dataset, make_phase4_group_kfolds
from metrics import EvalSummary
from plots import (
    generate_feature_importance_plot,
    generate_permutation_importance_plot,
    generate_phase4_vs_ml_dashboard,
)
from stages import (
    build_unified_comparison_csv,
    run_stage1_baseline_7k,
    run_stage2_progressive_7k_to_13k,
    run_stage3_loco_25fold,
    run_stage4_group_5fold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 5: Forgery Detection with 4 ML Algorithms (Zero Data Leakage)",
        epilog=(
            "Examples:\n"
            "  python 05-ML-Detection/main.py                        # 4 ML x 4 stages + Nested Tuning + Calibration + Permutation\n"
            "  python 05-ML-Detection/main.py --no-tune              # Fast run with default parameters (~20s)\n"
            "  python 05-ML-Detection/main.py --auth-weight 2.0      # Apply 2x extra class weight to authentic cameras\n"
            "  python 05-ML-Detection/main.py --model rf svm         # Run Random Forest and SVM only\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=MASTER_FEATURES_CSV,
        help="Feature CSV file path (default: Dataset/features/all_features.csv).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ML_EVAL_DIR,
        help="Output directory (default: Dataset/evaluation/05_ml_detection).",
    )
    parser.add_argument(
        "--model",
        nargs="+",
        default=["all"],
        choices=("all", "lr", "rf", "svm", "gb", *MODEL_ORDER),
        help="ML algorithms to run (default: all).",
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Disable inner camera-disjoint hyperparameter search (Nested Group CV) for faster execution.",
    )
    parser.add_argument(
        "--auth-weight",
        type=float,
        default=1.0,
        help="Extra class-weight multiplier for authentic cameras on top of balanced weighting (default: 1.0).",
    )
    parser.add_argument(
        "--no-export-trees",
        action="store_true",
        help="Skip exporting sample decision trees (PNG/TXT) and Logistic Regression weight tables.",
    )
    return parser.parse_args()


def _resolve_models(raw_models: List[str]) -> List[str]:
    if "all" in raw_models:
        return list(MODEL_ORDER)
    selected: List[str] = []
    for m in raw_models:
        key = MODEL_ALIASES[m]
        if key not in selected:
            selected.append(key)
    return selected


def _print_stage_table(title: str, ml_results: Dict[str, EvalSummary], p4_rows: List[Dict[str, str]]) -> None:
    print("\n" + "=" * 110)
    print(f" {title}")
    print("=" * 110)
    print(
        f"{'System':<28} {'Vid':>4} {'TN/A':>6} {'TP/F':>8} "
        f"{'Spec%':>7} {'Rec%':>7} {'BalAcc%':>8} {'Prec%':>7} {'F1%':>7} "
        f"{'FF%':>6} {'TL%':>6} {'RF%':>6}"
    )
    print("-" * 110)

    for r in p4_rows:
        g_tot = int(r["tn"]) + int(r["fp"])
        s_tot = int(r["tp"]) + int(r["fn"])
        print(
            f"{r['disp']:<28} {int(r['total_videos']):>4} {int(r['tn']):>2}/{g_tot:<3} {int(r['tp']):>3}/{s_tot:<4} "
            f"{float(r['specificity']):>6.2f}% {float(r['recall']):>6.2f}% {float(r['balanced_accuracy']):>7.2f}% "
            f"{float(r['precision']):>6.2f}% {float(r['f1_score']):>6.2f}% "
            f"{float(r['ff_recall']):>5.1f}% {float(r['tl_recall']):>5.1f}% {float(r['rf_recall']):>5.1f}%"
        )

    for mk, m in ml_results.items():
        g_tot = m.tn + m.fp
        s_tot = m.tp + m.fn
        auc_txt = f" (AUC {m.roc_auc:.1f}%)" if m.roc_auc is not None else ""
        print(
            f"{MODEL_DISPLAY_NAMES[mk]:<28} {m.total:>4} {m.tn:>2}/{g_tot:<3} {m.tp:>3}/{s_tot:<4} "
            f"{m.specificity:>6.2f}% {m.recall:>6.2f}% {m.balanced_accuracy:>7.2f}% "
            f"{m.precision:>6.2f}% {m.f1_score:>6.2f}% "
            f"{m.ff_recall:>5.1f}% {m.tl_recall:>5.1f}% {m.rf_recall:>5.1f}%{auc_txt}"
        )


def main() -> int:
    args = parse_args()
    model_keys = _resolve_models(args.model)
    tune = not args.no_tune
    export_trees = not args.no_export_trees
    bundle = load_dataset(args.csv)

    print("=" * 110)
    print(" PHASE 5: MACHINE LEARNING EXPERIMENTS (4 ALGORITHMS x 4 STAGES — ZERO DATA LEAKAGE)")
    print("=" * 110)
    print(f"Data Source    : {args.csv}")
    print(
        f"Dataset Size   : {len(bundle.y)} videos | {len(bundle.unique_cameras)} cameras | "
        f"{len(bundle.feature_names)} physical features (all fed directly to ML)"
    )
    print(f"Algorithms     : {', '.join(MODEL_DISPLAY_NAMES[k] for k in model_keys)}")
    print(
        f"Settings       : Nested Group Tuning={'ON' if tune else 'OFF'} | "
        f"Authentic Weight={args.auth_weight:.2f}x | SVM Calibration=Camera-Disjoint Sigmoid"
    )
    print(f"Base 7 Train   : {', '.join(BASE_7_TRAIN_CAMERAS)}")
    folds5 = make_phase4_group_kfolds(bundle.unique_cameras, k=5)
    print("5-Fold Groups  : " + " | ".join(f"G{i + 1}=[{','.join(g)}]" for i, g in enumerate(folds5)))

    p4_all = load_csv_rows(PHASE4_BENCHMARK_CSV)

    def _p4_pick(mod: str, proto: str, disp: str) -> List[Dict[str, str]]:
        out = []
        for r in p4_all:
            if r.get("module") == mod and r.get("protocol") == proto:
                out.append({**r, "disp": disp})
        return out

    # Stage 1: 7k -> 18k Blind Test
    s1 = run_stage1_baseline_7k(bundle, model_keys, args.out_dir, tune=tune, auth_weight=args.auth_weight)
    _print_stage_table(
        "STAGE 1 — 7-CAMERA TRAIN -> 18-CAMERA LOCKED BLIND TEST (230 VIDEOS)",
        s1,
        _p4_pick("01_baseline_rule_tree", "18k_blind_test", "Phase 4 Rule (Baseline 7k)")
        + _p4_pick("02_adaptive_rule_tree", "step01_7k_to_18k", "Phase 4 Rule (Adaptive 7k)"),
    )

    # Stage 2: Progressive 7 -> 13 Learning Curve
    curves, s2_13k = run_stage2_progressive_7k_to_13k(
        bundle, model_keys, args.out_dir, tune=tune, auth_weight=args.auth_weight
    )
    _print_stage_table(
        "STAGE 2 FINAL STEP — 13-CAMERA TRAIN -> 12-CAMERA LOCKED BLIND TEST (156 VIDEOS)",
        s2_13k,
        _p4_pick("02_adaptive_rule_tree", "step07_13k_to_12k", "Phase 4 Rule (Adaptive 13k)"),
    )

    # Stage 3: 25-Fold LOCO-CV
    s3_loco, mean_imp = run_stage3_loco_25fold(
        bundle, model_keys, args.out_dir, tune=tune, auth_weight=args.auth_weight
    )
    _print_stage_table(
        "STAGE 3 — 25-FOLD LEAVE-ONE-CAMERA-OUT CV (24 TRAIN -> 1 BLIND TEST, 321 VIDEOS)",
        s3_loco,
        _p4_pick("03_loco_25fold_cv", "25fold_loco_cv", "Phase 4 Rule (C++ 8-Branch)"),
    )

    # Stage 4: 5-Fold Group CV + Permutation Importance (ALL 4 models incl. SVM)
    s4_group5, perm_imp, internals = run_stage4_group_5fold(
        bundle,
        model_keys,
        args.out_dir,
        tune=tune,
        auth_weight=args.auth_weight,
        export_trees=export_trees,
    )
    _print_stage_table(
        "STAGE 4 — 5-FOLD GROUP CV (20 TRAIN -> 5 BLIND TEST, 321 VIDEOS)",
        s4_group5,
        _p4_pick("04_group_5fold_cv", "5fold_group_cv", "Phase 4 Rule (C++ 8-Branch)"),
    )

    # Unified CSV + Visual Dashboards
    summary_csv = build_unified_comparison_csv(s1, s2_13k, s3_loco, s4_group5, model_keys, args.out_dir)
    dash_png = generate_phase4_vs_ml_dashboard(curves, s3_loco, s4_group5, model_keys, args.out_dir)
    imp_png = generate_feature_importance_plot(bundle.feature_names, mean_imp, args.out_dir)
    perm_png = generate_permutation_importance_plot(bundle.feature_names, perm_imp, args.out_dir)

    print("\n" + "=" * 110)
    print(" SAVED OUTPUTS")
    print("=" * 110)
    print(f"  - Unified Summary CSV     : {summary_csv}")
    print(f"  - Comparison Dashboard    : {dash_png}")
    if imp_png:
        print(f"  - Intrinsic Importance    : {imp_png}")
    if perm_png:
        print(f"  - Permutation Importance  : {perm_png}")
    if internals:
        print(f"  - Model Internals         : {args.out_dir}/model_internals/ ({len(internals)} files)")
    print(f"  - Stage Folders           : {args.out_dir}/stage1..stage4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
