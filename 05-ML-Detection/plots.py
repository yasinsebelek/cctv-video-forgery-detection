"""Publication-grade visual dashboards comparing Phase 4 C++ rules vs the 4 ML algorithms."""

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cctv_mpl_cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import (
    ML_EVAL_DIR,
    MODEL_DISPLAY_NAMES,
    MODULE_PREFIX_NAMES,
    PHASE4_BENCHMARK_CSV,
    PHASE4_LEARNING_CURVE_CSV,
)
from data_loader import load_csv_rows
from metrics import EvalSummary

MODEL_COLORS = {
    "phase4": "#0f172a",
    "logistic_regression": "#2563eb",
    "random_forest": "#16a34a",
    "svm": "#d97706",
    "gradient_boosting": "#dc2626",
}


def generate_phase4_vs_ml_dashboard(
    curves: Dict[str, List[Dict[str, object]]],
    loco_results: Dict[str, EvalSummary],
    group5_results: Dict[str, EvalSummary],
    model_keys: Sequence[str],
    out_dir: Path = ML_EVAL_DIR,
) -> Path:
    """3-panel comparison: 25-Fold LOCO bars, 7->13 Learning Curve, Attack-Type Recall (FF/TL/RF)."""
    p4_bench = load_csv_rows(PHASE4_BENCHMARK_CSV)
    p4_lc = load_csv_rows(PHASE4_LEARNING_CURVE_CSV)

    p4_loco = next((r for r in p4_bench if r.get("module") == "03_loco_25fold_cv"), None)

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.8))
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: 25-Fold LOCO Overall Comparison (Phase 4 C++ vs 4 ML)
    ax1 = axes[0]
    labels: List[str] = []
    spec: List[float] = []
    rec: List[float] = []
    bal: List[float] = []

    if p4_loco:
        labels.append("Phase 4\n(C++ Rules)")
        spec.append(float(p4_loco["specificity"]))
        rec.append(float(p4_loco["recall"]))
        bal.append(float(p4_loco["balanced_accuracy"]))

    short_labels = {
        "logistic_regression": "Logistic\nReg.",
        "random_forest": "Random\nForest",
        "svm": "SVM\n(RBF)",
        "gradient_boosting": "Gradient\nBoosting",
    }
    for mk in model_keys:
        m = loco_results[mk]
        labels.append(short_labels.get(mk, mk))
        spec.append(m.specificity)
        rec.append(m.recall)
        bal.append(m.balanced_accuracy)

    x = np.arange(len(labels))
    w = 0.26
    b1 = ax1.bar(x - w, spec, width=w, color="#0d9488", label="Specificity (Authentic)")
    b2 = ax1.bar(x, rec, width=w, color="#2563eb", label="Recall (Forged)")
    b3 = ax1.bar(x + w, bal, width=w, color="#7c3aed", label="Balanced Accuracy")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.4,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color="#1e293b",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("1. 25-Fold LOCO-CV (Phase 4 Rules vs 4 ML)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # Panel 2: 7 -> 13 Progressive Learning Curve (Balanced Accuracy on Unseen Cameras)
    ax2 = axes[1]
    if p4_lc:
        p4_cams = [int(r["train_cams"]) for r in p4_lc]
        p4_bal = [float(r["test_bal_acc"]) for r in p4_lc]
        ax2.plot(
            p4_cams,
            p4_bal,
            marker="D",
            lw=2.5,
            linestyle="--",
            color=MODEL_COLORS["phase4"],
            label="Phase 4 (C++ Rules)",
            zorder=5,
        )

    markers = {"logistic_regression": "o", "random_forest": "s", "svm": "^", "gradient_boosting": "P"}
    for mk in model_keys:
        if mk not in curves:
            continue
        cams = [int(r["train_cams"]) for r in curves[mk]]
        bals = [float(r["test_bal_acc"]) for r in curves[mk]]
        ax2.plot(
            cams,
            bals,
            marker=markers.get(mk, "o"),
            lw=2.1,
            color=MODEL_COLORS.get(mk, "#334155"),
            label=MODEL_DISPLAY_NAMES[mk],
        )

    ax2.set_xticks(list(range(7, 14)))
    ax2.set_ylim(34, 102)
    ax2.set_xlabel("Training Cameras (Remaining Cameras Locked Blind Test)")
    ax2.set_ylabel("Blind Test Balanced Accuracy (%)")
    ax2.set_title("2. Progressive Learning Curve (7 → 13 Cameras)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower center", ncol=2, fontsize=7.6, framealpha=0.94)

    # Panel 3: Attack-Type Recall under 25-Fold LOCO (FF / TL / RF)
    ax3 = axes[2]
    ff: List[float] = []
    tl: List[float] = []
    rf: List[float] = []

    if p4_loco:
        ff.append(float(p4_loco["ff_recall"]))
        tl.append(float(p4_loco["tl_recall"]))
        rf.append(float(p4_loco["rf_recall"]))

    for mk in model_keys:
        m = loco_results[mk]
        ff.append(m.ff_recall)
        tl.append(m.tl_recall)
        rf.append(m.rf_recall)

    c1 = ax3.bar(x - w, ff, width=w, color="#16a34a", label="Frame Freezing (FF)")
    c2 = ax3.bar(x, tl, width=w, color="#0284c7", label="Temporal Looping (TL)")
    c3 = ax3.bar(x + w, rf, width=w, color="#ea580c", label="Region Freezing (RF)")

    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.4,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color="#1e293b",
            )

    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.3)
    ax3.set_ylim(0, 114)
    ax3.set_ylabel("Attack Detection Recall (%)")
    ax3.set_title("3. Recall by Attack Type (25-Fold LOCO)", fontsize=10.5, fontweight="bold", pad=10)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax3.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "Phase 5 — Machine Learning (133 Features, Zero Data Leakage) vs Phase 4 Rule-Based C++ Engine",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = out_dir / "phase4_vs_ml_dashboard.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def generate_feature_importance_plot(
    feature_names: Sequence[str],
    mean_importances: Dict[str, np.ndarray],
    out_dir: Path = ML_EVAL_DIR,
) -> Path | None:
    """Plot Top-15 features and 7-module contributions learned automatically by ML across 25 LOCO folds."""
    if not mean_importances:
        return None

    avail = list(mean_importances.keys())
    avg_imp = np.mean(np.vstack([mean_importances[m] for m in avail]), axis=0)
    top_idx = np.argsort(avg_imp)[::-1][:15][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    # Left: Top 15 features
    top_names = [feature_names[i] for i in top_idx]
    top_vals = [float(avg_imp[i]) * 100.0 for i in top_idx]
    mod_palette = {
        "fs_": "#2563eb",
        "ta_": "#0891b2",
        "ma_": "#059669",
        "si_": "#d97706",
        "va_": "#7c3aed",
        "ra_": "#db2777",
        "cn_": "#dc2626",
    }
    colors = [next((c for p, c in mod_palette.items() if name.startswith(p)), "#475569") for name in top_names]

    bars = ax1.barh(top_names, top_vals, color=colors, edgecolor="#ffffff", height=0.72)
    for bar, val in zip(bars, top_vals):
        ax1.text(val + 0.15, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1e293b")
    ax1.set_xlim(0, max(top_vals) * 1.18)
    ax1.set_xlabel("Mean Learned Importance Share (%)")
    ax1.set_title("1. Top 15 Features Learned Automatically from All 133", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax1.tick_params(axis="y", labelsize=8.6)

    # Right: Contribution by 7 forensic modules
    mod_totals: Dict[str, float] = {label: 0.0 for label in MODULE_PREFIX_NAMES.values()}
    mod_colors: List[str] = []
    for pref, label in MODULE_PREFIX_NAMES.items():
        mod_colors.append(mod_palette.get(pref, "#475569"))
        for j, fname in enumerate(feature_names):
            if fname.startswith(pref):
                mod_totals[label] += float(avg_imp[j]) * 100.0

    m_labels = list(mod_totals.keys())[::-1]
    m_vals = [mod_totals[k] for k in m_labels]
    m_cols = mod_colors[::-1]
    mbars = ax2.barh(m_labels, m_vals, color=m_cols, edgecolor="#ffffff", height=0.65)
    for bar, val in zip(mbars, m_vals):
        ax2.text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#1e293b")
    ax2.set_xlim(0, max(m_vals) * 1.22)
    ax2.set_xlabel("Total Importance Share (%)")
    ax2.set_title("2. Contribution of the 7 Forensic Modules to ML Decisions", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax2.tick_params(axis="y", labelsize=8.6)

    model_str = " + ".join(MODEL_DISPLAY_NAMES[m] for m in avail)
    fig.suptitle(
        f"ML Feature Importance Analysis (25-Fold LOCO Training Average: {model_str})",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = out_dir / "learned_feature_importance.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def generate_permutation_importance_plot(
    feature_names: Sequence[str],
    perm_importances: Dict[str, np.ndarray],
    out_dir: Path = ML_EVAL_DIR,
) -> Path | None:
    """Plot Permutation Importance across ALL 4 models (including RBF SVM) on 5-Fold Group CV."""
    if not perm_importances:
        return None

    avail = list(perm_importances.keys())
    mean_drop = np.mean(np.vstack([perm_importances[m] for m in avail]), axis=0)
    top_idx = np.argsort(mean_drop)[::-1][:15][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    mod_palette = {
        "fs_": "#2563eb",
        "ta_": "#0891b2",
        "ma_": "#059669",
        "si_": "#d97706",
        "va_": "#7c3aed",
        "ra_": "#db2777",
        "cn_": "#dc2626",
    }

    # Left: Overall Top-15 Permutation Importance (mean drop in Balanced Accuracy %)
    top_names = [feature_names[i] for i in top_idx]
    top_vals = [float(mean_drop[i]) * 100.0 for i in top_idx]
    colors = [next((c for p, c in mod_palette.items() if name.startswith(p)), "#475569") for name in top_names]

    bars = ax1.barh(top_names, top_vals, color=colors, edgecolor="#ffffff", height=0.72)
    max_v = max(max(top_vals), 0.1)
    for bar, val in zip(bars, top_vals):
        ax1.text(
            max(val, 0.0) + max_v * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f} pts",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#1e293b",
        )
    ax1.axvline(0.0, color="#64748b", lw=1.0)
    ax1.set_xlim(min(0.0, min(top_vals) * 1.1), max_v * 1.28)
    ax1.set_xlabel("Balanced Accuracy Drop When Shuffled (Percentage Points)")
    ax1.set_title("1. All 4 Models Average — Top 15 Features (Permutation)", fontsize=10.4, fontweight="bold", pad=10)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax1.tick_params(axis="y", labelsize=8.5)

    # Right: SVM (RBF) Top-12 Permutation Importance (or first available model)
    focus_key = "svm" if "svm" in perm_importances else avail[0]
    focus_vals_all = perm_importances[focus_key]
    s_idx = np.argsort(focus_vals_all)[::-1][:12][::-1]
    s_names = [feature_names[i] for i in s_idx]
    s_vals = [float(focus_vals_all[i]) * 100.0 for i in s_idx]
    s_cols = [next((c for p, c in mod_palette.items() if name.startswith(p)), "#475569") for name in s_names]

    sbars = ax2.barh(s_names, s_vals, color=s_cols, edgecolor="#ffffff", height=0.70)
    s_max = max(max(s_vals), 0.1)
    for bar, val in zip(sbars, s_vals):
        ax2.text(
            max(val, 0.0) + s_max * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f} pts",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#1e293b",
        )
    ax2.axvline(0.0, color="#64748b", lw=1.0)
    ax2.set_xlim(min(0.0, min(s_vals) * 1.1), s_max * 1.32)
    ax2.set_xlabel("Balanced Accuracy Drop (Percentage Points)")
    ax2.set_title(f"2. {MODEL_DISPLAY_NAMES[focus_key]} — Top 12 Most Impactful Features", fontsize=10.4, fontweight="bold", pad=10)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax2.tick_params(axis="y", labelsize=8.5)

    model_str = " + ".join(MODEL_DISPLAY_NAMES[m] for m in avail)
    fig.suptitle(
        f"Model-Agnostic Permutation Importance (5-Fold Group CV Blind Test Folds: {model_str})",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = out_dir / "permutation_importance_all4.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path
