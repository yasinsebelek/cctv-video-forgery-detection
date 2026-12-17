#!/usr/bin/env python3
"""End-to-End Single-Video Forensic Analysis & Pipeline Runner (CCTV Video Forensics).

Runs a single video end-to-end without modifying any individual phase runner (01..05):

1) Default Mode — Single-Video Forensic Analysis (Live Demo / Inference):
     .venv/bin/python run_pipeline.py <video.mp4>
     .venv/bin/python run_pipeline.py <video.mp4> --prepare          # Apply Phase 1 OSD/REC crop first
     .venv/bin/python run_pipeline.py <video.mp4> --blind            # Exclude camera from training if inside Dataset/
     .venv/bin/python run_pipeline.py <video.mp4> --out-json r.json  # Save detailed JSON report

   Flow:
     [Optional Phase 1 Crop] -> Phase 3 (C++17 133 Features) -> Phase 4 (8-Branch Rule Engine) -> Phase 5 (4 ML Models)

2) Full Dataset Ingestion Mode (--full-dataset):
     .venv/bin/python run_pipeline.py <new_video.mp4> --full-dataset
   Runs a new raw video sequentially through Phase 1 -> Phase 2 -> Phase 3 (--group) -> Phase 4 -> Phase 5.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "Dataset"
RAW_DIR = DATASET_DIR / "raw"
OUTPUT_DIR = DATASET_DIR / "output"
MASTER_FEATURES_CSV = DATASET_DIR / "features" / "all_features.csv"
MODEL_CACHE_PATH = DATASET_DIR / "evaluation" / "05_ml_detection" / "pipeline_model_cache.joblib"

PHASE1_DIR = PROJECT_ROOT / "01-Video-Preparation"
PHASE2_DIR = PROJECT_ROOT / "02-Video-Manipulation"
PHASE3_DIR = PROJECT_ROOT / "03-Forgery-Detection"
PHASE3_BIN = PHASE3_DIR / "bin" / "forgery_detector"
PHASE4_DIR = PROJECT_ROOT / "04-Decision-Engine"
PHASE4_RUN_SH = PHASE4_DIR / "run_all.sh"
PHASE5_DIR = PROJECT_ROOT / "05-ML-Detection"


# ---------------------------------------------------------------------------
# Phase 4 (04-Decision-Engine) Exact 8-Branch Adaptive Rule Tree Replica
# Reference: 04-Decision-Engine/modules/02_adaptive_rule_tree/src/adaptive_rule_tree.cpp
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BranchSpec:
    branch_id: int
    name: str
    feature: str
    bound_type: str  # "unit_upper" | "pos_lower" | "pos_upper"
    base_margin: float
    op: str          # ">" | "<"
    default_val: float
    decimals: int
    unit: str = ""


PHASE4_BRANCHES: Tuple[BranchSpec, ...] = (
    BranchSpec(1, "Branch 1 [NCC Ceiling]", "fs_ncc_mean", "unit_upper", 0.10, ">", 0.0, 6),
    BranchSpec(2, "Branch 2 [Near-Duplicate]", "fs_near_dup_ratio", "unit_upper", 0.10, ">", 0.0, 4),
    BranchSpec(3, "Branch 3 [Flow Dir Std]", "ma_coherence_std", "pos_lower", 0.08, "<", 1.0, 4),
    BranchSpec(4, "Branch 4 [Flow Dir Mean]", "ma_coherence_mean", "pos_lower", 0.08, "<", 1.0, 4),
    BranchSpec(5, "Branch 5 [Variogram Lag1]", "va_temp_lag1_mean", "pos_lower", 0.10, "<", 100.0, 4),
    BranchSpec(6, "Branch 6 [Strict Freeze]", "si_longest_strict_sec", "pos_upper", 0.35, ">", 0.0, 2, "s"),
    BranchSpec(7, "Branch 7 [Structural Freeze]", "si_longest_struct_ratio", "unit_upper", 0.05, ">", 0.0, 4),
    BranchSpec(8, "Branch 8 [Sensor Noise Std]", "cn_consec_corr_std", "pos_lower", 0.10, "<", 1.0, 5),
)


def _compute_boundary_threshold(
    vals: Sequence[float],
    bound_type: str,
    base_margin: float,
    scale: float,
) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    eff_m = min(0.60, base_margin * scale)
    if bound_type == "unit_upper":
        gap = max(0.0, 1.0 - s[-1])
        return 1.0 - gap * (1.0 - eff_m)
    if bound_type == "pos_lower":
        return max(0.0, s[0] * (1.0 - eff_m))
    return s[-1] * (1.0 + eff_m)


class AdaptiveRuleTreeReplica:
    """Exact Python replica of the Phase 4 C++ AdaptiveRuleTree algorithm."""

    def __init__(self, adaptive_margin: bool = True) -> None:
        self.adaptive_margin = adaptive_margin
        self.thresholds: Dict[str, float] = {}
        self.margin_scale: float = 1.0
        self.n_train_cameras: int = 0
        self.n_train_auth: int = 0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cameras: np.ndarray,
        feature_names: Sequence[str],
    ) -> "AdaptiveRuleTreeReplica":
        auth_mask = y == 0
        if not np.any(auth_mask):
            raise RuntimeError("No authentic samples found in all_features.csv for Phase 4 threshold fitting.")

        feat_idx = {name: i for i, name in enumerate(feature_names)}
        self.n_train_auth = int(auth_mask.sum())
        self.n_train_cameras = len(set(str(c) for c in cameras))
        self.margin_scale = max(1.0, math.sqrt(20.0 / float(self.n_train_auth))) if self.adaptive_margin else 1.0

        self.thresholds = {}
        for br in PHASE4_BRANCHES:
            col = feat_idx[br.feature]
            vals = X[auth_mask, col].tolist()
            self.thresholds[br.feature] = _compute_boundary_threshold(
                vals, br.bound_type, br.base_margin, self.margin_scale
            )
        return self

    def predict(self, feat_map: Dict[str, float]) -> Dict[str, Any]:
        triggered: List[Dict[str, Any]] = []
        branch_details: List[Dict[str, Any]] = []

        for br in PHASE4_BRANCHES:
            val = float(feat_map.get(br.feature, br.default_val))
            thr = float(self.thresholds[br.feature])
            hit = (val > thr) if br.op == ">" else (val < thr)
            detail = {
                "branch_id": br.branch_id,
                "name": br.name,
                "feature": br.feature,
                "value": val,
                "operator": br.op,
                "threshold": thr,
                "triggered": hit,
                "text": (
                    f"{br.name}: {br.feature}={val:.{br.decimals}f}{br.unit} "
                    f"{br.op} {thr:.{br.decimals}f}{br.unit}"
                ),
            }
            branch_details.append(detail)
            if hit:
                triggered.append(detail)

        is_forged = len(triggered) > 0
        score = len(triggered) / float(len(PHASE4_BRANCHES))
        return {
            "is_forged": is_forged,
            "verdict": "FORGED" if is_forged else "AUTHENTIC",
            "triggered_count": len(triggered),
            "total_branches": len(PHASE4_BRANCHES),
            "score": score,
            "margin_scale": self.margin_scale,
            "n_train_cameras": self.n_train_cameras,
            "triggered_rules": triggered,
            "all_branches": branch_details,
        }


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def _detect_camera_from_path(video_path: Path) -> Optional[str]:
    """Return camera group name if `video_path` resides under Dataset/output/<camera>/..."""
    try:
        rel = video_path.resolve().relative_to(OUTPUT_DIR.resolve())
        if len(rel.parts) >= 2 and re.match(r"^video-\d+$", rel.parts[0]):
            return rel.parts[0]
    except ValueError:
        pass
    return None


def _file_signature(path: Path) -> str:
    st = path.stat()
    raw = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _run_phase1_crop_only(video_path: Path, out_video: Path, manual_crop: Optional[str]) -> Dict[str, Any]:
    """Run Phase 1 VideoCropper into a temporary H.264 file without modifying the original video."""
    helper_code = r"""
import json, sys
from pathlib import Path

phase1_dir = Path(sys.argv[1])
in_video = Path(sys.argv[2])
out_video = Path(sys.argv[3])
manual_crop_raw = sys.argv[4]

sys.path.insert(0, str(phase1_dir))
from preparation.video_cropper import VideoCropper

manual_box = None
if manual_crop_raw and manual_crop_raw.lower() not in ("auto", "none"):
    parts = [int(x.strip()) for x in manual_crop_raw.split(",")]
    manual_box = (parts[0], parts[1], parts[2], parts[3])

cropper = VideoCropper(auto_crop_enabled=(manual_crop_raw.lower() != "none"))
res = cropper.process_video(video_path=in_video, output_path=out_video, manual_crop_box=manual_box)
print("__PREP_JSON__" + json.dumps({
    "accepted": bool(res.get("accepted")),
    "should_crop": bool(res.get("should_crop")),
    "applied": bool(res.get("applied")),
    "crop_box": res.get("crop_box"),
    "reason": res.get("reason", ""),
    "output_path": str(res.get("output_path") or out_video),
}))
"""
    crop_arg = manual_crop if manual_crop is not None else "auto"
    proc = subprocess.run(
        [sys.executable, "-c", helper_code, str(PHASE1_DIR), str(video_path), str(out_video), crop_arg],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Phase 1 preparation/cropping failed:\n{proc.stderr.strip() or proc.stdout.strip()}")

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__PREP_JSON__"):
            return json.loads(line[len("__PREP_JSON__") :])
    raise RuntimeError(f"Could not parse Phase 1 cropping output:\n{proc.stdout}")


def _run_phase3_cpp(video_path: Path, out_csv: Path, verbose: bool = False) -> Tuple[Dict[str, str], Dict[str, float], float]:
    """Invoke the compiled C++17 Phase 3 binary in single-video mode and return all 133 features."""
    if not PHASE3_BIN.is_file():
        raise FileNotFoundError(
            f"Phase 3 C++ binary not found: {PHASE3_BIN}\n"
            "Build it with:\n"
            "  cmake -S 03-Forgery-Detection -B 03-Forgery-Detection/build\n"
            "  cmake --build 03-Forgery-Detection/build -j4"
        )

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(PHASE3_BIN), str(video_path), "--out", str(out_csv)],
        cwd=str(PHASE3_DIR),
        capture_output=True,
        text=True,
    )
    elapsed_sec = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Phase 3 C++ feature extraction failed:\n{proc.stderr.strip() or proc.stdout.strip()}")
    if verbose and proc.stdout.strip():
        print(proc.stdout.strip())

    if not out_csv.is_file():
        raise RuntimeError(f"Phase 3 did not generate output CSV: {out_csv}")

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"Phase 3 output CSV is empty: {out_csv}")

    raw_row = rows[-1]
    meta_keys = {
        "video_group",
        "filename",
        "label",
        "attack_type",
        "subtype",
        "width",
        "height",
        "fps",
        "actual_frames",
    }
    meta = {k: raw_row.get(k, "") for k in meta_keys if k in raw_row}
    feat_map: Dict[str, float] = {}
    for k, v in raw_row.items():
        if k in meta_keys:
            continue
        try:
            fv = float(v)
            feat_map[k] = fv if math.isfinite(fv) else 0.0
        except (TypeError, ValueError):
            feat_map[k] = 0.0

    return meta, feat_map, elapsed_sec


def _load_phase5_modules():
    """Import 05-ML-Detection modules without modifying any Phase 5 files."""
    p5_str = str(PHASE5_DIR)
    if p5_str not in sys.path:
        sys.path.insert(0, p5_str)
    import config as p5_config  # type: ignore
    import data_loader as p5_loader  # type: ignore
    import models as p5_models  # type: ignore

    return p5_config, p5_loader, p5_models


def _train_or_load_models(
    csv_path: Path,
    model_keys: Sequence[str],
    exclude_cameras: Sequence[str],
    tune: bool,
    auth_weight: float,
    retrain: bool,
) -> Tuple[AdaptiveRuleTreeReplica, Dict[str, Any], Dict[str, Dict[str, Any]], List[str], List[str], bool]:
    """Fit or load cached Phase 4 rule tree and Phase 5 ML models on training cameras."""
    _, p5_loader, p5_models = _load_phase5_modules()
    bundle = p5_loader.load_dataset(csv_path)

    excl_set = set(exclude_cameras)
    train_cams = [c for c in bundle.unique_cameras if c not in excl_set]
    if not train_cams:
        raise ValueError("No training cameras remaining! Check --exclude-camera arguments.")

    train_mask = np.array([c in set(train_cams) for c in bundle.cameras], dtype=bool)
    X_tr = bundle.X[train_mask]
    y_tr = bundle.y[train_mask]
    g_tr = bundle.cameras[train_mask]

    # Phase 4 adaptive rule tree (< 1 ms)
    rule_tree = AdaptiveRuleTreeReplica(adaptive_margin=True).fit(
        X_tr, y_tr, g_tr, bundle.feature_names
    )

    # Phase 5 ML models (use disk cache for full dataset; always fit fresh when excluding a blind camera)
    cache_key = {
        "csv_sig": _file_signature(csv_path),
        "exclude_cameras": sorted(excl_set),
        "model_keys": list(model_keys),
        "tune": bool(tune),
        "auth_weight": float(auth_weight),
    }

    can_use_cache = (not retrain) and (not excl_set) and MODEL_CACHE_PATH.is_file()
    if can_use_cache:
        try:
            cached = joblib.load(MODEL_CACHE_PATH)
            if cached.get("cache_key") == cache_key:
                return (
                    rule_tree,
                    cached["estimators"],
                    cached["best_params"],
                    bundle.feature_names,
                    train_cams,
                    True,
                )
        except Exception:
            pass

    estimators: Dict[str, Any] = {}
    best_params_map: Dict[str, Dict[str, Any]] = {}
    for mk in model_keys:
        est, best_p = p5_models.fit_with_optional_nested_tuning(
            model_key=mk,
            X_train=X_tr,
            y_train=y_tr,
            train_groups=g_tr,
            tune=tune,
            auth_weight=auth_weight,
        )
        estimators[mk] = est
        best_params_map[mk] = best_p

    if not excl_set:
        MODEL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "cache_key": cache_key,
                "estimators": estimators,
                "best_params": best_params_map,
                "feature_names": bundle.feature_names,
                "train_cameras": train_cams,
            },
            MODEL_CACHE_PATH,
        )

    return rule_tree, estimators, best_params_map, bundle.feature_names, train_cams, False


def _run_subprocess_checked(cmd: List[str], cwd: Path, label: str) -> None:
    print(f"\n{'=' * 78}")
    print(f" {label}")
    print(f" Command: {' '.join(cmd)}")
    print(f"{'=' * 78}")
    proc = subprocess.run(cmd, cwd=str(cwd))
    if proc.returncode != 0:
        raise RuntimeError(f"{label} exited with error code {proc.returncode}.")


def run_full_dataset_pipeline(args: argparse.Namespace) -> int:
    """Ingest a new raw video sequentially through Phase 1 -> 2 -> 3 -> 4 -> 5."""
    src_video = Path(args.video).expanduser().resolve()
    if not src_video.is_file():
        candidate = RAW_DIR / args.video
        if not candidate.is_file() and not Path(args.video).suffix:
            candidate = RAW_DIR / f"{args.video}.mp4"
        if candidate.is_file():
            src_video = candidate.resolve()
        else:
            print(f"Error: Video file not found: {args.video}", file=sys.stderr)
            return 1

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_target = RAW_DIR / src_video.name
    if src_video != raw_target.resolve():
        if raw_target.exists():
            print(f"Info: {raw_target.name} already exists in Dataset/raw/, using existing file.")
        else:
            shutil.copy2(src_video, raw_target)
            print(f"Copied: {src_video} -> {raw_target}")

    video_stem = raw_target.stem

    # 1. Phase 1 — Video Preparation
    cmd1 = [sys.executable, str(PHASE1_DIR / "main.py"), raw_target.name]
    if args.crop:
        cmd1.extend(["--crop", args.crop])
    if args.force:
        cmd1.append("--force")
    _run_subprocess_checked(cmd1, PROJECT_ROOT, f"[PHASE 1/5] Video Preparation ({raw_target.name})")

    # 2. Phase 2 — Controlled Video Manipulation
    cmd2 = [sys.executable, str(PHASE2_DIR / "main.py"), video_stem]
    if args.force:
        cmd2.append("--force")
    _run_subprocess_checked(cmd2, PROJECT_ROOT, f"[PHASE 2/5] Controlled Video Manipulation ({video_stem})")

    # 3. Phase 3 — C++17 Forensic Feature Extraction (--group + auto-merge all_features.csv)
    if not PHASE3_BIN.is_file():
        raise FileNotFoundError(f"Phase 3 binary not found: {PHASE3_BIN}")
    cmd3 = [str(PHASE3_BIN), "--group", video_stem, "--threads", str(args.threads)]
    _run_subprocess_checked(cmd3, PHASE3_DIR, f"[PHASE 3/5] C++17 Forensic Feature Extraction ({video_stem})")

    if not args.skip_eval:
        # 4. Phase 4 — C++17 Decision Engine & Cross-Validation
        _run_subprocess_checked([str(PHASE4_RUN_SH)], PROJECT_ROOT, "[PHASE 4/5] C++17 Decision Engine (4 Modules)")

        # 5. Phase 5 — Machine Learning Evaluation
        cmd5 = [sys.executable, str(PHASE5_DIR / "main.py")]
        if args.no_tune:
            cmd5.append("--no-tune")
        if args.auth_weight != 1.0:
            cmd5.extend(["--auth-weight", str(args.auth_weight)])
        _run_subprocess_checked(cmd5, PROJECT_ROOT, "[PHASE 5/5] Machine Learning Evaluation (4 Models)")

    print("\nAll dataset pipeline stages completed successfully.")
    return 0


def run_single_video_analysis(args: argparse.Namespace) -> int:
    """Analyze a single video end-to-end and report Phase 3 + Phase 4 + Phase 5 results."""
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.is_file():
        print(f"Error: Video file not found: {video_path}", file=sys.stderr)
        return 1

    if not args.csv.is_file():
        print(
            f"Error: Training feature table not found: {args.csv}\n"
            "Phase 3 output (Dataset/features/all_features.csv) must exist first.",
            file=sys.stderr,
        )
        return 1

    p5_config, _, p5_models = _load_phase5_modules()
    if "all" in args.model:
        model_keys = list(p5_config.MODEL_ORDER)
    else:
        model_keys = list(dict.fromkeys(p5_config.MODEL_ALIASES[m] for m in args.model))

    detected_cam = _detect_camera_from_path(video_path)
    exclude_cams = list(args.exclude_camera or [])
    if args.blind and detected_cam and detected_cam not in exclude_cams:
        exclude_cams.append(detected_cam)

    total_t0 = time.perf_counter()

    print("=" * 84)
    print(" CCTV VIDEO FORENSICS — END-TO-END SINGLE VIDEO ANALYSIS PIPELINE")
    print("=" * 84)
    print(f" Target Video    : {video_path}")
    if detected_cam:
        if detected_cam in exclude_cams:
            print(f" Leakage Guard   : ACTIVE ({detected_cam} excluded from training -> 100% blind test)")
        else:
            print(
                f" Note            : This video belongs to dataset camera '{detected_cam}'. "
                "Add '--blind' for a strict zero-leakage blind demo."
            )

    prep_info: Optional[Dict[str, Any]] = None

    with tempfile.TemporaryDirectory(prefix="cctv_pipe_") as tmp_str:
        tmp_dir = Path(tmp_str)
        target_video = video_path

        # [Optional Phase 1] OSD/REC cropping + standard H.264 preparation
        if args.prepare or args.crop:
            print("\n[1/4] Phase 1 — Preparation (OSD/REC Cropping & H.264 Standardization)...")
            t_prep = time.perf_counter()
            prepped_path = tmp_dir / f"{video_path.stem}_prepared.mp4"
            prep_info = _run_phase1_crop_only(video_path, prepped_path, args.crop)
            if not prep_info.get("accepted"):
                print(f"  Warning: Crop rejected ({prep_info.get('reason')}); using original video.")
            else:
                target_video = Path(prep_info["output_path"])
                print(
                    f"  Done ({time.perf_counter() - t_prep:.2f} s) | "
                    f"Crop={prep_info.get('crop_box')} | Applied={prep_info.get('applied')}"
                )
        else:
            print("\n[1/4] Phase 1 — Skipped (analyzing video directly; pass --prepare for raw CCTV)")

        # [Phase 3] C++17 Forensic Feature Extraction
        print("\n[2/4] Phase 3 — C++17 Raw-Y Forensic Feature Extraction (7 Modules, 133 Features)...")
        tmp_csv = tmp_dir / "single_features.csv"
        meta, feat_map, p3_sec = _run_phase3_cpp(target_video, tmp_csv, verbose=args.verbose)
        print(
            f"  Done ({p3_sec:.2f} s) | "
            f"{meta.get('width', '?')}x{meta.get('height', '?')} @ {meta.get('fps', '?')} fps | "
            f"{meta.get('actual_frames', '?')} frames | {len(feat_map)} features"
        )
        if args.out_csv:
            args.out_csv.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp_csv, args.out_csv)

        # [Phase 4 & Phase 5 Model Preparation]
        print("\n[3/4] Phase 4 & Phase 5 — Preparing Rule Engine and ML Models...")
        t_mdl = time.perf_counter()
        rule_tree, estimators, best_params_map, feature_names, train_cams, from_cache = _train_or_load_models(
            csv_path=args.csv,
            model_keys=model_keys,
            exclude_cameras=exclude_cams,
            tune=not args.no_tune,
            auth_weight=args.auth_weight,
            retrain=args.retrain,
        )
        cache_note = "loaded from cache" if from_cache else "trained fresh"
        print(
            f"  Done ({time.perf_counter() - t_mdl:.2f} s) | "
            f"{len(train_cams)} training cameras | ML models {cache_note}"
        )

        # [Inference]
        print("\n[4/4] Decision Analysis (Phase 4 Rule Engine + Phase 5 ML Models)")
        p4_res = rule_tree.predict(feat_map)

        X_single = np.array([[feat_map.get(fn, 0.0) for fn in feature_names]], dtype=np.float64)
        p5_results: Dict[str, Dict[str, Any]] = {}
        for mk in model_keys:
            y_pred, y_prob = p5_models.predict_with_scores(estimators[mk], X_single)
            pred_int = int(y_pred[0])
            prob_val = float(y_prob[0])
            p5_results[mk] = {
                "name": p5_config.MODEL_DISPLAY_NAMES.get(mk, mk),
                "is_forged": bool(pred_int == 1),
                "verdict": "FORGED" if pred_int == 1 else "AUTHENTIC",
                "forgery_probability": prob_val,
                "best_params": best_params_map.get(mk, {}),
            }

    total_sec = time.perf_counter() - total_t0

    # --- Print Report ---
    print("\n" + "=" * 84)
    print(" FORENSIC SUMMARY")
    print("=" * 84)
    print(
        f" [Phase 4 — C++ 8-Branch Rule Engine]  Verdict: {p4_res['verdict']:<9} | "
        f"Triggered: {p4_res['triggered_count']}/{p4_res['total_branches']} "
        f"(Confidence: {p4_res['score'] * 100:.1f}%)"
    )
    if p4_res["triggered_rules"]:
        for r in p4_res["triggered_rules"]:
            print(f"    -> {r['text']}")
    else:
        print("    -> No physical anomaly threshold exceeded (8/8 clean).")

    print("\n [Phase 5 — Machine Learning Models (133 Features)]")
    print(f"  {'Model':<26} {'Verdict':<12} {'Forgery Probability':>20}")
    print("  " + "-" * 60)
    ml_forged_votes = 0
    for mk in model_keys:
        r = p5_results[mk]
        if r["is_forged"]:
            ml_forged_votes += 1
        print(f"  {r['name']:<26} {r['verdict']:<12} {r['forgery_probability'] * 100:>19.2f}%")

    total_votes = (1 if p4_res["is_forged"] else 0) + ml_forged_votes
    max_votes = 1 + len(model_keys)
    lr_res = p5_results.get("logistic_regression")
    if p4_res["is_forged"] and ml_forged_votes >= math.ceil(len(model_keys) / 2):
        consensus = "FORGED (High Confidence — Rule Engine + ML Agree)"
    elif not p4_res["is_forged"] and ml_forged_votes == 0:
        consensus = "AUTHENTIC (High Confidence — All Systems Clean)"
    elif p4_res["is_forged"] or (lr_res and lr_res["is_forged"] and lr_res["forgery_probability"] >= 0.70):
        consensus = "SUSPICIOUS / LIKELY FORGED (Secondary Review Recommended)"
    else:
        consensus = "LIKELY AUTHENTIC (Partial ML Signal — Review Recommended)"

    print("\n" + "-" * 84)
    print(f" OVERALL ASSESSMENT  : {consensus}")
    print(f" Vote Breakdown      : {total_votes}/{max_votes} systems flagged FORGED | Total Time: {total_sec:.2f} s")
    print("=" * 84)

    if args.out_csv:
        print(f" Feature CSV Saved   : {args.out_csv}")

    if args.out_json:
        report = {
            "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_video": str(video_path),
            "detected_dataset_camera": detected_cam,
            "excluded_train_cameras": exclude_cams,
            "train_camera_count": len(train_cams),
            "preparation": prep_info,
            "video_metadata": meta,
            "phase3_elapsed_sec": round(p3_sec, 3),
            "total_elapsed_sec": round(total_sec, 3),
            "phase4_rule_engine": p4_res,
            "phase5_ml_models": p5_results,
            "consensus": {
                "summary": consensus,
                "forged_votes": total_votes,
                "total_systems": max_votes,
            },
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f" JSON Report Saved   : {args.out_json}")

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CCTV Video Forensics — End-to-End Single-Video Pipeline",
        epilog=(
            "Examples:\n"
            "  # 1) Live demo / single-video analysis (Phase 3 C++ -> Phase 4 Rules -> Phase 5 ML):\n"
            "  .venv/bin/python run_pipeline.py Dataset/output/video-1/videos/authentic/video-1.mp4 --blind\n"
            "  .venv/bin/python run_pipeline.py /path/to/external_cctv.mp4 --prepare --out-json report.json\n\n"
            "  # 2) Ingest a new raw video end-to-end into the dataset (Phase 1 -> 2 -> 3 -> 4 -> 5):\n"
            "  .venv/bin/python run_pipeline.py /path/to/video-26.mp4 --full-dataset\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("video", type=str, help="Path to the video to analyze (or ingest with --full-dataset).")

    # Mode selection
    parser.add_argument(
        "--full-dataset",
        action="store_true",
        help="Instead of single-video inference, run the video through the full Phase 1 -> 2 -> 3 -> 4 -> 5 dataset pipeline.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="(With --full-dataset) Skip Phase 4 and Phase 5 evaluation; run only Phase 1 -> 2 -> 3.",
    )
    parser.add_argument("--force", action="store_true", help="(With --full-dataset) Force regeneration in Phase 1 & 2.")
    parser.add_argument("--threads", type=int, default=4, help="(With --full-dataset) Phase 3 C++ worker threads (default: 4).")

    # Single-video analysis options
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Run Phase 1 automatic OSD/REC cropping and H.264 standardization before analysis (original untouched).",
    )
    parser.add_argument(
        "--crop",
        type=str,
        default=None,
        metavar="X,Y,W,H|none",
        help="Manual crop box ('x,y,w,h') or 'none' to disable cropping.",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="If the video is inside Dataset/output/<camera>/, exclude that camera from training for a 100%% blind zero-leakage test.",
    )
    parser.add_argument(
        "--exclude-camera",
        nargs="+",
        default=None,
        metavar="CAM",
        help="Manually exclude camera group(s) from training (e.g., --exclude-camera video-1).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=MASTER_FEATURES_CSV,
        help="Training feature CSV path (default: Dataset/features/all_features.csv).",
    )
    parser.add_argument(
        "--model",
        nargs="+",
        default=["all"],
        choices=("all", "lr", "rf", "svm", "gb", "logistic_regression", "random_forest", "gradient_boosting"),
        help="Phase 5 ML models to run (default: all).",
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Disable Nested Group CV hyperparameter search during ML training (faster).",
    )
    parser.add_argument(
        "--auth-weight",
        type=float,
        default=1.0,
        help="Extra class-weight multiplier for authentic cameras (default: 1.0).",
    )
    parser.add_argument("--retrain", action="store_true", help="Ignore cached ML models and retrain from scratch.")
    parser.add_argument("--out-json", type=Path, default=None, help="Save full analysis report to a JSON file.")
    parser.add_argument("--out-csv", type=Path, default=None, help="Save the 133 extracted Phase 3 features to CSV.")
    parser.add_argument("--verbose", action="store_true", help="Also print detailed Phase 3 C++ per-module summary.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.full_dataset:
            return run_full_dataset_pipeline(args)
        return run_single_video_analysis(args)
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
