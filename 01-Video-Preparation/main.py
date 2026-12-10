"""Entry point for Phase 1: CCTV Video Preparation Pipeline."""

import argparse
import logging
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from config.settings import (
    AUTHENTIC_SUBDIR,
    AUTO_CROP_ENABLED,
    DEFAULT_CROP_BOX,
    METADATA_SUBDIR,
    OUTPUT_DIR,
    OUTPUT_VIDEO_EXTENSION,
    PREPARATION_SUBDIR,
    RAW_DIR,
    REJECTED_DIR,
    SUPPORTED_VIDEO_EXTENSIONS,
    VIDEOS_SUBDIR,
    YOLO_ENABLED,
)
from preparation import (
    DurationNormalizer,
    EmptyFrameSelector,
    MotionDetector,
    VideoCropper,
    VideoValidator,
)
from utils.io_utils import compute_file_sha256, copy_file, ensure_dir, list_video_files, load_json, save_json
from utils.plot_utils import save_motion_graph

logger = logging.getLogger("video_preparation")


def _parse_crop_arg(raw_value: Optional[str]) -> Tuple[bool, Optional[Tuple[int, int, int, int]]]:
    """Parse --crop: None -> auto crop, 'none' -> disable crop, 'x,y,w,h' -> manual ROI."""
    if raw_value is None:
        return AUTO_CROP_ENABLED, DEFAULT_CROP_BOX
    cleaned = raw_value.strip().lower()
    if cleaned in ("none", "off", "false", "0"):
        return False, None
    parts = [p.strip() for p in raw_value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--crop değeri 'none' veya 4 tamsayı olmalıdır: x,y,genislik,yukseklik")
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--crop koordinatları tamsayı olmalıdır") from exc
    return True, (x, y, w, h)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Faz 1: CCTV Video Hazırlama Pipeline",
        epilog=(
            "Örnekler:\n"
            "  python 01-Video-Preparation/main.py                        # Tüm videoları hazırla (bitmişleri atlar)\n"
            "  python 01-Video-Preparation/main.py video-1.mp4            # Sadece seçili video(ları) hazırla\n"
            "  python 01-Video-Preparation/main.py video-1.mp4 --force    # Zorla yeniden işle\n"
            "  python 01-Video-Preparation/main.py video-1.mp4 --crop 0,24,720,552\n"
            "  python 01-Video-Preparation/main.py video-1.mp4 --crop none\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "videos",
        nargs="*",
        metavar="VIDEO",
        help="İşlenecek video dosya adları (Dataset/raw/ içinden). Boş bırakılırsa tüm videolar işlenir.",
    )
    parser.add_argument(
        "--crop",
        type=str,
        default=None,
        metavar="X,Y,W,H|none",
        help="Manuel kırpma kutusu ('x,y,w,h') veya kırpmayı kapatmak için 'none'.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Zaten düzgün işlenmiş videoları da zorla yeniden işle.",
    )
    return parser.parse_args()


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_raw_videos(
    raw_dir: Path,
    video_names: Optional[List[str]] = None,
) -> List[Path]:
    """Resolve and strictly enforce that requested video file(s) reside inside raw_dir."""
    resolved_raw = Path(raw_dir).resolve()
    ensure_dir(resolved_raw)
    if not video_names:
        return list_video_files(resolved_raw)

    exts = {ext.lower() for ext in SUPPORTED_VIDEO_EXTENSIONS}
    selected: List[Path] = []
    seen = set()

    for raw_name in video_names:
        p = Path(raw_name)
        candidate = p.resolve() if p.is_absolute() else (resolved_raw / p).resolve()
        if not candidate.is_file() and not p.suffix:
            for ext in SUPPORTED_VIDEO_EXTENSIONS:
                alt = (resolved_raw / f"{raw_name}{ext}").resolve()
                if alt.is_file():
                    candidate = alt
                    break
        try:
            candidate.relative_to(resolved_raw)
        except ValueError as exc:
            raise ValueError(f"Video mutlaka '{resolved_raw}' (Dataset/raw/) klasörü içinde olmalıdır: {raw_name}") from exc
        if not candidate.is_file():
            raise FileNotFoundError(f"Video '{raw_name}' '{resolved_raw}' klasöründe bulunamadı.")
        if candidate.suffix.lower() not in exts:
            raise ValueError(f"Desteklenmeyen format '{candidate.suffix}'. Desteklenenler: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}")
        if candidate not in seen:
            seen.add(candidate)
            selected.append(candidate)
    return selected


def _strip_internal(motion_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Remove bulky in-memory plotting arrays before serializing compact JSON reports."""
    return {k: v for k, v in motion_dict.items() if not k.startswith("_")}


def _reject_video(
    raw_video_path: Path,
    rejected_dir: Path,
    report_path: Path,
    report: Dict[str, Any],
    stage: str,
    reason: str,
) -> Dict[str, Any]:
    logger.warning("REJECTED [%s] at stage '%s': %s", raw_video_path.name, stage, reason)
    rejected_copy = copy_file(raw_video_path, rejected_dir)
    report["status"] = "rejected"
    report["rejection_stage"] = stage
    report["rejection_reason"] = reason
    report["rejected_video_path"] = str(rejected_copy.resolve())
    report["processed_video_path"] = None
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(report, report_path)
    return report


def process_single_video(
    raw_video_path: Path,
    output_dir: Path,
    rejected_dir: Path,
    validator: VideoValidator,
    motion_detector: MotionDetector,
    duration_normalizer: DurationNormalizer,
    cropper: VideoCropper,
    empty_frame_selector: EmptyFrameSelector,
    manual_crop_box: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, Any]:
    """Run the full 10-stage preparation pipeline for a single video into Dataset/output/<stem>/."""
    stem = raw_video_path.stem
    video_out_dir = ensure_dir(output_dir / stem)
    auth_video_dir = ensure_dir(video_out_dir / VIDEOS_SUBDIR / AUTHENTIC_SUBDIR)
    prep_meta_dir = ensure_dir(video_out_dir / METADATA_SUBDIR / PREPARATION_SUBDIR)
    report_path = prep_meta_dir / f"{stem}_analysis.json"
    motion_graph_path = prep_meta_dir / f"{stem}_motion_graph.png"
    crop_preview_path = prep_meta_dir / f"{stem}_crop_preview.png"

    raw_hash = compute_file_sha256(raw_video_path)
    report: Dict[str, Any] = {
        "file_name": raw_video_path.name,
        "output_folder": str(video_out_dir.resolve()),
        "raw_video_path": str(raw_video_path.resolve()),
        "raw_video_sha256": raw_hash,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "in_progress",
        "rejection_stage": None,
        "rejection_reason": None,
    }

    # 1. VideoValidator
    logger.info("[%s] 1/10 Validating readability", raw_video_path.name)
    is_valid, val_reason = validator.validate_video(raw_video_path)
    if not is_valid:
        return _reject_video(raw_video_path, rejected_dir, report_path, report, "initial_validation", val_reason)

    # 2. Metadata extraction
    logger.info("[%s] 2/10 Extracting raw video metadata", raw_video_path.name)
    report["raw_video_metadata"] = validator.extract_metadata(raw_video_path)
    save_json(report, report_path)

    # 3. Resolution validation
    logger.info("[%s] 3/10 Validating resolution (>=512x512)", raw_video_path.name)
    res_ok, res_reason = validator.validate_resolution(raw_video_path)
    if not res_ok:
        return _reject_video(raw_video_path, rejected_dir, report_path, report, "resolution_validation", res_reason)

    # Plan crop ROI before motion analysis so edge counters/REC LEDs never pollute motion detection
    crop_plan = cropper.plan_crop(raw_video_path, manual_crop_box=manual_crop_box)
    if not crop_plan["accepted"]:
        preview_box = tuple(crop_plan["crop_box"]) if crop_plan.get("crop_box") else None
        cropper.save_crop_preview(raw_video_path, crop_preview_path, crop_box=preview_box)
        report["video_cropping"] = {**crop_plan, "preview_image_path": str(crop_preview_path.resolve())}
        return _reject_video(raw_video_path, rejected_dir, report_path, report, "video_cropping", crop_plan["reason"])

    planned_roi = (
        tuple(int(v) for v in crop_plan["crop_box"])
        if crop_plan.get("should_crop") and crop_plan.get("crop_box")
        else None
    )

    # 4. MotionDetector (inside clean planned ROI)
    logger.info("[%s] 4/10 Running hybrid motion + YOLO analysis (roi=%s)", raw_video_path.name, list(planned_roi) if planned_roi else "full")
    initial_motion = motion_detector.detect_motion(raw_video_path, roi=planned_roi)

    with tempfile.TemporaryDirectory(prefix=f"cctv_prep_{stem}_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # 5. DurationNormalizer
        logger.info("[%s] 5/10 Normalizing duration (30-60s)", raw_video_path.name)
        duration_result = duration_normalizer.normalize_video(
            video_path=raw_video_path,
            output_dir=tmp_dir / "duration",
            motion_analysis=initial_motion,
        )
        report["duration_normalization"] = {k: v for k, v in duration_result.items() if k != "output_path"}
        if not duration_result["accepted"] or not duration_result["output_path"]:
            report["motion_analysis"] = _strip_internal(initial_motion)
            return _reject_video(raw_video_path, rejected_dir, report_path, report, "duration_normalization", duration_result["reason"])

        working_video = Path(duration_result["output_path"])
        duration_trimmed = bool(duration_result["modified"])

        # 6. VideoCropper (apply planned FFmpeg crop on the selected 30-60s clip)
        logger.info("[%s] 6/10 Applying spatial crop", raw_video_path.name)
        cropped_tmp = tmp_dir / "cropped" / f"{stem}{OUTPUT_VIDEO_EXTENSION}"
        crop_result = cropper.process_video(
            video_path=working_video,
            output_path=cropped_tmp,
            manual_crop_box=manual_crop_box,
            crop_plan=crop_plan,
        )
        preview_box = tuple(crop_result["crop_box"]) if crop_result.get("crop_box") else None
        cropper.save_crop_preview(working_video, crop_preview_path, crop_box=preview_box)
        report["video_cropping"] = {
            **{k: v for k, v in crop_result.items() if k != "output_path"},
            "preview_image_path": str(crop_preview_path.resolve()),
        }
        if not crop_result["accepted"]:
            return _reject_video(raw_video_path, rejected_dir, report_path, report, "video_cropping", crop_result["reason"])

        if crop_result["applied"] and crop_result["output_path"]:
            working_video = Path(crop_result["output_path"])

        # 7. MotionDetector (re-analyze ONLY if duration was trimmed; crop-only already ran on the exact ROI!)
        if duration_trimmed:
            logger.info("[%s] 7/10 Re-running motion + YOLO analysis on trimmed 60s clip", raw_video_path.name)
            final_motion = motion_detector.detect_motion(working_video)
        else:
            logger.info("[%s] 7/10 Reusing ROI motion analysis (duration unchanged)", raw_video_path.name)
            final_motion = initial_motion

        timeline = final_motion.get("_timeline")
        report["motion_analysis"] = _strip_internal(final_motion)

        # 8. EmptyFrameSelector + Motion Graph
        logger.info("[%s] 8/10 Selecting background PNG frame & plotting motion graph", raw_video_path.name)
        bg_result = empty_frame_selector.save_background_frame(
            video_path=working_video,
            output_dir=prep_meta_dir,
            motion_analysis=final_motion,
            file_stem=stem,
        )
        report["background_frame"] = bg_result
        save_motion_graph(
            motion_analysis=final_motion,
            output_path=motion_graph_path,
            timeline=timeline,
            background_selection=bg_result,
        )
        report["motion_graph_path"] = str(motion_graph_path.resolve())

        if not bg_result["found"]:
            return _reject_video(raw_video_path, rejected_dir, report_path, report, "empty_frame_selection", bg_result["reason"])

        processed_video_path = copy_file(working_video, auth_video_dir, new_name=f"{stem}{working_video.suffix.lower()}")
        save_json(report, report_path)

        # 9. Final Validation
        logger.info("[%s] 9/10 Running final compliance validation", raw_video_path.name)
        final_ok, final_details = validator.validate_final(
            processed_video_path=processed_video_path,
            raw_video_path=raw_video_path,
            raw_original_hash=raw_hash,
            motion_analysis=final_motion,
            background_selection=bg_result,
            report_path=report_path,
        )
        report["final_validation"] = {
            "passed": final_details["passed"],
            "checks": final_details["checks"],
            "reasons": final_details["reasons"],
        }
        if not final_ok:
            processed_video_path.unlink(missing_ok=True)
            if bg_result.get("output_path"):
                Path(bg_result["output_path"]).unlink(missing_ok=True)
            reason = "; ".join(final_details.get("reasons", ["Failed final validation"]))
            return _reject_video(raw_video_path, rejected_dir, report_path, report, "final_validation", reason)

        # 10. Final JSON Report
        logger.info("[%s] 10/10 Finalizing report", raw_video_path.name)
        report["status"] = "processed"
        report["processed_video_path"] = str(processed_video_path.resolve())
        report["processed_video_metadata"] = final_details.get("processed_metadata")
        report["crop_preview_path"] = str(crop_preview_path.resolve())
        report["manipulation_readiness"] = {
            "supported_methods": ["Full Frame Freezing", "Temporal Frame Looping", "Region-Based Freezing"],
            "video_path": str(processed_video_path.resolve()),
            "background_frame_path": bg_result.get("output_path"),
            "background_frame_index": bg_result.get("frame_index"),
            "background_frame_timestamp_sec": bg_result.get("timestamp_sec"),
            "longest_static_interval": bg_result.get("selected_interval"),
        }
        report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(report, report_path)
        logger.info("ACCEPTED [%s] -> %s", raw_video_path.name, video_out_dir)
        return report


def _check_phase1_complete(
    raw_video_path: Path,
    output_dir: Path,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Return (is_complete, reason, existing_report) to skip valid finished videos and re-run partial ones."""
    stem = raw_video_path.stem
    video_out_dir = Path(output_dir) / stem
    auth_video_dir = video_out_dir / VIDEOS_SUBDIR / AUTHENTIC_SUBDIR
    prep_meta_dir = video_out_dir / METADATA_SUBDIR / PREPARATION_SUBDIR
    if not video_out_dir.is_dir():
        return False, "çıktı klasörü yok", None

    report_path = prep_meta_dir / f"{stem}_analysis.json"
    if not report_path.is_file() or report_path.stat().st_size == 0:
        return False, "analysis.json eksik veya boş", None

    try:
        report = load_json(report_path)
    except Exception:
        return False, "analysis.json bozuk", None

    if not isinstance(report, dict) or report.get("status") != "processed":
        return False, f"status='{report.get('status') if isinstance(report, dict) else 'invalid'}'", None

    if not (report.get("final_validation") or {}).get("passed", False):
        return False, "final_validation geçmemiş", None

    saved_hash = report.get("raw_video_sha256")
    if saved_hash and saved_hash != compute_file_sha256(raw_video_path):
        return False, "ham video dosyası değişmiş (SHA-256 farklı)", None

    required_files = [
        auth_video_dir / f"{stem}{OUTPUT_VIDEO_EXTENSION}",
        prep_meta_dir / f"{stem}_background.png",
        prep_meta_dir / f"{stem}_motion_graph.png",
        prep_meta_dir / f"{stem}_crop_preview.png",
    ]
    for req in required_files:
        if not req.is_file() or req.stat().st_size == 0:
            return False, f"eksik veya boş dosya: {req.name}", None

    return True, "tüm çıktılar eksiksiz ve doğrulanmış", report


def run_pipeline(
    raw_dir: Path = RAW_DIR,
    output_dir: Path = OUTPUT_DIR,
    rejected_dir: Path = REJECTED_DIR,
    crop_box: Optional[Tuple[int, int, int, int]] = DEFAULT_CROP_BOX,
    auto_crop: bool = AUTO_CROP_ENABLED,
    video_files: Optional[List[Path]] = None,
    force: bool = False,
    allow_static: bool = True,
) -> Dict[str, Any]:
    """Run the 10-stage preparation pipeline on selected or all raw videos."""
    ensure_dir(raw_dir)
    ensure_dir(output_dir)
    ensure_dir(rejected_dir)

    validator = VideoValidator()
    motion_detector = MotionDetector(yolo_enabled=YOLO_ENABLED)
    duration_normalizer = DurationNormalizer(allow_static=allow_static)
    cropper = VideoCropper(crop_box=crop_box, auto_crop_enabled=auto_crop)
    empty_frame_selector = EmptyFrameSelector()

    targets = video_files if video_files is not None else list_video_files(raw_dir)
    logger.info("Processing %d video(s) from %s -> %s", len(targets), raw_dir, output_dir)

    reports: List[Dict[str, Any]] = []
    accepted = rejected = skipped = 0

    for video_path in tqdm(targets, desc="Preparing CCTV videos", unit="video"):
        if not force:
            is_complete, reason, existing = _check_phase1_complete(video_path, output_dir)
            if is_complete and existing is not None:
                logger.warning(
                    "[%s] Zaten düzgün işlenmiş, atlanıyor (yeniden işlemek için --force kullanın).",
                    video_path.name,
                )
                reports.append({**existing, "skipped_existing": True})
                accepted += 1
                skipped += 1
                continue
            if (Path(output_dir) / video_path.stem).is_dir():
                logger.info("[%s] Yarım kalmış veya eksik çıktı tespit edildi (%s); yeniden işleniyor.", video_path.name, reason)

        try:
            res = process_single_video(
                raw_video_path=video_path,
                output_dir=output_dir,
                rejected_dir=rejected_dir,
                validator=validator,
                motion_detector=motion_detector,
                duration_normalizer=duration_normalizer,
                cropper=cropper,
                empty_frame_selector=empty_frame_selector,
                manual_crop_box=crop_box,
            )
        except Exception as exc:
            logger.exception("Unhandled error while processing %s: %s", video_path.name, exc)
            fb_dir = ensure_dir(output_dir / video_path.stem)
            fb_meta = ensure_dir(fb_dir / METADATA_SUBDIR / PREPARATION_SUBDIR)
            res = _reject_video(
                raw_video_path=video_path,
                rejected_dir=rejected_dir,
                report_path=fb_meta / f"{video_path.stem}_analysis.json",
                report={"file_name": video_path.name, "output_folder": str(fb_dir.resolve()), "raw_video_path": str(video_path.resolve())},
                stage="unexpected_error",
                reason=str(exc),
            )
        reports.append(res)
        if res.get("status") == "processed":
            accepted += 1
        else:
            rejected += 1

    summary = {
        "raw_dir": str(Path(raw_dir).resolve()),
        "output_dir": str(Path(output_dir).resolve()),
        "rejected_dir": str(Path(rejected_dir).resolve()),
        "total_videos": len(targets),
        "processed_count": accepted,
        "skipped_count": skipped,
        "rejected_count": rejected,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": [
            {
                "file_name": item.get("file_name"),
                "status": item.get("status"),
                "skipped_existing": bool(item.get("skipped_existing", False)),
                "output_folder": item.get("output_folder"),
                "rejection_stage": item.get("rejection_stage"),
                "rejection_reason": item.get("rejection_reason"),
                "processed_video_path": item.get("processed_video_path"),
                "background_frame_path": (item.get("background_frame") or {}).get("output_path"),
                "motion_graph_path": item.get("motion_graph_path"),
            }
            for item in reports
        ],
    }
    summary_path = output_dir / "pipeline_summary.json"
    save_json(summary, summary_path)
    logger.info(
        "Pipeline finished: total=%d | processed=%d (skipped=%d) | rejected=%d",
        len(targets),
        accepted,
        skipped,
        rejected,
    )
    return summary


def main() -> None:
    args = parse_args()
    _configure_logging()

    try:
        auto_crop, manual_crop_box = _parse_crop_arg(args.crop)
        selected_videos = resolve_raw_videos(RAW_DIR, video_names=args.videos or None)
    except (argparse.ArgumentTypeError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    if not selected_videos:
        logger.warning("'%s' klasöründe desteklenen video bulunamadı.", RAW_DIR)
        return

    run_pipeline(
        raw_dir=RAW_DIR,
        output_dir=OUTPUT_DIR,
        rejected_dir=REJECTED_DIR,
        crop_box=manual_crop_box,
        auto_crop=auto_crop,
        video_files=selected_videos,
        force=args.force,
    )


if __name__ == "__main__":
    main()
