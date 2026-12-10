"""Entry point for Phase 2: CCTV Video Manipulation Pipeline."""

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from config.settings import (
    FREEZE_NOISE_DEFAULT_SIGMA,
    FREEZE_NOISE_MAX_SIGMA,
    FREEZE_NOISE_MIN_SIGMA,
    FREEZE_NOISE_SAMPLE_PAIRS,
    FREEZING_VARIANTS,
    LOOP_EDGE_SAFETY_MARGIN_SEC,
    LOOPING_VARIANTS,
    METADATA_SUBDIR,
    METHOD_FRAME_FREEZING,
    METHOD_REGION_FREEZING,
    METHOD_TEMPORAL_LOOPING,
    OUTPUT_DIR,
    OUTPUT_VIDEO_EXTENSION,
    REGION_VARIANTS,
    VIDEOS_SUBDIR,
)
from manipulation import RegionFreezer, SingleFrameFreezer, TemporalFrameLooper
from manipulation.common import resolve_frozen_context
from utils.io_utils import ensure_dir, load_json, resolve_input_root, resolve_target_bundles, save_json
from utils.video_utils import probe_video_meta

logger = logging.getLogger("video_manipulation")

IMPLEMENTED_METHODS = (METHOD_TEMPORAL_LOOPING, METHOD_FRAME_FREEZING, METHOD_REGION_FREEZING)
METHOD_VARIANTS: Dict[str, Tuple[str, ...]] = {
    METHOD_TEMPORAL_LOOPING: LOOPING_VARIANTS,
    METHOD_FRAME_FREEZING: FREEZING_VARIANTS,
    METHOD_REGION_FREEZING: REGION_VARIANTS,
}
METHOD_FILE_PREFIX: Dict[str, str] = {
    METHOD_TEMPORAL_LOOPING: "loop",
    METHOD_FRAME_FREEZING: "freeze",
    METHOD_REGION_FREEZING: "region",
}
METHOD_ALIASES: Dict[str, str] = {
    "all": "all",
    "loop": METHOD_TEMPORAL_LOOPING,
    METHOD_TEMPORAL_LOOPING: METHOD_TEMPORAL_LOOPING,
    "freeze": METHOD_FRAME_FREEZING,
    METHOD_FRAME_FREEZING: METHOD_FRAME_FREEZING,
    "region": METHOD_REGION_FREEZING,
    METHOD_REGION_FREEZING: METHOD_REGION_FREEZING,
}
ALL_VARIANTS = tuple(dict.fromkeys(LOOPING_VARIANTS + FREEZING_VARIANTS + REGION_VARIANTS))


def _parse_roi_arg(roi_str: Optional[str]) -> Optional[Tuple[int, int, int, int]]:
    if not roi_str:
        return None
    parts = [p.strip() for p in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi parametresi 'x,y,w,h' biçiminde 4 tam sayı olmalıdır (örn: --roi 200,150,180,220).")
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError as exc:
        raise ValueError("--roi değerleri tam sayı olmalıdır (örn: --roi 200,150,180,220).") from exc
    if w <= 0 or h <= 0:
        raise ValueError("--roi genişlik (w) ve yükseklik (h) pozitif olmalıdır.")
    return (x, y, w, h)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Faz 2: CCTV Video Manipülasyonu Pipeline",
        epilog=(
            "Örnekler:\n"
            "  python 02-Video-Manipulation/main.py                                        # Tüm videolar, 3 yöntem (bitmişleri atlar)\n"
            "  python 02-Video-Manipulation/main.py video-1 video-12                       # Seçili video(lar), 3 yöntem\n"
            "  python 02-Video-Manipulation/main.py video-1 --method loop                  # Sadece döngü (loop | freeze | region)\n"
            "  python 02-Video-Manipulation/main.py video-1 --method freeze --variant full_pure partial_noisy\n"
            "  python 02-Video-Manipulation/main.py video-1 --method region --roi 200,140,180,220\n"
            "  python 02-Video-Manipulation/main.py video-16 --method freeze --start 15 --end 30 --noise 2.5\n"
            "  python 02-Video-Manipulation/main.py video-1 --force                        # Zorla yeniden üret\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "videos",
        nargs="*",
        metavar="VIDEO",
        help="İşlenecek video adları (örn: video-1). Boş bırakılırsa Faz 1'deki tüm hazır videolar işlenir.",
    )
    parser.add_argument(
        "--method",
        default="all",
        choices=("all", "loop", "freeze", "region", *IMPLEMENTED_METHODS),
        help="Manipülasyon yöntemi: loop | freeze | region | all (varsayılan: all).",
    )
    parser.add_argument(
        "--variant",
        nargs="+",
        choices=ALL_VARIANTS,
        default=None,
        help=(
            "Opsiyonel varyasyon filtresi (boşsa 4 varyasyonun tamamı üretilir).\n"
            f"  loop   : {', '.join(LOOPING_VARIANTS)}\n"
            f"  freeze : {', '.join(FREEZING_VARIANTS)}\n"
            f"  region : {', '.join(REGION_VARIANTS)}"
        ),
    )
    parser.add_argument("--start", type=float, default=None, help="Kısmi mod için manuel başlangıç (sn).")
    parser.add_argument("--end", type=float, default=None, help="Kısmi mod için manuel bitiş (sn).")
    parser.add_argument(
        "--roi",
        type=str,
        default=None,
        metavar="X,Y,W,H",
        help="region yöntemi için manuel bölge (örn: 200,140,180,220). Boşsa otomatik seçilir.",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=None,
        metavar="SIGMA",
        help="noisy varyasyonlar için manuel gürültü şiddeti (örn: 2.5). Boşsa kameradan otomatik ölçülür.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Zaten düzgün işlenmiş yöntem/varyasyonları da zorla yeniden üret.",
    )
    return parser.parse_args()


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _resolve_method_plan(
    method: str,
    requested_variants: Optional[Tuple[str, ...]],
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Map requested --method and --variant flags into (method_name, variants) pairs."""
    target_methods = list(IMPLEMENTED_METHODS) if method == "all" else [method]
    plan: List[Tuple[str, Tuple[str, ...]]] = []

    for m in target_methods:
        allowed = METHOD_VARIANTS[m]
        if requested_variants is None:
            plan.append((m, allowed))
        else:
            matched = tuple(v for v in requested_variants if v in allowed)
            if matched:
                plan.append((m, matched))
            elif method != "all":
                raise ValueError(
                    f"'{m}' yöntemi için geçerli varyasyon seçilmedi. "
                    f"Geçerli seçenekler: {', '.join(allowed)}"
                )

    if not plan:
        raise ValueError("Seçilen yöntem ve varyasyon kombinasyonu boş sonuç üretti.")
    return plan


def _check_phase2_method_complete(
    output_dir: Path,
    stem: str,
    method_name: str,
    requested_variants: Tuple[str, ...],
) -> Tuple[bool, str]:
    """Return (is_complete, reason) verifying variant MP4s in `videos/` and GT/PNGs in `metadata/`."""
    videos_dir = Path(output_dir) / stem / VIDEOS_SUBDIR / method_name
    meta_dir = Path(output_dir) / stem / METADATA_SUBDIR / method_name
    if not videos_dir.is_dir() or not meta_dir.is_dir():
        return False, "yöntem çıktı klasörü yok"

    prefix = METHOD_FILE_PREFIX[method_name]
    required_method_files = [meta_dir / f"{stem}_{method_name}_timeline.png"]
    if method_name == METHOD_REGION_FREEZING:
        required_method_files.append(meta_dir / f"{stem}_region_mask.png")
        required_method_files.append(meta_dir / f"{stem}_region_preview.png")

    for req in required_method_files:
        if not req.is_file() or req.stat().st_size == 0:
            return False, f"eksik veya boş dosya: {req.name}"

    for variant in requested_variants:
        mp4_path = videos_dir / f"{stem}_{prefix}_{variant}{OUTPUT_VIDEO_EXTENSION}"
        gt_path = meta_dir / f"{stem}_{prefix}_{variant}_gt.json"
        if not mp4_path.is_file() or mp4_path.stat().st_size == 0:
            return False, f"eksik veya boş video: {mp4_path.name}"
        if not gt_path.is_file() or gt_path.stat().st_size == 0:
            return False, f"eksik veya boş GT JSON: {gt_path.name}"
        try:
            gt = load_json(gt_path)
            if (
                not isinstance(gt, dict)
                or gt.get("method") != method_name
                or gt.get("variant") != variant
                or int(gt.get("total_frames") or 0) <= 0
            ):
                return False, f"geçersiz GT JSON: {gt_path.name}"
        except Exception:
            return False, f"bozuk GT JSON: {gt_path.name}"

    return True, "tüm varyasyonlar ve ek çıktılar eksiksiz"


def run_pipeline(
    input_dir: Optional[Path] = None,
    output_dir: Path = OUTPUT_DIR,
    video_names: Optional[List[str]] = None,
    process_all: bool = False,
    method: str = "all",
    variants: Optional[Tuple[str, ...]] = None,
    manual_start_sec: Optional[float] = None,
    manual_end_sec: Optional[float] = None,
    manual_roi: Optional[Tuple[int, int, int, int]] = None,
    noise_sigma_override: Optional[float] = None,
    noise_scale: float = 1.0,
    force: bool = False,
) -> Dict[str, Any]:
    """Run Phase 2 manipulation pipeline on selected or all prepared video bundles."""
    method_plan = _resolve_method_plan(method, variants)
    input_root = resolve_input_root(input_dir)
    _, bundles = resolve_target_bundles(input_root, video_names=video_names, process_all=process_all)
    ensure_dir(output_dir)

    generators: Dict[str, Any] = {
        METHOD_TEMPORAL_LOOPING: TemporalFrameLooper(),
        METHOD_FRAME_FREEZING: SingleFrameFreezer(
            noise_sigma_override=noise_sigma_override,
            noise_scale=noise_scale,
        ),
        METHOD_REGION_FREEZING: RegionFreezer(
            noise_sigma_override=noise_sigma_override,
            noise_scale=noise_scale,
        ),
    }

    logger.info(
        "Input root: %s | Videos: %d | Plan: %s",
        input_root,
        len(bundles),
        ", ".join(f"{m}({len(vs)})" for m, vs in method_plan),
    )

    results: List[Dict[str, Any]] = []
    succeeded = failed = skipped_methods = 0

    for bundle in tqdm(bundles, desc="Generating forged videos", unit="video"):
        stem = str(bundle["stem"])
        video_entry: Dict[str, Any] = {"video_name": stem, "methods": {}}
        video_ok = True

        # Filter out already-complete methods unless --force is set; re-run partial/broken ones
        pending_plan: List[Tuple[str, Tuple[str, ...]]] = []
        for method_name, method_variants in method_plan:
            if not force:
                is_complete, reason = _check_phase2_method_complete(output_dir, stem, method_name, method_variants)
                if is_complete:
                    logger.warning(
                        "[%s / %s] Zaten düzgün işlenmiş (%d/%d varyasyon tam), atlanıyor (yeniden işlemek için --force kullanın).",
                        stem,
                        method_name,
                        len(method_variants),
                        len(method_variants),
                    )
                    video_entry["methods"][method_name] = {
                        "status": "skipped_existing",
                        "videos_dir": str((Path(output_dir) / stem / VIDEOS_SUBDIR / method_name).resolve()),
                        "metadata_dir": str((Path(output_dir) / stem / METADATA_SUBDIR / method_name).resolve()),
                        "variants_checked": list(method_variants),
                    }
                    skipped_methods += 1
                    continue
                if (Path(output_dir) / stem / VIDEOS_SUBDIR / method_name).is_dir() or (
                    Path(output_dir) / stem / METADATA_SUBDIR / method_name
                ).is_dir():
                    logger.info(
                        "[%s / %s] Yarım kalmış veya eksik çıktı tespit edildi (%s); yeniden işleniyor.",
                        stem,
                        method_name,
                        reason,
                    )
            pending_plan.append((method_name, method_variants))

        if pending_plan:
            needs_frozen_ctx = any(m in (METHOD_FRAME_FREEZING, METHOD_REGION_FREEZING) for m, _ in pending_plan)
            shared_ctx: Dict[str, Any] = {}
            try:
                if needs_frozen_ctx:
                    shared_ctx = resolve_frozen_context(
                        bundle=bundle,
                        edge_margin_sec=LOOP_EDGE_SAFETY_MARGIN_SEC,
                        noise_min_sigma=FREEZE_NOISE_MIN_SIGMA,
                        noise_max_sigma=FREEZE_NOISE_MAX_SIGMA,
                        noise_default_sigma=FREEZE_NOISE_DEFAULT_SIGMA,
                        noise_sample_pairs=FREEZE_NOISE_SAMPLE_PAIRS,
                        noise_sigma_override=noise_sigma_override,
                        noise_scale=noise_scale,
                    )
                else:
                    shared_ctx = {
                        "analysis": load_json(Path(bundle["analysis_path"])),
                        "video_meta": probe_video_meta(Path(bundle["video_path"])),
                    }
            except Exception as exc:
                logger.debug("Shared context precompute deferred [%s]: %s", stem, exc)
                shared_ctx = {}

            for method_name, method_variants in pending_plan:
                try:
                    kwargs: Dict[str, Any] = {
                        "bundle": bundle,
                        "output_root": output_dir,
                        "variants": method_variants,
                        "manual_start_sec": manual_start_sec,
                        "manual_end_sec": manual_end_sec,
                        "shared_context": shared_ctx,
                    }
                    if method_name == METHOD_REGION_FREEZING:
                        kwargs["manual_roi"] = manual_roi
                    res = generators[method_name].generate_for_video(**kwargs)
                    res["status"] = "completed"
                    video_entry["methods"][method_name] = res
                except Exception as exc:
                    logger.exception("Manipülasyon başarısız [%s / %s]: %s", stem, method_name, exc)
                    video_entry["methods"][method_name] = {"status": "failed", "error": str(exc)}
                    video_ok = False
            shared_ctx.clear()

        if not pending_plan:
            video_entry["status"] = "skipped_existing"
            succeeded += 1
        elif video_ok:
            video_entry["status"] = "completed"
            succeeded += 1
        else:
            video_entry["status"] = "partial_or_failed"
            failed += 1
        results.append(video_entry)

    summary = {
        "input_dir": str(input_root),
        "output_dir": str(Path(output_dir).resolve()),
        "methods_executed": {m: list(vs) for m, vs in method_plan},
        "total_videos": len(bundles),
        "succeeded_count": succeeded,
        "skipped_methods_count": skipped_methods,
        "failed_count": failed,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    summary_path = Path(output_dir) / "manipulation_summary.json"
    save_json(summary, summary_path)
    logger.info(
        "Finished: total=%d | succeeded=%d | skipped_methods=%d | failed=%d | summary=%s",
        len(bundles),
        succeeded,
        skipped_methods,
        failed,
        summary_path,
    )
    return summary


def main() -> None:
    args = parse_args()
    _configure_logging()

    if (args.start is None) != (args.end is None):
        logger.error("--start ve --end parametreleri birlikte verilmelidir.")
        sys.exit(1)

    try:
        parsed_roi = _parse_roi_arg(args.roi)
        resolved_method = METHOD_ALIASES[args.method]
        run_pipeline(
            video_names=args.videos or None,
            process_all=not bool(args.videos),
            method=resolved_method,
            variants=tuple(args.variant) if args.variant else None,
            manual_start_sec=args.start,
            manual_end_sec=args.end,
            manual_roi=parsed_roi,
            noise_sigma_override=args.noise,
            force=args.force,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
