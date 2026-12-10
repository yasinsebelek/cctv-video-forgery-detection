"""Method 2: Single Frame Freezing (full/partial x pure/noisy) — O(1) memory streaming."""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from config.settings import (
    FREEZE_NOISE_DEFAULT_SIGMA,
    FREEZE_NOISE_LUMA_WEIGHT,
    FREEZE_NOISE_MAX_SIGMA,
    FREEZE_NOISE_MIN_SIGMA,
    FREEZE_NOISE_SAMPLE_PAIRS,
    FREEZE_NOISE_SEED,
    FREEZING_VARIANTS,
    LOOP_EDGE_SAFETY_MARGIN_SEC,
    METADATA_SUBDIR,
    METHOD_FRAME_FREEZING,
    OUTPUT_VIDEO_EXTENSION,
    PARTIAL_CROSSFADE_FRAMES,
    PARTIAL_MAX_DURATION_SEC,
    PARTIAL_MAX_VIDEO_RATIO,
    PARTIAL_MIN_DURATION_SEC,
    VIDEOS_SUBDIR,
)
from manipulation.common import (
    derive_variant_seed,
    encode_rle,
    generate_sensor_noise,
    resolve_frozen_context,
    select_target_motion_segment,
)
from utils.io_utils import ensure_dir, save_json
from utils.plot_utils import save_manipulation_timeline_graph
from utils.video_utils import iter_video_frames, write_frames_ffmpeg

logger = logging.getLogger(__name__)


class SingleFrameFreezer:
    """Generates 4 Single Frame Freezing forgery variants with O(1) memory (only 1 frame in RAM).

    The frozen frame is extracted directly from the prepared video using the center of
    the longest static interval reported in Phase 1 JSON.
    """

    def __init__(
        self,
        edge_margin_sec: float = LOOP_EDGE_SAFETY_MARGIN_SEC,
        partial_min_sec: float = PARTIAL_MIN_DURATION_SEC,
        partial_max_sec: float = PARTIAL_MAX_DURATION_SEC,
        partial_max_ratio: float = PARTIAL_MAX_VIDEO_RATIO,
        crossfade_frames: int = PARTIAL_CROSSFADE_FRAMES,
        noise_min_sigma: float = FREEZE_NOISE_MIN_SIGMA,
        noise_max_sigma: float = FREEZE_NOISE_MAX_SIGMA,
        noise_default_sigma: float = FREEZE_NOISE_DEFAULT_SIGMA,
        noise_luma_weight: float = FREEZE_NOISE_LUMA_WEIGHT,
        noise_sample_pairs: int = FREEZE_NOISE_SAMPLE_PAIRS,
        noise_seed: int = FREEZE_NOISE_SEED,
        noise_sigma_override: Optional[float] = None,
        noise_scale: float = 1.0,
    ) -> None:
        self.edge_margin_sec = edge_margin_sec
        self.partial_min_sec = partial_min_sec
        self.partial_max_sec = partial_max_sec
        self.partial_max_ratio = partial_max_ratio
        self.crossfade_frames = max(0, int(crossfade_frames))
        self.noise_min_sigma = float(noise_min_sigma)
        self.noise_max_sigma = float(noise_max_sigma)
        self.noise_default_sigma = float(noise_default_sigma)
        self.noise_luma_weight = float(min(1.0, max(0.0, noise_luma_weight)))
        self.noise_sample_pairs = max(1, int(noise_sample_pairs))
        self.noise_seed = int(noise_seed)
        self.noise_sigma_override = None if noise_sigma_override is None else max(0.0, float(noise_sigma_override))
        self.noise_scale = max(0.0, float(noise_scale))

    def _synthesize_variant(
        self,
        video_path: Path,
        frozen_frame: np.ndarray,
        total_frames: int,
        fps: float,
        width: int,
        height: int,
        stem: str,
        variant: str,
        frozen_info: Dict[str, Any],
        noise_stats: Dict[str, Any],
        target_seg: Optional[Dict[str, Any]],
        videos_out_dir: Path,
        meta_out_dir: Path,
    ) -> Dict[str, Any]:
        """Stream one freezing variant directly into FFmpeg and save its Ground-Truth JSON."""
        scope, noise_mode = variant.split("_", 1)  # full|partial, pure|noisy
        is_noisy = noise_mode == "noisy"

        frozen_idx = int(frozen_info["frame_index"])
        frozen_float = frozen_frame.astype(np.float32) if is_noisy else None
        sigma_vec = np.array(noise_stats["applied_sigma_bgr"], dtype=np.float32).reshape(1, 1, 3)

        variant_seed = derive_variant_seed(self.noise_seed, METHOD_FRAME_FREEZING, stem, variant) if is_noisy else None
        rng = np.random.default_rng(variant_seed) if is_noisy else None

        if scope == "full":
            frame_labels = [1] * total_frames
            source_map = [frozen_idx] * total_frames
            manipulated_intervals = [
                {
                    "start_frame": 0,
                    "end_frame": total_frames - 1,
                    "frame_count": total_frames,
                    "start_time_sec": 0.0,
                    "end_time_sec": round(total_frames / fps, 4),
                    "duration_sec": round(total_frames / fps, 4),
                }
            ]
            applied_crossfade = 0

            def _frame_stream() -> Iterator[np.ndarray]:
                for _ in range(total_frames):
                    if is_noisy:
                        assert frozen_float is not None and rng is not None
                        noise = generate_sensor_noise(height, width, sigma_vec, self.noise_luma_weight, rng)
                        yield np.clip(frozen_float + noise, 0.0, 255.0).astype(np.uint8)
                    else:
                        yield frozen_frame
        else:
            assert target_seg is not None
            t_start = int(target_seg["start_frame"])
            t_end = int(target_seg["end_frame"])
            t_len = t_end - t_start + 1
            fade = min(self.crossfade_frames, t_len // 4)
            applied_crossfade = fade

            frame_labels = [1 if (t_start <= i <= t_end) else 0 for i in range(total_frames)]
            source_map = [frozen_idx if (t_start <= i <= t_end) else i for i in range(total_frames)]
            manipulated_intervals = [
                {
                    "start_frame": t_start,
                    "end_frame": t_end,
                    "frame_count": t_len,
                    "start_time_sec": round(t_start / fps, 4),
                    "end_time_sec": round((t_end + 1) / fps, 4),
                    "duration_sec": round(t_len / fps, 4),
                }
            ]

            def _frame_stream() -> Iterator[np.ndarray]:
                for i, orig_frame in iter_video_frames(video_path):
                    if t_start <= i <= t_end:
                        rel = i - t_start
                        if is_noisy:
                            assert frozen_float is not None and rng is not None
                            noise = generate_sensor_noise(height, width, sigma_vec, self.noise_luma_weight, rng)
                            forged = np.clip(frozen_float + noise, 0.0, 255.0).astype(np.uint8)
                        else:
                            forged = frozen_frame

                        if fade > 0 and rel < fade and t_start > 0:
                            alpha = (rel + 1) / float(fade + 1)
                            yield cv2.addWeighted(orig_frame, 1.0 - alpha, forged, alpha, 0.0)
                        elif fade > 0 and (t_len - 1 - rel) < fade and t_end < (total_frames - 1):
                            alpha = (t_len - rel) / float(fade + 1)
                            yield cv2.addWeighted(orig_frame, 1.0 - alpha, forged, alpha, 0.0)
                        else:
                            yield forged
                    else:
                        yield orig_frame

        video_out_path = videos_out_dir / f"{stem}_freeze_{variant}{OUTPUT_VIDEO_EXTENSION}"
        gt_out_path = meta_out_dir / f"{stem}_freeze_{variant}_gt.json"

        write_frames_ffmpeg(_frame_stream(), video_out_path, width=width, height=height, fps=fps)

        manipulated_count = sum(frame_labels)
        noise_profile = {
            "enabled": is_noisy,
            "luma_weight": self.noise_luma_weight if is_noisy else None,
            "seed": variant_seed,
            **noise_stats,
        }
        gt_report = {
            "video_name": stem,
            "method": METHOD_FRAME_FREEZING,
            "variant": variant,
            "scope": scope,
            "noise_mode": noise_mode,
            "forged_video_path": str(video_out_path.resolve()),
            "width": width,
            "height": height,
            "fps": round(fps, 4),
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 4),
            "frozen_source_frame": frozen_info,
            "noise_profile": noise_profile,
            "manipulated_intervals": manipulated_intervals,
            "crossfade_frames": applied_crossfade,
            "manipulated_frame_count": manipulated_count,
            "manipulated_ratio": round(manipulated_count / max(1, total_frames), 4),
            "frame_labels_rle": encode_rle(frame_labels),
            "source_frame_indices": source_map,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_json(gt_report, gt_out_path)
        logger.info(
            "[%s] Created %s -> %s (manipulated=%.1f%%, noise=%s)",
            stem,
            variant,
            video_out_path.name,
            gt_report["manipulated_ratio"] * 100.0,
            noise_stats["applied_sigma_bgr"] if is_noisy else "off",
        )
        return gt_report

    def generate_for_video(
        self,
        bundle: Dict[str, Path],
        output_root: Path,
        variants: Tuple[str, ...] = FREEZING_VARIANTS,
        manual_start_sec: Optional[float] = None,
        manual_end_sec: Optional[float] = None,
        shared_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate requested Single Frame Freezing variants for a single prepared video bundle."""
        stem = str(bundle["stem"])
        video_path = Path(bundle["video_path"])
        fctx = resolve_frozen_context(
            bundle=bundle,
            edge_margin_sec=self.edge_margin_sec,
            noise_min_sigma=self.noise_min_sigma,
            noise_max_sigma=self.noise_max_sigma,
            noise_default_sigma=self.noise_default_sigma,
            noise_sample_pairs=self.noise_sample_pairs,
            noise_sigma_override=self.noise_sigma_override,
            noise_scale=self.noise_scale,
            shared_context=shared_context,
        )
        analysis = fctx["analysis"]
        total_frames, fps, width, height = fctx["video_meta"]
        duration_sec = total_frames / fps
        frozen_info = fctx["frozen_info"]
        frozen_idx = int(frozen_info["frame_index"])
        frozen_frame = fctx["frozen_frame"]
        noise_stats = fctx["noise_stats"]

        needs_partial = any(v.startswith("partial_") for v in variants)
        target_seg = (
            select_target_motion_segment(
                analysis=analysis,
                total_frames=total_frames,
                fps=fps,
                avoid_bounds=(frozen_idx, frozen_idx),
                partial_min_sec=self.partial_min_sec,
                partial_max_sec=self.partial_max_sec,
                partial_max_ratio=self.partial_max_ratio,
                manual_start_sec=manual_start_sec,
                manual_end_sec=manual_end_sec,
                required=True,
            )
            if needs_partial
            else None
        )

        videos_out_dir = ensure_dir(Path(output_root) / stem / VIDEOS_SUBDIR / METHOD_FRAME_FREEZING)
        meta_out_dir = ensure_dir(Path(output_root) / stem / METADATA_SUBDIR / METHOD_FRAME_FREEZING)
        variant_reports: List[Dict[str, Any]] = []

        for variant in variants:
            if variant not in FREEZING_VARIANTS:
                raise ValueError(f"Geçersiz varyasyon '{variant}'. Seçenekler: {', '.join(FREEZING_VARIANTS)}")
            rep = self._synthesize_variant(
                video_path=video_path,
                frozen_frame=frozen_frame,
                total_frames=total_frames,
                fps=fps,
                width=width,
                height=height,
                stem=stem,
                variant=variant,
                frozen_info=frozen_info,
                noise_stats=noise_stats,
                target_seg=target_seg,
                videos_out_dir=videos_out_dir,
                meta_out_dir=meta_out_dir,
            )
            variant_reports.append(rep)

        timeline_path = meta_out_dir / f"{stem}_{METHOD_FRAME_FREEZING}_timeline.png"
        save_manipulation_timeline_graph(stem, METHOD_FRAME_FREEZING, duration_sec, variant_reports, timeline_path)

        return {
            "video_name": stem,
            "method": METHOD_FRAME_FREEZING,
            "source_video_path": str(video_path),
            "videos_dir": str(videos_out_dir.resolve()),
            "metadata_dir": str(meta_out_dir.resolve()),
            "timeline_graph_path": str(timeline_path.resolve()),
            "frozen_source_frame": frozen_info,
            "noise_estimation": noise_stats,
            "target_motion_segment": target_seg,
            "variants": [
                {
                    "variant": r["variant"],
                    "forged_video_path": r["forged_video_path"],
                    "manipulated_ratio": r["manipulated_ratio"],
                    "manipulated_intervals": r["manipulated_intervals"],
                }
                for r in variant_reports
            ],
        }
