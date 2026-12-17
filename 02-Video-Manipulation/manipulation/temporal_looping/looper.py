"""Method 1: Temporal Frame Looping (full/partial x forward/pingpong) — streaming memory."""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from config.settings import (
    LOOP_EDGE_SAFETY_MARGIN_SEC,
    LOOP_SOURCE_MAX_SEC,
    LOOP_SOURCE_MIN_SEC,
    LOOP_SOURCE_TARGET_SEC,
    LOOPING_VARIANTS,
    METADATA_SUBDIR,
    METHOD_TEMPORAL_LOOPING,
    OUTPUT_VIDEO_EXTENSION,
    PARTIAL_CROSSFADE_FRAMES,
    PARTIAL_MAX_DURATION_SEC,
    PARTIAL_MAX_VIDEO_RATIO,
    PARTIAL_MIN_DURATION_SEC,
    VIDEOS_SUBDIR,
)
from manipulation.common import (
    encode_rle,
    get_longest_static_bounds,
    select_target_motion_segment,
)
from utils.io_utils import ensure_dir, load_json, save_json
from utils.plot_utils import save_manipulation_timeline_graph
from utils.video_utils import iter_video_frames, probe_video_meta, read_frame_range, write_frames_ffmpeg

logger = logging.getLogger(__name__)


class TemporalFrameLooper:
    """Generates 4 Temporal Frame Looping forgery variants using streaming frame I/O.

    Only the 3-5s static source clip is held in RAM; the rest of the video is streamed
    directly into FFmpeg.
    """

    def __init__(
        self,
        source_min_sec: float = LOOP_SOURCE_MIN_SEC,
        source_max_sec: float = LOOP_SOURCE_MAX_SEC,
        source_target_sec: float = LOOP_SOURCE_TARGET_SEC,
        edge_margin_sec: float = LOOP_EDGE_SAFETY_MARGIN_SEC,
        partial_min_sec: float = PARTIAL_MIN_DURATION_SEC,
        partial_max_sec: float = PARTIAL_MAX_DURATION_SEC,
        partial_max_ratio: float = PARTIAL_MAX_VIDEO_RATIO,
        crossfade_frames: int = PARTIAL_CROSSFADE_FRAMES,
    ) -> None:
        self.source_min_sec = source_min_sec
        self.source_max_sec = source_max_sec
        self.source_target_sec = source_target_sec
        self.edge_margin_sec = edge_margin_sec
        self.partial_min_sec = partial_min_sec
        self.partial_max_sec = partial_max_sec
        self.partial_max_ratio = partial_max_ratio
        self.crossfade_frames = max(0, int(crossfade_frames))

    def select_source_static_segment(
        self,
        analysis: Dict[str, Any],
        total_frames: int,
        fps: float,
    ) -> Dict[str, Any]:
        """Select a clean 3-5s segment from the center of the longest static interval."""
        s_frame, e_frame = get_longest_static_bounds(analysis, total_frames)
        avail_frames = e_frame - s_frame + 1
        avail_sec = avail_frames / fps

        if avail_sec < (self.source_min_sec - 0.25):
            raise ValueError(
                f"Longest static interval ({avail_sec:.2f}s) is shorter than minimum loop source duration "
                f"({self.source_min_sec:.1f}s)."
            )

        margin_sec = min(self.edge_margin_sec, max(0.0, (avail_sec - self.source_min_sec) / 2.0))
        usable_sec = avail_sec - (2.0 * margin_sec)
        chosen_sec = min(self.source_max_sec, max(self.source_min_sec, min(usable_sec, self.source_target_sec)))
        chosen_frames = max(2, min(avail_frames, int(round(chosen_sec * fps))))

        mid_frame = (s_frame + e_frame) // 2
        src_start = max(s_frame, mid_frame - (chosen_frames // 2))
        src_end = min(e_frame, src_start + chosen_frames - 1)
        src_start = max(s_frame, src_end - chosen_frames + 1)

        return {
            "start_frame": int(src_start),
            "end_frame": int(src_end),
            "frame_count": int(src_end - src_start + 1),
            "start_time_sec": round(src_start / fps, 4),
            "end_time_sec": round((src_end + 1) / fps, 4),
            "duration_sec": round((src_end - src_start + 1) / fps, 4),
        }

    @staticmethod
    def _build_loop_sequence(clip_len: int, target_len: int, loop_mode: str) -> List[int]:
        """Build 0-based relative index cycle of length target_len without duplicate ping-pong pivots."""
        if clip_len < 2:
            return [0] * target_len
        base = list(range(clip_len))
        cycle = base + base[-2:0:-1] if loop_mode == "pingpong" else base
        cycle_len = len(cycle)
        return [cycle[i % cycle_len] for i in range(target_len)]

    def _synthesize_variant(
        self,
        video_path: Path,
        src_frames: List[np.ndarray],
        total_frames: int,
        fps: float,
        width: int,
        height: int,
        stem: str,
        variant: str,
        source_seg: Dict[str, Any],
        target_seg: Optional[Dict[str, Any]],
        videos_out_dir: Path,
        meta_out_dir: Path,
    ) -> Dict[str, Any]:
        """Stream one looping variant directly into FFmpeg and save its Ground-Truth JSON."""
        scope, loop_mode = variant.split("_", 1)  # full|partial, forward|pingpong
        src_start = int(source_seg["start_frame"])
        clip_len = len(src_frames)

        if scope == "full":
            rel_seq = self._build_loop_sequence(clip_len, total_frames, loop_mode)
            frame_labels = [1] * total_frames
            source_map = [src_start + r for r in rel_seq]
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
                for r in rel_seq:
                    yield src_frames[r]
        else:
            assert target_seg is not None
            t_start = int(target_seg["start_frame"])
            t_end = int(target_seg["end_frame"])
            t_len = t_end - t_start + 1
            rel_seq = self._build_loop_sequence(clip_len, t_len, loop_mode)
            fade = min(self.crossfade_frames, t_len // 4)
            applied_crossfade = fade

            frame_labels = [1 if (t_start <= i <= t_end) else 0 for i in range(total_frames)]
            source_map = [src_start + rel_seq[i - t_start] if (t_start <= i <= t_end) else i for i in range(total_frames)]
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
                        forged = src_frames[rel_seq[rel]]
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

        video_out_path = videos_out_dir / f"{stem}_loop_{variant}{OUTPUT_VIDEO_EXTENSION}"
        gt_out_path = meta_out_dir / f"{stem}_loop_{variant}_gt.json"

        write_frames_ffmpeg(_frame_stream(), video_out_path, width=width, height=height, fps=fps)

        manipulated_count = sum(frame_labels)
        gt_report = {
            "video_name": stem,
            "method": METHOD_TEMPORAL_LOOPING,
            "variant": variant,
            "scope": scope,
            "loop_mode": loop_mode,
            "forged_video_path": str(video_out_path.resolve()),
            "width": width,
            "height": height,
            "fps": round(fps, 4),
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 4),
            "source_static_segment": source_seg,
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
            "[%s] Created %s -> %s (manipulated=%.1f%%)",
            stem,
            variant,
            video_out_path.name,
            gt_report["manipulated_ratio"] * 100.0,
        )
        return gt_report

    def generate_for_video(
        self,
        bundle: Dict[str, Path],
        output_root: Path,
        variants: Tuple[str, ...] = LOOPING_VARIANTS,
        manual_start_sec: Optional[float] = None,
        manual_end_sec: Optional[float] = None,
        shared_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate requested Temporal Frame Looping variants for a single prepared video bundle."""
        stem = str(bundle["stem"])
        video_path = Path(bundle["video_path"])
        ctx = shared_context or {}
        analysis = ctx.get("analysis") or load_json(Path(bundle["analysis_path"]))
        total_frames, fps, width, height = ctx.get("video_meta") or probe_video_meta(video_path)
        duration_sec = total_frames / fps

        source_seg = self.select_source_static_segment(analysis, total_frames, fps)
        src_frames = read_frame_range(video_path, int(source_seg["start_frame"]), int(source_seg["end_frame"]))

        needs_partial = any(v.startswith("partial_") for v in variants)
        target_seg = (
            select_target_motion_segment(
                analysis=analysis,
                total_frames=total_frames,
                fps=fps,
                avoid_bounds=(int(source_seg["start_frame"]), int(source_seg["end_frame"])),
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

        videos_out_dir = ensure_dir(Path(output_root) / stem / VIDEOS_SUBDIR / METHOD_TEMPORAL_LOOPING)
        meta_out_dir = ensure_dir(Path(output_root) / stem / METADATA_SUBDIR / METHOD_TEMPORAL_LOOPING)
        variant_reports: List[Dict[str, Any]] = []

        try:
            for variant in variants:
                if variant not in LOOPING_VARIANTS:
                    raise ValueError(f"Invalid variant '{variant}'. Options: {', '.join(LOOPING_VARIANTS)}")
                rep = self._synthesize_variant(
                    video_path=video_path,
                    src_frames=src_frames,
                    total_frames=total_frames,
                    fps=fps,
                    width=width,
                    height=height,
                    stem=stem,
                    variant=variant,
                    source_seg=source_seg,
                    target_seg=target_seg,
                    videos_out_dir=videos_out_dir,
                    meta_out_dir=meta_out_dir,
                )
                variant_reports.append(rep)
        finally:
            src_frames.clear()

        timeline_path = meta_out_dir / f"{stem}_{METHOD_TEMPORAL_LOOPING}_timeline.png"
        save_manipulation_timeline_graph(stem, METHOD_TEMPORAL_LOOPING, duration_sec, variant_reports, timeline_path)

        return {
            "video_name": stem,
            "method": METHOD_TEMPORAL_LOOPING,
            "source_video_path": str(video_path),
            "videos_dir": str(videos_out_dir.resolve()),
            "metadata_dir": str(meta_out_dir.resolve()),
            "timeline_graph_path": str(timeline_path.resolve()),
            "source_static_segment": source_seg,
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
