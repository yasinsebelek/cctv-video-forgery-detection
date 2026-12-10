"""Video duration normalization module using motion and static interval analysis."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    DURATION_TOLERANCE_SEC,
    DURATION_WINDOW_STEP_SEC,
    MAX_DURATION_SEC,
    MIN_DURATION_SEC,
    MIN_STATIC_DURATION_SEC,
    MOTION_MIN_ACTIVITY_RATIO,
    OUTPUT_VIDEO_EXTENSION,
    TARGET_CLIP_DURATION_SEC,
)
from utils.io_utils import copy_file, ensure_dir
from utils.video_utils import get_video_info, trim_video_ffmpeg


class DurationNormalizer:
    """Preserves 30-60s clips or selects the single best continuous 60s segment for longer videos."""

    def __init__(
        self,
        min_duration: float = MIN_DURATION_SEC,
        max_duration: float = MAX_DURATION_SEC,
        target_duration: float = TARGET_CLIP_DURATION_SEC,
        min_static_duration_sec: float = MIN_STATIC_DURATION_SEC,
        min_activity_ratio: float = MOTION_MIN_ACTIVITY_RATIO,
        window_step_sec: float = DURATION_WINDOW_STEP_SEC,
        duration_tolerance: float = DURATION_TOLERANCE_SEC,
        allow_static: bool = True,
    ) -> None:
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.target_duration = target_duration
        self.min_static_duration_sec = min_static_duration_sec
        self.min_activity_ratio = min_activity_ratio
        self.window_step_sec = max(0.25, float(window_step_sec))
        self.duration_tolerance = duration_tolerance
        self.allow_static = bool(allow_static)

    @staticmethod
    def _clip_intervals_to_window(
        intervals: List[Dict[str, Any]],
        win_start: float,
        win_end: float,
    ) -> List[Tuple[float, float]]:
        clipped: List[Tuple[float, float]] = []
        for item in intervals:
            s = max(win_start, float(item["start_time_sec"]))
            e = min(win_end, float(item["end_time_sec"]))
            if e > s:
                clipped.append((s, e))
        return clipped

    def select_best_window(
        self,
        total_duration_sec: float,
        motion_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Choose the single best continuous target_duration window balancing static & motion needs."""
        win_len = min(self.target_duration, total_duration_sec)
        required_static_sec = self.min_static_duration_sec
        motion_intervals = motion_analysis.get("motion_intervals", [])
        static_intervals = motion_analysis.get("static_intervals", [])

        max_start = max(0.0, total_duration_sec - win_len)
        candidate_starts = set()

        t = 0.0
        while t <= max_start + 1e-6:
            candidate_starts.add(round(min(t, max_start), 4))
            t += self.window_step_sec
        candidate_starts.add(round(max_start, 4))

        for item in static_intervals + motion_intervals:
            for boundary in (float(item["start_time_sec"]), float(item["end_time_sec"]) - win_len):
                candidate_starts.add(round(min(max(0.0, boundary), max_start), 4))

        best_candidate: Optional[Dict[str, Any]] = None
        best_static_only: Optional[Dict[str, Any]] = None
        best_fallback: Optional[Dict[str, Any]] = None

        for start_sec in sorted(candidate_starts):
            end_sec = start_sec + win_len
            clipped_static = self._clip_intervals_to_window(static_intervals, start_sec, end_sec)
            clipped_motion = self._clip_intervals_to_window(motion_intervals, start_sec, end_sec)

            longest_static = max((e - s for s, e in clipped_static), default=0.0)
            total_static = sum(e - s for s, e in clipped_static)
            total_motion = sum(e - s for s, e in clipped_motion)
            motion_ratio = total_motion / win_len if win_len > 0 else 0.0
            static_ratio = total_static / win_len if win_len > 0 else 0.0

            meets_static = longest_static >= (required_static_sec - self.duration_tolerance)
            meets_motion = motion_ratio >= self.min_activity_ratio

            static_score = min(longest_static / max(required_static_sec, 1e-6), 2.5)
            motion_balance = 1.0 - abs(motion_ratio - 0.35)
            score = (static_score * 2.0) + max(0.0, motion_balance) + min(motion_ratio * 2.0, 1.0)

            candidate = {
                "start_sec": round(start_sec, 4),
                "end_sec": round(end_sec, 4),
                "duration_sec": round(win_len, 4),
                "longest_static_sec": round(longest_static, 4),
                "required_static_sec": round(required_static_sec, 4),
                "motion_ratio": round(motion_ratio, 4),
                "static_ratio": round(static_ratio, 4),
                "score": round(score, 4),
            }

            if meets_static and meets_motion:
                if best_candidate is None or candidate["score"] > best_candidate["score"]:
                    best_candidate = candidate
            if meets_static and (best_static_only is None or candidate["score"] > best_static_only["score"]):
                best_static_only = candidate
            if best_fallback is None or candidate["score"] > best_fallback["score"]:
                best_fallback = candidate

        if best_candidate is not None:
            return {"found": True, "window": best_candidate, "reason": "Optimal 60s window selected"}
        if self.allow_static and best_static_only is not None:
            return {
                "found": True,
                "window": best_static_only,
                "reason": "Static-only 60s window selected (no motion detected)",
            }

        fb = best_fallback or {}
        return {
            "found": False,
            "window": best_fallback,
            "reason": (
                f"No continuous 60s window satisfied required static interval (>={required_static_sec:.2f}s) "
                f"and motion (>={self.min_activity_ratio:.2%}). "
                f"Best: longest_static={fb.get('longest_static_sec', 0.0):.2f}s, "
                f"motion_ratio={fb.get('motion_ratio', 0.0):.2%}"
            ),
        }

    def normalize_video(
        self,
        video_path: Path,
        output_dir: Path,
        motion_analysis: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Normalize video duration to 30-60s without modifying raw originals."""
        src = Path(video_path)
        ensure_dir(output_dir)
        info = get_video_info(src)
        duration = float(info["duration_sec"])
        has_audio = bool(info.get("has_audio", False))

        if duration < (self.min_duration - self.duration_tolerance):
            return {
                "accepted": False,
                "action": "rejected",
                "original_duration_sec": round(duration, 4),
                "output_path": None,
                "selected_window": None,
                "modified": False,
                "reason": f"Video duration {duration:.2f}s is shorter than minimum {self.min_duration:.1f}s",
            }

        if duration <= (self.max_duration + self.duration_tolerance):
            if motion_analysis is not None:
                required_static = self.min_static_duration_sec
                longest_static = (motion_analysis.get("longest_static_interval") or {}).get("duration_sec", 0.0)
                motion_ratio = float(motion_analysis.get("motion_ratio", 0.0))
                if longest_static < (required_static - self.duration_tolerance):
                    return {
                        "accepted": False,
                        "action": "rejected",
                        "original_duration_sec": round(duration, 4),
                        "output_path": None,
                        "selected_window": None,
                        "modified": False,
                        "reason": (
                            f"Video ({duration:.2f}s) lacks sufficient continuous static interval: "
                            f"longest={longest_static:.2f}s, required={required_static:.2f}s"
                        ),
                    }
                if not self.allow_static and motion_ratio < self.min_activity_ratio:
                    return {
                        "accepted": False,
                        "action": "rejected",
                        "original_duration_sec": round(duration, 4),
                        "output_path": None,
                        "selected_window": None,
                        "modified": False,
                        "reason": (
                            f"Video ({duration:.2f}s) lacks sufficient motion activity: "
                            f"motion_ratio={motion_ratio:.2%}, required>={self.min_activity_ratio:.2%}"
                        ),
                    }

            copied_path = copy_file(src, output_dir, new_name=src.name)
            return {
                "accepted": True,
                "action": "kept_original_duration",
                "original_duration_sec": round(duration, 4),
                "output_duration_sec": round(duration, 4),
                "output_path": str(copied_path),
                "selected_window": {"start_sec": 0.0, "end_sec": round(duration, 4), "duration_sec": round(duration, 4)},
                "modified": False,
                "reason": f"Video duration {duration:.2f}s is within 30-60s; preserved as-is",
            }

        if motion_analysis is None:
            raise ValueError("motion_analysis is required to select the best 60s segment for videos > 60s")

        selection = self.select_best_window(duration, motion_analysis)
        if not selection["found"]:
            return {
                "accepted": False,
                "action": "rejected",
                "original_duration_sec": round(duration, 4),
                "output_path": None,
                "selected_window": selection.get("window"),
                "modified": False,
                "reason": selection["reason"],
            }

        window = selection["window"]
        out_path = Path(output_dir) / f"{src.stem}{OUTPUT_VIDEO_EXTENSION}"
        trim_video_ffmpeg(
            input_path=src,
            output_path=out_path,
            start_sec=window["start_sec"],
            duration_sec=window["duration_sec"],
            has_audio=has_audio,
        )
        out_info = get_video_info(out_path)
        return {
            "accepted": True,
            "action": "trimmed_best_60s_segment",
            "original_duration_sec": round(duration, 4),
            "output_duration_sec": round(out_info["duration_sec"], 4),
            "output_path": str(out_path),
            "selected_window": window,
            "modified": True,
            "reason": (
                f"Selected optimal {window['duration_sec']:.2f}s segment "
                f"[{window['start_sec']:.2f}s, {window['end_sec']:.2f}s] from {duration:.2f}s video"
            ),
        }
