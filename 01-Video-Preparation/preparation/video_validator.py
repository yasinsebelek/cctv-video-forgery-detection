"""Video integrity and final compliance validation module."""

import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from config.settings import (
    DURATION_TOLERANCE_SEC,
    MAX_DURATION_SEC,
    MAX_VALID_FPS,
    MIN_DURATION_SEC,
    MIN_HEIGHT,
    MIN_STATIC_DURATION_SEC,
    MIN_VALID_FPS,
    MIN_WIDTH,
    VALIDATION_SAMPLE_POSITIONS,
)
from utils.io_utils import compute_file_sha256
from utils.video_utils import get_video_info, open_video_capture

logger = logging.getLogger(__name__)


class VideoValidator:
    """Validates video readability, stream integrity, and final acceptance criteria."""

    def __init__(
        self,
        min_valid_fps: float = MIN_VALID_FPS,
        max_valid_fps: float = MAX_VALID_FPS,
        min_duration: float = MIN_DURATION_SEC,
        max_duration: float = MAX_DURATION_SEC,
        min_width: int = MIN_WIDTH,
        min_height: int = MIN_HEIGHT,
        min_static_duration_sec: float = MIN_STATIC_DURATION_SEC,
        duration_tolerance: float = DURATION_TOLERANCE_SEC,
    ) -> None:
        self.min_valid_fps = min_valid_fps
        self.max_valid_fps = max_valid_fps
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.min_width = min_width
        self.min_height = min_height
        self.min_static_duration_sec = min_static_duration_sec
        self.duration_tolerance = duration_tolerance

    def extract_metadata(self, video_path: Path) -> Dict[str, Any]:
        """Extract complete metadata for a video file without modifying originals."""
        info = get_video_info(Path(video_path))
        return {**info, "analyzed_at_utc": datetime.now(timezone.utc).isoformat()}

    def is_valid_resolution(self, width: int, height: int) -> bool:
        """Return True if both width and height independently meet configured minimums."""
        return width >= self.min_width and height >= self.min_height

    def validate_resolution(self, video_path: Path) -> Tuple[bool, str]:
        """Validate minimum video dimensions without upscaling or altering aspect ratio."""
        try:
            info = get_video_info(video_path)
        except Exception as exc:
            return False, f"Failed to read video resolution: {exc}"

        width, height = int(info["width"]), int(info["height"])
        if self.is_valid_resolution(width, height):
            return True, f"Resolution {width}x{height} meets minimum {self.min_width}x{self.min_height}"
        return (
            False,
            f"Resolution {width}x{height} is below required minimum "
            f"{self.min_width}x{self.min_height} (upscaling is not permitted)",
        )

    def validate_video(self, video_path: Path) -> Tuple[bool, str]:
        """Verify that a video file is openable, readable, and has valid stream metadata."""
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            return False, f"Video file does not exist: {path}"
        if path.stat().st_size == 0:
            return False, f"Video file is empty (0 bytes): {path.name}"

        try:
            info = get_video_info(path)
        except Exception as exc:
            logger.warning("Failed to inspect video %s: %s", path.name, exc)
            return False, f"Unreadable or corrupted video stream: {exc}"

        fps = info.get("fps", 0.0)
        frame_count = info.get("frame_count", 0)
        width = info.get("width", 0)
        height = info.get("height", 0)
        duration_sec = info.get("duration_sec", 0.0)

        if width <= 0 or height <= 0:
            return False, f"Invalid frame dimensions ({width}x{height})"
        if not math.isfinite(fps) or fps < self.min_valid_fps or fps > self.max_valid_fps:
            return False, f"Invalid FPS value: {fps}"
        if frame_count <= 0:
            return False, f"Invalid frame count: {frame_count}"
        if duration_sec <= 0:
            return False, f"Invalid video duration: {duration_sec}"

        try:
            cap = open_video_capture(path)
        except Exception as exc:
            return False, f"Cannot open video stream: {exc}"

        try:
            ok, first_frame = cap.read()
            if not ok or first_frame is None or first_frame.size == 0:
                return False, "Failed to decode the initial video frame"

            for ratio in VALIDATION_SAMPLE_POSITIONS:
                if ratio <= 0.0:
                    continue
                target_idx = min(max(0, int((frame_count - 1) * ratio)), max(0, frame_count - 1))
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    return False, f"Corrupted or unreadable frame near index {target_idx}"
        finally:
            cap.release()

        return True, "Video stream is readable and valid"

    def validate_final(
        self,
        processed_video_path: Path,
        raw_video_path: Path,
        raw_original_hash: str,
        motion_analysis: Optional[Dict[str, Any]],
        background_selection: Optional[Dict[str, Any]],
        report_path: Optional[Path] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Run complete final validation before accepting a video into dataset/output/."""
        checks: Dict[str, bool] = {}
        reasons: List[str] = []

        is_readable, read_msg = self.validate_video(processed_video_path)
        checks["video_readable_and_valid_fps"] = is_readable
        if not is_readable:
            reasons.append(f"Processed video failed readability/FPS check: {read_msg}")
            return False, {"passed": False, "checks": checks, "reasons": reasons}

        info = get_video_info(processed_video_path)
        duration_sec = info["duration_sec"]
        width = info["width"]
        height = info["height"]
        fps = info["fps"]

        duration_ok = (
            (self.min_duration - self.duration_tolerance)
            <= duration_sec
            <= (self.max_duration + self.duration_tolerance)
        )
        checks["duration_within_bounds"] = duration_ok
        if not duration_ok:
            reasons.append(
                f"Duration {duration_sec:.2f}s outside [{self.min_duration:.1f}s, {self.max_duration:.1f}s]"
            )

        resolution_ok = width >= self.min_width and height >= self.min_height
        checks["resolution_valid"] = resolution_ok
        if not resolution_ok:
            reasons.append(f"Resolution {width}x{height} below minimum {self.min_width}x{self.min_height}")

        fps_ok = math.isfinite(fps) and self.min_valid_fps <= fps <= self.max_valid_fps
        checks["fps_valid"] = fps_ok
        if not fps_ok:
            reasons.append(f"Invalid FPS: {fps}")

        required_static_sec = self.min_static_duration_sec
        longest_static = (motion_analysis or {}).get("longest_static_interval")
        longest_static_sec = float(longest_static["duration_sec"]) if longest_static else 0.0
        static_ok = longest_static_sec >= (required_static_sec - self.duration_tolerance)
        checks["sufficient_static_interval"] = static_ok
        if not static_ok:
            reasons.append(
                f"Longest continuous static interval ({longest_static_sec:.2f}s) < required {required_static_sec:.2f}s"
            )

        bg_ok = False
        if background_selection and background_selection.get("found"):
            bg_file = background_selection.get("output_path")
            if bg_file and Path(bg_file).is_file():
                bg_img = cv2.imread(str(bg_file))
                bg_ok = bg_img is not None and bg_img.size > 0
        checks["background_frame_saved"] = bg_ok
        if not bg_ok:
            reasons.append("Background frame was not successfully selected or saved")

        report_ok = bool(report_path and Path(report_path).is_file())
        checks["json_report_exists"] = report_ok
        if not report_ok:
            reasons.append("JSON analysis report was not found")

        original_ok = False
        if Path(raw_video_path).is_file():
            try:
                original_ok = compute_file_sha256(raw_video_path) == raw_original_hash
            except OSError:
                original_ok = False
        checks["original_video_unchanged"] = original_ok
        if not original_ok:
            reasons.append("Original raw video integrity check failed")

        passed = all(checks.values())
        return passed, {
            "passed": passed,
            "checks": checks,
            "reasons": reasons,
            "processed_metadata": info,
            "required_static_sec": round(required_static_sec, 4),
            "longest_static_sec": round(longest_static_sec, 4),
        }
