"""Empty / background frame selection module for CCTV forgery preparation."""

from pathlib import Path
from typing import Any, Dict, Optional

import cv2

from config.settings import (
    BACKGROUND_FRAME_SELECTION,
    DURATION_TOLERANCE_SEC,
    EMPTY_FRAME_IMAGE_FORMAT,
    MIN_STATIC_DURATION_SEC,
)
from utils.io_utils import ensure_dir
from utils.video_utils import get_video_info, open_video_capture


class EmptyFrameSelector:
    """Selects the middle frame of the longest continuous static interval (>= MIN_STATIC_DURATION_SEC)."""

    def __init__(
        self,
        min_static_duration_sec: float = MIN_STATIC_DURATION_SEC,
        selection_strategy: str = BACKGROUND_FRAME_SELECTION,
        image_format: str = EMPTY_FRAME_IMAGE_FORMAT,
        duration_tolerance: float = DURATION_TOLERANCE_SEC,
    ) -> None:
        self.min_static_duration_sec = min_static_duration_sec
        self.selection_strategy = selection_strategy
        self.image_format = image_format if image_format.startswith(".") else f".{image_format}"
        self.duration_tolerance = duration_tolerance

    def select_background_frame(
        self,
        video_path: Path,
        motion_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Find the longest static interval >= MIN_STATIC_DURATION_SEC and pick its middle frame."""
        path = Path(video_path)
        info = get_video_info(path)
        duration_sec = float(motion_analysis.get("duration_sec") or info["duration_sec"])
        fps = float(motion_analysis.get("fps") or info["fps"])

        required_static_sec = self.min_static_duration_sec
        static_intervals = motion_analysis.get("static_intervals", [])
        qualifying = [
            seg
            for seg in static_intervals
            if float(seg["duration_sec"]) >= (required_static_sec - self.duration_tolerance)
        ]

        if not qualifying:
            longest_available = max((float(s["duration_sec"]) for s in static_intervals), default=0.0)
            return {
                "found": False,
                "frame_index": None,
                "timestamp_sec": None,
                "selected_interval": None,
                "required_static_sec": round(required_static_sec, 4),
                "longest_available_static_sec": round(longest_available, 4),
                "reason": (
                    f"No continuous static interval meets required {required_static_sec:.2f}s "
                    f"(video duration: {duration_sec:.2f}s, longest found: {longest_available:.2f}s)"
                ),
            }

        best_interval = max(qualifying, key=lambda seg: float(seg["duration_sec"]))
        start_frame = int(best_interval["start_frame"])
        end_frame = int(best_interval["end_frame"])

        if self.selection_strategy == "start":
            frame_index = start_frame
        elif self.selection_strategy == "end":
            frame_index = end_frame
        else:
            frame_index = (start_frame + end_frame) // 2

        timestamp_sec = (frame_index / fps) if fps > 0 else 0.0
        return {
            "found": True,
            "frame_index": int(frame_index),
            "timestamp_sec": round(timestamp_sec, 4),
            "selected_interval": best_interval,
            "required_static_sec": round(required_static_sec, 4),
            "selection_strategy": self.selection_strategy,
            "image_format": self.image_format,
            "reason": (
                f"Selected {self.selection_strategy} frame (#{frame_index}, t={timestamp_sec:.2f}s) "
                f"from longest static interval [{best_interval['start_time_sec']:.2f}s, "
                f"{best_interval['end_time_sec']:.2f}s] ({best_interval['duration_sec']:.2f}s)"
            ),
        }

    @staticmethod
    def _read_frame_at_index(video_path: Path, frame_index: int) -> Any:
        cap = open_video_capture(video_path)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                return frame

            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            current = 0
            last_valid = None
            while current <= frame_index:
                ok, img = cap.read()
                if not ok or img is None:
                    break
                last_valid = img
                if current == frame_index:
                    return img
                current += 1
            if last_valid is not None:
                return last_valid
            raise IOError(f"Could not read frame {frame_index} from {video_path.name}")
        finally:
            cap.release()

    def save_background_frame(
        self,
        video_path: Path,
        output_dir: Path,
        motion_analysis: Dict[str, Any],
        file_stem: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Select and save the background reference frame as lossless PNG."""
        path = Path(video_path)
        selection = self.select_background_frame(path, motion_analysis=motion_analysis)
        if not selection["found"]:
            selection["output_path"] = None
            return selection

        ensure_dir(output_dir)
        stem = file_stem or path.stem
        out_path = Path(output_dir) / f"{stem}_background{self.image_format}"
        frame = self._read_frame_at_index(path, int(selection["frame_index"]))

        if not cv2.imwrite(str(out_path), frame):
            raise IOError(f"Failed to save background frame image to {out_path}")

        selection["output_path"] = str(out_path.resolve())
        selection["image_width"] = int(frame.shape[1])
        selection["image_height"] = int(frame.shape[0])
        return selection
