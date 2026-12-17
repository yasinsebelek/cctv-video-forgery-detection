"""Streaming video read/write helpers using OpenCV and FFmpeg H.264 pipe."""

import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config.settings import (
    FFMPEG_BINARY,
    OUTPUT_PIXEL_FORMAT,
    OUTPUT_VIDEO_CODEC,
    OUTPUT_VIDEO_CRF,
    OUTPUT_VIDEO_PRESET,
)

_FALLBACK_BIN_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin")


def resolve_binary(binary_name: str) -> Optional[str]:
    found = shutil.which(binary_name)
    if found:
        return found
    for directory in _FALLBACK_BIN_DIRS:
        candidate = Path(directory) / binary_name
        if candidate.is_file():
            return str(candidate)
    return None


def probe_video_meta(video_path: Path) -> Tuple[int, float, int, int]:
    """Read (total_frames, fps, width, height) from video header without decoding pixels into RAM."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Failed to open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

        if width <= 0 or height <= 0:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise IOError(f"Failed to read frame from video: {video_path}")
            height, width = frame.shape[:2]
            if frame_count <= 0:
                frame_count = 1
                while cap.grab():
                    frame_count += 1
        elif frame_count <= 0:
            while cap.grab():
                frame_count += 1
    finally:
        cap.release()

    if frame_count <= 0 or width <= 0 or height <= 0:
        raise IOError(f"Invalid video metadata: {video_path}")
    return frame_count, fps, width, height


def iter_video_frames(video_path: Path) -> Iterator[Tuple[int, np.ndarray]]:
    """Stream (frame_index, bgr_frame) one frame at a time with O(1) memory."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Failed to open video: {video_path}")
    idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


def read_frame_at(video_path: Path, frame_index: int) -> np.ndarray:
    """Read a single frame at frame_index with sequential fallback."""
    target = max(0, int(frame_index))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Failed to open video: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, frame = cap.read()
        if ret and frame is not None:
            return frame

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        last_valid: Optional[np.ndarray] = None
        cur = 0
        while cur <= target:
            ok, img = cap.read()
            if not ok or img is None:
                break
            last_valid = img
            if cur == target:
                return img
            cur += 1
        if last_valid is not None:
            return last_valid
        raise IOError(f"Failed to read frame #{target}: {video_path}")
    finally:
        cap.release()


def read_frame_range(video_path: Path, start_frame: int, end_frame: int) -> List[np.ndarray]:
    """Read only the inclusive [start_frame..end_frame] slice into memory (e.g., 3-5s loop clip)."""
    start = max(0, int(start_frame))
    end = max(start, int(end_frame))
    needed = end - start + 1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Failed to open video: {video_path}")

    frames: List[np.ndarray] = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for _ in range(needed):
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frames.append(frame)

        # Fallback to sequential scan if codec seek missed frames
        if len(frames) < needed:
            frames.clear()
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            idx = 0
            while idx <= end:
                if idx < start:
                    if not cap.grab():
                        break
                else:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    frames.append(frame)
                idx += 1
    finally:
        cap.release()

    if not frames:
        raise IOError(f"Failed to read frame range [{start}..{end}]: {video_path}")
    return frames


def iter_frames_at_indices(video_path: Path, indices: Sequence[int]) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (frame_idx, frame) for sorted unique indices in a single forward pass using cheap grab() skips."""
    sorted_targets = sorted({max(0, int(i)) for i in indices})
    if not sorted_targets:
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Failed to open video: {video_path}")
    try:
        first_target = sorted_targets[0]
        cur = 0
        if first_target > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first_target)
            pos = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0))
            if pos == first_target:
                cur = first_target
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        t_ptr = 0
        n_targets = len(sorted_targets)
        while t_ptr < n_targets:
            target = sorted_targets[t_ptr]
            if cur < target:
                if not cap.grab():
                    break
                cur += 1
                continue
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            yield target, frame
            cur += 1
            t_ptr += 1
    finally:
        cap.release()


def write_frames_ffmpeg(
    frames: Iterable[np.ndarray],
    output_path: Path,
    width: int,
    height: int,
    fps: float,
) -> Path:
    """Encode BGR frames to H.264 MP4 via FFmpeg stdin pipe matching Phase 1 encoding parameters."""
    ffmpeg_bin = resolve_binary(FFMPEG_BINARY)
    if not ffmpeg_bin:
        raise FileNotFoundError(f"FFmpeg not found: {FFMPEG_BINARY}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        OUTPUT_VIDEO_CODEC,
        "-preset",
        OUTPUT_VIDEO_PRESET,
        "-crf",
        str(OUTPUT_VIDEO_CRF),
        "-pix_fmt",
        OUTPUT_PIXEL_FORMAT,
        "-movflags",
        "+faststart",
        str(out),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            proc.stdin.write(frame.tobytes())
    except BrokenPipeError:
        pass
    finally:
        proc.stdin.close()

    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg encoding failed (code={ret}): {stderr_bytes.decode('utf-8', errors='replace')}")
    return out
