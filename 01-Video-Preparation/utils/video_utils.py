"""Video helper utilities wrapping OpenCV and FFmpeg/FFprobe."""

import json
import logging
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from config.settings import (
    FFMPEG_BINARY,
    FFPROBE_BINARY,
    OUTPUT_PIXEL_FORMAT,
    OUTPUT_VIDEO_CODEC,
    OUTPUT_VIDEO_CRF,
    OUTPUT_VIDEO_PRESET,
)

logger = logging.getLogger(__name__)

_FALLBACK_BIN_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin")
_VIDEO_INFO_CACHE: Dict[Tuple[str, int, int, int], Dict[str, Any]] = {}
_VIDEO_INFO_CACHE_MAX = 64


def resolve_binary(binary_name: str) -> Optional[str]:
    """Locate an external binary on PATH or common system locations."""
    found = shutil.which(binary_name)
    if found:
        return found
    for directory in _FALLBACK_BIN_DIRS:
        candidate = Path(directory) / binary_name
        if candidate.is_file():
            return str(candidate)
    return None


def open_video_capture(video_path: Path) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture handle and validate it opened cleanly."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Failed to open video file: {path}")
    return cap


def _decode_fourcc(fourcc_int: int) -> str:
    """Decode an OpenCV integer FourCC value into a readable codec string."""
    if not fourcc_int:
        return "unknown"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    codec = "".join(ch for ch in chars if 32 <= ord(ch) <= 126).strip()
    return codec if codec else "unknown"


def _parse_rate(rate_str: Optional[str]) -> float:
    """Parse FFprobe fractional frame-rate string such as '30000/1001'."""
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    try:
        if "/" in rate_str:
            num_s, den_s = rate_str.split("/", 1)
            num, den = float(num_s), float(den_s)
            return num / den if den > 0 else 0.0
        return float(rate_str)
    except ValueError:
        return 0.0


def _compute_aspect_ratio_label(width: int, height: int) -> str:
    """Return simplified aspect ratio string such as '16:9'."""
    if width <= 0 or height <= 0:
        return "unknown"
    divisor = math.gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def get_ffprobe_info(video_path: Path) -> Optional[Dict[str, Any]]:
    """Extract raw video stream and container metadata via ffprobe when available."""
    ffprobe_bin = resolve_binary(FFPROBE_BINARY)
    if not ffprobe_bin:
        return None

    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(result.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
        logger.debug("ffprobe failed for %s: %s", video_path, exc)
        return None


def get_video_info(video_path: Path) -> Dict[str, Any]:
    """Extract video metadata using FFprobe as primary source and OpenCV only as fallback."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    st = path.stat()
    file_size_bytes = st.st_size
    cache_key = (str(path.resolve()), st.st_ino, st.st_mtime_ns, file_size_bytes)
    cached = _VIDEO_INFO_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    width = 0
    height = 0
    fps = 0.0
    frame_count = 0
    codec = "unknown"
    duration_sec = 0.0
    has_audio = False

    # 1. Primary metadata source: FFprobe (container + stream headers, no pixel decoding)
    probe_data = get_ffprobe_info(path)
    if probe_data:
        streams = probe_data.get("streams", [])
        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        fmt = probe_data.get("format", {})

        if video_stream:
            width = int(video_stream.get("width") or 0)
            height = int(video_stream.get("height") or 0)
            probe_codec = video_stream.get("codec_name")
            if probe_codec:
                codec = str(probe_codec)

            probe_fps = _parse_rate(video_stream.get("avg_frame_rate")) or _parse_rate(
                video_stream.get("r_frame_rate")
            )
            if math.isfinite(probe_fps) and probe_fps > 0:
                fps = probe_fps

            nb_frames = video_stream.get("nb_frames")
            if nb_frames and str(nb_frames).isdigit() and int(nb_frames) > 0:
                frame_count = int(nb_frames)

            stream_duration = video_stream.get("duration")
            if stream_duration:
                try:
                    val = float(stream_duration)
                    if val > 0:
                        duration_sec = val
                except ValueError:
                    pass

        fmt_duration = fmt.get("duration")
        if fmt_duration and duration_sec <= 0:
            try:
                val = float(fmt_duration)
                if val > 0:
                    duration_sec = val
            except ValueError:
                pass

    if duration_sec <= 0 and fps > 0 and frame_count > 0:
        duration_sec = frame_count / fps
    if frame_count <= 0 and fps > 0 and duration_sec > 0:
        frame_count = int(round(duration_sec * fps))

    # 2. Fallback to OpenCV ONLY if FFprobe is unavailable or returned incomplete core metadata
    if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
        cap = open_video_capture(path)
        try:
            if width <= 0:
                width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            if height <= 0:
                height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if fps <= 0:
                cv_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if math.isfinite(cv_fps) and cv_fps > 0:
                    fps = cv_fps
            if frame_count <= 0:
                cv_fc = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
                if cv_fc > 0:
                    frame_count = cv_fc
            if codec == "unknown":
                codec = _decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC) or 0))
        finally:
            cap.release()

        if duration_sec <= 0 and fps > 0 and frame_count > 0:
            duration_sec = frame_count / fps
        if frame_count <= 0 and fps > 0 and duration_sec > 0:
            frame_count = int(round(duration_sec * fps))

    aspect_ratio = round(width / height, 4) if (width > 0 and height > 0) else 0.0
    aspect_ratio_label = _compute_aspect_ratio_label(width, height)

    result = {
        "file_name": path.name,
        "file_path": str(path.resolve()),
        "duration_sec": round(duration_sec, 4),
        "fps": round(fps, 4),
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "codec": codec,
        "aspect_ratio": aspect_ratio,
        "aspect_ratio_label": aspect_ratio_label,
        "file_size_bytes": file_size_bytes,
        "file_size_mb": round(file_size_bytes / (1024 * 1024), 4),
        "has_audio": has_audio,
    }
    if len(_VIDEO_INFO_CACHE) >= _VIDEO_INFO_CACHE_MAX:
        _VIDEO_INFO_CACHE.clear()
    _VIDEO_INFO_CACHE[cache_key] = result
    return dict(result)


def run_ffmpeg_command(args: List[str]) -> subprocess.CompletedProcess:
    """Execute an FFmpeg command via subprocess."""
    ffmpeg_bin = resolve_binary(FFMPEG_BINARY)
    if not ffmpeg_bin:
        raise FileNotFoundError(
            f"FFmpeg binary '{FFMPEG_BINARY}' was not found on PATH or standard install directories."
        )

    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", *args]
    logger.debug("Running FFmpeg command: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg command failed (code {result.returncode}): {result.stderr.strip()}"
        )
    return result


def trim_video_ffmpeg(
    input_path: Path,
    output_path: Path,
    start_sec: float,
    duration_sec: float,
    has_audio: bool = False,
) -> Path:
    """Create a trimmed copy of a video preserving original FPS and quality."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    args = [
        "-ss",
        f"{max(0.0, start_sec):.4f}",
        "-i",
        str(input_path),
        "-t",
        f"{duration_sec:.4f}",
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
    ]
    if has_audio:
        args.extend(["-c:a", "aac", "-b:a", "128k"])
    else:
        args.append("-an")
    args.append(str(out))

    run_ffmpeg_command(args)
    return out


def crop_video_ffmpeg(
    input_path: Path,
    output_path: Path,
    crop_box: Tuple[int, int, int, int],
    has_audio: bool = False,
) -> Path:
    """Create a spatially cropped copy of a video without changing aspect ratio or upscaling."""
    x, y, width, height = crop_box
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Ensure even dimensions for yuv420p/H.264 compatibility without upscaling
    even_w = width - (width % 2)
    even_h = height - (height % 2)

    args = [
        "-i",
        str(input_path),
        "-vf",
        f"crop={even_w}:{even_h}:{x}:{y}",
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
    ]
    if has_audio:
        args.extend(["-c:a", "copy"])
    else:
        args.append("-an")
    args.append(str(out))

    run_ffmpeg_command(args)
    return out
