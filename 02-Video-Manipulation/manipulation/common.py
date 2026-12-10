"""Shared core logic for Phase 2 video manipulation methods (O(1) memory streaming)."""

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from utils.io_utils import load_json
from utils.video_utils import iter_frames_at_indices, probe_video_meta, read_frame_at


def extract_motion_block(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Support both compact Phase 1 JSON (`motion_analysis`) and legacy nested format."""
    if "motion_analysis" in analysis and isinstance(analysis["motion_analysis"], dict):
        return analysis["motion_analysis"]
    stages = analysis.get("stages", {})
    final_block = stages.get("final_motion_analysis", {})
    if isinstance(final_block, dict) and "analysis" in final_block:
        return final_block["analysis"]
    if "initial_motion_analysis" in stages:
        return stages["initial_motion_analysis"]
    raise ValueError("Faz 1 JSON dosyasında hareket analizi bilgisi bulunamadı.")


def get_longest_static_bounds(analysis: Dict[str, Any], total_frames: int) -> Tuple[int, int]:
    """Return clamped (start_frame, end_frame) of the longest static interval."""
    motion = extract_motion_block(analysis)
    longest_static = motion.get("longest_static_interval")
    if not longest_static:
        static_list = motion.get("static_intervals", [])
        longest_static = max(static_list, key=lambda x: float(x["duration_sec"]), default=None)
    if not longest_static:
        raise ValueError("Videoda kaynak olarak kullanılabilecek durağan (statik) aralık bulunamadı.")

    s_frame = max(0, int(longest_static["start_frame"]))
    e_frame = min(total_frames - 1, int(longest_static["end_frame"]))
    if e_frame < s_frame:
        raise ValueError("Durağan aralık geçersiz (end_frame < start_frame).")
    return s_frame, e_frame


def select_static_middle_frame(
    analysis: Dict[str, Any],
    total_frames: int,
    fps: float,
) -> Tuple[Dict[str, Any], Tuple[int, int]]:
    """Pick the exact middle frame index of the longest static interval."""
    s_frame, e_frame = get_longest_static_bounds(analysis, total_frames)
    mid_frame = (s_frame + e_frame) // 2
    frame_info = {
        "frame_index": int(mid_frame),
        "time_sec": round(mid_frame / fps, 4),
        "source_static_interval": {
            "start_frame": int(s_frame),
            "end_frame": int(e_frame),
            "duration_sec": round((e_frame - s_frame + 1) / fps, 4),
        },
        "selection_mode": "video_longest_static_middle",
    }
    return frame_info, (s_frame, e_frame)


def select_target_motion_segment(
    analysis: Dict[str, Any],
    total_frames: int,
    fps: float,
    avoid_bounds: Tuple[int, int],
    partial_min_sec: float,
    partial_max_sec: float,
    partial_max_ratio: float,
    manual_start_sec: Optional[float] = None,
    manual_end_sec: Optional[float] = None,
    required: bool = True,
) -> Optional[Dict[str, Any]]:
    """Select target motion segment for partial variants (bounded so partial stays distinct from full)."""
    duration_sec = total_frames / fps

    if manual_start_sec is not None and manual_end_sec is not None:
        t_start = max(0, min(total_frames - 2, int(round(manual_start_sec * fps))))
        t_end = max(t_start + 1, min(total_frames - 1, int(round(manual_end_sec * fps)) - 1))
        return {
            "start_frame": int(t_start),
            "end_frame": int(t_end),
            "frame_count": int(t_end - t_start + 1),
            "start_time_sec": round(t_start / fps, 4),
            "end_time_sec": round((t_end + 1) / fps, 4),
            "duration_sec": round((t_end - t_start + 1) / fps, 4),
            "selection_mode": "manual",
        }

    motion = extract_motion_block(analysis)
    motion_intervals = motion.get("motion_intervals", [])
    if not motion_intervals:
        if required:
            raise ValueError("Kısmi manipülasyon için videoda hareketli aralık (motion_interval) bulunamadı.")
        return None

    best_motion = max(motion_intervals, key=lambda x: float(x["duration_sec"]))
    m_start = max(0, int(best_motion["start_frame"]))
    m_end = min(total_frames - 1, int(best_motion["end_frame"]))
    m_dur = (m_end - m_start + 1) / fps

    max_partial_sec = max(partial_min_sec, min(partial_max_sec, duration_sec * partial_max_ratio))
    if m_dur > max_partial_sec:
        target_frames = int(round(max_partial_sec * fps))
        mid = (m_start + m_end) // 2
        t_start = max(m_start, mid - (target_frames // 2))
        t_end = min(m_end, t_start + target_frames - 1)
        t_start = max(m_start, t_end - target_frames + 1)
    else:
        t_start, t_end = m_start, m_end

    avoid_s, avoid_e = avoid_bounds
    if not (t_end < avoid_s or t_start > avoid_e):
        left_len = max(0, avoid_s - t_start)
        right_len = max(0, t_end - avoid_e)
        if left_len >= right_len and m_start < avoid_s:
            t_end = min(t_end, avoid_s - 1)
        elif m_end > avoid_e:
            t_start = max(t_start, avoid_e + 1)

    if t_end <= t_start:
        if required:
            raise ValueError("Kaynak kesitle çakışmayan geçerli kısmi hareket aralığı seçilemedi.")
        return None

    return {
        "start_frame": int(t_start),
        "end_frame": int(t_end),
        "frame_count": int(t_end - t_start + 1),
        "start_time_sec": round(t_start / fps, 4),
        "end_time_sec": round((t_end + 1) / fps, 4),
        "duration_sec": round((t_end - t_start + 1) / fps, 4),
        "selection_mode": "auto_longest_motion",
    }


def estimate_camera_noise_sigma(
    video_path: Path,
    static_bounds: Tuple[int, int],
    fps: float,
    edge_margin_sec: float,
    noise_min_sigma: float,
    noise_max_sigma: float,
    noise_default_sigma: float,
    noise_sample_pairs: int,
    noise_sigma_override: Optional[float] = None,
    noise_scale: float = 1.0,
) -> Dict[str, Any]:
    """Estimate per-channel camera sensor noise sigma by streaming consecutive static pairs (O(1) memory)."""
    if noise_sigma_override is not None:
        manual_vec = [round(noise_sigma_override, 4)] * 3
        return {
            "estimation_method": "manual_override",
            "sample_pairs_used": 0,
            "noise_scale": 1.0,
            "estimated_sigma_bgr": manual_vec,
            "applied_sigma_bgr": manual_vec,
        }

    s_frame, e_frame = static_bounds
    avail = e_frame - s_frame + 1
    margin_frames = int(round(edge_margin_sec * fps))
    if avail > (2 * margin_frames + 3):
        inner_start, inner_end = s_frame + margin_frames, e_frame - margin_frames
    else:
        inner_start, inner_end = s_frame, e_frame

    pair_indices = list(range(inner_start + 1, inner_end + 1))
    if not pair_indices:
        scaled_default = round(noise_default_sigma * noise_scale, 4)
        default_vec = [round(noise_default_sigma, 4)] * 3
        return {
            "estimation_method": "default_fallback",
            "sample_pairs_used": 0,
            "noise_scale": round(noise_scale, 4),
            "estimated_sigma_bgr": default_vec,
            "applied_sigma_bgr": [scaled_default] * 3,
        }

    if len(pair_indices) > noise_sample_pairs:
        chosen = np.linspace(0, len(pair_indices) - 1, noise_sample_pairs, dtype=int)
        pair_indices = [pair_indices[i] for i in chosen]

    pair_set = set(pair_indices)
    needed_indices = sorted({i - 1 for i in pair_indices} | pair_set)

    mad_rows: List[List[float]] = []
    std_rows: List[List[float]] = []
    sqrt2 = math.sqrt(2.0)

    prev_idx = -2
    prev_frame: Optional[np.ndarray] = None
    for idx, frame in iter_frames_at_indices(video_path, needed_indices):
        if idx in pair_set and prev_idx == idx - 1 and prev_frame is not None:
            diff = frame.astype(np.float32) - prev_frame.astype(np.float32)
            abs_diff = np.abs(diff)
            mad_rows.append([(1.4826 * float(np.median(abs_diff[:, :, c]))) / sqrt2 for c in range(3)])
            std_rows.append([float(np.std(diff[:, :, c])) / sqrt2 for c in range(3)])
        prev_idx = idx
        prev_frame = frame

    if not mad_rows:
        scaled_default = round(noise_default_sigma * noise_scale, 4)
        default_vec = [round(noise_default_sigma, 4)] * 3
        return {
            "estimation_method": "default_fallback",
            "sample_pairs_used": 0,
            "noise_scale": round(noise_scale, 4),
            "estimated_sigma_bgr": default_vec,
            "applied_sigma_bgr": [scaled_default] * 3,
        }

    med_mad = np.median(np.array(mad_rows, dtype=np.float64), axis=0)
    med_std = np.median(np.array(std_rows, dtype=np.float64), axis=0)

    est_bgr: List[float] = []
    app_bgr: List[float] = []
    for c in range(3):
        est = float(med_mad[c]) if med_mad[c] >= 0.5 else float(max(med_mad[c], med_std[c]))
        clamped = float(min(noise_max_sigma, max(noise_min_sigma, est))) * noise_scale
        est_bgr.append(round(est, 4))
        app_bgr.append(round(clamped, 4))

    return {
        "estimation_method": "consecutive_static_mad_std",
        "sample_pairs_used": len(mad_rows),
        "noise_scale": round(noise_scale, 4),
        "estimated_sigma_bgr": est_bgr,
        "applied_sigma_bgr": app_bgr,
    }


def derive_variant_seed(base_seed: int, namespace: str, stem: str, variant: str) -> int:
    """Deterministic per-video, per-variant PRNG seed for reproducibility."""
    digest = hashlib.sha256(f"{base_seed}:{namespace}:{stem}:{variant}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def generate_sensor_noise(
    h: int,
    w: int,
    sigma_bgr: np.ndarray,
    luma_weight: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate correlated-luma + independent-chroma Gaussian sensor noise."""
    luma_coef = math.sqrt(luma_weight)
    chroma_coef = math.sqrt(1.0 - luma_weight)
    luma = rng.standard_normal((h, w, 1), dtype=np.float32)
    chroma = rng.standard_normal((h, w, 3), dtype=np.float32)
    return (luma_coef * luma + chroma_coef * chroma) * sigma_bgr


def encode_rle(labels: List[int]) -> List[Dict[str, int]]:
    """Compact Run-Length Encoding of frame labels (0 = authentic, 1 = manipulated)."""
    if not labels:
        return []
    runs: List[Dict[str, int]] = []
    start = 0
    current = labels[0]
    for idx in range(1, len(labels)):
        if labels[idx] != current:
            runs.append({"label": int(current), "start_frame": start, "end_frame": idx - 1})
            start = idx
            current = labels[idx]
    runs.append({"label": int(current), "start_frame": start, "end_frame": len(labels) - 1})
    return runs


def resolve_frozen_context(
    bundle: Dict[str, Path],
    edge_margin_sec: float,
    noise_min_sigma: float,
    noise_max_sigma: float,
    noise_default_sigma: float,
    noise_sample_pairs: int,
    noise_sigma_override: Optional[float] = None,
    noise_scale: float = 1.0,
    shared_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load or reuse shared analysis, video metadata, read-only frozen frame, and camera noise stats."""
    video_path = Path(bundle["video_path"])
    ctx = shared_context or {}

    analysis = ctx.get("analysis") or load_json(Path(bundle["analysis_path"]))
    video_meta = ctx.get("video_meta") or probe_video_meta(video_path)
    total_frames, fps, width, height = video_meta

    if "frozen_info" in ctx and "static_bounds" in ctx:
        frozen_info, static_bounds = ctx["frozen_info"], ctx["static_bounds"]
    else:
        frozen_info, static_bounds = select_static_middle_frame(analysis, total_frames, fps)

    frozen_frame = ctx.get("frozen_frame")
    if frozen_frame is None:
        frozen_frame = read_frame_at(video_path, int(frozen_info["frame_index"]))
        frozen_frame.setflags(write=False)

    noise_stats = ctx.get("noise_stats")
    if noise_stats is None:
        noise_stats = estimate_camera_noise_sigma(
            video_path=video_path,
            static_bounds=static_bounds,
            fps=fps,
            edge_margin_sec=edge_margin_sec,
            noise_min_sigma=noise_min_sigma,
            noise_max_sigma=noise_max_sigma,
            noise_default_sigma=noise_default_sigma,
            noise_sample_pairs=noise_sample_pairs,
            noise_sigma_override=noise_sigma_override,
            noise_scale=noise_scale,
        )

    return {
        "analysis": analysis,
        "video_meta": (total_frames, fps, width, height),
        "frozen_info": frozen_info,
        "static_bounds": static_bounds,
        "frozen_frame": frozen_frame,
        "noise_stats": noise_stats,
    }
