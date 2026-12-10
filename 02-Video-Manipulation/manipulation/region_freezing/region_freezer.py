"""Method 3: Region Freezing / Spatial-Temporal Splicing — O(1) memory streaming."""

import logging
import math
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
    LOOP_EDGE_SAFETY_MARGIN_SEC,
    METADATA_SUBDIR,
    METHOD_REGION_FREEZING,
    OUTPUT_VIDEO_EXTENSION,
    PARTIAL_CROSSFADE_FRAMES,
    PARTIAL_MAX_DURATION_SEC,
    PARTIAL_MAX_VIDEO_RATIO,
    PARTIAL_MIN_DURATION_SEC,
    REGION_BOUNDARY_RING_PX,
    REGION_FEATHER_PX,
    REGION_HEATMAP_SAMPLE_FRAMES,
    REGION_ILLUMINATION_MATCH_STRENGTH,
    REGION_ILLUMINATION_MAX_SHIFT,
    REGION_MAX_AREA_RATIO,
    REGION_MIN_AREA_RATIO,
    REGION_PADDING_RATIO,
    REGION_VARIANTS,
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
from utils.plot_utils import save_manipulation_timeline_graph, save_region_preview_image
from utils.video_utils import iter_frames_at_indices, iter_video_frames, write_frames_ffmpeg

logger = logging.getLogger(__name__)


class RegionFreezer:
    """Generates 4 Region Freezing (Spatial-Temporal Splicing) variants + exact binary mask with O(1) RAM.

    Only a selected spatial ROI (auto-detected via streaming motion heatmap or supplied via --roi)
    is frozen using the empty static frame extracted directly from the prepared video.
    """

    def __init__(
        self,
        edge_margin_sec: float = LOOP_EDGE_SAFETY_MARGIN_SEC,
        partial_min_sec: float = PARTIAL_MIN_DURATION_SEC,
        partial_max_sec: float = PARTIAL_MAX_DURATION_SEC,
        partial_max_ratio: float = PARTIAL_MAX_VIDEO_RATIO,
        crossfade_frames: int = PARTIAL_CROSSFADE_FRAMES,
        min_area_ratio: float = REGION_MIN_AREA_RATIO,
        max_area_ratio: float = REGION_MAX_AREA_RATIO,
        padding_ratio: float = REGION_PADDING_RATIO,
        feather_px: int = REGION_FEATHER_PX,
        boundary_ring_px: int = REGION_BOUNDARY_RING_PX,
        illum_strength: float = REGION_ILLUMINATION_MATCH_STRENGTH,
        illum_max_shift: float = REGION_ILLUMINATION_MAX_SHIFT,
        heatmap_sample_frames: int = REGION_HEATMAP_SAMPLE_FRAMES,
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
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)
        self.padding_ratio = float(padding_ratio)
        self.feather_px = max(0, int(feather_px))
        self.boundary_ring_px = max(2, int(boundary_ring_px))
        self.illum_strength = float(min(1.0, max(0.0, illum_strength)))
        self.illum_max_shift = max(0.0, float(illum_max_shift))
        self.heatmap_sample_frames = max(5, int(heatmap_sample_frames))
        self.noise_min_sigma = float(noise_min_sigma)
        self.noise_max_sigma = float(noise_max_sigma)
        self.noise_default_sigma = float(noise_default_sigma)
        self.noise_luma_weight = float(min(1.0, max(0.0, noise_luma_weight)))
        self.noise_sample_pairs = max(1, int(noise_sample_pairs))
        self.noise_seed = int(noise_seed)
        self.noise_sigma_override = None if noise_sigma_override is None else max(0.0, float(noise_sigma_override))
        self.noise_scale = max(0.0, float(noise_scale))

    @staticmethod
    def _clamp_box(x: int, y: int, w: int, h: int, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        w = max(16, min(frame_w, int(w)))
        h = max(16, min(frame_h, int(h)))
        x = max(0, min(frame_w - w, int(x)))
        y = max(0, min(frame_h - h, int(y)))
        return x, y, w, h

    def select_roi(
        self,
        video_path: Path,
        total_frames: int,
        frozen_frame: np.ndarray,
        target_seg: Optional[Dict[str, Any]],
        manual_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[Dict[str, Any], int, np.ndarray]:
        """Select spatial ROI via O(1)-memory streaming heatmap and return (roi_info, preview_idx, preview_orig_bgr)."""
        frame_h, frame_w = frozen_frame.shape[:2]
        frame_area = float(frame_w * frame_h)

        if target_seg is not None:
            s_idx, e_idx = int(target_seg["start_frame"]), int(target_seg["end_frame"])
        else:
            s_idx, e_idx = 0, total_frames - 1

        sample_count = min(self.heatmap_sample_frames, max(1, e_idx - s_idx + 1))
        sample_indices = np.linspace(s_idx, e_idx, sample_count, dtype=int).tolist()

        if manual_roi is not None:
            rx, ry, rw, rh = self._clamp_box(*manual_roi, frame_w=frame_w, frame_h=frame_h)
            selection_mode = "manual_roi"

            bg_roi = frozen_frame[ry : ry + rh, rx : rx + rw].astype(np.float32)
            preview_idx = sample_indices[len(sample_indices) // 2]
            preview_orig = frozen_frame
            best_roi_diff = -1.0
            for idx, frame in iter_frames_at_indices(video_path, sample_indices):
                score = float(np.mean(np.abs(frame[ry : ry + rh, rx : rx + rw].astype(np.float32) - bg_roi)))
                if score > best_roi_diff:
                    best_roi_diff = score
                    preview_idx = int(idx)
                    preview_orig = frame
        else:
            bg_gray = cv2.GaussianBlur(cv2.cvtColor(frozen_frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            heatmap = np.zeros((frame_h, frame_w), dtype=np.float32)

            # Single streaming pass: accumulate heatmap and track peak-diff frame simultaneously
            peak_idx = sample_indices[len(sample_indices) // 2]
            peak_frame = frozen_frame
            best_global_diff = -1.0

            for idx, frame in iter_frames_at_indices(video_path, sample_indices):
                g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
                diff = cv2.absdiff(g, bg_gray)
                diff[diff < 12] = 0
                heatmap += diff.astype(np.float32)
                energy = float(diff.mean())
                if energy > best_global_diff:
                    best_global_diff = energy
                    peak_idx = int(idx)
                    peak_frame = frame

            max_val = float(heatmap.max())
            if max_val <= 1e-3:
                rw = max(32, int(round(frame_w * 0.25)))
                rh = max(32, int(round(frame_h * 0.25)))
                rx, ry = (frame_w - rw) // 2, (frame_h - rh) // 2
                selection_mode = "fallback_center_box"
            else:
                norm_map = np.clip((heatmap / max_val) * 255.0, 0.0, 255.0).astype(np.uint8)
                nz = norm_map[norm_map > 0]
                pct_thresh = float(np.percentile(nz, 65)) if nz.size > 0 else 25.0
                otsu_thresh, _ = cv2.threshold(norm_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                thresh_val = max(20.0, min(pct_thresh, float(otsu_thresh)))
                binary = (norm_map >= thresh_val).astype(np.uint8) * 255

                open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_k)
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)

                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
                best_label, best_energy = -1, -1.0
                for lbl in range(1, num_labels):
                    if int(stats[lbl, cv2.CC_STAT_AREA]) < 64:
                        continue
                    energy = float(heatmap[labels == lbl].sum())
                    if energy > best_energy:
                        best_energy, best_label = energy, lbl

                if best_label < 0:
                    rw = max(32, int(round(frame_w * 0.25)))
                    rh = max(32, int(round(frame_h * 0.25)))
                    rx, ry = (frame_w - rw) // 2, (frame_h - rh) // 2
                    selection_mode = "fallback_center_box"
                else:
                    bx = int(stats[best_label, cv2.CC_STAT_LEFT])
                    by = int(stats[best_label, cv2.CC_STAT_TOP])
                    bw = int(stats[best_label, cv2.CC_STAT_WIDTH])
                    bh = int(stats[best_label, cv2.CC_STAT_HEIGHT])

                    pad_x = max(int(round(bw * self.padding_ratio)), self.feather_px + 4)
                    pad_y = max(int(round(bh * self.padding_ratio)), self.feather_px + 4)
                    rx, ry, rw, rh = self._clamp_box(
                        bx - pad_x, by - pad_y, bw + 2 * pad_x, bh + 2 * pad_y, frame_w, frame_h
                    )

                    area_ratio = (rw * rh) / frame_area
                    if area_ratio < self.min_area_ratio:
                        scale = math.sqrt(self.min_area_ratio / max(area_ratio, 1e-6))
                        new_w, new_h = int(round(rw * scale)), int(round(rh * scale))
                        cx, cy = rx + rw / 2.0, ry + rh / 2.0
                        rx, ry, rw, rh = self._clamp_box(
                            int(round(cx - new_w / 2.0)), int(round(cy - new_h / 2.0)), new_w, new_h, frame_w, frame_h
                        )
                    elif area_ratio > self.max_area_ratio:
                        scale = math.sqrt(self.max_area_ratio / area_ratio)
                        new_w, new_h = max(32, int(round(rw * scale))), max(32, int(round(rh * scale)))
                        sub_heat = heatmap[ry : ry + rh, rx : rx + rw]
                        ys, xs = np.indices(sub_heat.shape)
                        total_e = float(sub_heat.sum())
                        if total_e > 1e-3:
                            cx = rx + float((xs * sub_heat).sum() / total_e)
                            cy = ry + float((ys * sub_heat).sum() / total_e)
                        else:
                            cx, cy = rx + rw / 2.0, ry + rh / 2.0
                        rx, ry, rw, rh = self._clamp_box(
                            int(round(cx - new_w / 2.0)), int(round(cy - new_h / 2.0)), new_w, new_h, frame_w, frame_h
                        )

                    selection_mode = "auto_motion_heatmap"

            preview_idx = peak_idx
            preview_orig = peak_frame

        roi_info = {
            "x": int(rx),
            "y": int(ry),
            "w": int(rw),
            "h": int(rh),
            "area_px": int(rw * rh),
            "area_ratio": round((rw * rh) / frame_area, 4),
            "selection_mode": selection_mode,
        }
        return roi_info, preview_idx, preview_orig

    def _build_masks(
        self,
        frame_w: int,
        frame_h: int,
        roi_info: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int], np.ndarray, int]:
        """Build exact binary GT mask, interior smoothstep feathered alpha, and outer illumination ring."""
        x, y, w, h = int(roi_info["x"]), int(roi_info["y"]), int(roi_info["w"]), int(roi_info["h"])

        binary_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        binary_mask[y : y + h, x : x + w] = 255

        eff_feather = min(self.feather_px, max(0, min(w, h) // 4))
        if eff_feather >= 2:
            pad_mask = np.full((h + 2, w + 2), 255, dtype=np.uint8)
            if y > 0:
                pad_mask[0, :] = 0
            if y + h < frame_h:
                pad_mask[-1, :] = 0
            if x > 0:
                pad_mask[:, 0] = 0
            if x + w < frame_w:
                pad_mask[:, -1] = 0
            dist = cv2.distanceTransform(pad_mask, cv2.DIST_L2, 5)[1:-1, 1:-1]
            t = np.clip((dist - 1.0) / float(eff_feather), 0.0, 1.0)
            alpha_roi = (t * t * (3.0 - 2.0 * t)).astype(np.float32)[:, :, None]
        else:
            alpha_roi = np.ones((h, w, 1), dtype=np.float32)

        r = self.boundary_ring_px
        rx0, ry0 = max(0, x - r), max(0, y - r)
        rx1, ry1 = min(frame_w, x + w + r), min(frame_h, y + h + r)
        ring_mask = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
        ring_mask[(y - ry0) : (y + h - ry0), (x - rx0) : (x + w - rx0)] = False

        return binary_mask, alpha_roi, (rx0, ry0, rx1, ry1), ring_mask, eff_feather

    def _compute_ring_delta(
        self,
        frame: np.ndarray,
        ring_box: Tuple[int, int, int, int],
        ring_mask: np.ndarray,
        bg_ring_median: np.ndarray,
    ) -> np.ndarray:
        if not np.any(ring_mask) or self.illum_strength <= 0.0:
            return np.zeros((1, 1, 3), dtype=np.float32)
        rx0, ry0, rx1, ry1 = ring_box
        cur_pixels = frame[ry0:ry1, rx0:rx1][ring_mask]
        if len(cur_pixels) > 256:
            cur_pixels = cur_pixels[::2]
        cur_median = np.median(cur_pixels, axis=0).astype(np.float32)
        delta = np.clip((cur_median - bg_ring_median) * self.illum_strength, -self.illum_max_shift, self.illum_max_shift)
        return delta.reshape(1, 1, 3)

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
        roi_info: Dict[str, Any],
        alpha_roi: np.ndarray,
        ring_box: Tuple[int, int, int, int],
        ring_mask: np.ndarray,
        bg_ring_median: np.ndarray,
        eff_feather: int,
        noise_stats: Dict[str, Any],
        target_seg: Optional[Dict[str, Any]],
        videos_out_dir: Path,
        meta_out_dir: Path,
        mask_path: Path,
        preview_idx: int,
        const_delta_cache: Dict[Tuple[int, int], np.ndarray],
    ) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
        """Stream one Region Freezing variant directly into FFmpeg and save its Ground-Truth JSON."""
        scope, noise_mode = variant.split("_", 1)  # full|partial, pure|noisy
        is_noisy = noise_mode == "noisy"

        x, y, w, h = int(roi_info["x"]), int(roi_info["y"]), int(roi_info["w"]), int(roi_info["h"])
        bg_patch_float = frozen_frame[y : y + h, x : x + w].astype(np.float32)

        sigma_vec = np.array(noise_stats["applied_sigma_bgr"], dtype=np.float32).reshape(1, 1, 3)
        variant_seed = derive_variant_seed(self.noise_seed, METHOD_REGION_FREEZING, stem, variant) if is_noisy else None
        rng = np.random.default_rng(variant_seed) if is_noisy else None

        if scope == "full":
            t_start, t_end = 0, total_frames - 1
            applied_crossfade = 0
            frame_labels = [1] * total_frames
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
        else:
            assert target_seg is not None
            t_start = int(target_seg["start_frame"])
            t_end = int(target_seg["end_frame"])
            t_len = t_end - t_start + 1
            applied_crossfade = min(self.crossfade_frames, t_len // 4)
            frame_labels = [1 if (t_start <= i <= t_end) else 0 for i in range(total_frames)]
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

        if not is_noisy:
            cache_key = (t_start, t_end)
            const_delta = const_delta_cache.get(cache_key)
            if const_delta is None:
                probe_indices = np.linspace(t_start, t_end, min(12, max(1, t_end - t_start + 1)), dtype=int).tolist()
                deltas = [
                    self._compute_ring_delta(f, ring_box, ring_mask, bg_ring_median)
                    for _, f in iter_frames_at_indices(video_path, probe_indices)
                ]
                const_delta = (
                    np.median(np.stack(deltas, axis=0), axis=0).astype(np.float32)
                    if deltas
                    else np.zeros((1, 1, 3), dtype=np.float32)
                )
                const_delta_cache[cache_key] = const_delta
            static_patch_float = np.clip(bg_patch_float + const_delta, 0.0, 255.0)
        else:
            static_patch_float = bg_patch_float

        t_len = t_end - t_start + 1
        captured_preview: List[Optional[np.ndarray]] = [None]

        def _frame_stream() -> Iterator[np.ndarray]:
            for i, orig_frame in iter_video_frames(video_path):
                if t_start <= i <= t_end:
                    rel = i - t_start
                    w_time = 1.0
                    if applied_crossfade > 0 and rel < applied_crossfade and t_start > 0:
                        w_time = (rel + 1) / float(applied_crossfade + 1)
                    elif applied_crossfade > 0 and (t_len - 1 - rel) < applied_crossfade and t_end < (total_frames - 1):
                        w_time = (t_len - rel) / float(applied_crossfade + 1)

                    if is_noisy:
                        assert rng is not None
                        delta = self._compute_ring_delta(orig_frame, ring_box, ring_mask, bg_ring_median)
                        noise = generate_sensor_noise(h, w, sigma_vec, self.noise_luma_weight, rng)
                        patch_f = np.clip(bg_patch_float + delta + noise, 0.0, 255.0)
                    else:
                        patch_f = static_patch_float

                    eff_alpha = alpha_roi * np.float32(w_time)
                    orig_roi_f = orig_frame[y : y + h, x : x + w].astype(np.float32)
                    blended_roi = np.clip(eff_alpha * patch_f + (1.0 - eff_alpha) * orig_roi_f, 0.0, 255.0).astype(np.uint8)

                    # Modify streamed frame in-place (caller owns this freshly decoded frame)
                    orig_frame[y : y + h, x : x + w] = blended_roi
                    if i == preview_idx:
                        captured_preview[0] = orig_frame.copy()
                    yield orig_frame
                else:
                    yield orig_frame

        video_out_path = videos_out_dir / f"{stem}_region_{variant}{OUTPUT_VIDEO_EXTENSION}"
        gt_out_path = meta_out_dir / f"{stem}_region_{variant}_gt.json"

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
            "method": METHOD_REGION_FREEZING,
            "variant": variant,
            "scope": scope,
            "noise_mode": noise_mode,
            "forged_video_path": str(video_out_path.resolve()),
            "binary_mask_path": str(mask_path.resolve()),
            "width": width,
            "height": height,
            "fps": round(fps, 4),
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 4),
            "roi": roi_info,
            "spatial_blending": {
                "feather_px": int(eff_feather),
                "illumination_matching": "per_frame_ring" if is_noisy else "interval_constant_ring",
                "boundary_ring_px": int(self.boundary_ring_px),
            },
            "frozen_source_frame": frozen_info,
            "noise_profile": noise_profile,
            "manipulated_intervals": manipulated_intervals,
            "crossfade_frames": applied_crossfade,
            "manipulated_frame_count": manipulated_count,
            "manipulated_ratio": round(manipulated_count / max(1, total_frames), 4),
            "frame_labels_rle": encode_rle(frame_labels),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_json(gt_report, gt_out_path)
        logger.info(
            "[%s] Created %s -> %s (roi=%dx%d %.1f%%, temporal=%.1f%%, noise=%s)",
            stem,
            variant,
            video_out_path.name,
            w,
            h,
            roi_info["area_ratio"] * 100.0,
            gt_report["manipulated_ratio"] * 100.0,
            noise_stats["applied_sigma_bgr"] if is_noisy else "off",
        )
        return gt_report, captured_preview[0]

    def generate_for_video(
        self,
        bundle: Dict[str, Path],
        output_root: Path,
        variants: Tuple[str, ...] = REGION_VARIANTS,
        manual_start_sec: Optional[float] = None,
        manual_end_sec: Optional[float] = None,
        manual_roi: Optional[Tuple[int, int, int, int]] = None,
        shared_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate requested Region Freezing variants + binary GT mask + preview with O(1) memory."""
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
        target_seg = select_target_motion_segment(
            analysis=analysis,
            total_frames=total_frames,
            fps=fps,
            avoid_bounds=(frozen_idx, frozen_idx),
            partial_min_sec=self.partial_min_sec,
            partial_max_sec=self.partial_max_sec,
            partial_max_ratio=self.partial_max_ratio,
            manual_start_sec=manual_start_sec,
            manual_end_sec=manual_end_sec,
            required=needs_partial,
        )

        roi_info, preview_idx, preview_orig = self.select_roi(
            video_path=video_path,
            total_frames=total_frames,
            frozen_frame=frozen_frame,
            target_seg=target_seg,
            manual_roi=manual_roi,
        )
        binary_mask, alpha_roi, ring_box, ring_mask, eff_feather = self._build_masks(width, height, roi_info)
        rx0, ry0, rx1, ry1 = ring_box
        bg_ring_median = (
            np.median(frozen_frame[ry0:ry1, rx0:rx1][ring_mask], axis=0).astype(np.float32)
            if np.any(ring_mask)
            else np.zeros(3, dtype=np.float32)
        )

        videos_out_dir = ensure_dir(Path(output_root) / stem / VIDEOS_SUBDIR / METHOD_REGION_FREEZING)
        meta_out_dir = ensure_dir(Path(output_root) / stem / METADATA_SUBDIR / METHOD_REGION_FREEZING)
        mask_path = meta_out_dir / f"{stem}_region_mask.png"
        cv2.imwrite(str(mask_path), binary_mask)

        variant_reports: List[Dict[str, Any]] = []
        preview_forged: Optional[np.ndarray] = None
        const_delta_cache: Dict[Tuple[int, int], np.ndarray] = {}

        for variant in variants:
            if variant not in REGION_VARIANTS:
                raise ValueError(f"Geçersiz varyasyon '{variant}'. Seçenekler: {', '.join(REGION_VARIANTS)}")
            rep, captured = self._synthesize_variant(
                video_path=video_path,
                frozen_frame=frozen_frame,
                total_frames=total_frames,
                fps=fps,
                width=width,
                height=height,
                stem=stem,
                variant=variant,
                frozen_info=frozen_info,
                roi_info=roi_info,
                alpha_roi=alpha_roi,
                ring_box=ring_box,
                ring_mask=ring_mask,
                bg_ring_median=bg_ring_median,
                eff_feather=eff_feather,
                noise_stats=noise_stats,
                target_seg=target_seg,
                videos_out_dir=videos_out_dir,
                meta_out_dir=meta_out_dir,
                mask_path=mask_path,
                preview_idx=preview_idx,
                const_delta_cache=const_delta_cache,
            )
            variant_reports.append(rep)
            if captured is not None and (preview_forged is None or variant.endswith("_noisy")):
                preview_forged = captured

        if preview_forged is None:
            preview_forged = preview_orig.copy()
            x, y, w, h = int(roi_info["x"]), int(roi_info["y"]), int(roi_info["w"]), int(roi_info["h"])
            preview_forged[y : y + h, x : x + w] = frozen_frame[y : y + h, x : x + w]

        preview_path = meta_out_dir / f"{stem}_region_preview.png"
        save_region_preview_image(
            video_name=stem,
            orig_bgr=preview_orig,
            forged_bgr=preview_forged,
            binary_mask=binary_mask,
            roi_info=roi_info,
            preview_frame_idx=preview_idx,
            preview_time_sec=preview_idx / fps,
            output_path=preview_path,
        )

        timeline_path = meta_out_dir / f"{stem}_{METHOD_REGION_FREEZING}_timeline.png"
        save_manipulation_timeline_graph(
            stem, METHOD_REGION_FREEZING, duration_sec, variant_reports, timeline_path, roi_info=roi_info
        )

        return {
            "video_name": stem,
            "method": METHOD_REGION_FREEZING,
            "source_video_path": str(video_path),
            "videos_dir": str(videos_out_dir.resolve()),
            "metadata_dir": str(meta_out_dir.resolve()),
            "binary_mask_path": str(mask_path.resolve()),
            "preview_image_path": str(preview_path.resolve()),
            "timeline_graph_path": str(timeline_path.resolve()),
            "roi": roi_info,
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
