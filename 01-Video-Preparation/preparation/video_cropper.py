"""Resolution-independent video cropping module for black borders and top/bottom CCTV overlays."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config.settings import (
    AUTO_CROP_ENABLED,
    BLACK_BORDER_MAX_PIXEL_THRESHOLD,
    BLACK_BORDER_MIN_MARGIN_PX,
    BLACK_BORDER_PIXEL_THRESHOLD,
    BLACK_BORDER_SEAM_CONTRAST,
    BLACK_BORDER_STD_THRESHOLD,
    DEFAULT_CROP_BOX,
    EDGE_OVERLAY_INITIAL_GAP_RATIO,
    EDGE_OVERLAY_INTERNAL_GAP_RATIO,
    EDGE_OVERLAY_LIGHT_BAND_RATIO,
    EDGE_OVERLAY_LIGHT_CORNER_WIDTH_RATIO,
    EDGE_OVERLAY_MAX_BAND_RATIO,
    EDGE_OVERLAY_MIN_PADDING_PX,
    EDGE_OVERLAY_PADDING_RATIO,
    EDGE_OVERLAY_RED_DOMINANCE,
    EDGE_OVERLAY_RED_MIN_R,
    EDGE_OVERLAY_SAMPLE_FRAMES,
    MIN_HEIGHT,
    MIN_WIDTH,
)
from utils.video_utils import crop_video_ffmpeg, get_video_info, open_video_capture

CropBox = Tuple[int, int, int, int]  # (x, y, width, height)


def _to_odd(value: int, minimum: int = 3) -> int:
    v = max(minimum, int(value))
    return v if v % 2 == 1 else v + 1


class VideoCropper:
    """Detects 4-side pure black borders and top/bottom CCTV timestamps, OSD labels, and corner REC LEDs."""

    def __init__(
        self,
        crop_box: Optional[CropBox] = DEFAULT_CROP_BOX,
        auto_crop_enabled: bool = AUTO_CROP_ENABLED,
        min_width: int = MIN_WIDTH,
        min_height: int = MIN_HEIGHT,
    ) -> None:
        self.crop_box = crop_box
        self.auto_crop_enabled = auto_crop_enabled
        self.min_width = int(min_width)
        self.min_height = int(min_height)

    def _is_valid_resolution(self, width: int, height: int) -> bool:
        return width >= self.min_width and height >= self.min_height

    @staticmethod
    def _is_pure_black_line(mean_line: np.ndarray, std_line: np.ndarray, max_line: np.ndarray) -> bool:
        return bool(
            float(np.mean(mean_line)) <= BLACK_BORDER_PIXEL_THRESHOLD
            and float(np.mean(std_line)) <= BLACK_BORDER_STD_THRESHOLD
            and float(np.max(max_line)) <= BLACK_BORDER_MAX_PIXEL_THRESHOLD
        )

    @staticmethod
    def _has_border_seam(mean_img: np.ndarray, cut_idx: int, axis: int, side: str) -> bool:
        h, w = mean_img.shape
        if axis == 0:
            if side == "top":
                if cut_idx <= 0 or cut_idx + 3 >= h:
                    return False
                outside = float(np.mean(mean_img[max(0, cut_idx - 3) : cut_idx, :]))
                inside = float(np.mean(mean_img[cut_idx : min(h, cut_idx + 4), :]))
            else:
                if cut_idx >= h - 1 or cut_idx - 3 < 0:
                    return False
                outside = float(np.mean(mean_img[cut_idx + 1 : min(h, cut_idx + 4), :]))
                inside = float(np.mean(mean_img[max(0, cut_idx - 3) : cut_idx + 1, :]))
        else:
            if side == "left":
                if cut_idx <= 0 or cut_idx + 3 >= w:
                    return False
                outside = float(np.mean(mean_img[:, max(0, cut_idx - 3) : cut_idx]))
                inside = float(np.mean(mean_img[:, cut_idx : min(w, cut_idx + 4)]))
            else:
                if cut_idx >= w - 1 or cut_idx - 3 < 0:
                    return False
                outside = float(np.mean(mean_img[:, cut_idx + 1 : min(w, cut_idx + 4)]))
                inside = float(np.mean(mean_img[:, max(0, cut_idx - 3) : cut_idx + 1]))
        return (inside - outside) >= BLACK_BORDER_SEAM_CONTRAST

    @staticmethod
    def _sample_bgr_frames(video_path: Path, sample_count: int) -> List[np.ndarray]:
        """Sample BGR frames with deterministic golden-ratio phase jitter to avoid blinking-LED aliasing."""
        info = get_video_info(video_path)
        frame_count = max(1, int(info["frame_count"]))
        count = min(sample_count, frame_count)
        base_indices = np.linspace(0, max(0, frame_count - 1), num=count, dtype=int)
        fps = max(1.0, float(info.get("fps") or 25.0))
        jitter_span = max(1, min(int(round(fps * 0.9)), max(1, frame_count // max(1, count * 2))))

        cap = open_video_capture(video_path)
        frames: List[np.ndarray] = []
        try:
            for i, base_idx in enumerate(base_indices):
                offset = int(round(((i * 0.61803398875) % 1.0) * jitter_span))
                idx = min(frame_count - 1, max(0, int(base_idx) + offset))
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret and frame is not None:
                    frames.append(frame)
        finally:
            cap.release()
        return frames

    def _detect_black_margins(
        self,
        mean_img: np.ndarray,
        std_img: np.ndarray,
        max_img: np.ndarray,
    ) -> Tuple[int, int, int, int]:
        height, width = mean_img.shape

        top = 0
        while top < height // 4 and self._is_pure_black_line(mean_img[top, :], std_img[top, :], max_img[top, :]):
            top += 1

        bottom_idx = height - 1
        while bottom_idx > (height * 3) // 4 and self._is_pure_black_line(
            mean_img[bottom_idx, :], std_img[bottom_idx, :], max_img[bottom_idx, :]
        ):
            bottom_idx -= 1

        left = 0
        while left < width // 4 and self._is_pure_black_line(mean_img[:, left], std_img[:, left], max_img[:, left]):
            left += 1

        right_idx = width - 1
        while right_idx > (width * 3) // 4 and self._is_pure_black_line(
            mean_img[:, right_idx], std_img[:, right_idx], max_img[:, right_idx]
        ):
            right_idx -= 1

        if top < BLACK_BORDER_MIN_MARGIN_PX or not self._has_border_seam(mean_img, top, 0, "top"):
            top = 0
        bottom = height - 1 - bottom_idx
        if bottom < BLACK_BORDER_MIN_MARGIN_PX or not self._has_border_seam(mean_img, bottom_idx, 0, "bottom"):
            bottom = 0
        if left < BLACK_BORDER_MIN_MARGIN_PX or not self._has_border_seam(mean_img, left, 1, "left"):
            left = 0
        right = width - 1 - right_idx
        if right < BLACK_BORDER_MIN_MARGIN_PX or not self._has_border_seam(mean_img, right_idx, 1, "right"):
            right = 0

        return int(top), int(bottom), int(left), int(right)

    @staticmethod
    def _find_corner_red_led_rows(
        binary_mask: np.ndarray,
        band_y_offset: int,
        band_height: int,
        min_area: int,
        max_area: int,
    ) -> set[int]:
        """Detect isolated solid red REC/status LEDs strictly in left/right corner zones."""
        band_h, band_w = binary_mask.shape
        left_max_x = int(round(band_w * EDGE_OVERLAY_LIGHT_CORNER_WIDTH_RATIO))
        right_min_x = int(round(band_w * (1.0 - EDGE_OVERLAY_LIGHT_CORNER_WIDTH_RATIO)))

        num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_mask.astype(np.uint8), connectivity=8
        )
        hit_rows: set[int] = set()
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            cx = int(stats[label_id, cv2.CC_STAT_LEFT])
            cy = int(stats[label_id, cv2.CC_STAT_TOP])
            cw = int(stats[label_id, cv2.CC_STAT_WIDTH])
            ch = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            center_x = float(centroids[label_id][0])

            if not (min_area <= area <= max_area):
                continue
            if not (0.50 <= (cw / max(1, ch)) <= 2.0):
                continue
            if (area / max(1, cw * ch)) < 0.55:
                continue
            if cy <= 0 or (cy + ch) >= band_h or cx <= 0 or (cx + cw) >= band_w:
                continue
            if left_max_x < center_x < right_min_x:
                continue

            for row in range(cy, min(band_height, cy + ch)):
                hit_rows.add(band_y_offset + row)
        return hit_rows

    def detect_crop(self, video_path: Path) -> Dict[str, Any]:
        """Detect 4-side black borders and top/bottom CCTV text, timestamps, HUD bars, and corner REC LEDs."""
        path = Path(video_path)
        info = get_video_info(path)
        width, height = int(info["width"]), int(info["height"])

        sampled_bgr = self._sample_bgr_frames(path, EDGE_OVERLAY_SAMPLE_FRAMES)
        if not sampled_bgr:
            return {
                "suggested_crop_box": None,
                "reliable": False,
                "valid_after_crop": False,
                "margins_px": {"top": 0, "bottom": 0, "left": 0, "right": 0},
                "detected_features": {"top": [], "bottom": [], "left": [], "right": []},
                "reason": "No frames available for crop inspection",
            }

        bgr_stack = np.stack(sampled_bgr, axis=0)
        gray_stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in sampled_bgr], axis=0)

        median_gray = np.median(gray_stack, axis=0).astype(np.uint8)
        mean_gray = np.mean(gray_stack, axis=0)
        std_gray = np.std(gray_stack, axis=0)
        min_gray = np.min(gray_stack, axis=0).astype(np.uint8)
        max_gray = np.max(gray_stack, axis=0).astype(np.uint8)

        black_top, black_bottom, black_left, black_right = self._detect_black_margins(
            mean_gray, std_gray, max_gray
        )
        x0, x1 = black_left, width - black_right
        active_w = max(1, x1 - x0)

        scale = max(0.75, height / 720.0)
        max_band = max(24, int(round(height * EDGE_OVERLAY_MAX_BAND_RATIO)))
        light_band = min(max_band, max(40, int(round(height * EDGE_OVERLAY_LIGHT_BAND_RATIO))))
        initial_gap = max(20, int(round(height * EDGE_OVERLAY_INITIAL_GAP_RATIO)))
        internal_gap = max(4, int(round(height * EDGE_OVERLAY_INTERNAL_GAP_RATIO)))
        padding = max(EDGE_OVERLAY_MIN_PADDING_PX, int(round(height * EDGE_OVERLAY_PADDING_RATIO)))

        tophat_k = _to_odd(int(round(9 * scale)), minimum=7)
        erode_k = _to_odd(int(round(3 * scale)), minimum=3)
        light_min_area = max(12, int(round(16 * scale * scale)))
        light_max_area = max(450, int(round(1200 * scale * scale)))
        dyn_min_px = max(8, int(round(8 * scale)))
        static_min_px = max(10, int(round(10 * scale)))

        act_gray_stack = gray_stack[:, :, x0:x1]
        act_median_gray = median_gray[:, x0:x1]
        act_std_gray = std_gray[:, x0:x1]
        act_min_gray = min_gray[:, x0:x1]
        act_max_gray = max_gray[:, x0:x1]
        act_temp_range = act_max_gray.astype(np.int16) - act_min_gray.astype(np.int16)

        morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (tophat_k, tophat_k))
        tophat_max = cv2.morphologyEx(act_max_gray, cv2.MORPH_TOPHAT, morph_kernel)
        tophat_med = cv2.morphologyEx(act_median_gray, cv2.MORPH_TOPHAT, morph_kernel)
        local_min = cv2.erode(act_median_gray, np.ones((erode_k, erode_k), np.uint8))

        # 1. Dynamic ticking timestamp mask (requires thin character strokes via tophat)
        dynamic_px_mask = (
            (act_temp_range >= 80)
            & (act_max_gray >= 180)
            & (act_min_gray <= 100)
            & (tophat_max >= 65)
        )
        step_diffs = np.abs(np.diff(act_gray_stack.astype(np.int16), axis=0)) >= 40
        active_step_ratio = np.mean(np.count_nonzero(step_diffs & dynamic_px_mask[None, :, :], axis=2) >= 3, axis=0)

        # 2. Static high-contrast CCTV camera label mask
        static_osd_mask = (
            (act_median_gray >= 195)
            & (local_min <= 115)
            & (tophat_med >= 65)
            & (act_std_gray <= 12.0)
        )

        # 3. Per-frame red corner REC LED mask
        act_bgr_stack = bgr_stack[:, :, x0:x1, :]
        r_ch = act_bgr_stack[:, :, :, 2].astype(np.int16)
        gb_max = np.maximum(act_bgr_stack[:, :, :, 0], act_bgr_stack[:, :, :, 1]).astype(np.int16)
        per_frame_red = (r_ch >= EDGE_OVERLAY_RED_MIN_R) & ((r_ch - gb_max) >= EDGE_OVERLAY_RED_DOMINANCE)
        red_led_mask = np.sum(per_frame_red, axis=0) >= min(2, len(sampled_bgr))

        light_rows: set[int] = set()
        light_rows.update(
            self._find_corner_red_led_rows(red_led_mask[:light_band, :], 0, light_band, light_min_area, light_max_area)
        )
        light_rows.update(
            self._find_corner_red_led_rows(
                red_led_mask[height - light_band :, :], height - light_band, light_band, light_min_area, light_max_area
            )
        )

        def _classify_row(y: int) -> List[str]:
            tags: List[str] = []
            if y < black_top or y >= height - black_bottom:
                tags.append("black_border")

            if float(np.mean(act_median_gray[y, :] <= 20)) >= 0.60 and float(np.max(act_max_gray[y, :])) >= 185.0:
                bright_row = act_max_gray[y, :] >= 150
                if int(np.count_nonzero(bright_row[1:] != bright_row[:-1])) >= 4:
                    tags.append("hud_bar")

            dyn_row = dynamic_px_mask[y, :]
            if dyn_min_px <= int(np.count_nonzero(dyn_row)) <= int(active_w * 0.55) and float(active_step_ratio[y]) >= 0.30:
                if int(np.count_nonzero(dyn_row[1:] != dyn_row[:-1])) >= 4:
                    tags.append("dynamic_timestamp")

            st_row = static_osd_mask[y, :]
            if static_min_px <= int(np.count_nonzero(st_row)) <= int(active_w * 0.50):
                if int(np.count_nonzero(st_row[1:] != st_row[:-1])) >= 4:
                    tags.append("camera_text")

            if y in light_rows:
                tags.append("camera_light")
            return tags

        def _scan_edge(row_indices: List[int], pure_black_depth: int) -> Tuple[int, List[str]]:
            last_hit_offset = -1
            consecutive_clean = 0
            found_tags: set[str] = set()

            for offset, y in enumerate(row_indices):
                tags = _classify_row(y)
                if tags:
                    last_hit_offset = offset
                    consecutive_clean = 0
                    found_tags.update(tags)
                else:
                    consecutive_clean += 1
                    if consecutive_clean > (initial_gap if last_hit_offset < 0 else internal_gap):
                        break

            if last_hit_offset < 0:
                return 0, []
            if last_hit_offset >= (len(row_indices) - 2) and "black_border" not in found_tags:
                return (pure_black_depth, ["black_border"]) if pure_black_depth > 0 else (0, [])
            return min(max_band, last_hit_offset + 1 + padding), sorted(found_tags)

        top_cut, top_tags = _scan_edge(list(range(0, max_band)), black_top)
        bottom_cut, bottom_tags = _scan_edge(list(range(height - 1, height - 1 - max_band, -1)), black_bottom)
        left_tags = ["black_border"] if black_left > 0 else []
        right_tags = ["black_border"] if black_right > 0 else []

        margins = {"top": int(top_cut), "bottom": int(bottom_cut), "left": int(black_left), "right": int(black_right)}
        features = {"top": top_tags, "bottom": bottom_tags, "left": left_tags, "right": right_tags}

        if top_cut == 0 and bottom_cut == 0 and black_left == 0 and black_right == 0:
            return {
                "suggested_crop_box": None,
                "reliable": True,
                "valid_after_crop": True,
                "margins_px": margins,
                "detected_features": features,
                "reason": "No unnecessary borders or overlays detected; preserving full frame",
            }

        crop_w = (width - black_left - black_right)
        crop_h = (height - top_cut - bottom_cut)
        crop_w -= crop_w % 2
        crop_h -= crop_h % 2
        box = [int(black_left), int(top_cut), int(crop_w), int(crop_h)]

        if not self._is_valid_resolution(crop_w, crop_h):
            return {
                "suggested_crop_box": box,
                "reliable": False,
                "valid_after_crop": False,
                "margins_px": margins,
                "detected_features": features,
                "reason": (
                    f"Detected crop ({crop_w}x{crop_h}) falls below minimum "
                    f"{self.min_width}x{self.min_height}"
                ),
            }

        return {
            "suggested_crop_box": box,
            "reliable": True,
            "valid_after_crop": True,
            "margins_px": margins,
            "detected_features": features,
            "reason": (
                f"Detected edge artifacts (top={top_cut}px {top_tags}, bottom={bottom_cut}px {bottom_tags}, "
                f"left={black_left}px {left_tags}, right={black_right}px {right_tags})"
            ),
        }

    def validate_crop_box(self, video_width: int, video_height: int, crop_box: CropBox) -> Tuple[bool, str, CropBox]:
        x, y, w, h = (int(v) for v in crop_box)
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            return False, f"Invalid crop box: {crop_box}", (x, y, w, h)
        if x + w > video_width or y + h > video_height:
            return False, f"Crop box {crop_box} exceeds video dimensions ({video_width}x{video_height})", (x, y, w, h)

        even_w, even_h = w - (w % 2), h - (h % 2)
        if not self._is_valid_resolution(even_w, even_h):
            return (
                False,
                f"Post-crop resolution {even_w}x{even_h} falls below minimum "
                f"{self.min_width}x{self.min_height}; crop rejected",
                (x, y, even_w, even_h),
            )
        return True, f"Valid crop box {(x, y, even_w, even_h)}", (x, y, even_w, even_h)

    def plan_crop(self, video_path: Path, manual_crop_box: Optional[CropBox] = None) -> Dict[str, Any]:
        """Plan crop coordinates and verify >=512x512 compliance without encoding yet."""
        src = Path(video_path)
        info = get_video_info(src)
        selected_box: Optional[CropBox] = manual_crop_box or self.crop_box

        if selected_box is not None:
            ok, reason, norm = self.validate_crop_box(info["width"], info["height"], selected_box)
            return {
                "accepted": ok,
                "should_crop": ok,
                "crop_source": "manual_roi",
                "crop_box": list(norm if ok else selected_box),
                "reason": reason,
            }

        if not self.auto_crop_enabled:
            return {
                "accepted": True,
                "should_crop": False,
                "crop_source": "none",
                "crop_box": None,
                "reason": "Auto-crop disabled; preserving full frame",
            }

        suggestion = self.detect_crop(src)
        suggested = suggestion.get("suggested_crop_box")
        if suggested is not None:
            if suggestion.get("reliable") and suggestion.get("valid_after_crop"):
                return {
                    "accepted": True,
                    "should_crop": True,
                    "crop_source": "auto_edge_crop",
                    "crop_box": [int(v) for v in suggested],
                    "margins_px": suggestion.get("margins_px"),
                    "detected_features": suggestion.get("detected_features"),
                    "reason": suggestion["reason"],
                }
            if suggestion.get("valid_after_crop") is False:
                return {
                    "accepted": False,
                    "should_crop": False,
                    "crop_source": "auto_edge_crop",
                    "crop_box": [int(v) for v in suggested],
                    "reason": suggestion["reason"],
                }

        return {
            "accepted": True,
            "should_crop": False,
            "crop_source": "none",
            "crop_box": None,
            "reason": suggestion["reason"],
        }

    def crop_video(self, video_path: Path, output_path: Path, crop_box: CropBox) -> Path:
        """Apply validated spatial crop via FFmpeg without upscaling or distorting aspect ratio."""
        src = Path(video_path)
        info = get_video_info(src)
        ok, reason, norm_box = self.validate_crop_box(info["width"], info["height"], crop_box)
        if not ok:
            raise ValueError(reason)

        crop_video_ffmpeg(src, Path(output_path), norm_box, has_audio=bool(info.get("has_audio", False)))
        out_info = get_video_info(Path(output_path))
        if not self._is_valid_resolution(int(out_info["width"]), int(out_info["height"])):
            Path(output_path).unlink(missing_ok=True)
            raise ValueError(
                f"Post-crop resolution {out_info['width']}x{out_info['height']} "
                f"falls below minimum {self.min_width}x{self.min_height}"
            )
        return Path(output_path)

    def process_video(
        self,
        video_path: Path,
        output_path: Path,
        manual_crop_box: Optional[CropBox] = None,
        crop_plan: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute a pre-computed or freshly planned crop via FFmpeg."""
        src = Path(video_path)
        plan = crop_plan if crop_plan is not None else self.plan_crop(src, manual_crop_box=manual_crop_box)
        if not plan.get("accepted"):
            return {**plan, "applied": False, "output_path": None}
        if not plan.get("should_crop") or not plan.get("crop_box"):
            return {**plan, "applied": False, "output_path": str(src)}

        box: CropBox = tuple(int(v) for v in plan["crop_box"])  # type: ignore[assignment]
        try:
            cropped_path = self.crop_video(src, output_path, box)
        except ValueError as exc:
            return {**plan, "accepted": False, "applied": False, "output_path": None, "reason": str(exc)}

        cropped_info = get_video_info(cropped_path)
        return {
            **plan,
            "accepted": True,
            "applied": True,
            "post_crop_resolution": {"width": cropped_info["width"], "height": cropped_info["height"]},
            "output_path": str(cropped_path),
        }

    def save_crop_preview(self, video_path: Path, output_path: Path, crop_box: Optional[CropBox] = None) -> Path:
        """Save a visual preview image with 100px rulers and the planned/applied crop rectangle."""
        src = Path(video_path)
        info = get_video_info(src)
        cap = open_video_capture(src)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(info["frame_count"]) // 2))
            ret, frame = cap.read()
            if not ret or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
            if not ret or frame is None:
                raise IOError(f"Could not read preview frame from {src.name}")
        finally:
            cap.release()

        preview = frame.copy()
        h, w = preview.shape[:2]
        grid_color = (180, 180, 180)
        for gx in range(100, w, 100):
            cv2.line(preview, (gx, 0), (gx, 14), grid_color, 1)
            cv2.putText(preview, str(gx), (gx + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, grid_color, 1)
        for gy in range(100, h, 100):
            cv2.line(preview, (0, gy), (14, gy), grid_color, 1)
            cv2.putText(preview, str(gy), (2, gy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, grid_color, 1)

        if crop_box is not None:
            x, y, cw, ch = (int(v) for v in crop_box)
            shaded = (preview * 0.40).astype(np.uint8)
            x1, y1 = max(0, min(w, x)), max(0, min(h, y))
            x2, y2 = max(0, min(w, x + cw)), max(0, min(h, y + ch))
            shaded[y1:y2, x1:x2] = preview[y1:y2, x1:x2]
            preview = shaded
            cv2.rectangle(preview, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (0, 255, 0), 2)
            cv2.putText(
                preview,
                f"CROP: x={x}, y={y}, w={cw}, h={ch}",
                (x1 + 8, max(24, y1 + 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), preview):
            raise IOError(f"Failed to save crop preview to {out}")
        return out
