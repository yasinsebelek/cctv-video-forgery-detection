"""Hybrid motion detection combining Frame Differencing, MOG2, Pretrained YOLO, and Temporal Analysis."""

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config.settings import (
    MOTION_FRAME_DIFF_THRESHOLD,
    MOTION_GAUSSIAN_BLUR_KERNEL,
    MOTION_LIGHTING_DIFF_THRESHOLD,
    MOTION_LOCAL_BLOB_MIN_AREA_RATIO,
    MOTION_MIN_ACTIVITY_RATIO,
    MOTION_MIN_AREA_RATIO,
    MOTION_MIN_INTERVAL_GAP_SEC,
    MOTION_MOG2_BLOB_MIN_AREA_RATIO,
    MOTION_MOG2_DETECT_SHADOWS,
    MOTION_MOG2_HISTORY,
    MOTION_MOG2_MIN_AREA_RATIO,
    MOTION_MOG2_VAR_THRESHOLD,
    MOTION_MOG2_WARMUP_SEC,
    MOTION_MORPH_KERNEL_SIZE,
    MOTION_SAMPLE_RATE,
    MOTION_TEMPORAL_MAX_WINDOW_FRAMES,
    MOTION_TEMPORAL_MIN_WINDOW_FRAMES,
    MOTION_TEMPORAL_WINDOW_SEC,
    MOTION_TIMELINE_STEP_SEC,
    YOLO_BATCH_SIZE,
    YOLO_CONFIDENCE_THRESHOLD,
    YOLO_ENABLED,
    YOLO_IMG_SIZE,
    YOLO_MODEL_NAME,
    YOLO_MODEL_PATH,
    YOLO_SAMPLE_INTERVAL_SEC,
    YOLO_STATIC_DECOR_IOU_THRESHOLD,
    YOLO_STATIC_DECOR_MAX_CENTER_SHIFT_RATIO,
    YOLO_STATIC_DECOR_MAX_PIXEL_STD,
    YOLO_STATIC_DECOR_MIN_PRESENCE_RATIO,
    YOLO_TARGET_CLASSES,
)
from utils.video_utils import get_video_info, open_video_capture

logger = logging.getLogger(__name__)

_ANALYSIS_MAX_WIDTH = 640
_YOLO_MODEL_CACHE: Dict[str, Any] = {}


class MotionDetector:
    """Detects visual changes and active people/vehicles to separate motion from truly empty segments."""

    def __init__(
        self,
        diff_threshold: int = MOTION_FRAME_DIFF_THRESHOLD,
        min_area_ratio: float = MOTION_MIN_AREA_RATIO,
        local_blob_min_area_ratio: float = MOTION_LOCAL_BLOB_MIN_AREA_RATIO,
        sample_rate: int = MOTION_SAMPLE_RATE,
        mog2_history: int = MOTION_MOG2_HISTORY,
        mog2_var_threshold: float = MOTION_MOG2_VAR_THRESHOLD,
        mog2_detect_shadows: bool = MOTION_MOG2_DETECT_SHADOWS,
        mog2_min_area_ratio: float = MOTION_MOG2_MIN_AREA_RATIO,
        mog2_blob_min_area_ratio: float = MOTION_MOG2_BLOB_MIN_AREA_RATIO,
        mog2_warmup_sec: float = MOTION_MOG2_WARMUP_SEC,
        lighting_diff_threshold: float = MOTION_LIGHTING_DIFF_THRESHOLD,
        temporal_window_sec: float = MOTION_TEMPORAL_WINDOW_SEC,
        min_interval_gap_sec: float = MOTION_MIN_INTERVAL_GAP_SEC,
        min_activity_ratio: float = MOTION_MIN_ACTIVITY_RATIO,
        yolo_enabled: bool = YOLO_ENABLED,
        yolo_model_path: Path = YOLO_MODEL_PATH,
        yolo_confidence: float = YOLO_CONFIDENCE_THRESHOLD,
        yolo_sample_interval_sec: float = YOLO_SAMPLE_INTERVAL_SEC,
        yolo_target_classes: Tuple[int, ...] = YOLO_TARGET_CLASSES,
    ) -> None:
        self.diff_threshold = diff_threshold
        self.min_area_ratio = min_area_ratio
        self.local_blob_min_area_ratio = local_blob_min_area_ratio
        self.sample_rate = max(1, int(sample_rate))
        self.mog2_history = mog2_history
        self.mog2_var_threshold = mog2_var_threshold
        self.mog2_detect_shadows = mog2_detect_shadows
        self.mog2_min_area_ratio = mog2_min_area_ratio
        self.mog2_blob_min_area_ratio = mog2_blob_min_area_ratio
        self.mog2_warmup_sec = mog2_warmup_sec
        self.lighting_diff_threshold = lighting_diff_threshold
        self.temporal_window_sec = temporal_window_sec
        self.min_interval_gap_sec = min_interval_gap_sec
        self.min_activity_ratio = min_activity_ratio
        self.yolo_enabled = yolo_enabled
        self.yolo_model_path = Path(yolo_model_path)
        self.yolo_confidence = yolo_confidence
        self.yolo_sample_interval_sec = max(0.1, float(yolo_sample_interval_sec))
        self.yolo_target_classes = tuple(int(c) for c in yolo_target_classes)

    @staticmethod
    def _slice_roi(frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
        if roi is None:
            return frame
        fh, fw = frame.shape[:2]
        rx, ry, rw, rh = (int(v) for v in roi)
        x1, y1 = max(0, min(fw - 1, rx)), max(0, min(fh - 1, ry))
        x2, y2 = max(x1 + 1, min(fw, rx + rw)), max(y1 + 1, min(fh, ry + rh))
        return frame[y1:y2, x1:x2]

    @classmethod
    def _prepare_analysis_gray(
        cls,
        frame: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        frame = cls._slice_roi(frame, roi)
        h, w = frame.shape[:2]
        if w > _ANALYSIS_MAX_WIDTH:
            scale = _ANALYSIS_MAX_WIDTH / float(w)
            frame = cv2.resize(
                frame, (_ANALYSIS_MAX_WIDTH, max(2, int(round(h * scale)))), interpolation=cv2.INTER_AREA
            )
        return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), MOTION_GAUSSIAN_BLUR_KERNEL, 0)

    @staticmethod
    def _largest_blob_ratio(binary_mask: np.ndarray, total_pixels: float) -> float:
        if total_pixels <= 0 or cv2.countNonZero(binary_mask) == 0:
            return 0.0
        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        if num_labels <= 1:
            return 0.0
        return float(np.max(stats[1:, cv2.CC_STAT_AREA])) / total_pixels

    @staticmethod
    def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    def _load_yolo_model(self) -> Optional[Any]:
        if not self.yolo_enabled:
            return None
        cache_key = str(self.yolo_model_path)
        if cache_key in _YOLO_MODEL_CACHE:
            return _YOLO_MODEL_CACHE[cache_key]

        try:
            os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "cctv_yolo_cfg"))
            from ultralytics import YOLO
        except ImportError:
            logger.warning("ultralytics is not installed; continuing with classical motion analysis only.")
            return None

        source = str(self.yolo_model_path) if self.yolo_model_path.is_file() else YOLO_MODEL_NAME
        try:
            model = YOLO(source)
            _YOLO_MODEL_CACHE[cache_key] = model
            return model
        except Exception as exc:
            logger.warning("Failed to load YOLO model (%s): %s", source, exc)
            return None

    @staticmethod
    def _downscale_gray(cropped_bgr: np.ndarray) -> np.ndarray:
        h, w = cropped_bgr.shape[:2]
        if w > _ANALYSIS_MAX_WIDTH:
            scale = _ANALYSIS_MAX_WIDTH / float(w)
            cropped_bgr = cv2.resize(
                cropped_bgr, (_ANALYSIS_MAX_WIDTH, max(2, int(round(h * scale)))), interpolation=cv2.INTER_AREA
            )
        return cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2GRAY)

    def _run_yolo_batch(
        self,
        model: Any,
        batch_bgr: List[np.ndarray],
        total_area: float,
        names_map: Dict[int, Any],
        per_sample_dets: List[List[Dict[str, Any]]],
    ) -> None:
        if not batch_bgr:
            return
        results = model.predict(
            source=batch_bgr,
            conf=self.yolo_confidence,
            classes=list(self.yolo_target_classes),
            imgsz=YOLO_IMG_SIZE,
            verbose=False,
        )
        for res in results:
            dets: List[Dict[str, Any]] = []
            boxes = getattr(res, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                for coords, cls_id in zip(xyxy, cls_ids):
                    x1, y1, x2, y2 = (float(v) for v in coords)
                    dets.append(
                        {
                            "box": (x1, y1, x2, y2),
                            "cls_id": int(cls_id),
                            "cls_name": str(names_map.get(int(cls_id), cls_id)),
                            "area_ratio": max(0.0, (x2 - x1) * (y2 - y1)) / total_area,
                        }
                    )
            per_sample_dets.append(dets)
        batch_bgr.clear()

    def _finalize_yolo_occupancy(
        self,
        valid_indices: List[int],
        per_sample_dets: List[List[Dict[str, Any]]],
        sampled_grays: List[np.ndarray],
        roi_w: int,
        roi_h: int,
        step_frames: int,
        frame_indices: List[int],
    ) -> Tuple[List[bool], List[float], Dict[str, Any]]:
        """Filter permanent static decor (mannequins/parked cars) and align YOLO occupancy to frame_indices."""
        n_frames = len(frame_indices)
        if not valid_indices or roi_w <= 0 or roi_h <= 0:
            return [False] * n_frames, [0.0] * n_frames, {"enabled": True, "sampled_frames": 0, "occupied_samples": 0}

        tracks: List[Dict[str, Any]] = []
        for s_idx, dets in enumerate(per_sample_dets):
            for det in dets:
                matched, best_iou = None, 0.0
                for tr in tracks:
                    if tr["cls_id"] == det["cls_id"]:
                        iou = self._box_iou(tr["ref_box"], det["box"])
                        if iou >= YOLO_STATIC_DECOR_IOU_THRESHOLD and iou > best_iou:
                            best_iou, matched = iou, tr
                center = ((det["box"][0] + det["box"][2]) * 0.5, (det["box"][1] + det["box"][3]) * 0.5)
                if matched is not None:
                    matched["sample_ids"].add(s_idx)
                    matched["centers"].append(center)
                    det["track_id"] = matched["id"]
                else:
                    tid = len(tracks)
                    tracks.append({"id": tid, "cls_id": det["cls_id"], "ref_box": det["box"], "sample_ids": {s_idx}, "centers": [center]})
                    det["track_id"] = tid

        num_samples = len(valid_indices)
        static_decor_ids: set[int] = set()
        candidate_tracks = [
            tr for tr in tracks
            if (len(tr["sample_ids"]) / max(1, num_samples)) >= YOLO_STATIC_DECOR_MIN_PRESENCE_RATIO
        ]
        if candidate_tracks and sampled_grays:
            gray_stack = np.stack(sampled_grays, axis=0)
            gh, gw = gray_stack.shape[1], gray_stack.shape[2]
            sx, sy = gw / max(1.0, float(roi_w)), gh / max(1.0, float(roi_h))
            for tr in candidate_tracks:
                centers = np.array(tr["centers"], dtype=float)
                shift = max(float(np.std(centers[:, 0])) / max(1.0, float(roi_w)), float(np.std(centers[:, 1])) / max(1.0, float(roi_h)))
                if shift <= YOLO_STATIC_DECOR_MAX_CENTER_SHIFT_RATIO:
                    bx1 = max(0, min(gw - 1, int(round(tr["ref_box"][0] * sx))))
                    by1 = max(0, min(gh - 1, int(round(tr["ref_box"][1] * sy))))
                    bx2 = max(bx1 + 1, min(gw, int(round(tr["ref_box"][2] * sx))))
                    by2 = max(by1 + 1, min(gh, int(round(tr["ref_box"][3] * sy))))
                    if float(np.mean(np.std(gray_stack[:, by1:by2, bx1:bx2], axis=0))) <= YOLO_STATIC_DECOR_MAX_PIXEL_STD:
                        static_decor_ids.add(tr["id"])

        sample_occupied: List[bool] = []
        sample_scores: List[float] = []
        class_counts: Dict[str, int] = {}
        max_concurrent = 0

        for dets in per_sample_dets:
            active = [d for d in dets if d.get("track_id") not in static_decor_ids]
            sample_occupied.append(len(active) > 0)
            sample_scores.append(sum(d["area_ratio"] for d in active))
            max_concurrent = max(max_concurrent, len(active))
            for d in active:
                class_counts[d["cls_name"]] = class_counts.get(d["cls_name"], 0) + 1

        half_step = step_frames * 0.55
        yolo_flags = [False] * n_frames
        yolo_scores = [0.0] * n_frames
        sample_arr = np.array(valid_indices, dtype=int)

        for out_i, f_idx in enumerate(frame_indices):
            pos = int(np.searchsorted(sample_arr, f_idx))
            best_s, best_dist = None, float("inf")
            for cand in (pos - 1, pos):
                if 0 <= cand < len(valid_indices):
                    dist = abs(f_idx - valid_indices[cand])
                    if dist < best_dist:
                        best_dist, best_s = dist, cand
            if best_s is not None and best_dist <= half_step:
                yolo_flags[out_i] = sample_occupied[best_s]
                yolo_scores[out_i] = sample_scores[best_s]

        occupied_samples = sum(1 for x in sample_occupied if x)
        return yolo_flags, yolo_scores, {
            "enabled": True,
            "model": self.yolo_model_path.name if self.yolo_model_path.is_file() else YOLO_MODEL_NAME,
            "sampled_frames": num_samples,
            "occupied_samples": occupied_samples,
            "occupancy_ratio": round(occupied_samples / max(1, num_samples), 4),
            "static_decor_filtered_count": len(static_decor_ids),
            "max_concurrent_objects": max_concurrent,
            "detected_class_counts": class_counts,
        }

    @staticmethod
    def _compute_temporal_window(effective_fps: float, window_sec: float) -> Tuple[int, int]:
        raw = int(round(max(1.0, effective_fps) * window_sec))
        win = max(MOTION_TEMPORAL_MIN_WINDOW_FRAMES, min(MOTION_TEMPORAL_MAX_WINDOW_FRAMES, raw))
        if win % 2 == 0:
            win = min(MOTION_TEMPORAL_MAX_WINDOW_FRAMES, win + 1)
        return win, (win // 2) + 1

    @staticmethod
    def _apply_temporal_filter(raw_flags: List[bool], window: int, min_active: int) -> List[bool]:
        n = len(raw_flags)
        if n == 0 or window <= 1 or n < min_active:
            return list(raw_flags)
        half = window // 2
        filtered: List[bool] = []
        for idx in range(n):
            start, end = max(0, idx - half), min(n, idx + half + 1)
            required = min(min_active, max(1, ((end - start) + 1) // 2))
            filtered.append(sum(1 for f in raw_flags[start:end] if f) >= required)
        return filtered

    def _bridge_short_gaps(self, flags: List[bool], effective_fps: float) -> List[bool]:
        if not flags or effective_fps <= 0 or self.min_interval_gap_sec <= 0:
            return list(flags)
        max_gap = int(round(self.min_interval_gap_sec * effective_fps))
        if max_gap <= 0:
            return list(flags)
        bridged, n, idx = list(flags), len(flags), 0
        while idx < n:
            if not bridged[idx]:
                gap_start = idx
                while idx < n and not bridged[idx]:
                    idx += 1
                if gap_start > 0 and idx < n and (idx - gap_start) <= max_gap:
                    for pos in range(gap_start, idx):
                        bridged[pos] = True
            else:
                idx += 1
        return bridged

    @staticmethod
    def _extract_intervals(
        frame_indices: List[int],
        flags: List[bool],
        scores: List[float],
        fps: float,
        total_frames: int,
        target_state: bool,
    ) -> List[Dict[str, Any]]:
        intervals: List[Dict[str, Any]] = []
        n, idx = len(flags), 0
        while idx < n:
            if flags[idx] == target_state:
                run_start = idx
                while idx < n and flags[idx] == target_state:
                    idx += 1
                run_end = idx - 1
                start_f, end_f = frame_indices[run_start], frame_indices[run_end]
                next_f = frame_indices[idx] if idx < n else min(total_frames, end_f + 1)
                start_t = start_f / fps if fps > 0 else 0.0
                end_t = next_f / fps if fps > 0 else 0.0
                run_scores = scores[run_start : run_end + 1]
                intervals.append(
                    {
                        "start_frame": int(start_f),
                        "end_frame": int(end_f),
                        "frame_count": int(end_f - start_f + 1),
                        "start_time_sec": round(start_t, 4),
                        "end_time_sec": round(end_t, 4),
                        "duration_sec": round(max(0.0, end_t - start_t), 4),
                        "mean_motion_score": round(float(np.mean(run_scores)) if run_scores else 0.0, 6),
                    }
                )
            else:
                idx += 1
        return intervals

    @staticmethod
    def _build_timeline(
        frame_indices: List[int],
        scores: List[float],
        flags: List[bool],
        fps: float,
        step_sec: float = MOTION_TIMELINE_STEP_SEC,
    ) -> Dict[str, List[Any]]:
        if not frame_indices or fps <= 0:
            return {"timestamps_sec": [], "motion_scores": [], "is_motion": []}
        step = max(1, int(round(step_sec * fps)))
        timestamps, binned_scores, binned_flags = [], [], []
        for start in range(0, len(frame_indices), step):
            end = min(len(frame_indices), start + step)
            mid = (start + end - 1) // 2
            timestamps.append(round(frame_indices[mid] / fps, 3))
            binned_scores.append(round(float(np.mean(scores[start:end])), 6))
            binned_flags.append(1 if (sum(1 for f in flags[start:end] if f) / max(1, end - start)) >= 0.5 else 0)
        return {"timestamps_sec": timestamps, "motion_scores": binned_scores, "is_motion": binned_flags}

    def detect_motion(
        self,
        video_path: Path,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, Any]:
        """Run hybrid motion + pretrained YOLO occupancy analysis inside optional ROI."""
        path = Path(video_path)
        info = get_video_info(path)
        fps = float(info["fps"])
        expected_frames = int(info["frame_count"])
        effective_fps = fps / self.sample_rate if fps > 0 else 0.0

        mog2_warmup = max(3, int(round(max(1.0, effective_fps) * self.mog2_warmup_sec)))
        temp_win, temp_min = self._compute_temporal_window(effective_fps, self.temporal_window_sec)

        cap = open_video_capture(path)
        bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=self.mog2_history,
            varThreshold=self.mog2_var_threshold,
            detectShadows=self.mog2_detect_shadows,
        )
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MOTION_MORPH_KERNEL_SIZE, MOTION_MORPH_KERNEL_SIZE))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        frame_indices: List[int] = []
        base_flags: List[bool] = []
        base_scores: List[float] = []
        prev_gray: Optional[np.ndarray] = None
        prev_brightness: Optional[float] = None
        frame_idx = 0
        sampled_count = 0

        # Single-pass streaming YOLO state (avoids 2nd video pass, random seeks, and full-res frame buffering)
        yolo_model = self._load_yolo_model() if (self.yolo_enabled and fps > 0) else None
        yolo_step = max(1, int(round(fps * self.yolo_sample_interval_sec))) if fps > 0 else 1
        yolo_names = getattr(yolo_model, "names", {}) or {} if yolo_model is not None else {}
        yolo_batch_bgr: List[np.ndarray] = []
        yolo_valid_indices: List[int] = []
        yolo_sampled_grays: List[np.ndarray] = []
        yolo_per_sample_dets: List[List[Dict[str, Any]]] = []
        yolo_roi_w = yolo_roi_h = 0
        last_frame_raw: Optional[np.ndarray] = None
        last_frame_idx = -1

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if yolo_model is not None:
                    last_frame_raw = frame
                    last_frame_idx = frame_idx
                    if frame_idx % yolo_step == 0:
                        cropped = self._slice_roi(frame, roi)
                        yolo_roi_h, yolo_roi_w = cropped.shape[:2]
                        yolo_batch_bgr.append(cropped)
                        yolo_valid_indices.append(frame_idx)
                        yolo_sampled_grays.append(self._downscale_gray(cropped))
                        if len(yolo_batch_bgr) >= YOLO_BATCH_SIZE:
                            self._run_yolo_batch(
                                yolo_model, yolo_batch_bgr, float(yolo_roi_w * yolo_roi_h), yolo_names, yolo_per_sample_dets
                            )

                if frame_idx % self.sample_rate != 0:
                    frame_idx += 1
                    continue

                blurred = self._prepare_analysis_gray(frame, roi=roi)
                total_px = float(blurred.size)
                brightness = float(np.mean(blurred))

                diff_ratio = diff_blob = lighting_diff = 0.0
                if prev_gray is not None:
                    _, dm = cv2.threshold(cv2.absdiff(blurred, prev_gray), self.diff_threshold, 255, cv2.THRESH_BINARY)
                    dm = cv2.morphologyEx(cv2.morphologyEx(dm, cv2.MORPH_OPEN, k_open), cv2.MORPH_CLOSE, k_close)
                    diff_ratio = float(cv2.countNonZero(dm)) / total_px
                    diff_blob = self._largest_blob_ratio(dm, total_px)
                    if prev_brightness is not None:
                        lighting_diff = abs(brightness - prev_brightness)

                fg = (bg_sub.apply(blurred) > 0).astype(np.uint8) * 255
                fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open), cv2.MORPH_CLOSE, k_close)
                mog2_ratio = float(cv2.countNonZero(fg)) / total_px
                mog2_blob = self._largest_blob_ratio(fg, total_px)

                mog2_ready = sampled_count >= mog2_warmup
                active = bool(
                    diff_ratio >= self.min_area_ratio
                    or diff_blob >= self.local_blob_min_area_ratio
                    or (mog2_ready and (mog2_ratio >= self.mog2_min_area_ratio or mog2_blob >= self.mog2_blob_min_area_ratio))
                    or lighting_diff >= self.lighting_diff_threshold
                )
                score = max(diff_ratio, mog2_ratio if mog2_ready else 0.0, lighting_diff / 255.0)

                frame_indices.append(frame_idx)
                base_flags.append(active)
                base_scores.append(score)
                prev_gray, prev_brightness = blurred, brightness
                sampled_count += 1
                frame_idx += 1
        finally:
            cap.release()

        actual_frames = frame_idx if frame_idx > 0 else expected_frames
        duration_sec = actual_frames / fps if fps > 0 else info["duration_sec"]

        if yolo_model is not None:
            if last_frame_raw is not None and last_frame_idx > 0 and (
                not yolo_valid_indices or yolo_valid_indices[-1] != last_frame_idx
            ):
                cropped = self._slice_roi(last_frame_raw, roi)
                yolo_roi_h, yolo_roi_w = cropped.shape[:2]
                yolo_batch_bgr.append(cropped)
                yolo_valid_indices.append(last_frame_idx)
                yolo_sampled_grays.append(self._downscale_gray(cropped))
            last_frame_raw = None
            if yolo_batch_bgr and yolo_roi_w > 0 and yolo_roi_h > 0:
                self._run_yolo_batch(
                    yolo_model, yolo_batch_bgr, float(yolo_roi_w * yolo_roi_h), yolo_names, yolo_per_sample_dets
                )
            yolo_flags, yolo_scores, yolo_summary = self._finalize_yolo_occupancy(
                yolo_valid_indices, yolo_per_sample_dets, yolo_sampled_grays, yolo_roi_w, yolo_roi_h, yolo_step, frame_indices
            )
            yolo_sampled_grays.clear()
        else:
            yolo_flags, yolo_scores, yolo_summary = [False] * len(frame_indices), [0.0] * len(frame_indices), {"enabled": False}
        raw_flags = [bool(b or y) for b, y in zip(base_flags, yolo_flags)]
        active_scores = [max(s, ys) for s, ys in zip(base_scores, yolo_scores)]

        final_flags = self._bridge_short_gaps(
            self._apply_temporal_filter(raw_flags, temp_win, temp_min), effective_fps
        )
        motion_intervals = self._extract_intervals(frame_indices, final_flags, active_scores, fps, actual_frames, True)
        static_intervals = self._extract_intervals(frame_indices, final_flags, active_scores, fps, actual_frames, False)

        total_motion = sum(seg["duration_sec"] for seg in motion_intervals)
        total_static = sum(seg["duration_sec"] for seg in static_intervals)
        motion_ratio = (total_motion / duration_sec) if duration_sec > 0 else 0.0
        static_ratio = (total_static / duration_sec) if duration_sec > 0 else 0.0

        return {
            "file_name": path.name,
            "methods_used": [
                "frame_differencing_global_and_blob",
                "mog2_background_subtraction_global_and_blob",
                *(["pretrained_yolo_object_occupancy"] if yolo_summary.get("enabled") else []),
                "lighting_change_detection",
                "fps_adaptive_temporal_consistency",
            ],
            "analysis_roi": list(roi) if roi is not None else None,
            "fps": round(fps, 4),
            "total_frames": int(actual_frames),
            "duration_sec": round(duration_sec, 4),
            "has_motion": bool(motion_ratio >= self.min_activity_ratio and len(motion_intervals) > 0),
            "total_motion_sec": round(total_motion, 4),
            "total_static_sec": round(total_static, 4),
            "motion_ratio": round(motion_ratio, 4),
            "static_ratio": round(static_ratio, 4),
            "motion_intervals": motion_intervals,
            "static_intervals": static_intervals,
            "longest_motion_interval": max(motion_intervals, key=lambda x: x["duration_sec"], default=None),
            "longest_static_interval": max(static_intervals, key=lambda x: x["duration_sec"], default=None),
            "yolo_occupancy": yolo_summary,
            # Kept in memory for plotting; stripped before saving compact JSON reports
            "_timeline": self._build_timeline(frame_indices, active_scores, final_flags, fps),
        }
