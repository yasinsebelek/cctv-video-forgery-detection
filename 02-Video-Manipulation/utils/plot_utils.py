"""Ground-truth timeline and preview plotting utilities for Phase 2 manipulations."""

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.io_utils import ensure_dir


def save_manipulation_timeline_graph(
    video_name: str,
    method: str,
    duration_sec: float,
    variant_reports: List[Dict[str, Any]],
    output_path: Path,
    roi_info: Optional[Dict[str, Any]] = None,
) -> Path:
    """Plot a stacked ground-truth timeline for Temporal Looping, Frame Freezing, or Region Freezing."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cctv_mpl_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    out = Path(output_path)
    ensure_dir(out.parent)

    n = max(1, len(variant_reports))
    fig, ax = plt.subplots(figsize=(14, 1.35 * n + 1.9))
    fig.patch.set_facecolor("#ffffff")

    y_labels: List[str] = []
    for idx, rep in enumerate(variant_reports):
        y = n - 1 - idx
        y_labels.append(rep.get("variant", f"variant_{idx}"))

        # Base bar: untouched authentic video (blue)
        ax.barh(y, duration_sec, left=0.0, height=0.56, color="#3b82f6", alpha=0.80, edgecolor="#ffffff")

        if method == "temporal_looping":
            bar_color = "#dc2626"
            tag = f"Sahte ({rep.get('loop_mode')})"
        elif method == "frame_freezing":
            is_noisy = rep.get("noise_mode") == "noisy"
            bar_color = "#b91c1c" if is_noisy else "#dc2626"
            tag = "Donmuş (Gürültülü)" if is_noisy else "Donmuş (Saf)"
        else:
            is_noisy = rep.get("noise_mode") == "noisy"
            bar_color = "#7c3aed" if is_noisy else "#ea580c"
            tag = "Bölgesel + Gürültü" if is_noisy else "Bölgesel (Saf)"

        for seg in rep.get("manipulated_intervals", []):
            s = float(seg["start_time_sec"])
            d = float(seg["duration_sec"])
            ax.barh(y, d, left=s, height=0.56, color=bar_color, alpha=0.92, edgecolor="#ffffff", linewidth=0.8)
            if d >= max(3.0, duration_sec * 0.08):
                ax.text(
                    s + d / 2.0,
                    y,
                    f"{tag}\n{s:.1f}s – {s + d:.1f}s",
                    ha="center",
                    va="center",
                    color="#ffffff",
                    fontsize=8,
                    fontweight="bold",
                )

        # Source marker: green dashed box for 3-5s static segment OR vertical diamond for single static frame
        src_seg = rep.get("source_static_segment")
        src_frame = rep.get("frozen_source_frame")
        if src_seg:
            rect = mpatches.Rectangle(
                (float(src_seg["start_time_sec"]), y - 0.34),
                float(src_seg["duration_sec"]),
                0.68,
                linewidth=2.0,
                edgecolor="#15803d",
                facecolor="#22c55e",
                alpha=0.28,
                linestyle="--",
            )
            ax.add_patch(rect)
        elif src_frame is not None:
            src_t = float(src_frame["time_sec"])
            ax.vlines(src_t, y - 0.36, y + 0.36, colors="#15803d", linestyles="--", linewidth=2.2, zorder=5)
            ax.scatter([src_t], [y], color="#22c55e", edgecolors="#14532d", s=42, marker="D", zorder=6)

    ax.set_yticks(list(range(n - 1, -1, -1)))
    ax.set_yticklabels(y_labels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, max(duration_sec, 1.0))
    ax.set_xlabel("Zaman (saniye)", fontsize=10, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)

    if method == "temporal_looping":
        handles = [
            mpatches.Patch(color="#3b82f6", alpha=0.80, label="Orijinal Gerçek Kısım"),
            mpatches.Patch(color="#dc2626", alpha=0.92, label="Manipüle Edilen Kısım (Döngü)"),
            mpatches.Patch(facecolor="#22c55e", edgecolor="#15803d", linestyle="--", linewidth=1.8, alpha=0.45, label="Kaynak Alınan Durağan Kesit (3-5s)"),
        ]
        title = f"{video_name} — Temporal Frame Looping Ground-Truth Özeti"
    elif method == "frame_freezing":
        handles = [
            mpatches.Patch(color="#3b82f6", alpha=0.80, label="Orijinal Gerçek Kısım"),
            mpatches.Patch(color="#dc2626", alpha=0.92, label="Dondurulmuş Kısım (Saf)"),
            mpatches.Patch(color="#b91c1c", alpha=0.92, label="Dondurulmuş Kısım (+ Sensör Gürültüsü)"),
            mlines.Line2D([], [], color="#15803d", linestyle="--", marker="D", markerfacecolor="#22c55e", markersize=6, linewidth=2.0, label="Kaynak Alınan Durağan Kare"),
        ]
        title = f"{video_name} — Single Frame Freezing Ground-Truth Özeti"
    else:
        handles = [
            mpatches.Patch(color="#3b82f6", alpha=0.80, label="Orijinal Gerçek Kısım"),
            mpatches.Patch(color="#ea580c", alpha=0.92, label="Bölgesel Dondurma (Saf)"),
            mpatches.Patch(color="#7c3aed", alpha=0.92, label="Bölgesel Dondurma (+ Gürültü & Işık)"),
            mlines.Line2D([], [], color="#15803d", linestyle="--", marker="D", markerfacecolor="#22c55e", markersize=6, linewidth=2.0, label="Kaynak Durağan Kare"),
        ]
        roi_str = (
            f" (ROI=({roi_info['x']}, {roi_info['y']}, {roi_info['w']}x{roi_info['h']}) | Alan=%{roi_info['area_ratio'] * 100:.1f})"
            if roi_info
            else ""
        )
        title = f"{video_name} — Region Freezing Ground-Truth Özeti{roi_str}"

    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=len(handles), fontsize=8.4, framealpha=0.95)
    fig.suptitle(title, fontsize=12.0, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    return out


def save_region_preview_image(
    video_name: str,
    orig_bgr: Any,
    forged_bgr: Any,
    binary_mask: Any,
    roi_info: Dict[str, Any],
    preview_frame_idx: int,
    preview_time_sec: float,
    output_path: Path,
) -> Path:
    """Save a 3-panel preview: Original (with ROI box) | Region-Frozen Result | Binary GT Mask."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cctv_mpl_cache"))
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    out = Path(output_path)
    ensure_dir(out.parent)

    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    forged_rgb = cv2.cvtColor(forged_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    fig.patch.set_facecolor("#ffffff")

    x, y, w, h = int(roi_info["x"]), int(roi_info["y"]), int(roi_info["w"]), int(roi_info["h"])

    axes[0].imshow(orig_rgb)
    axes[0].add_patch(
        mpatches.Rectangle((x, y), w, h, linewidth=2.2, edgecolor="#ef4444", facecolor="none", linestyle="--")
    )
    axes[0].set_title(f"Orijinal Kare (#{preview_frame_idx}, {preview_time_sec:.1f}s)", fontsize=10.5, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(forged_rgb)
    axes[1].set_title("Bölgesel Dondurma Sonrası (Dikişsiz)", fontsize=10.5, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(binary_mask, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(f"Ground-Truth Maske (Alan: %{roi_info['area_ratio'] * 100:.1f})", fontsize=10.5, fontweight="bold")
    axes[2].axis("off")

    fig.suptitle(
        f"{video_name} — Region Freezing Önizleme | ROI=({x}, {y}, {w}x{h}) [{roi_info['selection_mode']}]",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    return out
