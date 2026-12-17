"""Matplotlib plotting utilities for final motion vs. static video timelines."""

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from utils.io_utils import ensure_dir


def save_motion_graph(
    motion_analysis: Dict[str, Any],
    output_path: Path,
    timeline: Optional[Dict[str, Any]] = None,
    background_selection: Optional[Dict[str, Any]] = None,
) -> Path:
    """Render and save a PNG chart showing motion/occupied vs. static/empty segments."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cctv_mpl_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    path = Path(output_path)
    ensure_dir(path.parent)

    duration_sec = float(motion_analysis.get("duration_sec", 0.0))
    motion_intervals = motion_analysis.get("motion_intervals", [])
    static_intervals = motion_analysis.get("static_intervals", [])
    tl = timeline if timeline is not None else motion_analysis.get("timeline", {})
    timestamps = tl.get("timestamps_sec", [])
    scores = tl.get("motion_scores", [])

    file_name = motion_analysis.get("file_name", path.stem)
    motion_sec = float(motion_analysis.get("total_motion_sec", 0.0))
    static_sec = float(motion_analysis.get("total_static_sec", 0.0))
    motion_pct = float(motion_analysis.get("motion_ratio", 0.0)) * 100.0
    static_pct = float(motion_analysis.get("static_ratio", 0.0)) * 100.0

    fig, (ax_score, ax_bar) = plt.subplots(
        2,
        1,
        figsize=(14, 6),
        gridspec_kw={"height_ratios": [3.2, 1.0]},
        sharex=True,
    )
    fig.patch.set_facecolor("#ffffff")

    selected_interval = (background_selection or {}).get("selected_interval")

    def _is_selected(seg: Dict[str, Any]) -> bool:
        return (
            selected_interval is not None
            and abs(float(seg["start_time_sec"]) - float(selected_interval["start_time_sec"])) < 1e-3
            and abs(float(seg["end_time_sec"]) - float(selected_interval["end_time_sec"])) < 1e-3
        )

    for seg in static_intervals:
        best = _is_selected(seg)
        ax_score.axvspan(
            seg["start_time_sec"],
            seg["end_time_sec"],
            color="#16a34a" if best else "#86efac",
            alpha=0.28 if best else 0.22,
            lw=0,
        )
    for seg in motion_intervals:
        ax_score.axvspan(seg["start_time_sec"], seg["end_time_sec"], color="#ef4444", alpha=0.24, lw=0)

    if timestamps and scores:
        ax_score.plot(timestamps, scores, color="#1e293b", linewidth=1.6, label="Motion / Occupancy Score")
        ax_score.fill_between(timestamps, scores, color="#334155", alpha=0.10)

    bg_ts = (background_selection or {}).get("timestamp_sec")
    bg_idx = (background_selection or {}).get("frame_index")
    if bg_ts is not None and (background_selection or {}).get("found"):
        ax_score.axvline(
            float(bg_ts),
            color="#1d4ed8",
            linestyle="--",
            linewidth=1.8,
            label=f"Selected Background Frame (#{bg_idx} @ {float(bg_ts):.2f}s)",
        )
        ax_bar.axvline(float(bg_ts), color="#1d4ed8", linestyle="--", linewidth=1.8)

    ax_score.set_ylabel("Motion / Change Score", fontsize=10, fontweight="bold")
    ax_score.grid(True, linestyle=":", alpha=0.45)
    ax_score.set_xlim(0, max(duration_sec, 1.0))

    for seg in static_intervals:
        start_s, dur_s = float(seg["start_time_sec"]), float(seg["duration_sec"])
        best = _is_selected(seg)
        ax_bar.barh(0, dur_s, left=start_s, height=0.62, color="#15803d" if best else "#4ade80", edgecolor="#ffffff", linewidth=0.8)
        if dur_s >= max(2.5, duration_sec * 0.06):
            ax_bar.text(
                start_s + dur_s / 2.0,
                0,
                f"Static\n{dur_s:.1f}s",
                ha="center",
                va="center",
                color="#ffffff" if best else "#052e16",
                fontsize=8,
                fontweight="bold",
            )

    for seg in motion_intervals:
        start_s, dur_s = float(seg["start_time_sec"]), float(seg["duration_sec"])
        ax_bar.barh(0, dur_s, left=start_s, height=0.62, color="#dc2626", edgecolor="#ffffff", linewidth=0.8)
        if dur_s >= max(2.5, duration_sec * 0.06):
            ax_bar.text(
                start_s + dur_s / 2.0,
                0,
                f"Motion\n{dur_s:.1f}s",
                ha="center",
                va="center",
                color="#ffffff",
                fontsize=8,
                fontweight="bold",
            )

    ax_bar.set_yticks([])
    ax_bar.set_ylim(-0.5, 0.5)
    ax_bar.set_xlabel("Time (seconds)", fontsize=10, fontweight="bold")
    ax_bar.set_ylabel("State", fontsize=10, fontweight="bold")
    ax_bar.grid(True, axis="x", linestyle=":", alpha=0.45)

    legend_handles = [
        mpatches.Patch(color="#dc2626", alpha=0.75, label=f"Motion / Occupied ({motion_sec:.1f}s / {motion_pct:.1f}%)"),
        mpatches.Patch(color="#4ade80", alpha=0.85, label=f"Static / Empty ({static_sec:.1f}s / {static_pct:.1f}%)"),
        mpatches.Patch(color="#15803d", alpha=0.90, label="Longest Static Interval"),
    ]
    line_handles, _ = ax_score.get_legend_handles_labels()
    ax_score.legend(handles=legend_handles + line_handles, loc="upper right", fontsize=8.5, framealpha=0.92, ncol=2)

    fig.suptitle(
        f"{file_name} — Final Video Motion / Static Analysis (Duration: {duration_sec:.2f}s)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(path), dpi=150)
    plt.close(fig)
    return path
