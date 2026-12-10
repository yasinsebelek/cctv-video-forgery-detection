"""Configuration settings for Phase 2: CCTV Video Manipulation."""

from pathlib import Path

# Project & unified root Dataset paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
DATASET_DIR = PROJECT_ROOT / "Dataset"
OUTPUT_DIR = DATASET_DIR / "output"

# Phase 2 reads prepared authentic videos and writes manipulations into the same Dataset/output/<video_name>/
PHASE1_OUTPUT_DIR = OUTPUT_DIR

# Per-video subfolder names inside Dataset/output/<video_name>/
VIDEOS_SUBDIR = "videos"
AUTHENTIC_SUBDIR = "authentic"
METADATA_SUBDIR = "metadata"
PREPARATION_SUBDIR = "preparation"

# Method folder names inside Dataset/output/<video_name>/{videos,metadata}/
METHOD_TEMPORAL_LOOPING = "temporal_looping"
METHOD_FRAME_FREEZING = "frame_freezing"
METHOD_REGION_FREEZING = "region_freezing"

# Video encoding settings (match Phase 1 codec/quality to prevent bitrate shortcuts in Phase 3)
FFMPEG_BINARY = "ffmpeg"
FFPROBE_BINARY = "ffprobe"
OUTPUT_VIDEO_CODEC = "libx264"
OUTPUT_VIDEO_EXTENSION = ".mp4"
OUTPUT_VIDEO_CRF = 18
OUTPUT_VIDEO_PRESET = "medium"
OUTPUT_PIXEL_FORMAT = "yuv420p"

# Method 1: Temporal Frame Looping settings
LOOP_SOURCE_MIN_SEC = 3.0
LOOP_SOURCE_MAX_SEC = 5.0
LOOP_SOURCE_TARGET_SEC = 4.5
LOOP_EDGE_SAFETY_MARGIN_SEC = 0.25

# Partial manipulation bounds (ensures partial mode stays distinct from full-video mode)
PARTIAL_MIN_DURATION_SEC = 3.0
PARTIAL_MAX_DURATION_SEC = 15.0
PARTIAL_MAX_VIDEO_RATIO = 0.35
PARTIAL_CROSSFADE_FRAMES = 6

# Available Temporal Frame Looping variants (2x2 matrix: scope x loop_mode)
LOOPING_VARIANTS = (
    "full_forward",
    "full_pingpong",
    "partial_forward",
    "partial_pingpong",
)

# Method 2: Single Frame Freezing settings
FREEZING_VARIANTS = (
    "full_pure",
    "full_noisy",
    "partial_pure",
    "partial_noisy",
)
FREEZE_NOISE_MIN_SIGMA = 1.2
FREEZE_NOISE_MAX_SIGMA = 5.0
FREEZE_NOISE_DEFAULT_SIGMA = 2.0
FREEZE_NOISE_LUMA_WEIGHT = 0.75  # 75% correlated luma + 25% independent per-channel chroma
FREEZE_NOISE_SAMPLE_PAIRS = 25
FREEZE_NOISE_SEED = 42

# Method 3: Region Freezing (Spatial-Temporal Splicing) settings
REGION_VARIANTS = (
    "full_pure",
    "full_noisy",
    "partial_pure",
    "partial_noisy",
)
REGION_MIN_AREA_RATIO = 0.04
REGION_MAX_AREA_RATIO = 0.35
REGION_PADDING_RATIO = 0.12
REGION_FEATHER_PX = 12
REGION_BOUNDARY_RING_PX = 8
REGION_ILLUMINATION_MATCH_STRENGTH = 0.75
REGION_ILLUMINATION_MAX_SHIFT = 18.0
REGION_HEATMAP_SAMPLE_FRAMES = 45
