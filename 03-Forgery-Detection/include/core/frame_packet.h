#pragma once

#include <cstdint>
#include <opencv2/core.hpp>
#include <string>

namespace forgery {

// Video-level metadata extracted once when the file is opened.
struct VideoMeta {
    std::string filepath;
    std::string codec_name;
    int width = 0;
    int height = 0;
    double fps = 0.0;
    double duration_sec = 0.0;
    int64_t estimated_frames = 0; // Container/header estimate; never assume exact!
    int time_base_num = 0;        // Stream time_base numerator (e.g., 1)
    int time_base_den = 1;        // Stream time_base denominator (e.g., 15360)
    double time_base_sec = 0.0;   // time_base_num / time_base_den in seconds
};

// Self-owned per-frame packet passed sequentially through every feature module.
// y_frame owns its own contiguous CV_8UC1 buffer (independent from FFmpeg's decoder pool).
struct FramePacket {
    int index = 0;              // 0-based decoded frame order (always exact)
    bool has_pts = false;       // True only if container/decoder provided a real PTS
    int64_t pts = 0;            // Real presentation timestamp (meaningful only if has_pts == true)
    double timestamp_sec = 0.0; // Real PTS*time_base if has_pts, otherwise FPS-based estimate
    char pict_type = '?';       // 'I', 'P', 'B', etc.
    bool is_keyframe = false;   // True if AV_FRAME_FLAG_KEY is set
    cv::Mat y_frame;            // Original-resolution raw Y (luminance) plane, CV_8UC1
};

} // namespace forgery
