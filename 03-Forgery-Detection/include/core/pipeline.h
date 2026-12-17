#pragma once

#include "core/dataset_scanner.h"
#include "core/feature_module.h"
#include "core/frame_packet.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace forgery {

// Combined execution result of the 7 forensic modules on a single video
struct VideoRunResult {
    bool ok = false;
    std::string error_msg;
    VideoMeta meta;
    int total_frames = 0;
    int count_i = 0;
    int count_p = 0;
    int count_b = 0;
    int missing_pts = 0;
    int non_monotonic_pts = 0;
    double elapsed_ms = 0.0;
    std::vector<std::pair<std::string, double>> features;
};

// Analysis pipeline running all 7 modules in a single-pass streaming loop
class AnalysisPipeline {
public:
    // Creates 7 independent feature modules per video (or per parallel thread)
    static std::vector<std::unique_ptr<IFeatureModule>> createAllModules();

    // Analyzes a single .mp4 video (prints summary to stdout if verbose_report = true)
    static VideoRunResult analyzeVideo(const std::string& video_path,
                                       bool verbose_report = true,
                                       int decoder_threads = 0);

    // Analyzes multiple videos in parallel using a C++ worker thread pool
    static std::vector<VideoRunResult> analyzeBatch(const std::vector<DatasetEntry>& entries,
                                                    int num_threads);
};

} // namespace forgery
