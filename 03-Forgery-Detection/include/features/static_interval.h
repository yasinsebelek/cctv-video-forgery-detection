#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <array>
#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [4/7] Static Interval Analysis (Full-Frame + 4x4 Regional Region-Freezing Detection)
struct StaticIntervalFeatures {
    // Actually processed transition count and true video duration (never uses estimated_frames)
    size_t transitions = 0;
    double total_duration_sec = 0.0;

    // --- Level 1: Strict (Pure) Static Intervals (raw_mae < strict_mae_thresh) ---
    double strict_total_ratio = 0.0;
    double longest_strict_sec = 0.0;
    double longest_strict_ratio = 0.0;
    size_t strict_interval_count = 0;
    int strict_start_frame = -1;
    int strict_end_frame = -1;

    // --- Level 2: Noise-Resilient Structural Static Intervals (blur_mae < struct_blur_thresh) ---
    double struct_total_ratio = 0.0;
    double longest_struct_sec = 0.0;
    double longest_struct_ratio = 0.0;
    size_t struct_interval_count = 0;
    double struct_mean_sec = 0.0;
    int struct_start_frame = -1;
    int struct_end_frame = -1;

    // Noise Suppression Ratio: raw_mae / (blur_mae + eps)
    SeriesStats noise_suppression;

    // --- Level 3: 4x4 Regional Static Analysis (Region Freezing Detector) ---
    // When only a region (ROI) of the frame is frozen, it contrasts sharply against live blocks
    double region_max_strict_ratio = 0.0;      // Highest strict static ratio among the 16 blocks
    double region_max_struct_ratio = 0.0;      // Highest structural static ratio among the 16 blocks
    double region_static_contrast = 0.0;       // Most static block minus median block structural static ratio
    double region_min_to_p75_blur_mae = 0.0;   // Ratio of least-moving block to upper-quartile block motion
    double region_max_noise_supp = 0.0;        // Highest noise suppression ratio among the 16 blocks
    double region_noise_supp_contrast = 0.0;   // Ratio of noisiest frozen block to median block (region_noisy!)
};

// [4/7] Streaming Static Interval & Regional Freezing Analysis Module
// Keeps only the last raw frame + last blurred frame in RAM.
class StaticIntervalModule : public IFeatureModule {
public:
    explicit StaticIntervalModule(double strict_mae_thresh = 0.05,
                                  double struct_blur_thresh = 0.08,
                                  double min_interval_sec = 0.5);

    std::string name() const override { return "StaticInterval"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const StaticIntervalFeatures& features() const { return features_; }

private:
    static constexpr int kGrid = 4;
    static constexpr int kNumBlocks = kGrid * kGrid;

    // Helper struct tracking the state of a contiguous static run
    struct RunTracker {
        bool in_run = false;
        int curr_start_frame = -1;
        double curr_start_sec = 0.0;
        size_t curr_len_frames = 0;

        size_t total_static_transitions = 0;
        size_t max_len_frames = 0;
        double max_duration_sec = 0.0;
        int best_start_frame = -1;
        int best_end_frame = -1;

        size_t qualifying_interval_count = 0;
        double qualifying_duration_sum_sec = 0.0;

        void reset();
        void update(bool is_static, int prev_frame, int curr_frame,
                    double prev_sec, double curr_sec, double min_interval_sec);
        void close(int last_frame, double last_sec, double min_interval_sec);
    };

    // O(1)-memory statistics accumulators for each 4x4 spatial block
    struct BlockAccum {
        double blur_mae_sum = 0.0;
        size_t strict_static_count = 0;
        size_t struct_static_count = 0;
        double noise_supp_sum = 0.0;
        size_t noise_supp_count = 0;

        void reset() {
            blur_mae_sum = 0.0;
            strict_static_count = 0;
            struct_static_count = 0;
            noise_supp_sum = 0.0;
            noise_supp_count = 0;
        }
    };

    double strict_mae_thresh_ = 0.05;
    double struct_blur_thresh_ = 0.08;
    double min_interval_sec_ = 0.5;
    double fallback_fps_ = 25.0;

    cv::Mat prev_y_;
    cv::Mat prev_blur_;
    int prev_frame_idx_ = -1;
    double prev_sec_ = 0.0;
    double first_sec_ = 0.0;
    bool has_first_frame_ = false;
    size_t transitions_ = 0;

    RunTracker strict_tracker_;
    RunTracker struct_tracker_;
    OnlineStats noise_suppression_stats_;
    std::array<BlockAccum, kNumBlocks> block_accums_;

    StaticIntervalFeatures features_;
};

} // namespace forgery
