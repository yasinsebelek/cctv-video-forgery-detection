#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [3/7] Motion / Optical Flow Analysis feature results
struct MotionAnalysisFeatures {
    // Number of actually processed frame transitions (never uses estimated_frames)
    size_t transitions = 0;

    // 1) Frame-wide mean optical flow magnitude: mean(sqrt(u^2 + v^2))
    SeriesStats flow_mag;

    // 2) Peak pixel motion speed per transition: max(sqrt(u^2 + v^2))
    // Critical for catching small pedestrian/vehicle motion in wide CCTV scenes
    SeriesStats flow_peak;

    // 3) Ratio of pixels showing meaningful motion (magnitude > active_mag_threshold)
    SeriesStats active_pixel_ratio;

    // 4) Directional coherence (Resultant Vector Length): ||sum(u,v)|| / sum(||u,v||) [0..1]
    // High for coherent object motion; approaches 0 under random noise jitter
    SeriesStats coherence;

    // 5) Motion jump between consecutive transitions: |M_t - M_{t-1}|
    // Captures frame deletion, insertion, and freeze entry/exit discontinuities
    SeriesStats flow_jump;

    // 6) Lag-1 autocorrelation of motion magnitude (smoothness of real motion)
    double flow_autocorr_lag1 = 0.0;

    // 7) Zero-motion transition ratio (active pixel ratio < 0.001)
    // Increases markedly under full or partial frame-freezing attacks
    double zero_motion_ratio = 0.0;
};

// [3/7] Streaming Motion Analysis Module (Farneback Dense Optical Flow)
// Retains only the last downscaled frame (prev_small_) in RAM; never mutates raw y_frame.
class MotionAnalysisModule : public IFeatureModule {
public:
    explicit MotionAnalysisModule(int max_flow_width = 320,
                                  float active_mag_threshold = 0.5f,
                                  double zero_motion_pixel_ratio = 0.001);

    std::string name() const override { return "MotionAnalysis"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const MotionAnalysisFeatures& features() const { return features_; }

private:
    // Downscales a temporary copy for optical flow speed (original y_frame is never modified)
    cv::Mat prepareForFlow(const cv::Mat& y_frame) const;

    int max_flow_width_ = 320;
    float active_mag_threshold_ = 0.5f;
    double zero_motion_pixel_ratio_ = 0.001;

    // Streaming state: only the previous downscaled frame (released in finalize())
    cv::Mat prev_small_;
    int prev_frame_idx_ = -1;

    // Online statistics accumulators
    OnlineStats flow_mag_stats_;
    OnlineStats flow_peak_stats_;
    OnlineStats active_ratio_stats_;
    OnlineStats coherence_stats_;
    OnlineStats flow_jump_stats_;

    size_t zero_motion_count_ = 0;

    // O(1) RAM state for Lag-1 autocorrelation and jump of motion magnitude
    bool has_prev_mag_ = false;
    double prev_mag_ = 0.0;
    size_t ac_count_ = 0;
    double ac_sum_x_ = 0.0;
    double ac_sum_y_ = 0.0;
    double ac_sum_xx_ = 0.0;
    double ac_sum_yy_ = 0.0;
    double ac_sum_xy_ = 0.0;

    MotionAnalysisFeatures features_;
};

} // namespace forgery
