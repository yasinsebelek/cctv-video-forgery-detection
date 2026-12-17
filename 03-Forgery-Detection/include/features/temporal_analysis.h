#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [2/7] Temporal Analysis feature results
struct TemporalAnalysisFeatures {
    // Actually processed frame transition counts (never uses estimated_frames)
    size_t d1_count = 0; // 1st difference transition count (N - 1)
    size_t d2_count = 0; // 2nd difference transition count (N - 2)

    // 1) Temporal 1st difference (velocity): D1(t) = mean(|I_t - I_{t-1}|)
    SeriesStats d1;

    // 2) Temporal 2nd difference (acceleration): D2(t) = mean(|I_t - 2*I_{t-1} + I_{t-2}|)
    // Small in smooth motion; spikes sharply under abrupt cuts/insertions or synthetic random noise
    SeriesStats d2;

    // Acceleration / Velocity ratio: d2.mean / d1.mean
    // Theoretically approaches sqrt(3) ~= 1.732 under independent white noise;
    // markedly lower during genuine smooth motion
    double d2_to_d1_ratio = 0.0;

    // 3) Luminance histogram L1 distance: sum(|h_t - h_{t-1}|) [0..2]
    SeriesStats hist_l1;

    // 4) Mean frame luminance (luma) change: |mean(I_t) - mean(I_{t-1})|
    SeriesStats luma_diff;

    // 5) Lag-1 autocorrelation of D1 time series (Pearson correlation between D1(t-1) and D1(t))
    // High in natural motion; drops under abrupt cuts or noisy freezes
    double d1_autocorr_lag1 = 0.0;

    // 6) Container PTS interval (dt = ts_t - ts_{t-1}) statistics (only when has_pts == true)
    SeriesStats dt_stats;
    size_t pts_non_monotonic_count = 0;

    // 7) GOP / I-frame transition ratio: (mean I-frame D1) / (mean P and B frame D1)
    // In frozen videos, P/B differences stay tiny while each I-frame produces a ghost spike
    double iframe_d1_mean = 0.0;
    double pb_d1_mean = 0.0;
    double iframe_diff_ratio = 0.0;
};

// [2/7] Streaming Temporal Analysis Module
// Keeps only the last 2 frames (I_{t-1}, I_{t-2}) and last histogram in RAM;
// all statistics are computed with O(1) online algorithms.
class TemporalAnalysisModule : public IFeatureModule {
public:
    std::string name() const override { return "TemporalAnalysis"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const TemporalAnalysisFeatures& features() const { return features_; }

private:
    // Computes a 256-bin normalized grayscale histogram (sums to 1.0)
    static cv::Mat computeNormalizedHistogram(const cv::Mat& y_frame);

    // Sliding window state: only the last 2 frames and previous histogram are kept in memory
    cv::Mat prev1_y_;    // I_{t-1}
    cv::Mat prev2_y_;    // I_{t-2}
    cv::Mat prev_hist_;  // h_{t-1}
    int prev1_idx_ = -1;
    double prev_luma_ = 0.0;
    bool has_prev_luma_ = false;

    // PTS timestamp tracking (used only when genuine PTS is present)
    bool has_prev_pts_ = false;
    int64_t prev_pts_ = 0;
    double prev_pts_sec_ = 0.0;
    size_t pts_non_monotonic_count_ = 0;

    // Online statistics accumulators
    OnlineStats d1_stats_;
    OnlineStats d2_stats_;
    OnlineStats hist_l1_stats_;
    OnlineStats luma_diff_stats_;
    OnlineStats dt_stats_;

    // O(1) RAM online sums for D1 Lag-1 autocorrelation
    bool has_prev_d1_ = false;
    double prev_d1_ = 0.0;
    size_t ac_count_ = 0;
    double ac_sum_x_ = 0.0;
    double ac_sum_y_ = 0.0;
    double ac_sum_xx_ = 0.0;
    double ac_sum_yy_ = 0.0;
    double ac_sum_xy_ = 0.0;

    // Counters for I-frame vs P/B-frame D1 averages
    double iframe_d1_sum_ = 0.0;
    size_t iframe_d1_count_ = 0;
    double pb_d1_sum_ = 0.0;
    size_t pb_d1_count_ = 0;

    TemporalAnalysisFeatures features_;
};

} // namespace forgery
