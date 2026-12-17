#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <deque>
#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [5/7] Variogram Analysis (Spatial and Temporal Semivariogram) feature results
// Semivariogram formula: gamma(h) = 0.5 * E[(I(p) - I(p + h))^2]
struct VariogramFeatures {
    // --- Temporal Semivariogram (lags: 1, 2, 4, 8 frames) ---
    // In genuine moving video, objects drift farther as lag increases -> gamma_T(8) >> gamma_T(1)
    // In synthetic white-noise freeze (nugget effect), all lags are equal -> gamma_T(8) ~= gamma_T(1)
    SeriesStats temp_lag1;
    SeriesStats temp_lag2;
    SeriesStats temp_lag4;
    SeriesStats temp_lag8;

    // Temporal growth ratio: gamma_T(8) / (gamma_T(1) + eps)
    // ~1.0 under synthetic white noise; markedly > 1.0 under smooth real motion
    double temp_growth_ratio_8_1 = 0.0;

    // Nugget-to-Sill ratio: gamma_T(1) / (gamma_T(8) + eps) [~1.0 = pure noise, low = smooth motion]
    double temp_nugget_ratio = 0.0;

    // Log-log Hurst slope: linear regression slope of log(gamma_T(tau)) vs log(tau)
    // ~0.0 under white noise; rises to 1.0 - 2.0 under smooth motion
    double temp_log_slope = 0.0;

    // --- Spatial Semivariogram (pixel distances: h = 1, 2, 4 pixels) ---
    // Synthetic pixel-wise noise injection inflates the nugget variance at h=1
    SeriesStats spatial_h1;
    SeriesStats spatial_h2;
    SeriesStats spatial_h4;

    // Spatial growth ratio: gamma_S(4) / (gamma_S(1) + eps)
    double spatial_growth_ratio_4_1 = 0.0;

    // Inter-frame coefficient of variation (std / mean) of spatial h=1 semivariogram
    // ~0 in full freeze; increases across transition boundaries in partial noise injection
    double spatial_h1_cv = 0.0;
};

// [5/7] Streaming Variogram Analysis Module
// Retains only a small circular sliding window (deque) of the last 8 frames in RAM.
class VariogramAnalysisModule : public IFeatureModule {
public:
    // spatial_sample_stride: frame interval for computing spatial variogram (default 5)
    explicit VariogramAnalysisModule(int spatial_sample_stride = 5);

    std::string name() const override { return "VariogramAnalysis"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const VariogramFeatures& features() const { return features_; }

private:
    static constexpr size_t kMaxTemporalLag = 8;

    // Temporal semivariogram between two frames: 0.5 * mean((I1 - I2)^2)
    static double computeTemporalSemivariance(const cv::Mat& img1, const cv::Mat& img2);

    // Horizontal + vertical spatial semivariogram at distance h pixels in a single frame
    static double computeSpatialSemivariance(const cv::Mat& img, int h);

    int spatial_sample_stride_ = 5;

    // Sliding window holding the last 8 frames (cleared in finalize())
    std::deque<cv::Mat> window_;

    OnlineStats temp_lag1_stats_;
    OnlineStats temp_lag2_stats_;
    OnlineStats temp_lag4_stats_;
    OnlineStats temp_lag8_stats_;

    OnlineStats spatial_h1_stats_;
    OnlineStats spatial_h2_stats_;
    OnlineStats spatial_h4_stats_;

    VariogramFeatures features_;
};

} // namespace forgery
