#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [6/7] Residual Analysis feature results
// Removes scene content from each frame via a 3x3 median filter: R_t = I_t - Median3x3(I_t)
struct ResidualFeatures {
    // Number of actually processed frames
    size_t frame_count = 0;

    // 1) Spatial residual energy: E_t = mean(R_t^2)
    // Increases under synthetic noise injection; stays nearly constant throughout a full freeze
    SeriesStats res_energy;

    // 2) Per-frame standard deviation of residual: std(R_t)
    SeriesStats res_std;

    // 3) Per-frame excess kurtosis of residual
    // Natural image residuals are heavy-tailed (high kurtosis); synthetic Gaussian noise lowers kurtosis
    SeriesStats res_kurtosis;

    // 4) Step change in residual energy between consecutive frames: |E_t - E_{t-1}|
    // Spikes sharply at partial noise-injection or splicing boundaries
    SeriesStats energy_step;

    // 5) Temporal residual difference: mean(|R_t - R_{t-1}|)
    SeriesStats temp_res_diff;

    // 6) Correlation between consecutive residual maps: NCC(R_{t-1}, R_t)
    // Pinned near ~1.0 in pure freeze; drops sharply under synthetic independent noise
    SeriesStats temp_res_corr;

    // Coefficient of variation (std / mean) of residual energy across the video
    double res_energy_cv = 0.0;
};

// [6/7] Streaming Residual Analysis Module
// Retains only the previous frame's CV_32F residual map (prev_res_) in RAM.
class ResidualAnalysisModule : public IFeatureModule {
public:
    std::string name() const override { return "ResidualAnalysis"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const ResidualFeatures& features() const { return features_; }

private:
    // Pearson correlation (NCC) between two CV_32F residual maps
    static double computeResidualNCC(const cv::Mat& r1, const cv::Mat& r2);

    // Sliding window: only the last residual matrix (released in finalize())
    cv::Mat prev_res_;
    int prev_idx_ = -1;
    bool has_prev_energy_ = false;
    double prev_energy_ = 0.0;

    OnlineStats res_energy_stats_;
    OnlineStats res_std_stats_;
    OnlineStats res_kurtosis_stats_;
    OnlineStats energy_step_stats_;
    OnlineStats temp_res_diff_stats_;
    OnlineStats temp_res_corr_stats_;

    ResidualFeatures features_;
};

} // namespace forgery
