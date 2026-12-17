#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [7/7] Camera Noise Analysis (Camera Noise / PRNU Consistency Analysis) feature results
// Extracts sensor noise W_t = I_t - Wiener5x5(I_t) from each frame via a local adaptive Wiener filter.
struct CameraNoiseFeatures {
    // Number of actually processed frames
    size_t frame_count = 0;

    // 1) Per-frame sensor noise standard deviation: std(W_t)
    SeriesStats noise_std;

    // 2) Inter-frame noise correlation between consecutive frames: NCC(W_{t-1}, W_t)
    // ~0.99+ in pure freeze; very low under synthetic independent noise; balanced in real cameras
    SeriesStats consec_noise_corr;

    // 3) Frame match against running camera fingerprint (PRNU): NCC(W_t, K_running)
    // Drops sharply for frames spliced from another camera or injected with synthetic noise
    SeriesStats prnu_corr;

    // 4) Coefficient of variation (std / mean) of noise distribution across 4x4 spatial blocks
    // Deviates from natural balance under regional splicing/inpainting or uniform synthetic noise
    SeriesStats spatial_block_cv;

    // 5) Final PRNU fingerprint energy: mean(K_final^2), K_final = (1/N) * sum(W_t)
    double prnu_final_energy = 0.0;

    // 6) PRNU persistence ratio: prnu_final_energy / (mean_frame_noise_energy + eps)
    // - Pure freeze (all W_t identical) ~= 1.0
    // - Independent synthetic white noise ~= 1/N (very close to zero)
    // - Authentic static CCTV settles at a natural intermediate level
    double prnu_persistence_ratio = 0.0;
};

// [7/7] Streaming Camera Noise / PRNU Analysis Module
// Keeps only a single running fingerprint accumulator (prnu_sum_) and the previous noise map (prev_noise_) in RAM.
class CameraNoiseModule : public IFeatureModule {
public:
    // prnu_warmup_frames: number of warmup frames before comparing against the running fingerprint
    explicit CameraNoiseModule(size_t prnu_warmup_frames = 25);

    std::string name() const override { return "CameraNoise"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const CameraNoiseFeatures& features() const { return features_; }

private:
    // Extracts sensor noise via a 5x5 local adaptive Wiener filter that suppresses scene edges
    static cv::Mat extractWienerNoise(const cv::Mat& y_frame);

    // Normalized cross-correlation (NCC) between two CV_32F noise maps
    static double computeNoiseNCC(const cv::Mat& w1, const cv::Mat& w2);

    // Splits the frame into a 4x4=16 grid and computes the coefficient of variation (CV) of block noise stddevs
    static double computeSpatialBlockCV(const cv::Mat& noise);

    size_t prnu_warmup_frames_ = 25;

    // Streaming state matrices (released from memory in finalize())
    cv::Mat prnu_sum_;   // Cumulative sum of W_t across frames (CV_32F, 1 frame size)
    cv::Mat prev_noise_; // Previous frame's W_{t-1} map (CV_32F)
    int prev_idx_ = -1;
    size_t frame_count_ = 0;
    double frame_noise_energy_sum_ = 0.0;

    OnlineStats noise_std_stats_;
    OnlineStats consec_corr_stats_;
    OnlineStats prnu_corr_stats_;
    OnlineStats spatial_cv_stats_;

    CameraNoiseFeatures features_;
};

} // namespace forgery
