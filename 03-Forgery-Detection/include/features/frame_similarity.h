#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [1/7] Frame Similarity and Temporal Loop Detection results
struct FrameSimilarityFeatures {
    // Number of actually processed consecutive frame transitions (never uses estimated_frames)
    size_t transitions = 0;

    // 1) MAE: Mean Absolute Error of pixels [0..255] -> LOW when similar
    SeriesStats mae;

    // 2) MSE: Mean Squared Error of pixels [0..65025] -> LOW when similar
    SeriesStats mse;

    // 3) PSNR: Logarithmic error measure (dB, capped at 100 dB) -> HIGH when similar
    SeriesStats psnr;

    // 4) SSIM: Local structural similarity [0..1] -> HIGH when similar
    SeriesStats ssim;

    // 5) NCC: Brightness/contrast-invariant correlation [-1..1] -> HIGH when similar
    SeriesStats ncc;

    // Exact duplicate / frozen frame ratio (MSE < 1e-4, i.e., PSNR >= ~88 dB)
    double exact_duplicate_ratio = 0.0;

    // Near-duplicate transition ratio (SSIM > 0.999 or MAE < 0.25)
    double near_duplicate_ratio = 0.0;

    // Highest correlation between non-adjacent frames (|i - j| >= min_non_adjacent_gap)
    double non_adjacent_max_corr = 0.0;
    std::pair<int, int> non_adjacent_best_pair{-1, -1};

    // --- Temporal Looping Detection: S = D * D^T diagonal analysis ---
    // Repeating forward diagonal length of dynamic (non-static) frames
    int loop_forward_dyn_run = 0;        // Longest dynamic forward loop (frame count)
    double loop_forward_dyn_ratio = 0.0; // Ratio to total sampled frames
    int loop_forward_best_lag = 0;       // Detected loop period (frames)

    // Symmetric backward-forward (ping-pong) anti-diagonal length of dynamic frames
    int loop_pingpong_dyn_run = 0;        // Longest dynamic ping-pong reflection (frame count)
    double loop_pingpong_dyn_ratio = 0.0;
    int loop_pingpong_center_frame = -1;  // Reflection (reversal) center frame
};

// [1/7] Streaming Frame Similarity & Loop Detection Module
// Retains only the last 1 frame (prev_y_) and compact 16x16 fingerprints in RAM.
class FrameSimilarityModule : public IFeatureModule {
public:
    static constexpr double kMaxPsnrDb = 100.0; // dB cap to avoid infinity when MSE = 0

    explicit FrameSimilarityModule(int min_non_adjacent_gap = 10,
                                   size_t max_descriptors = 3600);

    std::string name() const override { return "FrameSimilarity"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const FrameSimilarityFeatures& features() const { return features_; }

    // Core pairwise similarity metric functions (never modify inputs)
    static double computeMAE(const cv::Mat& img1, const cv::Mat& img2);
    static double computeMSE(const cv::Mat& img1, const cv::Mat& img2);
    static double computePSNRFromMSE(double mse);
    static double computeSSIM(const cv::Mat& img1, const cv::Mat& img2);
    static double computeNCC(const cv::Mat& img1, const cv::Mat& img2);

private:
    int min_non_adjacent_gap_ = 10;
    size_t max_descriptors_ = 3600;
    int descriptor_stride_ = 1;

    // Temporary streaming state (released from memory in finalize())
    cv::Mat prev_y_;
    int prev_frame_idx_ = -1;

    OnlineStats mae_stats_;
    OnlineStats mse_stats_;
    OnlineStats psnr_stats_;
    OnlineStats ssim_stats_;
    OnlineStats ncc_stats_;

    size_t exact_dup_count_ = 0;
    size_t near_dup_count_ = 0;

    // 16x16 unit-normalized frame descriptor vectors for duplicate & loop search (1 KB per frame)
    // and a flag indicating whether each frame contains genuine motion (to separate empty CCTV backgrounds)
    std::vector<cv::Mat> descriptors_;
    std::vector<int> descriptor_frame_indices_;
    std::vector<uint8_t> descriptor_is_dynamic_;

    FrameSimilarityFeatures features_;
};

} // namespace forgery
