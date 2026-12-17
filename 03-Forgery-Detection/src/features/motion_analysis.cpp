#include "features/motion_analysis.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace forgery {

MotionAnalysisModule::MotionAnalysisModule(int max_flow_width,
                                           float active_mag_threshold,
                                           double zero_motion_pixel_ratio)
    : max_flow_width_(max_flow_width),
      active_mag_threshold_(active_mag_threshold),
      zero_motion_pixel_ratio_(zero_motion_pixel_ratio) {}

cv::Mat MotionAnalysisModule::prepareForFlow(const cv::Mat& y_frame) const {
    if (y_frame.cols <= max_flow_width_) {
        return y_frame;
    }
    const double scale = static_cast<double>(max_flow_width_) / static_cast<double>(y_frame.cols);
    const int new_h = std::max(16, static_cast<int>(std::round(y_frame.rows * scale)));
    cv::Mat resized;
    cv::resize(y_frame, resized, cv::Size(max_flow_width_, new_h), 0, 0, cv::INTER_AREA);
    return resized;
}

void MotionAnalysisModule::init(const VideoMeta& /*meta*/) {
    prev_small_.release();
    prev_frame_idx_ = -1;

    flow_mag_stats_.reset();
    flow_peak_stats_.reset();
    active_ratio_stats_.reset();
    coherence_stats_.reset();
    flow_jump_stats_.reset();

    zero_motion_count_ = 0;
    has_prev_mag_ = false;
    prev_mag_ = 0.0;
    ac_count_ = 0;
    ac_sum_x_ = 0.0;
    ac_sum_y_ = 0.0;
    ac_sum_xx_ = 0.0;
    ac_sum_yy_ = 0.0;
    ac_sum_xy_ = 0.0;

    features_ = MotionAnalysisFeatures{};
}

void MotionAnalysisModule::processFrame(const FramePacket& packet) {
    // 1. Prepare a downscaled copy for fast optical flow without mutating original y_frame
    cv::Mat curr_small = prepareForFlow(packet.y_frame);

    // 2. If previous frame is available, compute Farneback dense optical flow
    if (!prev_small_.empty()) {
        cv::Mat flow; // 2-channel (u, v) CV_32FC2 motion vector field
        cv::calcOpticalFlowFarneback(
            prev_small_,
            curr_small,
            flow,
            0.5,  // pyramid scale
            3,    // pyramid levels
            13,   // averaging window size
            2,    // iterations
            5,    // polynomial neighborhood
            1.1,  // Gaussian sigma
            0     // flags
        );

        const int rows = flow.rows;
        const int cols = flow.cols;
        const size_t total_pixels = static_cast<size_t>(rows) * static_cast<size_t>(cols);

        double sum_mag = 0.0;
        double peak_mag = 0.0;
        double sum_u = 0.0;
        double sum_v = 0.0;
        size_t active_pixels = 0;

        // Accumulate mean magnitude, peak speed, active pixel count, and directional coherence in one pass
        for (int y = 0; y < rows; ++y) {
            const cv::Vec2f* row_ptr = flow.ptr<cv::Vec2f>(y);
            for (int x = 0; x < cols; ++x) {
                const float u = row_ptr[x][0];
                const float v = row_ptr[x][1];
                const double mag = std::sqrt(static_cast<double>(u) * u +
                                             static_cast<double>(v) * v);
                sum_mag += mag;
                if (mag > peak_mag) {
                    peak_mag = mag;
                }
                sum_u += static_cast<double>(u);
                sum_v += static_cast<double>(v);

                if (mag > static_cast<double>(active_mag_threshold_)) {
                    ++active_pixels;
                }
            }
        }

        const double mean_mag = (total_pixels > 0)
                                    ? (sum_mag / static_cast<double>(total_pixels))
                                    : 0.0;
        const double active_ratio = (total_pixels > 0)
                                        ? (static_cast<double>(active_pixels) /
                                           static_cast<double>(total_pixels))
                                        : 0.0;

        // Directional coherence R = ||(sum_u, sum_v)|| / (sum_mag + eps)
        // Coherent motion aligns in one direction (high R); random noise cancels out (low R)
        const double resultant_len = std::sqrt(sum_u * sum_u + sum_v * sum_v);
        const double coherence = (sum_mag > 1e-9) ? (resultant_len / sum_mag) : 0.0;

        flow_mag_stats_.push(mean_mag, prev_frame_idx_);
        flow_peak_stats_.push(peak_mag, prev_frame_idx_);
        active_ratio_stats_.push(active_ratio, prev_frame_idx_);
        coherence_stats_.push(coherence, prev_frame_idx_);

        if (active_ratio < zero_motion_pixel_ratio_) {
            ++zero_motion_count_;
        }

        // Consecutive motion jump and Lag-1 autocorrelation
        if (has_prev_mag_) {
            flow_jump_stats_.push(std::abs(mean_mag - prev_mag_), prev_frame_idx_);

            const double x = prev_mag_;
            const double y = mean_mag;
            ++ac_count_;
            ac_sum_x_ += x;
            ac_sum_y_ += y;
            ac_sum_xx_ += x * x;
            ac_sum_yy_ += y * y;
            ac_sum_xy_ += x * y;
        }
        prev_mag_ = mean_mag;
        has_prev_mag_ = true;
    }

    // 3. Retain only the latest downscaled frame; previous memory is released automatically
    prev_small_ = std::move(curr_small);
    prev_frame_idx_ = packet.index;
}

void MotionAnalysisModule::finalize() {
    features_.transitions = flow_mag_stats_.count();
    features_.flow_mag = flow_mag_stats_.finalize();
    features_.flow_peak = flow_peak_stats_.finalize();
    features_.active_pixel_ratio = active_ratio_stats_.finalize();
    features_.coherence = coherence_stats_.finalize();
    features_.flow_jump = flow_jump_stats_.finalize();

    if (features_.transitions > 0) {
        features_.zero_motion_ratio =
            static_cast<double>(zero_motion_count_) / static_cast<double>(features_.transitions);
    }

    // Motion magnitude Lag-1 Pearson autocorrelation
    if (ac_count_ >= 2) {
        const double n = static_cast<double>(ac_count_);
        const double num = n * ac_sum_xy_ - ac_sum_x_ * ac_sum_y_;
        const double den_x = n * ac_sum_xx_ - ac_sum_x_ * ac_sum_x_;
        const double den_y = n * ac_sum_yy_ - ac_sum_y_ * ac_sum_y_;
        const double den = std::sqrt(std::max(0.0, den_x * den_y));
        if (den > 1e-12) {
            features_.flow_autocorr_lag1 = num / den;
        }
    }

    // Release memory after analysis completes
    prev_small_.release();
}

void MotionAnalysisModule::printSummary(std::ostream& os) const {
    os << "=== [3/7] Motion Analysis (Optical Flow) ===\n";
    os << std::fixed << std::setprecision(5);

    os << "Flow Magnitude (mag) -> mean: " << features_.flow_mag.mean
       << " | std: " << features_.flow_mag.stddev
       << " | max: " << features_.flow_mag.max_val
       << " (frame " << features_.flow_mag.max_idx << "->" << (features_.flow_mag.max_idx + 1) << ")"
       << " | max_z: " << features_.flow_mag.max_zscore
       << " | kurtosis: " << std::setprecision(2) << features_.flow_mag.kurtosis << "\n";

    os << std::setprecision(5);
    os << "Peak Pixel Speed     -> mean: " << features_.flow_peak.mean
       << " | std: " << features_.flow_peak.stddev
       << " | max: " << features_.flow_peak.max_val
       << " (frame " << features_.flow_peak.max_idx << "->" << (features_.flow_peak.max_idx + 1) << ")\n";

    os << "Active Pixel Ratio   -> mean: " << features_.active_pixel_ratio.mean
       << " | std: " << features_.active_pixel_ratio.stddev
       << " | max: " << features_.active_pixel_ratio.max_val << "\n";

    os << "Direction Coherence  -> mean: " << features_.coherence.mean
       << " | std: " << features_.coherence.stddev
       << " | max: " << features_.coherence.max_val << "\n";

    os << "Motion Jump          -> mean: " << features_.flow_jump.mean
       << " | max: " << features_.flow_jump.max_val
       << " | max_z: " << features_.flow_jump.max_zscore << "\n";

    os << "Flow Lag-1 Autocorrelation     : " << features_.flow_autocorr_lag1 << "\n";
    os << "Zero-Motion Frame Ratio        : " << features_.zero_motion_ratio << "\n\n";
}

void MotionAnalysisModule::exportFeatures(std::vector<std::pair<std::string, double>>& out) const {
    out.emplace_back("ma_flow_mag_mean", features_.flow_mag.mean);
    out.emplace_back("ma_flow_mag_std", features_.flow_mag.stddev);
    out.emplace_back("ma_flow_mag_max", features_.flow_mag.max_val);
    out.emplace_back("ma_flow_mag_max_z", features_.flow_mag.max_zscore);
    out.emplace_back("ma_flow_mag_kurtosis", features_.flow_mag.kurtosis);

    out.emplace_back("ma_flow_peak_mean", features_.flow_peak.mean);
    out.emplace_back("ma_flow_peak_std", features_.flow_peak.stddev);
    out.emplace_back("ma_flow_peak_max", features_.flow_peak.max_val);

    out.emplace_back("ma_active_ratio_mean", features_.active_pixel_ratio.mean);
    out.emplace_back("ma_active_ratio_std", features_.active_pixel_ratio.stddev);
    out.emplace_back("ma_active_ratio_max", features_.active_pixel_ratio.max_val);

    out.emplace_back("ma_coherence_mean", features_.coherence.mean);
    out.emplace_back("ma_coherence_std", features_.coherence.stddev);
    out.emplace_back("ma_coherence_max", features_.coherence.max_val);

    out.emplace_back("ma_flow_jump_mean", features_.flow_jump.mean);
    out.emplace_back("ma_flow_jump_max", features_.flow_jump.max_val);
    out.emplace_back("ma_flow_jump_max_z", features_.flow_jump.max_zscore);

    out.emplace_back("ma_flow_autocorr_lag1", features_.flow_autocorr_lag1);
    out.emplace_back("ma_zero_motion_ratio", features_.zero_motion_ratio);
}

} // namespace forgery
