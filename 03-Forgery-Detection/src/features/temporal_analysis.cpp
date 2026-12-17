#include "features/temporal_analysis.h"

#include <cmath>
#include <iomanip>
#include <opencv2/imgproc.hpp>

namespace forgery {

cv::Mat TemporalAnalysisModule::computeNormalizedHistogram(const cv::Mat& y_frame) {
    cv::Mat hist;
    const int hist_size = 256;
    const float range[] = {0.0f, 256.0f};
    const float* hist_range = {range};
    cv::calcHist(&y_frame, 1, nullptr, cv::Mat(), hist, 1, &hist_size, &hist_range, true, false);

    // Divide by pixel count to form a probability distribution (sum = 1.0)
    const double total_pixels = static_cast<double>(y_frame.rows) * static_cast<double>(y_frame.cols);
    if (total_pixels > 0.0) {
        hist /= static_cast<float>(total_pixels);
    }
    return hist;
}

void TemporalAnalysisModule::init(const VideoMeta& /*meta*/) {
    prev1_y_.release();
    prev2_y_.release();
    prev_hist_.release();
    prev1_idx_ = -1;
    prev_luma_ = 0.0;
    has_prev_luma_ = false;

    has_prev_pts_ = false;
    prev_pts_ = 0;
    prev_pts_sec_ = 0.0;
    pts_non_monotonic_count_ = 0;

    d1_stats_.reset();
    d2_stats_.reset();
    hist_l1_stats_.reset();
    luma_diff_stats_.reset();
    dt_stats_.reset();

    has_prev_d1_ = false;
    prev_d1_ = 0.0;
    ac_count_ = 0;
    ac_sum_x_ = 0.0;
    ac_sum_y_ = 0.0;
    ac_sum_xx_ = 0.0;
    ac_sum_yy_ = 0.0;
    ac_sum_xy_ = 0.0;

    iframe_d1_sum_ = 0.0;
    iframe_d1_count_ = 0;
    pb_d1_sum_ = 0.0;
    pb_d1_count_ = 0;

    features_ = TemporalAnalysisFeatures{};
}

void TemporalAnalysisModule::processFrame(const FramePacket& packet) {
    // 1. Extract mean luminance (luma) and normalized luminance histogram
    const double curr_luma = cv::mean(packet.y_frame)[0];
    cv::Mat curr_hist = computeNormalizedHistogram(packet.y_frame);

    // 2. If real PTS is available, check timestamp intervals (dt) and monotonicity
    if (packet.has_pts) {
        if (has_prev_pts_) {
            if (packet.pts <= prev_pts_) {
                ++pts_non_monotonic_count_;
            }
            const double dt = packet.timestamp_sec - prev_pts_sec_;
            dt_stats_.push(dt, prev1_idx_);
        }
        prev_pts_ = packet.pts;
        prev_pts_sec_ = packet.timestamp_sec;
        has_prev_pts_ = true;
    }

    // 3. If at least 1 previous frame exists, compute 1st difference (velocity), histogram diff, and luma diff
    if (!prev1_y_.empty()) {
        // 3a) Temporal 1st difference: D1(t) = mean(|I_t - I_{t-1}|)
        cv::Mat abs_d1;
        cv::absdiff(packet.y_frame, prev1_y_, abs_d1);
        const double d1_val = cv::mean(abs_d1)[0];
        d1_stats_.push(d1_val, prev1_idx_);

        // 3b) Accumulate I-frame vs P/B-frame transition differences separately (GOP anomaly detection)
        if (packet.pict_type == 'I' || packet.is_keyframe) {
            iframe_d1_sum_ += d1_val;
            ++iframe_d1_count_;
        } else {
            pb_d1_sum_ += d1_val;
            ++pb_d1_count_;
        }

        // 3c) Update O(1) online sums for D1 Lag-1 autocorrelation
        if (has_prev_d1_) {
            const double x = prev_d1_;
            const double y = d1_val;
            ++ac_count_;
            ac_sum_x_ += x;
            ac_sum_y_ += y;
            ac_sum_xx_ += x * x;
            ac_sum_yy_ += y * y;
            ac_sum_xy_ += x * y;
        }
        prev_d1_ = d1_val;
        has_prev_d1_ = true;

        // 3d) Histogram L1 distance: sum(|h_t - h_{t-1}|)
        cv::Mat hist_abs;
        cv::absdiff(curr_hist, prev_hist_, hist_abs);
        const double hist_l1 = cv::sum(hist_abs)[0];
        hist_l1_stats_.push(hist_l1, prev1_idx_);

        // 3e) Mean luminance change: |mu_t - mu_{t-1}|
        if (has_prev_luma_) {
            luma_diff_stats_.push(std::abs(curr_luma - prev_luma_), prev1_idx_);
        }
    }

    // 4. If the last 2 frames (I_{t-1} and I_{t-2}) are available, compute 2nd difference (temporal acceleration):
    //    D2(t) = mean(|I_t - 2*I_{t-1} + I_{t-2}|)
    if (!prev1_y_.empty() && !prev2_y_.empty()) {
        cv::Mat f0, f1, f2;
        packet.y_frame.convertTo(f0, CV_32F);
        prev1_y_.convertTo(f1, CV_32F);
        prev2_y_.convertTo(f2, CV_32F);

        cv::Mat second_diff = cv::abs(f0 - 2.0f * f1 + f2);
        const double d2_val = cv::mean(second_diff)[0];
        // Record the middle frame (prev1_idx_) as the sample index
        d2_stats_.push(d2_val, prev1_idx_);
    }

    // 5. Advance sliding window by 1 step (old prev2_y_ is released automatically)
    prev2_y_ = prev1_y_;
    prev1_y_ = packet.y_frame;
    prev1_idx_ = packet.index;
    prev_hist_ = std::move(curr_hist);
    prev_luma_ = curr_luma;
    has_prev_luma_ = true;
}

void TemporalAnalysisModule::finalize() {
    features_.d1_count = d1_stats_.count();
    features_.d2_count = d2_stats_.count();
    features_.d1 = d1_stats_.finalize();
    features_.d2 = d2_stats_.finalize();
    features_.hist_l1 = hist_l1_stats_.finalize();
    features_.luma_diff = luma_diff_stats_.finalize();
    features_.dt_stats = dt_stats_.finalize();
    features_.pts_non_monotonic_count = pts_non_monotonic_count_;

    // Acceleration / Velocity ratio (D2 / D1)
    if (features_.d1.mean > 1e-9) {
        features_.d2_to_d1_ratio = features_.d2.mean / features_.d1.mean;
    }

    // Online Lag-1 Pearson autocorrelation computation
    if (ac_count_ >= 2) {
        const double n = static_cast<double>(ac_count_);
        const double num = n * ac_sum_xy_ - ac_sum_x_ * ac_sum_y_;
        const double den_x = n * ac_sum_xx_ - ac_sum_x_ * ac_sum_x_;
        const double den_y = n * ac_sum_yy_ - ac_sum_y_ * ac_sum_y_;
        const double den = std::sqrt(std::max(0.0, den_x * den_y));
        if (den > 1e-12) {
            features_.d1_autocorr_lag1 = num / den;
        }
    }

    // I-frame vs P/B-frame mean D1 comparison
    if (iframe_d1_count_ > 0) {
        features_.iframe_d1_mean = iframe_d1_sum_ / static_cast<double>(iframe_d1_count_);
    }
    if (pb_d1_count_ > 0) {
        features_.pb_d1_mean = pb_d1_sum_ / static_cast<double>(pb_d1_count_);
    }
    if (features_.pb_d1_mean > 1e-9) {
        features_.iframe_diff_ratio = features_.iframe_d1_mean / features_.pb_d1_mean;
    }

    // Release all retained frames from RAM once analysis finishes
    prev1_y_.release();
    prev2_y_.release();
    prev_hist_.release();
}

void TemporalAnalysisModule::printSummary(std::ostream& os) const {
    os << "=== [2/7] Temporal Analysis ===\n";
    os << std::fixed << std::setprecision(5);

    os << "1st Diff D1 (vel.)   -> mean: " << features_.d1.mean
       << " | std: " << features_.d1.stddev
       << " | max: " << features_.d1.max_val
       << " (frame " << features_.d1.max_idx << "->" << (features_.d1.max_idx + 1) << ")"
       << " | max_z: " << features_.d1.max_zscore
       << " | kurtosis: " << std::setprecision(2) << features_.d1.kurtosis << "\n";

    os << std::setprecision(5);
    os << "2nd Diff D2 (accel.) -> mean: " << features_.d2.mean
       << " | std: " << features_.d2.stddev
       << " | max: " << features_.d2.max_val
       << " (frame " << features_.d2.max_idx << ")"
       << " | max_z: " << features_.d2.max_zscore
       << " | kurtosis: " << std::setprecision(2) << features_.d2.kurtosis << "\n";

    os << std::setprecision(5);
    os << "Accel / Vel Ratio (D2/D1)      : " << features_.d2_to_d1_ratio
       << " (random noise ~= 1.73)\n";

    os << "Histogram L1 Diff    -> mean: " << features_.hist_l1.mean
       << " | std: " << features_.hist_l1.stddev
       << " | max: " << features_.hist_l1.max_val
       << " (frame " << features_.hist_l1.max_idx << "->" << (features_.hist_l1.max_idx + 1) << ")"
       << " | max_z: " << features_.hist_l1.max_zscore << "\n";

    os << "Luma Diff (luma)     -> mean: " << features_.luma_diff.mean
       << " | max: " << features_.luma_diff.max_val
       << " | max_z: " << features_.luma_diff.max_zscore << "\n";

    os << "D1 Lag-1 Autocorrelation       : " << features_.d1_autocorr_lag1 << "\n";

    os << "GOP I-Frame / PB-Frame Ratio   : " << std::setprecision(3) << features_.iframe_diff_ratio
       << " (I_mean=" << std::setprecision(5) << features_.iframe_d1_mean
       << " | PB_mean=" << features_.pb_d1_mean << ")\n";

    os << "PTS Time Interval (dt)         -> mean: " << features_.dt_stats.mean << " s"
       << " | std: " << features_.dt_stats.stddev << " s"
       << " | non_mono: " << features_.pts_non_monotonic_count << "\n\n";
}

void TemporalAnalysisModule::exportFeatures(
    std::vector<std::pair<std::string, double>>& out) const {
    out.emplace_back("ta_d1_mean", features_.d1.mean);
    out.emplace_back("ta_d1_std", features_.d1.stddev);
    out.emplace_back("ta_d1_max", features_.d1.max_val);
    out.emplace_back("ta_d1_max_z", features_.d1.max_zscore);
    out.emplace_back("ta_d1_kurtosis", features_.d1.kurtosis);

    out.emplace_back("ta_d2_mean", features_.d2.mean);
    out.emplace_back("ta_d2_std", features_.d2.stddev);
    out.emplace_back("ta_d2_max", features_.d2.max_val);
    out.emplace_back("ta_d2_max_z", features_.d2.max_zscore);
    out.emplace_back("ta_d2_kurtosis", features_.d2.kurtosis);

    out.emplace_back("ta_d2_to_d1_ratio", features_.d2_to_d1_ratio);

    out.emplace_back("ta_hist_l1_mean", features_.hist_l1.mean);
    out.emplace_back("ta_hist_l1_std", features_.hist_l1.stddev);
    out.emplace_back("ta_hist_l1_max", features_.hist_l1.max_val);
    out.emplace_back("ta_hist_l1_max_z", features_.hist_l1.max_zscore);

    out.emplace_back("ta_luma_diff_mean", features_.luma_diff.mean);
    out.emplace_back("ta_luma_diff_max", features_.luma_diff.max_val);
    out.emplace_back("ta_luma_diff_max_z", features_.luma_diff.max_zscore);

    out.emplace_back("ta_d1_autocorr_lag1", features_.d1_autocorr_lag1);
    out.emplace_back("ta_iframe_diff_ratio", features_.iframe_diff_ratio);
    out.emplace_back("ta_dt_std", features_.dt_stats.stddev);
    out.emplace_back("ta_pts_non_monotonic", static_cast<double>(features_.pts_non_monotonic_count));
}

} // namespace forgery
