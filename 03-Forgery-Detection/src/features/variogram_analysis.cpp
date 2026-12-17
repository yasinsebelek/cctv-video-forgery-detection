#include "features/variogram_analysis.h"

#include <cmath>
#include <iomanip>

namespace forgery {

VariogramAnalysisModule::VariogramAnalysisModule(int spatial_sample_stride)
    : spatial_sample_stride_(std::max(1, spatial_sample_stride)) {}

// Temporal semivariogram: gamma_T(tau) = 0.5 * mean((I_t - I_{t - tau})^2)
double VariogramAnalysisModule::computeTemporalSemivariance(const cv::Mat& img1,
                                                            const cv::Mat& img2) {
    cv::Mat f1, f2, diff;
    img1.convertTo(f1, CV_32F);
    img2.convertTo(f2, CV_32F);
    cv::subtract(f1, f2, diff);
    cv::Mat sq = diff.mul(diff);
    return 0.5 * cv::mean(sq)[0];
}

// Spatial semivariogram: semivariance of horizontal and vertical h-pixel shifted differences
// Formula: 0.5 * (mean((I(x,y) - I(x+h,y))^2) + mean((I(x,y) - I(x,y+h))^2)) / 2
double VariogramAnalysisModule::computeSpatialSemivariance(const cv::Mat& img, int h) {
    if (img.cols <= h || img.rows <= h) {
        return 0.0;
    }

    cv::Mat f;
    img.convertTo(f, CV_32F);

    // Horizontal differences: I(y, x + h) - I(y, x)
    cv::Mat dx = f(cv::Rect(h, 0, f.cols - h, f.rows)) - f(cv::Rect(0, 0, f.cols - h, f.rows));
    const double gamma_x = 0.5 * cv::mean(dx.mul(dx))[0];

    // Vertical differences: I(y + h, x) - I(y, x)
    cv::Mat dy = f(cv::Rect(0, h, f.cols, f.rows - h)) - f(cv::Rect(0, 0, f.cols, f.rows - h));
    const double gamma_y = 0.5 * cv::mean(dy.mul(dy))[0];

    return 0.5 * (gamma_x + gamma_y);
}

void VariogramAnalysisModule::init(const VideoMeta& /*meta*/) {
    window_.clear();
    temp_lag1_stats_.reset();
    temp_lag2_stats_.reset();
    temp_lag4_stats_.reset();
    temp_lag8_stats_.reset();
    spatial_h1_stats_.reset();
    spatial_h2_stats_.reset();
    spatial_h4_stats_.reset();
    features_ = VariogramFeatures{};
}

void VariogramAnalysisModule::processFrame(const FramePacket& packet) {
    const size_t w_size = window_.size();

    // 1. Compute temporal lag semivariograms (lag = 1, 2, 4, 8) from the sliding window
    //    window_.back() = I_{t-1}, window_[w_size - lag] = I_{t - lag}
    if (w_size >= 1) {
        temp_lag1_stats_.push(
            computeTemporalSemivariance(packet.y_frame, window_[w_size - 1]), packet.index);
    }
    if (w_size >= 2) {
        temp_lag2_stats_.push(
            computeTemporalSemivariance(packet.y_frame, window_[w_size - 2]), packet.index);
    }
    if (w_size >= 4) {
        temp_lag4_stats_.push(
            computeTemporalSemivariance(packet.y_frame, window_[w_size - 4]), packet.index);
    }
    if (w_size >= 8) {
        temp_lag8_stats_.push(
            computeTemporalSemivariance(packet.y_frame, window_[w_size - 8]), packet.index);
    }

    // 2. Spatial semivariogram (h = 1, 2, 4 pixels) -> sampled at configured stride
    if (packet.index % spatial_sample_stride_ == 0) {
        spatial_h1_stats_.push(computeSpatialSemivariance(packet.y_frame, 1), packet.index);
        spatial_h2_stats_.push(computeSpatialSemivariance(packet.y_frame, 2), packet.index);
        spatial_h4_stats_.push(computeSpatialSemivariance(packet.y_frame, 4), packet.index);
    }

    // 3. Update sliding window (retains at most 8 frames; oldest frame is dropped automatically)
    window_.push_back(packet.y_frame);
    if (window_.size() > kMaxTemporalLag) {
        window_.pop_front();
    }
}

void VariogramAnalysisModule::finalize() {
    features_.temp_lag1 = temp_lag1_stats_.finalize();
    features_.temp_lag2 = temp_lag2_stats_.finalize();
    features_.temp_lag4 = temp_lag4_stats_.finalize();
    features_.temp_lag8 = temp_lag8_stats_.finalize();

    features_.spatial_h1 = spatial_h1_stats_.finalize();
    features_.spatial_h2 = spatial_h2_stats_.finalize();
    features_.spatial_h4 = spatial_h4_stats_.finalize();

    // Temporal growth ratio and nugget-to-sill ratio
    const double g1 = features_.temp_lag1.mean;
    const double g2 = features_.temp_lag2.mean;
    const double g4 = features_.temp_lag4.mean;
    const double g8 = features_.temp_lag8.mean;

    if (g1 > 1e-9) {
        features_.temp_growth_ratio_8_1 = g8 / g1;
    }
    if (g8 > 1e-9) {
        features_.temp_nugget_ratio = g1 / g8;
    }

    // Log-log Hurst slope: x = log(tau), y = log(gamma_T(tau)), tau = {1, 2, 4, 8}
    // Ordinary least squares linear regression slope
    if (g1 > 1e-12 && g2 > 1e-12 && g4 > 1e-12 && g8 > 1e-12) {
        const double xs[4] = {std::log(1.0), std::log(2.0), std::log(4.0), std::log(8.0)};
        const double ys[4] = {std::log(g1), std::log(g2), std::log(g4), std::log(g8)};

        double mx = 0.0;
        double my = 0.0;
        for (int i = 0; i < 4; ++i) {
            mx += xs[i];
            my += ys[i];
        }
        mx /= 4.0;
        my /= 4.0;

        double num = 0.0;
        double den = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double dx = xs[i] - mx;
            num += dx * (ys[i] - my);
            den += dx * dx;
        }
        if (den > 1e-12) {
            features_.temp_log_slope = num / den;
        }
    }

    // Spatial growth ratio and h=1 coefficient of variation (CV = std / mean)
    if (features_.spatial_h1.mean > 1e-9) {
        features_.spatial_growth_ratio_4_1 = features_.spatial_h4.mean / features_.spatial_h1.mean;
        features_.spatial_h1_cv = features_.spatial_h1.stddev / features_.spatial_h1.mean;
    }

    // Release all frames held in the sliding window
    window_.clear();
}

void VariogramAnalysisModule::printSummary(std::ostream& os) const {
    os << "=== [5/7] Variogram Analysis (Spatial & Temporal Semivariogram) ===\n";
    os << std::fixed << std::setprecision(4);

    os << "Temporal gamma_T -> lag1: " << features_.temp_lag1.mean
       << " | lag2: " << features_.temp_lag2.mean
       << " | lag4: " << features_.temp_lag4.mean
       << " | lag8: " << features_.temp_lag8.mean << "\n";

    os << "Temporal Profile -> growth(8/1): " << features_.temp_growth_ratio_8_1
       << " | nugget(1/8): " << features_.temp_nugget_ratio
       << " | log_slope: " << features_.temp_log_slope
       << " (white noise ~= 0.0)\n";

    os << "Spatial gamma_S  -> h1: " << features_.spatial_h1.mean
       << " | h2: " << features_.spatial_h2.mean
       << " | h4: " << features_.spatial_h4.mean
       << " | growth(4/1): " << features_.spatial_growth_ratio_4_1
       << " | h1_CV: " << std::setprecision(5) << features_.spatial_h1_cv << "\n\n";
}

void VariogramAnalysisModule::exportFeatures(
    std::vector<std::pair<std::string, double>>& out) const {
    out.emplace_back("va_temp_lag1_mean", features_.temp_lag1.mean);
    out.emplace_back("va_temp_lag1_std", features_.temp_lag1.stddev);
    out.emplace_back("va_temp_lag2_mean", features_.temp_lag2.mean);
    out.emplace_back("va_temp_lag4_mean", features_.temp_lag4.mean);
    out.emplace_back("va_temp_lag8_mean", features_.temp_lag8.mean);

    out.emplace_back("va_temp_growth_8_1", features_.temp_growth_ratio_8_1);
    out.emplace_back("va_temp_nugget_ratio", features_.temp_nugget_ratio);
    out.emplace_back("va_temp_log_slope", features_.temp_log_slope);

    out.emplace_back("va_spatial_h1_mean", features_.spatial_h1.mean);
    out.emplace_back("va_spatial_h2_mean", features_.spatial_h2.mean);
    out.emplace_back("va_spatial_h4_mean", features_.spatial_h4.mean);
    out.emplace_back("va_spatial_growth_4_1", features_.spatial_growth_ratio_4_1);
    out.emplace_back("va_spatial_h1_cv", features_.spatial_h1_cv);
}

} // namespace forgery
