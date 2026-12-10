#include "core/stats_utils.h"

#include <algorithm>
#include <cmath>

namespace forgery {

OnlineStats::OnlineStats(size_t max_quantile_samples)
    : max_quantile_samples_(max_quantile_samples) {}

void OnlineStats::reset() {
    count_ = 0;
    mean_ = 0.0;
    m2_ = 0.0;
    m3_ = 0.0;
    m4_ = 0.0;
    min_val_ = 0.0;
    max_val_ = 0.0;
    min_idx_ = -1;
    max_idx_ = -1;
    reservoir_.clear();
    rng_.seed(42);
}

void OnlineStats::push(double value, int sample_index) {
    const int idx = (sample_index >= 0) ? sample_index : static_cast<int>(count_);

    if (count_ == 0) {
        min_val_ = value;
        max_val_ = value;
        min_idx_ = idx;
        max_idx_ = idx;
    } else {
        if (value < min_val_) {
            min_val_ = value;
            min_idx_ = idx;
        }
        if (value > max_val_) {
            max_val_ = value;
            max_idx_ = idx;
        }
    }

    // Pebay (2008) numerically stable online update for 1st..4th central moments
    const double n1 = static_cast<double>(count_);
    ++count_;
    const double n = static_cast<double>(count_);
    const double delta = value - mean_;
    const double delta_n = delta / n;
    const double delta_n2 = delta_n * delta_n;
    const double term1 = delta * delta_n * n1;

    mean_ += delta_n;
    m4_ += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * m2_ - 4.0 * delta_n * m3_;
    m3_ += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * m2_;
    m2_ += term1;

    // Bounded-memory reservoir for median / IQR / MAD
    if (max_quantile_samples_ > 0) {
        if (reservoir_.size() < max_quantile_samples_) {
            reservoir_.push_back(value);
        } else {
            // Algorithm R (Vitter): uniform random replacement with probability k / count_
            std::uniform_int_distribution<size_t> dist(0, count_ - 1);
            const size_t slot = dist(rng_);
            if (slot < max_quantile_samples_) {
                reservoir_[slot] = value;
            }
        }
    }
}

SeriesStats OnlineStats::finalize() const {
    SeriesStats s;
    s.count = count_;
    if (count_ == 0) {
        return s;
    }

    const double n = static_cast<double>(count_);
    s.mean = mean_;
    s.min_val = min_val_;
    s.max_val = max_val_;
    s.min_idx = min_idx_;
    s.max_idx = max_idx_;

    const double var = m2_ / n;
    s.stddev = (var > 0.0) ? std::sqrt(var) : 0.0;

    if (s.stddev > 1e-12) {
        s.min_zscore = (s.mean - s.min_val) / s.stddev;
        s.max_zscore = (s.max_val - s.mean) / s.stddev;
        if (m2_ > 1e-15) {
            s.skewness = (std::sqrt(n) * m3_) / std::pow(m2_, 1.5);
            s.kurtosis = (n * m4_) / (m2_ * m2_) - 3.0;
        }
    }

    if (!reservoir_.empty()) {
        std::vector<double> sorted = reservoir_;
        std::sort(sorted.begin(), sorted.end());

        s.median = StatsUtils::percentileSorted(sorted, 0.5);
        const double q1 = StatsUtils::percentileSorted(sorted, 0.25);
        const double q3 = StatsUtils::percentileSorted(sorted, 0.75);
        s.iqr = q3 - q1;

        std::vector<double> abs_devs(sorted.size());
        for (size_t i = 0; i < sorted.size(); ++i) {
            abs_devs[i] = std::abs(sorted[i] - s.median);
        }
        std::sort(abs_devs.begin(), abs_devs.end());
        s.mad_median = StatsUtils::percentileSorted(abs_devs, 0.5);

        // Consistency constant 1.4826 scales MAD to match normal distribution sigma
        const double robust_sigma = 1.4826 * s.mad_median;
        if (robust_sigma > 1e-12) {
            s.robust_max_zscore = (s.max_val - s.median) / robust_sigma;
            s.robust_min_zscore = (s.median - s.min_val) / robust_sigma;
        }
    }

    return s;
}

double StatsUtils::percentileSorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1) {
        return sorted[0];
    }
    const double clamped = std::max(0.0, std::min(1.0, p));
    const double idx = clamped * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

SeriesStats StatsUtils::compute(const std::vector<double>& values) {
    OnlineStats acc(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        acc.push(values[i], static_cast<int>(i));
    }
    return acc.finalize();
}

double StatsUtils::pearsonCorrelation(const std::vector<double>& x,
                                      const std::vector<double>& y) {
    if (x.size() != y.size() || x.size() < 2) {
        return 0.0;
    }
    const size_t n = x.size();
    double mean_x = 0.0;
    double mean_y = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mean_x += x[i];
        mean_y += y[i];
    }
    mean_x /= static_cast<double>(n);
    mean_y /= static_cast<double>(n);

    double num = 0.0;
    double den_x = 0.0;
    double den_y = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = x[i] - mean_x;
        const double dy = y[i] - mean_y;
        num += dx * dy;
        den_x += dx * dx;
        den_y += dy * dy;
    }
    const double den = std::sqrt(den_x * den_y);
    return (den > 1e-12) ? (num / den) : 0.0;
}

} // namespace forgery
