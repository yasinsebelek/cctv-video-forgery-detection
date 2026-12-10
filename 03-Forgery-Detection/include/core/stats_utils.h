#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace forgery {

struct SeriesStats {
    size_t count = 0;
    double mean = 0.0;
    double stddev = 0.0;
    double median = 0.0;
    double mad_median = 0.0;        // Median Absolute Deviation (robust scale)
    double iqr = 0.0;               // Q3 - Q1
    double min_val = 0.0;
    double max_val = 0.0;
    int min_idx = -1;
    int max_idx = -1;
    double min_zscore = 0.0;        // (mean - min) / std
    double max_zscore = 0.0;        // (max - mean) / std
    double robust_max_zscore = 0.0; // (max - median) / (1.4826 * mad_median)
    double robust_min_zscore = 0.0; // (median - min) / (1.4826 * mad_median)
    double skewness = 0.0;
    double kurtosis = 0.0;          // Excess kurtosis (normal distribution = 0)
};

// Streaming online statistics accumulator using Pebay's extension of Welford's algorithm.
// - Exact mean, stddev, min/max, z-scores, skewness, kurtosis in strict O(1) RAM.
// - Bounded-memory reservoir for median, IQR, MAD, and robust Z-scores:
//   * 100% exact up to max_quantile_samples (default 65,536 frames ~= 36 min @ 30fps, <= 512 KB).
//   * Safely capped via deterministic reservoir sampling on multi-hour videos.
//   * Pass max_quantile_samples = 0 for strict O(1) memory without quantile tracking.
class OnlineStats {
public:
    explicit OnlineStats(size_t max_quantile_samples = 65536);

    void reset();
    void push(double value, int sample_index = -1);

    size_t count() const { return count_; }
    SeriesStats finalize() const;

private:
    size_t max_quantile_samples_ = 65536;
    size_t count_ = 0;
    double mean_ = 0.0;
    double m2_ = 0.0;
    double m3_ = 0.0;
    double m4_ = 0.0;
    double min_val_ = 0.0;
    double max_val_ = 0.0;
    int min_idx_ = -1;
    int max_idx_ = -1;

    std::vector<double> reservoir_;
    std::mt19937_64 rng_{42};
};

class StatsUtils {
public:
    // Computes classical + robust descriptive statistics on an in-memory 1D series.
    static SeriesStats compute(const std::vector<double>& values);

    // Computes linear-interpolated percentile p in [0.0, 1.0] on an ALREADY sorted vector.
    static double percentileSorted(const std::vector<double>& sorted, double p);

    // Pearson correlation coefficient between two equal-length vectors.
    static double pearsonCorrelation(const std::vector<double>& x, const std::vector<double>& y);
};

} // namespace forgery
