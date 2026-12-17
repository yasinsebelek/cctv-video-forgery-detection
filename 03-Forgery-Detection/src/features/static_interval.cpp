#include "features/static_interval.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <opencv2/imgproc.hpp>

namespace forgery {

void StaticIntervalModule::RunTracker::reset() {
    in_run = false;
    curr_start_frame = -1;
    curr_start_sec = 0.0;
    curr_len_frames = 0;
    total_static_transitions = 0;
    max_len_frames = 0;
    max_duration_sec = 0.0;
    best_start_frame = -1;
    best_end_frame = -1;
    qualifying_interval_count = 0;
    qualifying_duration_sum_sec = 0.0;
}

void StaticIntervalModule::RunTracker::update(bool is_static,
                                              int prev_frame,
                                              int curr_frame,
                                              double prev_sec,
                                              double curr_sec,
                                              double min_interval_sec) {
    if (is_static) {
        ++total_static_transitions;
        if (!in_run) {
            in_run = true;
            curr_start_frame = prev_frame;
            curr_start_sec = prev_sec;
            curr_len_frames = 1;
        } else {
            ++curr_len_frames;
        }

        const double curr_dur = std::max(0.0, curr_sec - curr_start_sec);
        if (curr_len_frames > max_len_frames) {
            max_len_frames = curr_len_frames;
            max_duration_sec = curr_dur;
            best_start_frame = curr_start_frame;
            best_end_frame = curr_frame;
        }
    } else if (in_run) {
        const double run_dur = std::max(0.0, prev_sec - curr_start_sec);
        if (run_dur >= min_interval_sec) {
            ++qualifying_interval_count;
            qualifying_duration_sum_sec += run_dur;
        }
        in_run = false;
        curr_len_frames = 0;
    }
}

void StaticIntervalModule::RunTracker::close(int last_frame,
                                             double last_sec,
                                             double min_interval_sec) {
    if (!in_run) {
        return;
    }
    const double run_dur = std::max(0.0, last_sec - curr_start_sec);
    if (curr_len_frames > max_len_frames) {
        max_len_frames = curr_len_frames;
        max_duration_sec = run_dur;
        best_start_frame = curr_start_frame;
        best_end_frame = last_frame;
    }
    if (run_dur >= min_interval_sec) {
        ++qualifying_interval_count;
        qualifying_duration_sum_sec += run_dur;
    }
    in_run = false;
}

StaticIntervalModule::StaticIntervalModule(double strict_mae_thresh,
                                           double struct_blur_thresh,
                                           double min_interval_sec)
    : strict_mae_thresh_(strict_mae_thresh),
      struct_blur_thresh_(struct_blur_thresh),
      min_interval_sec_(min_interval_sec) {}

void StaticIntervalModule::init(const VideoMeta& meta) {
    fallback_fps_ = (meta.fps > 1e-3) ? meta.fps : 25.0;
    prev_y_.release();
    prev_blur_.release();
    prev_frame_idx_ = -1;
    prev_sec_ = 0.0;
    first_sec_ = 0.0;
    has_first_frame_ = false;
    transitions_ = 0;

    strict_tracker_.reset();
    struct_tracker_.reset();
    noise_suppression_stats_.reset();
    for (auto& b : block_accums_) {
        b.reset();
    }

    features_ = StaticIntervalFeatures{};
}

void StaticIntervalModule::processFrame(const FramePacket& packet) {
    const double curr_sec = packet.has_pts
                                ? packet.timestamp_sec
                                : (static_cast<double>(packet.index) / fallback_fps_);

    if (!has_first_frame_) {
        first_sec_ = curr_sec;
        has_first_frame_ = true;
    }

    // 1. Produce a 5x5 Gaussian blurred copy without mutating original y_frame
    cv::Mat curr_blur;
    cv::GaussianBlur(packet.y_frame, curr_blur, cv::Size(5, 5), 1.2);

    // 2. Measure both full-frame and 4x4 regional differences against previous frame
    if (!prev_y_.empty()) {
        cv::Mat raw_diff, blur_diff;
        cv::absdiff(packet.y_frame, prev_y_, raw_diff);
        cv::absdiff(curr_blur, prev_blur_, blur_diff);

        const double raw_mae = cv::mean(raw_diff)[0];
        const double blur_mae = cv::mean(blur_diff)[0];

        strict_tracker_.update(raw_mae < strict_mae_thresh_, prev_frame_idx_, packet.index,
                               prev_sec_, curr_sec, min_interval_sec_);
        struct_tracker_.update(blur_mae < struct_blur_thresh_, prev_frame_idx_, packet.index,
                               prev_sec_, curr_sec, min_interval_sec_);

        if (raw_mae > 0.005) {
            const double suppression = raw_mae / (blur_mae + 0.005);
            noise_suppression_stats_.push(suppression, prev_frame_idx_);
        }

        // 4x4 regional analysis (region_freezing detection at near-zero extra cost from existing diff matrices)
        const int bh = raw_diff.rows / kGrid;
        const int bw = raw_diff.cols / kGrid;
        if (bh >= 8 && bw >= 8) {
            for (int gy = 0; gy < kGrid; ++gy) {
                for (int gx = 0; gx < kGrid; ++gx) {
                    const int b_idx = gy * kGrid + gx;
                    const cv::Rect roi(gx * bw, gy * bh, bw, bh);
                    const double b_raw = cv::mean(raw_diff(roi))[0];
                    const double b_blur = cv::mean(blur_diff(roi))[0];

                    auto& acc = block_accums_[static_cast<size_t>(b_idx)];
                    acc.blur_mae_sum += b_blur;
                    if (b_raw < strict_mae_thresh_) {
                        ++acc.strict_static_count;
                    }
                    if (b_blur < struct_blur_thresh_) {
                        ++acc.struct_static_count;
                    }
                    if (b_raw > 0.005) {
                        acc.noise_supp_sum += b_raw / (b_blur + 0.005);
                        ++acc.noise_supp_count;
                    }
                }
            }
        }

        ++transitions_;
    }

    // 3. Retain only the last frame and its blurred copy
    prev_y_ = packet.y_frame;
    prev_blur_ = std::move(curr_blur);
    prev_frame_idx_ = packet.index;
    prev_sec_ = curr_sec;
}

void StaticIntervalModule::finalize() {
    if (has_first_frame_) {
        strict_tracker_.close(prev_frame_idx_, prev_sec_, min_interval_sec_);
        struct_tracker_.close(prev_frame_idx_, prev_sec_, min_interval_sec_);
        features_.total_duration_sec = std::max(0.0, prev_sec_ - first_sec_);
    }

    features_.transitions = transitions_;
    features_.noise_suppression = noise_suppression_stats_.finalize();

    if (transitions_ > 0) {
        const double total = static_cast<double>(transitions_);
        features_.strict_total_ratio =
            static_cast<double>(strict_tracker_.total_static_transitions) / total;
        features_.longest_strict_ratio =
            static_cast<double>(strict_tracker_.max_len_frames) / total;

        features_.struct_total_ratio =
            static_cast<double>(struct_tracker_.total_static_transitions) / total;
        features_.longest_struct_ratio =
            static_cast<double>(struct_tracker_.max_len_frames) / total;

        // 4x4 regional summary metrics (region_freezing contrast analysis)
        std::vector<double> strict_ratios;
        std::vector<double> struct_ratios;
        std::vector<double> blur_means;
        std::vector<double> noise_supps;
        strict_ratios.reserve(kNumBlocks);
        struct_ratios.reserve(kNumBlocks);
        blur_means.reserve(kNumBlocks);
        noise_supps.reserve(kNumBlocks);

        for (const auto& acc : block_accums_) {
            strict_ratios.push_back(static_cast<double>(acc.strict_static_count) / total);
            struct_ratios.push_back(static_cast<double>(acc.struct_static_count) / total);
            blur_means.push_back(acc.blur_mae_sum / total);
            if (acc.noise_supp_count > 0) {
                noise_supps.push_back(acc.noise_supp_sum /
                                      static_cast<double>(acc.noise_supp_count));
            }
        }

        std::sort(strict_ratios.begin(), strict_ratios.end());
        std::sort(struct_ratios.begin(), struct_ratios.end());
        std::sort(blur_means.begin(), blur_means.end());

        features_.region_max_strict_ratio = strict_ratios.back();
        features_.region_max_struct_ratio = struct_ratios.back();

        const double med_struct = StatsUtils::percentileSorted(struct_ratios, 0.5);
        features_.region_static_contrast = features_.region_max_struct_ratio - med_struct;

        const double p75_blur = StatsUtils::percentileSorted(blur_means, 0.75);
        if (p75_blur > 1e-6) {
            features_.region_min_to_p75_blur_mae = blur_means.front() / p75_blur;
        }

        if (!noise_supps.empty()) {
            std::sort(noise_supps.begin(), noise_supps.end());
            features_.region_max_noise_supp = noise_supps.back();
            const double med_supp = StatsUtils::percentileSorted(noise_supps, 0.5);
            if (med_supp > 1e-6) {
                features_.region_noise_supp_contrast = features_.region_max_noise_supp / med_supp;
            }
        }
    }

    features_.longest_strict_sec = strict_tracker_.max_duration_sec;
    features_.strict_interval_count = strict_tracker_.qualifying_interval_count;
    features_.strict_start_frame = strict_tracker_.best_start_frame;
    features_.strict_end_frame = strict_tracker_.best_end_frame;

    features_.longest_struct_sec = struct_tracker_.max_duration_sec;
    features_.struct_interval_count = struct_tracker_.qualifying_interval_count;
    features_.struct_start_frame = struct_tracker_.best_start_frame;
    features_.struct_end_frame = struct_tracker_.best_end_frame;

    if (struct_tracker_.qualifying_interval_count > 0) {
        features_.struct_mean_sec =
            struct_tracker_.qualifying_duration_sum_sec /
            static_cast<double>(struct_tracker_.qualifying_interval_count);
    }

    // Memory cleanup
    prev_y_.release();
    prev_blur_.release();
}

void StaticIntervalModule::printSummary(std::ostream& os) const {
    os << "=== [4/7] Static Interval & Regional Freezing Analysis ===\n";
    os << std::fixed << std::setprecision(4);

    os << "Strict Static (pure) -> total_ratio: " << features_.strict_total_ratio
       << " | longest: " << std::setprecision(2) << features_.longest_strict_sec << " s"
       << " (" << (features_.longest_strict_ratio * 100.0) << "%)"
       << " | intervals: " << features_.strict_interval_count;
    if (features_.strict_start_frame >= 0) {
        os << " [frame " << features_.strict_start_frame << "->" << features_.strict_end_frame << "]";
    }
    os << "\n";

    os << std::setprecision(4);
    os << "Struct Static (5x5)  -> total_ratio: " << features_.struct_total_ratio
       << " | longest: " << std::setprecision(2) << features_.longest_struct_sec << " s"
       << " (" << (features_.longest_struct_ratio * 100.0) << "%)"
       << " | intervals: " << features_.struct_interval_count
       << " | mean_len: " << features_.struct_mean_sec << " s";
    if (features_.struct_start_frame >= 0) {
        os << " [frame " << features_.struct_start_frame << "->" << features_.struct_end_frame << "]";
    }
    os << "\n";

    os << std::setprecision(4);
    os << "Noise Suppression    -> mean: " << features_.noise_suppression.mean
       << " | std: " << features_.noise_suppression.stddev
       << " | max: " << features_.noise_suppression.max_val << "\n";

    os << "4x4 Regional Grid    -> max_strict: " << features_.region_max_strict_ratio
       << " | max_struct: " << features_.region_max_struct_ratio
       << " | contrast: " << features_.region_static_contrast
       << " | min/p75_blur: " << features_.region_min_to_p75_blur_mae
       << " | noise_contrast: " << features_.region_noise_supp_contrast << "\n\n";
}

void StaticIntervalModule::exportFeatures(
    std::vector<std::pair<std::string, double>>& out) const {
    out.emplace_back("si_strict_total_ratio", features_.strict_total_ratio);
    out.emplace_back("si_longest_strict_sec", features_.longest_strict_sec);
    out.emplace_back("si_longest_strict_ratio", features_.longest_strict_ratio);
    out.emplace_back("si_strict_interval_count",
                     static_cast<double>(features_.strict_interval_count));

    out.emplace_back("si_struct_total_ratio", features_.struct_total_ratio);
    out.emplace_back("si_longest_struct_sec", features_.longest_struct_sec);
    out.emplace_back("si_longest_struct_ratio", features_.longest_struct_ratio);
    out.emplace_back("si_struct_interval_count",
                     static_cast<double>(features_.struct_interval_count));
    out.emplace_back("si_struct_mean_sec", features_.struct_mean_sec);

    out.emplace_back("si_noise_suppression_mean", features_.noise_suppression.mean);
    out.emplace_back("si_noise_suppression_std", features_.noise_suppression.stddev);
    out.emplace_back("si_noise_suppression_max", features_.noise_suppression.max_val);

    out.emplace_back("si_region_max_strict_ratio", features_.region_max_strict_ratio);
    out.emplace_back("si_region_max_struct_ratio", features_.region_max_struct_ratio);
    out.emplace_back("si_region_static_contrast", features_.region_static_contrast);
    out.emplace_back("si_region_min_to_p75_blur", features_.region_min_to_p75_blur_mae);
    out.emplace_back("si_region_max_noise_supp", features_.region_max_noise_supp);
    out.emplace_back("si_region_noise_supp_contrast", features_.region_noise_supp_contrast);
}

} // namespace forgery
