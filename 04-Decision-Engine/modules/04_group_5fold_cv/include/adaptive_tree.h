#pragma once

#include "model_interface.h"

#include <array>
#include <string>

namespace decision {

// 8 thresholds computed from 20 training cameras in a 5-Fold Group CV fold
struct Group5TreeConfig {
    double d1_fs_ncc_mean_min = 0.0;
    double d2_fs_near_dup_ratio_min = 0.0;
    double d3_ma_coherence_std_max = 0.0;
    double d4_ma_coherence_mean_max = 0.0;
    double d5_va_temp_lag1_mean_max = 0.0;
    double d6_si_longest_strict_sec_min = 0.0;
    double d7_si_longest_struct_ratio_min = 0.0;
    double d8_cn_consec_corr_std_max = 0.0;

    int n_train_cameras = 0;
    double margin_scale = 1.0;

    bool saveToFile(const std::string& filepath, int fold_idx) const;

    std::array<double, 8> toArray() const {
        return {
            d1_fs_ncc_mean_min,
            d2_fs_near_dup_ratio_min,
            d3_ma_coherence_std_max,
            d4_ma_coherence_mean_max,
            d5_va_temp_lag1_mean_max,
            d6_si_longest_strict_sec_min,
            d7_si_longest_struct_ratio_min,
            d8_cn_consec_corr_std_max
        };
    }
};

// Independent 8-branch automatic adaptive rule tree inside MODULE 04
class Group5AdaptiveTree : public IClassifierModel {
public:
    static constexpr int kBranchCount = 8;

    explicit Group5AdaptiveTree(bool adaptive_margin = true);

    std::string name() const override { return "04_group_5fold_cv"; }

    // Computes the 8 thresholds exclusively from authentic videos in the 20 training cameras
    void fit(const std::vector<VideoSample>& train_samples) override;

    // Predicts FORGED / AUTHENTIC for videos from the 5 held-out blind cameras
    Prediction predict(const VideoSample& sample) const override;

    const Group5TreeConfig& config() const { return cfg_; }

private:
    bool adaptive_margin_ = true;
    Group5TreeConfig cfg_;
};

} // namespace decision
