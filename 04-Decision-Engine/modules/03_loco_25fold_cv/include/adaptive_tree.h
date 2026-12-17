#pragma once

#include "model_interface.h"

#include <array>
#include <string>

namespace decision {

// Automatically computed thresholds for a single fold of the 8-branch camera-agnostic rule tree
struct LocoTreeConfig {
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

    static std::array<std::string, 8> thresholdNames() {
        return {
            "d1_fs_ncc_mean_min",
            "d2_fs_near_dup_ratio_min",
            "d3_ma_coherence_std_max",
            "d4_ma_coherence_mean_max",
            "d5_va_temp_lag1_mean_max",
            "d6_si_longest_strict_sec_min",
            "d7_si_longest_struct_ratio_min",
            "d8_cn_consec_corr_std_max"
        };
    }
};

// Independent 8-branch automatic adaptive rule tree inside MODULE 03
class LocoAdaptiveTree : public IClassifierModel {
public:
    static constexpr int kBranchCount = 8;

    explicit LocoAdaptiveTree(bool adaptive_margin = true);

    std::string name() const override { return "03_loco_25fold_cv"; }

    // Computes the 8 thresholds exclusively from authentic videos in the 24 training cameras
    void fit(const std::vector<VideoSample>& train_samples) override;

    // Predicts FORGED / AUTHENTIC for videos from the 1 held-out blind camera
    Prediction predict(const VideoSample& sample) const override;

    const LocoTreeConfig& config() const { return cfg_; }

private:
    bool adaptive_margin_ = true;
    LocoTreeConfig cfg_;
};

} // namespace decision
