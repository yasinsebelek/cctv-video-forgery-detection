#pragma once

#include "model_interface.h"

#include <ostream>
#include <string>

namespace decision {

// Module 02: Automatically computed thresholds for the improved 8-branch camera-agnostic rule tree
struct AdaptiveTreeConfig {
    double d1_fs_ncc_mean_min = 0.0;
    double d2_fs_near_dup_ratio_min = 0.0;
    double d3_ma_coherence_std_max = 0.0;
    double d4_ma_coherence_mean_max = 0.0;
    double d5_va_temp_lag1_mean_max = 0.0;
    double d6_si_longest_strict_sec_min = 0.0;
    double d7_si_longest_struct_ratio_min = 0.0;
    double d8_cn_consec_corr_std_max = 0.0;

    int n_train_cameras = 0;
    int n_train_videos = 0;
    double margin_scale = 1.0;
    bool adaptive_margin = true;

    bool saveToFile(const std::string& filepath) const;
};

// MODULE 02: Improved 8-Branch Automatically Adaptive Rule Tree
// The 3 fragile branches that caused false alarms in Module 01 (cn_min_z, ra_min_z, iframe_ratio)
// were removed and replaced with 8 camera-agnostic continuity/variogram/motion branches.
class AdaptiveRuleTree : public IClassifierModel {
public:
    static constexpr int kBranchCount = 8;

    explicit AdaptiveRuleTree(bool adaptive_margin = true);

    std::string name() const override { return "02_adaptive_rule_tree"; }

    // Automatically computes the 8 thresholds exclusively from authentic videos in the training set
    void fit(const std::vector<VideoSample>& train_samples) override;

    // Returns FORGED if at least one of the 8 branches triggers, otherwise AUTHENTIC
    Prediction predict(const VideoSample& sample) const override;

    const AdaptiveTreeConfig& config() const { return cfg_; }

    // Prints the computed thresholds cleanly to stdout/stream
    static void printConfig(std::ostream& os, const AdaptiveTreeConfig& cfg);

private:
    bool adaptive_margin_ = true;
    AdaptiveTreeConfig cfg_;
};

} // namespace decision
