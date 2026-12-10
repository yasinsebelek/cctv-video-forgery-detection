#pragma once

#include "model_interface.h"

#include <array>
#include <string>

namespace decision {

// 5-Fold Group CV turunda 20 egitim kamerasindan hesaplanan 8 esik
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

// MODUL 04 icindeki bagimsiz 8-dalli otomatik adaptif karar agaci
class Group5AdaptiveTree : public IClassifierModel {
public:
    static constexpr int kBranchCount = 8;

    explicit Group5AdaptiveTree(bool adaptive_margin = true);

    std::string name() const override { return "04_group_5fold_cv"; }

    // Yalnizca 20 egitim kamerasindaki gercek (authentic) videolardan 8 esigi hesaplar
    void fit(const std::vector<VideoSample>& train_samples) override;

    // Disarida birakilan 5 kor kameranin videolari icin SAHTE / GERCEK karari verir
    Prediction predict(const VideoSample& sample) const override;

    const Group5TreeConfig& config() const { return cfg_; }

private:
    bool adaptive_margin_ = true;
    Group5TreeConfig cfg_;
};

} // namespace decision
