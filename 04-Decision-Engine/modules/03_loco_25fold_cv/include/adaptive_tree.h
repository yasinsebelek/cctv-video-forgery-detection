#pragma once

#include "model_interface.h"

#include <array>
#include <string>

namespace decision {

// 8-dalli kamera-bagimsiz karar agacinin tek bir turda otomatik hesaplanan esikleri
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

// MODUL 03 icindeki bagimsiz 8-dalli otomatik adaptif karar agaci
class LocoAdaptiveTree : public IClassifierModel {
public:
    static constexpr int kBranchCount = 8;

    explicit LocoAdaptiveTree(bool adaptive_margin = true);

    std::string name() const override { return "03_loco_25fold_cv"; }

    // Yalnizca 24 egitim kamerasindaki gercek (authentic) videolardan 8 esigi hesaplar
    void fit(const std::vector<VideoSample>& train_samples) override;

    // Disarida birakilan 1 kor kameranin videosu icin SAHTE / GERCEK karari verir
    Prediction predict(const VideoSample& sample) const override;

    const LocoTreeConfig& config() const { return cfg_; }

private:
    bool adaptive_margin_ = true;
    LocoTreeConfig cfg_;
};

} // namespace decision
