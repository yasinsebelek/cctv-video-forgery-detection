#pragma once

#include "model_interface.h"

#include <ostream>
#include <string>

namespace decision {

// Modul 02: Iyilesitirilmis 8-dalli kamera-bagimsiz karar agacinin otomatik hesaplanan esikleri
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

// MODUL 02: Iyilesitirilmis 8-Dalli Otomatik Adaptif Karar Agaci
// Modul 01'de yanlis alarm patlatan 3 kirilgan dal (cn_min_z, ra_min_z, iframe_ratio)
// cikarilmis; yerine kamera-bagimsiz 8 sureklilik/variogram/hareket dali eklenmistir.
class AdaptiveRuleTree : public IClassifierModel {
public:
    static constexpr int kBranchCount = 8;

    explicit AdaptiveRuleTree(bool adaptive_margin = true);

    std::string name() const override { return "02_adaptive_rule_tree"; }

    // Yalnizca egitim kumesindeki gercek (authentic) videolardan 8 esigi otomatik hesaplar
    void fit(const std::vector<VideoSample>& train_samples) override;

    // 8 daldan en az biri tetiklenirse SAHTE, hicbiri tetiklenmezse GERCEK dondurur
    Prediction predict(const VideoSample& sample) const override;

    const AdaptiveTreeConfig& config() const { return cfg_; }

    // Hesaplanan esikleri terminale okunakli yazdirir
    static void printConfig(std::ostream& os, const AdaptiveTreeConfig& cfg);

private:
    bool adaptive_margin_ = true;
    AdaptiveTreeConfig cfg_;
};

} // namespace decision
