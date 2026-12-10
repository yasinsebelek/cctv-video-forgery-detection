#pragma once

#include "model_interface.h"

#include <ostream>
#include <string>
#include <vector>

namespace decision {

// Ilk deney (Baseline) 8 dalli karar agaci esik parametreleri
struct BaselineConfig {
    double d1_strict_static_sec_min = 2.00;
    double d2_cn_consec_min_z_min = 8.57;
    double d3_ra_temp_min_z_min = 9.48;
    double d4_cn_consec_std_max = 0.0156;
    double d4_ssim_mean_min = 0.9985;
    double d5_coherence_mean_max = 0.154;
    double d6_iframe_diff_ratio_min = 5.70;
    double d7_region_max_struct_min = 0.96;
    double d7_region_contrast_min = 0.25;
    double d8_ssim_mean_min = 0.9968;
    double d8_cn_consec_corr_min = 0.982;
    double d8_coherence_mean_max = 0.245;

    // Yapilandirma dosyasindan esikleri okur
    static BaselineConfig loadFromFile(const std::string& filepath);
};

// Her bir dalin tek basina kac gercek videoda FP, kac sahte videoda TP urettigini tutar
struct BranchAuditRow {
    int branch_id = 0;
    std::string branch_name;
    int auth_fp = 0;
    int auth_total = 0;
    int forg_tp = 0;
    int forg_total = 0;
    int unique_forg_tp = 0;
};

// MODUL 01: Ilk yaptigimiz 8-dalli elle kalibre karar agaci (Baseline)
class BaselineRuleTree : public IClassifierModel {
public:
    static constexpr int kBranchCount = 8;

    explicit BaselineRuleTree(const BaselineConfig& cfg = BaselineConfig{});

    std::string name() const override { return "01_baseline_rule_tree"; }

    // Sabit elle kalibre esikli model oldugu icin fit() isleminde esikler degismez
    void fit(const std::vector<VideoSample>& /*train_samples*/) override {}

    // 8 daldan en az biri tetiklenirse SAHTE, hicbiri tetiklenmezse GERCEK dondurur
    Prediction predict(const VideoSample& sample) const override;

    // Dal bazli hata otopsisi: hangi dalin kac FP ve TP urettigini tek tek hesaplar
    std::vector<BranchAuditRow> auditBranches(const std::vector<VideoSample>& samples) const;

    // Dal otopsi tablosunu terminale yazdirir ve CSV olarak kaydeder
    static void printBranchAudit(std::ostream& os, const std::vector<BranchAuditRow>& rows);
    static bool saveBranchAuditCsv(const std::string& filepath,
                                   const std::vector<BranchAuditRow>& rows);

private:
    bool evalBranch(int branch_idx, const VideoSample& sample, std::string* reason_out = nullptr) const;
    BaselineConfig cfg_;
};

} // namespace decision
