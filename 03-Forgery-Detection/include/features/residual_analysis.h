#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [6/7] Artik Analizi (Residual Analysis) ozellik sonuclari
// Her kareden 3x3 medyan filtre ile sahne icerigi cikarilir: R_t = I_t - Median3x3(I_t)
struct ResidualFeatures {
    // Gercekten islenen kare sayisi
    size_t frame_count = 0;

    // 1) Mekansal artik enerjisi: E_t = mean(R_t^2)
    // Yapay gurultu enjeksiyonunda artar; tam dondurmada video boyunca neredeyse sabit kalir
    SeriesStats res_energy;

    // 2) Artigin kare ici standart sapmasi: std(R_t)
    SeriesStats res_std;

    // 3) Artigin kare ici sivriligi (excess kurtosis)
    // Dogal goruntu artigi agir-kuyrukludur (yuksek kurtosis); yapay Gauss gurultusu kurtosis'i dusurur
    SeriesStats res_kurtosis;

    // 4) Ardisik kareler arasi artik enerjisi adim degisimi: |E_t - E_{t-1}|
    // Kismi gurultu ekleme veya baska videodan yama (splicing) sinirinda keskin sicrama yapar
    SeriesStats energy_step;

    // 5) Zamansal artik farki: mean(|R_t - R_{t-1}|)
    SeriesStats temp_res_diff;

    // 6) Ardisik artik haritalari korelasyonu: NCC(R_{t-1}, R_t)
    // Saf dondurmada ~1.0'a yapismis kalir; yapay bagimsiz gurultude sert duser
    SeriesStats temp_res_corr;

    // Artik enerjisinin video boyunca degisim katsayisi (std / mean)
    double res_energy_cv = 0.0;
};

// [6/7] Akan (Streaming) Artik Analizi Modulu
// RAM'de yalnizca bir onceki karenin CV_32F artik haritasini (prev_res_) tutar.
class ResidualAnalysisModule : public IFeatureModule {
public:
    std::string name() const override { return "ResidualAnalysis"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const ResidualFeatures& features() const { return features_; }

private:
    // Iki CV_32F artik haritasi arasinda Pearson korelasyonu (NCC)
    static double computeResidualNCC(const cv::Mat& r1, const cv::Mat& r2);

    // Kayan pencere: yalnizca son artik matrisi (finalize icinde serbest birakilir)
    cv::Mat prev_res_;
    int prev_idx_ = -1;
    bool has_prev_energy_ = false;
    double prev_energy_ = 0.0;

    OnlineStats res_energy_stats_;
    OnlineStats res_std_stats_;
    OnlineStats res_kurtosis_stats_;
    OnlineStats energy_step_stats_;
    OnlineStats temp_res_diff_stats_;
    OnlineStats temp_res_corr_stats_;

    ResidualFeatures features_;
};

} // namespace forgery
