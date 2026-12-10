#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <deque>
#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [5/7] Variogram Analizi (Mekansal ve Zamansal Semivariogram) ozellik sonuclari
// Semivariogram formulu: gamma(h) = 0.5 * E[(I(p) - I(p + h))^2]
struct VariogramFeatures {
    // --- Zamansal Semivariogram (gecikmeler: lag = 1, 2, 4, 8 kare) ---
    // Gercek hareketli videoda gecikme arttikca nesne uzaklasir -> gamma_T(8) >> gamma_T(1)
    // Yapay beyaz gurultulu donmada (nugget etkisi) tum gecikmeler esittir -> gamma_T(8) ~= gamma_T(1)
    SeriesStats temp_lag1;
    SeriesStats temp_lag2;
    SeriesStats temp_lag4;
    SeriesStats temp_lag8;

    // Zamansal buyume orani: gamma_T(8) / (gamma_T(1) + eps)
    // Yapay beyaz gurultude ~1.0; gercek akici harekette belirgin bicimde > 1.0
    double temp_growth_ratio_8_1 = 0.0;

    // Nugget-to-Sill orani: gamma_T(1) / (gamma_T(8) + eps) [~1.0 = saf gurultu, dusuk = akici hareket]
    double temp_nugget_ratio = 0.0;

    // Log-log Hurst egimi: log(gamma_T(tau)) vs log(tau) dogrusal regresyon egimi
    // Beyaz gurultude ~0.0; duzgun harekette 1.0 - 2.0 araligina cikar
    double temp_log_slope = 0.0;

    // --- Mekansal Semivariogram (piksel mesafeleri: h = 1, 2, 4 piksel) ---
    // Yapay piksel-bazli gurultu enjeksiyonu h=1'deki nugget varyansini sisirir
    SeriesStats spatial_h1;
    SeriesStats spatial_h2;
    SeriesStats spatial_h4;

    // Mekansal buyume orani: gamma_S(4) / (gamma_S(1) + eps)
    double spatial_growth_ratio_4_1 = 0.0;

    // Mekansal h=1 semivariograminin kareler arasi degisim katsayisi (std / mean)
    // Tam donmada ~0; kismi gurultu enjeksiyonunda bolgeler arasi geciste artar
    double spatial_h1_cv = 0.0;
};

// [5/7] Akan (Streaming) Variogram Analizi Modulu
// RAM'de yalnizca son 8 karelik kucuk bir dairesel pencere (deque) tutar.
class VariogramAnalysisModule : public IFeatureModule {
public:
    // spatial_sample_stride: mekansal variogramin kac karede bir hesaplanacagi (varsayilan 5)
    explicit VariogramAnalysisModule(int spatial_sample_stride = 5);

    std::string name() const override { return "VariogramAnalysis"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const VariogramFeatures& features() const { return features_; }

private:
    static constexpr size_t kMaxTemporalLag = 8;

    // Iki kare arasindaki zamansal semivariogram: 0.5 * mean((I1 - I2)^2)
    static double computeTemporalSemivariance(const cv::Mat& img1, const cv::Mat& img2);

    // Tek karede yatay + dikey h piksel mesafeli mekansal semivariogram
    static double computeSpatialSemivariance(const cv::Mat& img, int h);

    int spatial_sample_stride_ = 5;

    // Son 8 kareyi tutan kayan pencere (finalize icinde temizlenir)
    std::deque<cv::Mat> window_;

    OnlineStats temp_lag1_stats_;
    OnlineStats temp_lag2_stats_;
    OnlineStats temp_lag4_stats_;
    OnlineStats temp_lag8_stats_;

    OnlineStats spatial_h1_stats_;
    OnlineStats spatial_h2_stats_;
    OnlineStats spatial_h4_stats_;

    VariogramFeatures features_;
};

} // namespace forgery
