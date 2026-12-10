#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [2/7] Zamansal Analiz (Temporal Analysis) ozellik sonuclari
struct TemporalAnalysisFeatures {
    // Gercekten islenen kare gecis sayilari (estimated_frames asla kullanilmaz)
    size_t d1_count = 0; // 1. fark gecis sayisi (N - 1)
    size_t d2_count = 0; // 2. fark gecis sayisi (N - 2)

    // 1) Zamansal 1. fark (hiz): D1(t) = mean(|I_t - I_{t-1}|)
    SeriesStats d1;

    // 2) Zamansal 2. fark (ivme): D2(t) = mean(|I_t - 2*I_{t-1} + I_{t-2}|)
    // Duzgun harekette kucuktur; ani kesme/ekleme ve yapay rastgele gurultude sert yukselir
    SeriesStats d2;

    // Ivme / Hiz orani: d2.mean / d1.mean
    // Bagimsiz beyaz gurultude teorik olarak sqrt(3) ~= 1.732'ye yaklasir;
    // gercek akici harekette belirgin bicimde daha dusuktur
    double d2_to_d1_ratio = 0.0;

    // 3) Parlaklik histogrami L1 farki: sum(|h_t - h_{t-1}|) [0..2]
    SeriesStats hist_l1;

    // 4) Kare ortalama parlaklik (luma) degisimi: |mean(I_t) - mean(I_{t-1})|
    SeriesStats luma_diff;

    // 5) D1 zaman serisinin Lag-1 otokorelasyonu (D1(t-1) ile D1(t) arasi Pearson korelasyonu)
    // Dogal harekette yuksektir; ani kesintide veya rastgele gurultulu donmada duser
    double d1_autocorr_lag1 = 0.0;

    // 6) Konteyner PTS zaman araligi (dt = ts_t - ts_{t-1}) istatistikleri (yalnizca has_pts == true iken)
    SeriesStats dt_stats;
    size_t pts_non_monotonic_count = 0;

    // 7) GOP / I-frame gecis orani: (I-frame D1 ortalamasi) / (P ve B kareleri D1 ortalamasi)
    // Donmus videolarda P/B farki cok kucuk kalirken her I-frame'de hayalet sicrama olusur
    double iframe_d1_mean = 0.0;
    double pb_d1_mean = 0.0;
    double iframe_diff_ratio = 0.0;
};

// [2/7] Akan (Streaming) Zamansal Analiz Modulu
// RAM'de yalnizca son 2 kareyi (I_{t-1}, I_{t-2}) ve son histogrami tutar;
// tum istatistikler O(1) cevrimici algoritmalarla hesaplanir.
class TemporalAnalysisModule : public IFeatureModule {
public:
    std::string name() const override { return "TemporalAnalysis"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const TemporalAnalysisFeatures& features() const { return features_; }

private:
    // 256 kutulu normalize gri tonlama histogrami cikarir (toplami = 1.0)
    static cv::Mat computeNormalizedHistogram(const cv::Mat& y_frame);

    // Kayan pencere durumu: yalnizca son 2 kare ve onceki histogram bellekte tutulur
    cv::Mat prev1_y_;    // I_{t-1}
    cv::Mat prev2_y_;    // I_{t-2}
    cv::Mat prev_hist_;  // h_{t-1}
    int prev1_idx_ = -1;
    double prev_luma_ = 0.0;
    bool has_prev_luma_ = false;

    // PTS zaman damgasi takibi (yalnizca gercek PTS varsa kullanilir)
    bool has_prev_pts_ = false;
    int64_t prev_pts_ = 0;
    double prev_pts_sec_ = 0.0;
    size_t pts_non_monotonic_count_ = 0;

    // Cevrimici (online) istatistik akimcilari
    OnlineStats d1_stats_;
    OnlineStats d2_stats_;
    OnlineStats hist_l1_stats_;
    OnlineStats luma_diff_stats_;
    OnlineStats dt_stats_;

    // D1 Lag-1 otokorelasyonu icin O(1) RAM cevrimici toplamlar
    bool has_prev_d1_ = false;
    double prev_d1_ = 0.0;
    size_t ac_count_ = 0;
    double ac_sum_x_ = 0.0;
    double ac_sum_y_ = 0.0;
    double ac_sum_xx_ = 0.0;
    double ac_sum_yy_ = 0.0;
    double ac_sum_xy_ = 0.0;

    // I-frame vs P/B-frame D1 ortalamalari icin sayaclar
    double iframe_d1_sum_ = 0.0;
    size_t iframe_d1_count_ = 0;
    double pb_d1_sum_ = 0.0;
    size_t pb_d1_count_ = 0;

    TemporalAnalysisFeatures features_;
};

} // namespace forgery
