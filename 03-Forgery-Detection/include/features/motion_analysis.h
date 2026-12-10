#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [3/7] Hareket / Optik Akis Analizi (Motion Analysis) ozellik sonuclari
struct MotionAnalysisFeatures {
    // Gercekten islenen kare gecisi sayisi (estimated_frames asla kullanilmaz)
    size_t transitions = 0;

    // 1) Kare geneli ortalama optik akis buyuklugu: mean(sqrt(u^2 + v^2))
    SeriesStats flow_mag;

    // 2) Her gecisteki en yuksek piksel hareket hizi: max(sqrt(u^2 + v^2))
    // Genis CCTV sahnelerinde kucuk bir yaya/arac hareketini yakalamak icin kritik
    SeriesStats flow_peak;

    // 3) Anlamli hareket gosteren piksel orani (buyukluk > active_mag_threshold)
    SeriesStats active_pixel_ratio;

    // 4) Yon tutarliligi (Resultant Vector Length): ||sum(u,v)|| / sum(||u,v||) [0..1]
    // Gercek nesne hareketinde yuksek; rastgele gurultu titresiminde 0'a yaklasir
    SeriesStats coherence;

    // 5) Ardisik gecisler arasi hareket sicramasi: |M_t - M_{t-1}|
    // Kare silme, ekleme ve dondurma giris/cikis kirilmalarini yakalar
    SeriesStats flow_jump;

    // 6) Hareket buyuklugunun Lag-1 otokorelasyonu (gercek hareket akiciligi)
    double flow_autocorr_lag1 = 0.0;

    // 7) Hareketsiz (sifir-akis) gecis orani (aktif piksel orani < 0.001)
    // Tam veya kismi dondurma (freeze) saldirilarinda belirgin bicimde artar
    double zero_motion_ratio = 0.0;
};

// [3/7] Akan (Streaming) Hareket Analizi Modulu (Farneback Yogun Optik Akis)
// RAM'de yalnizca son 1 kucultulmus kareyi (prev_small_) tutar; ham y_frame'e dokunmaz.
class MotionAnalysisModule : public IFeatureModule {
public:
    explicit MotionAnalysisModule(int max_flow_width = 320,
                                  float active_mag_threshold = 0.5f,
                                  double zero_motion_pixel_ratio = 0.001);

    std::string name() const override { return "MotionAnalysis"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const MotionAnalysisFeatures& features() const { return features_; }

private:
    // Optik akis hizi icin gecici kopyayi kucultur (orijinal y_frame asla degistirilmez)
    cv::Mat prepareForFlow(const cv::Mat& y_frame) const;

    int max_flow_width_ = 320;
    float active_mag_threshold_ = 0.5f;
    double zero_motion_pixel_ratio_ = 0.001;

    // Akis durumu: yalnizca onceki kucultulmus kare (finalize icinde serbest birakilir)
    cv::Mat prev_small_;
    int prev_frame_idx_ = -1;

    // Cevrimici istatistik akimcilari
    OnlineStats flow_mag_stats_;
    OnlineStats flow_peak_stats_;
    OnlineStats active_ratio_stats_;
    OnlineStats coherence_stats_;
    OnlineStats flow_jump_stats_;

    size_t zero_motion_count_ = 0;

    // Hareket buyuklugu Lag-1 otokorelasyonu ve sicrama icin O(1) RAM durumu
    bool has_prev_mag_ = false;
    double prev_mag_ = 0.0;
    size_t ac_count_ = 0;
    double ac_sum_x_ = 0.0;
    double ac_sum_y_ = 0.0;
    double ac_sum_xx_ = 0.0;
    double ac_sum_yy_ = 0.0;
    double ac_sum_xy_ = 0.0;

    MotionAnalysisFeatures features_;
};

} // namespace forgery
