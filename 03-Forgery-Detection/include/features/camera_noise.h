#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [7/7] Kamera Gurultu Analizi (Camera Noise / PRNU Tutarlilik Analizi) ozellik sonuclari
// Her kareden yerel uyarlamali Wiener filtresi ile sensor gurultusu W_t = I_t - Wiener5x5(I_t) cikarilir.
struct CameraNoiseFeatures {
    // Gercekten islenen kare sayisi
    size_t frame_count = 0;

    // 1) Kare bazli sensor gurultusu standart sapmasi: std(W_t)
    SeriesStats noise_std;

    // 2) Ardisik kareler arasi gurultu korelasyonu: NCC(W_{t-1}, W_t)
    // Saf dondurmada ~0.99+; yapay bagimsiz gurultude cok dusuk; gercek kamerada dengeli
    SeriesStats consec_noise_corr;

    // 3) Akan kamera parmak izi (PRNU) ile kare uyumu: NCC(W_t, K_running)
    // Farkli kameradan eklenen veya yapay gurultulu karelerde parmak iziyle uyum coker
    SeriesStats prnu_corr;

    // 4) 4x4 mekansal bloklar arasi gurultu dagilimi degisim katsayisi (std / mean)
    // Bolgesel yama (splicing/inpainting) veya tekduze yapay gurultude dogal dengeden sapar
    SeriesStats spatial_block_cv;

    // 5) Nihai PRNU parmak izi enerjisi: mean(K_final^2), K_final = (1/N) * sum(W_t)
    double prnu_final_energy = 0.0;

    // 6) PRNU kalicilik orani: prnu_final_energy / (mean_frame_noise_energy + eps)
    // - Saf dondurmada (tum W_t ayni) ~= 1.0
    // - Bagimsiz yapay beyaz gurultude ~= 1/N (sifira cok yakin)
    // - Gercek sabit CCTV'de ikisinin arasinda dogal bir seviye alir
    double prnu_persistence_ratio = 0.0;
};

// [7/7] Akan (Streaming) Kamera Gurultu / PRNU Analizi Modulu
// RAM'de yalnizca tek bir akan parmak izi toplam matrisi (prnu_sum_) + son gurultu matrisi (prev_noise_) tutar.
class CameraNoiseModule : public IFeatureModule {
public:
    // prnu_warmup_frames: akan parmak iziyle karsilastirmaya baslamadan onceki isinma kare sayisi
    explicit CameraNoiseModule(size_t prnu_warmup_frames = 25);

    std::string name() const override { return "CameraNoise"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const CameraNoiseFeatures& features() const { return features_; }

private:
    // 5x5 yerel uyarlamali Wiener filtresi ile sahne kenarlarini bastirip sensor gurultusunu cikarir
    static cv::Mat extractWienerNoise(const cv::Mat& y_frame);

    // Iki CV_32F gurultu haritasi arasindaki normalize korelasyon (NCC)
    static double computeNoiseNCC(const cv::Mat& w1, const cv::Mat& w2);

    // Kareyi 4x4=16 bloga bolup blok gurultu standart sapmalarinin degisim katsayisini (CV) olcer
    static double computeSpatialBlockCV(const cv::Mat& noise);

    size_t prnu_warmup_frames_ = 25;

    // Akan durum matrisleri (finalize icinde bellekten serbest birakilir)
    cv::Mat prnu_sum_;   // Tum karelerin W_t toplami (CV_32F, 1 kare boyutu)
    cv::Mat prev_noise_; // Bir onceki karenin W_{t-1} haritasi (CV_32F)
    int prev_idx_ = -1;
    size_t frame_count_ = 0;
    double frame_noise_energy_sum_ = 0.0;

    OnlineStats noise_std_stats_;
    OnlineStats consec_corr_stats_;
    OnlineStats prnu_corr_stats_;
    OnlineStats spatial_cv_stats_;

    CameraNoiseFeatures features_;
};

} // namespace forgery
