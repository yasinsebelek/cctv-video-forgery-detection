#pragma once

#include "core/feature_module.h"
#include "core/stats_utils.h"

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace forgery {

// [1/7] Kare Benzerligi (Frame Similarity) ve Dongu (Loop) Tespit sonuclari
struct FrameSimilarityFeatures {
    // Gercekten islenen ardisik kare gecisi sayisi (estimated_frames asla kullanilmaz)
    size_t transitions = 0;

    // 1) MAE: Ortalama mutlak piksel farki [0..255] -> Benzerse DUSUK
    SeriesStats mae;

    // 2) MSE: Ortalama karesel piksel farki [0..65025] -> Benzerse DUSUK
    SeriesStats mse;

    // 3) PSNR: Hatanin logaritmik ifadesi (dB, tavan 100 dB) -> Benzerse YUKSEK
    SeriesStats psnr;

    // 4) SSIM: Yerel yapisal benzerlik [0..1] -> Benzerse YUKSEK
    SeriesStats ssim;

    // 5) NCC: Parlaklik/kontrast bagimsiz korelasyon [-1..1] -> Benzerse YUKSEK
    SeriesStats ncc;

    // Birebir/donmus kopya kare orani (MSE < 1e-4, yani PSNR >= ~88 dB)
    double exact_duplicate_ratio = 0.0;

    // Cok yuksek benzerlikli (yakin-kopya) gecis orani (SSIM > 0.999 veya MAE < 0.25)
    double near_duplicate_ratio = 0.0;

    // Ardisik olmayan kareler arasindaki en yuksek korelasyon (|i - j| >= min_non_adjacent_gap)
    double non_adjacent_max_corr = 0.0;
    std::pair<int, int> non_adjacent_best_pair{-1, -1};

    // --- Zamansal Dongu (Temporal Looping) Tespiti: S = D * D^T kosegen analizi ---
    // Hareketli (statik olmayan) karelerin tekrar eden ileri (forward) kosegen uzunlugu
    int loop_forward_dyn_run = 0;       // En uzun hareketli ileri dongu (kare sayisi)
    double loop_forward_dyn_ratio = 0.0; // Toplam orneklenen kareye orani
    int loop_forward_best_lag = 0;      // Tespit edilen dongu periyodu (kare)

    // Hareketli karelerin simetrik geri-ileri (ping-pong) ters kosegen uzunlugu
    int loop_pingpong_dyn_run = 0;       // En uzun hareketli ping-pong yansima (kare sayisi)
    double loop_pingpong_dyn_ratio = 0.0;
    int loop_pingpong_center_frame = -1; // Yansima (geri donus) merkez karesi
};

// [1/7] Akan (Streaming) Kare Benzerligi & Dongu Tespit Modulu
// RAM'de yalnizca son 1 kareyi (prev_y_) ve 16x16 kucuk parmak izlerini tutar.
class FrameSimilarityModule : public IFeatureModule {
public:
    static constexpr double kMaxPsnrDb = 100.0; // MSE = 0 iken sonsuz cikmamasi icin dB tavani

    explicit FrameSimilarityModule(int min_non_adjacent_gap = 10,
                                   size_t max_descriptors = 3600);

    std::string name() const override { return "FrameSimilarity"; }
    void init(const VideoMeta& meta) override;
    void processFrame(const FramePacket& packet) override;
    void finalize() override;
    void printSummary(std::ostream& os) const override;
    void exportFeatures(std::vector<std::pair<std::string, double>>& out) const override;

    const FrameSimilarityFeatures& features() const { return features_; }

    // Iki kare arasindaki temel metrik fonksiyonlari (girdileri asla degistirmez)
    static double computeMAE(const cv::Mat& img1, const cv::Mat& img2);
    static double computeMSE(const cv::Mat& img1, const cv::Mat& img2);
    static double computePSNRFromMSE(double mse);
    static double computeSSIM(const cv::Mat& img1, const cv::Mat& img2);
    static double computeNCC(const cv::Mat& img1, const cv::Mat& img2);

private:
    int min_non_adjacent_gap_ = 10;
    size_t max_descriptors_ = 3600;
    int descriptor_stride_ = 1;

    // Akis sirasinda tutulan gecici durumlar (finalize icinde bellekten birakilir)
    cv::Mat prev_y_;
    int prev_frame_idx_ = -1;

    OnlineStats mae_stats_;
    OnlineStats mse_stats_;
    OnlineStats psnr_stats_;
    OnlineStats ssim_stats_;
    OnlineStats ncc_stats_;

    size_t exact_dup_count_ = 0;
    size_t near_dup_count_ = 0;

    // Kopya & dongu aramasi icin 16x16 birim-normlu kare ozet vektorleri (kare basi 1 KB)
    // ve her karenin gercek hareket icerip icermedigi bilgisi (bos CCTV arka planini ayirmak icin)
    std::vector<cv::Mat> descriptors_;
    std::vector<int> descriptor_frame_indices_;
    std::vector<uint8_t> descriptor_is_dynamic_;

    FrameSimilarityFeatures features_;
};

} // namespace forgery
