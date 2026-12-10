#include "features/camera_noise.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <opencv2/imgproc.hpp>

namespace forgery {

CameraNoiseModule::CameraNoiseModule(size_t prnu_warmup_frames)
    : prnu_warmup_frames_(prnu_warmup_frames) {}

// Yerel Uyarlamali Wiener Gurultu Cikarici (5x5 pencere):
// - Duz bolgelerde (yerel varyans <= gurultu tabani): I_hat ~= mu -> W = I - mu (saf sensor gurultusu)
// - Keskin kenarlarda (yerel varyans >> gurultu tabani): I_hat ~= I -> W ~= 0 (sahne kenari bastirilir)
cv::Mat CameraNoiseModule::extractWienerNoise(const cv::Mat& y_frame) {
    cv::Mat f;
    y_frame.convertTo(f, CV_32F);

    cv::Mat mu, mu2;
    cv::boxFilter(f, mu, CV_32F, cv::Size(5, 5));
    cv::boxFilter(f.mul(f), mu2, CV_32F, cv::Size(5, 5));

    // Yerel varyans: Var(X) = E[X^2] - E[X]^2 (sayisal negatiflere karsi 0 ile sinirlanir)
    cv::Mat local_var = mu2 - mu.mul(mu);
    cv::max(local_var, 0.0f, local_var);

    // MATLAB wiener2 yaklasimi: kare geneli ortalama yerel varyans gurultu tabani olarak kullanilir
    const float noise_var = std::max(1e-3f, static_cast<float>(cv::mean(local_var)[0]));

    // Wiener kazanci: g = max(0, local_var - noise_var) / max(local_var, noise_var)
    cv::Mat num_var = local_var - noise_var;
    cv::max(num_var, 0.0f, num_var);

    cv::Mat den_var;
    cv::max(local_var, noise_var, den_var);

    cv::Mat gain;
    cv::divide(num_var, den_var, gain);

    // Temizlenmis tahmin: I_hat = mu + gain * (I - mu)
    // Sensor gurultusu:   W = I - I_hat = (1 - gain) * (I - mu)
    cv::Mat centered = f - mu;
    cv::Mat noise = (1.0f - gain).mul(centered);

    // Sifir-ortalamali hale getir (parlaklik ofsetini temizle)
    noise -= static_cast<float>(cv::mean(noise)[0]);
    return noise;
}

double CameraNoiseModule::computeNoiseNCC(const cv::Mat& w1, const cv::Mat& w2) {
    const double m1 = cv::mean(w1)[0];
    const double m2 = cv::mean(w2)[0];

    cv::Mat z1 = w1 - static_cast<float>(m1);
    cv::Mat z2 = w2 - static_cast<float>(m2);

    const double num = z1.dot(z2);
    const double den = std::sqrt(z1.dot(z1) * z2.dot(z2));
    if (den < 1e-12) {
        return 0.0;
    }
    return num / den;
}

double CameraNoiseModule::computeSpatialBlockCV(const cv::Mat& noise) {
    constexpr int kGrid = 4;
    const int bh = noise.rows / kGrid;
    const int bw = noise.cols / kGrid;
    if (bh < 4 || bw < 4) {
        return 0.0;
    }

    double block_stds[kGrid * kGrid];
    int count = 0;
    double sum = 0.0;

    for (int gy = 0; gy < kGrid; ++gy) {
        for (int gx = 0; gx < kGrid; ++gx) {
            cv::Mat block = noise(cv::Rect(gx * bw, gy * bh, bw, bh));
            cv::Scalar mean_s, std_s;
            cv::meanStdDev(block, mean_s, std_s);
            block_stds[count] = std_s[0];
            sum += std_s[0];
            ++count;
        }
    }

    const double mean_std = sum / static_cast<double>(count);
    if (mean_std < 1e-9) {
        return 0.0;
    }

    double sq_diff = 0.0;
    for (int i = 0; i < count; ++i) {
        const double d = block_stds[i] - mean_std;
        sq_diff += d * d;
    }
    const double std_of_stds = std::sqrt(sq_diff / static_cast<double>(count));
    return std_of_stds / mean_std;
}

void CameraNoiseModule::init(const VideoMeta& /*meta*/) {
    prnu_sum_.release();
    prev_noise_.release();
    prev_idx_ = -1;
    frame_count_ = 0;
    frame_noise_energy_sum_ = 0.0;

    noise_std_stats_.reset();
    consec_corr_stats_.reset();
    prnu_corr_stats_.reset();
    spatial_cv_stats_.reset();

    features_ = CameraNoiseFeatures{};
}

void CameraNoiseModule::processFrame(const FramePacket& packet) {
    // 1. Orijinal cozunurluklu ham Y karesinden Wiener sensor gurultusunu (W_t) cikar
    cv::Mat noise = extractWienerNoise(packet.y_frame);

    const double energy = cv::mean(noise.mul(noise))[0];
    const double noise_std = std::sqrt(std::max(0.0, energy));
    noise_std_stats_.push(noise_std, packet.index);
    frame_noise_energy_sum_ += energy;

    // 2. 4x4 mekansal blok gurultu tutarliligini olc (her 5 karede bir ornekleyerek hizli tut)
    if (packet.index % 5 == 0) {
        spatial_cv_stats_.push(computeSpatialBlockCV(noise), packet.index);
    }

    // 3. Ardisik kareler arasi gurultu korelasyonu: NCC(W_{t-1}, W_t)
    if (!prev_noise_.empty()) {
        const double c_corr = computeNoiseNCC(prev_noise_, noise);
        consec_corr_stats_.push(c_corr, prev_idx_);
    }

    // 4. Isinma karelerinden sonra mevcut kareyi biriken kamera parmak izi (prnu_sum_) ile kiyasla
    //    (NCC olcekten bagimsiz oldugu icin prnu_sum_'i N'ye bolmeye gerek yoktur)
    if (frame_count_ >= prnu_warmup_frames_ && !prnu_sum_.empty()) {
        const double p_corr = computeNoiseNCC(prnu_sum_, noise);
        prnu_corr_stats_.push(p_corr, packet.index);
    }

    // 5. Akan kamera parmak izi toplamini guncelle
    if (prnu_sum_.empty()) {
        prnu_sum_ = noise.clone();
    } else {
        prnu_sum_ += noise;
    }

    // 6. Yalnizca son gurultu haritasini tut (eskisi otomatik birakilir)
    prev_noise_ = std::move(noise);
    prev_idx_ = packet.index;
    ++frame_count_;
}

void CameraNoiseModule::finalize() {
    features_.frame_count = frame_count_;
    features_.noise_std = noise_std_stats_.finalize();
    features_.consec_noise_corr = consec_corr_stats_.finalize();
    features_.prnu_corr = prnu_corr_stats_.finalize();
    features_.spatial_block_cv = spatial_cv_stats_.finalize();

    // Nihai ortalama parmak izi enerjisi ve PRNU kalicilik orani
    if (frame_count_ > 0 && !prnu_sum_.empty()) {
        const double n = static_cast<double>(frame_count_);
        cv::Mat prnu_mean = prnu_sum_ / static_cast<float>(n);
        features_.prnu_final_energy = cv::mean(prnu_mean.mul(prnu_mean))[0];

        const double mean_frame_energy = frame_noise_energy_sum_ / n;
        if (mean_frame_energy > 1e-9) {
            features_.prnu_persistence_ratio = features_.prnu_final_energy / mean_frame_energy;
        }
    }

    // Analiz bittigi anda tum matrisleri RAM'den temizle
    prnu_sum_.release();
    prev_noise_.release();
}

void CameraNoiseModule::printSummary(std::ostream& os) const {
    os << "=== [7/7] Camera Noise Analysis (Kamera Gurultusu & PRNU) ===\n";
    os << std::fixed << std::setprecision(5);

    os << "Gurultu Std (W_t)    -> mean: " << features_.noise_std.mean
       << " | std: " << features_.noise_std.stddev
       << " | min: " << features_.noise_std.min_val
       << " | max: " << features_.noise_std.max_val << "\n";

    os << "Ardisik Gurultu Corr -> mean: " << features_.consec_noise_corr.mean
       << " | std: " << features_.consec_noise_corr.stddev
       << " | min: " << features_.consec_noise_corr.min_val
       << " (kare " << features_.consec_noise_corr.min_idx << "->"
       << (features_.consec_noise_corr.min_idx + 1) << ")"
       << " | min_z: " << features_.consec_noise_corr.min_zscore << "\n";

    os << "PRNU Parmak Izi Corr -> mean: " << features_.prnu_corr.mean
       << " | std: " << features_.prnu_corr.stddev
       << " | min: " << features_.prnu_corr.min_val
       << " (kare " << features_.prnu_corr.min_idx << ")"
       << " | min_z: " << features_.prnu_corr.min_zscore << "\n";

    os << "4x4 Blok Gurultu CV  -> mean: " << features_.spatial_block_cv.mean
       << " | std: " << features_.spatial_block_cv.stddev << "\n";

    os << "PRNU Kalicilik Orani : " << features_.prnu_persistence_ratio
       << " (saf donma ~= 1.0 | beyaz gurultu ~= 0.0) | final_enerji: "
       << features_.prnu_final_energy << "\n\n";
}

void CameraNoiseModule::exportFeatures(std::vector<std::pair<std::string, double>>& out) const {
    out.emplace_back("cn_noise_std_mean", features_.noise_std.mean);
    out.emplace_back("cn_noise_std_std", features_.noise_std.stddev);

    out.emplace_back("cn_consec_corr_mean", features_.consec_noise_corr.mean);
    out.emplace_back("cn_consec_corr_std", features_.consec_noise_corr.stddev);
    out.emplace_back("cn_consec_corr_min", features_.consec_noise_corr.min_val);
    out.emplace_back("cn_consec_corr_min_z", features_.consec_noise_corr.min_zscore);

    out.emplace_back("cn_prnu_corr_mean", features_.prnu_corr.mean);
    out.emplace_back("cn_prnu_corr_std", features_.prnu_corr.stddev);
    out.emplace_back("cn_prnu_corr_min", features_.prnu_corr.min_val);
    out.emplace_back("cn_prnu_corr_min_z", features_.prnu_corr.min_zscore);

    out.emplace_back("cn_spatial_block_cv_mean", features_.spatial_block_cv.mean);
    out.emplace_back("cn_spatial_block_cv_std", features_.spatial_block_cv.stddev);

    out.emplace_back("cn_prnu_final_energy", features_.prnu_final_energy);
    out.emplace_back("cn_prnu_persistence_ratio", features_.prnu_persistence_ratio);
}

} // namespace forgery
