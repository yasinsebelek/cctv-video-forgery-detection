#include "features/residual_analysis.h"

#include <cmath>
#include <iomanip>
#include <opencv2/imgproc.hpp>

namespace forgery {

double ResidualAnalysisModule::computeResidualNCC(const cv::Mat& r1, const cv::Mat& r2) {
    const double m1 = cv::mean(r1)[0];
    const double m2 = cv::mean(r2)[0];

    cv::Mat z1 = r1 - static_cast<float>(m1);
    cv::Mat z2 = r2 - static_cast<float>(m2);

    const double num = z1.dot(z2);
    const double den = std::sqrt(z1.dot(z1) * z2.dot(z2));
    if (den < 1e-12) {
        return 0.0;
    }
    return num / den;
}

void ResidualAnalysisModule::init(const VideoMeta& /*meta*/) {
    prev_res_.release();
    prev_idx_ = -1;
    has_prev_energy_ = false;
    prev_energy_ = 0.0;

    res_energy_stats_.reset();
    res_std_stats_.reset();
    res_kurtosis_stats_.reset();
    energy_step_stats_.reset();
    temp_res_diff_stats_.reset();
    temp_res_corr_stats_.reset();

    features_ = ResidualFeatures{};
}

void ResidualAnalysisModule::processFrame(const FramePacket& packet) {
    // 1. 3x3 medyan filtre ile sahnenin dusuk frekansli yapisini tahmin et
    //    (Medyan filtre keskin kenarlari korudugu icin yuksek frekansli artiklari temiz ayirir)
    cv::Mat denoised;
    cv::medianBlur(packet.y_frame, denoised, 3);

    cv::Mat f_orig, f_den, residual;
    packet.y_frame.convertTo(f_orig, CV_32F);
    denoised.convertTo(f_den, CV_32F);
    cv::subtract(f_orig, f_den, residual); // R_t = I_t - Median3x3(I_t)

    // 2. Kare ici artik enerjisi, standart sapma ve sivrilik (excess kurtosis)
    const double mean_r = cv::mean(residual)[0];
    cv::Mat centered = residual - static_cast<float>(mean_r);
    cv::Mat r2 = centered.mul(centered);
    const double var_r = cv::mean(r2)[0];
    const double energy = cv::mean(residual.mul(residual))[0];
    const double std_r = std::sqrt(std::max(0.0, var_r));

    double kurtosis = 0.0;
    if (var_r > 1e-9) {
        cv::Mat r4 = r2.mul(r2);
        const double m4 = cv::mean(r4)[0];
        kurtosis = (m4 / (var_r * var_r)) - 3.0;
    }

    res_energy_stats_.push(energy, packet.index);
    res_std_stats_.push(std_r, packet.index);
    res_kurtosis_stats_.push(kurtosis, packet.index);

    // 3. Ardisik kareler arasi artik enerjisi degisimi, artik farki ve artik korelasyonu
    if (has_prev_energy_) {
        energy_step_stats_.push(std::abs(energy - prev_energy_), prev_idx_);
    }
    prev_energy_ = energy;
    has_prev_energy_ = true;

    if (!prev_res_.empty()) {
        cv::Mat diff_r;
        cv::absdiff(residual, prev_res_, diff_r);
        temp_res_diff_stats_.push(cv::mean(diff_r)[0], prev_idx_);

        const double corr = computeResidualNCC(prev_res_, residual);
        temp_res_corr_stats_.push(corr, prev_idx_);
    }

    // 4. Yalnizca son artik matrisini tut (onceki otomatik bellekten silinir)
    prev_res_ = std::move(residual);
    prev_idx_ = packet.index;
}

void ResidualAnalysisModule::finalize() {
    features_.frame_count = res_energy_stats_.count();
    features_.res_energy = res_energy_stats_.finalize();
    features_.res_std = res_std_stats_.finalize();
    features_.res_kurtosis = res_kurtosis_stats_.finalize();
    features_.energy_step = energy_step_stats_.finalize();
    features_.temp_res_diff = temp_res_diff_stats_.finalize();
    features_.temp_res_corr = temp_res_corr_stats_.finalize();

    if (features_.res_energy.mean > 1e-9) {
        features_.res_energy_cv = features_.res_energy.stddev / features_.res_energy.mean;
    }

    // Bellek temizligi
    prev_res_.release();
}

void ResidualAnalysisModule::printSummary(std::ostream& os) const {
    os << "=== [6/7] Residual Analysis (Yuksek Frekans Artik Analizi) ===\n";
    os << std::fixed << std::setprecision(4);

    os << "Artik Enerjisi (E)   -> mean: " << features_.res_energy.mean
       << " | std: " << features_.res_energy.stddev
       << " | CV: " << features_.res_energy_cv
       << " | max_z: " << features_.res_energy.max_zscore << "\n";

    os << "Artik Std / Kurtosis -> std_mean: " << features_.res_std.mean
       << " | kurtosis_mean: " << std::setprecision(2) << features_.res_kurtosis.mean
       << " | kurtosis_std: " << features_.res_kurtosis.stddev << "\n";

    os << std::setprecision(4);
    os << "Enerji Adim Degisimi -> mean: " << features_.energy_step.mean
       << " | max: " << features_.energy_step.max_val
       << " (kare " << features_.energy_step.max_idx << "->" << (features_.energy_step.max_idx + 1) << ")"
       << " | max_z: " << features_.energy_step.max_zscore << "\n";

    os << "Zamansal Artik Farki -> mean: " << features_.temp_res_diff.mean
       << " | std: " << features_.temp_res_diff.stddev
       << " | max_z: " << features_.temp_res_diff.max_zscore << "\n";

    os << "Zamansal Artik Corr  -> mean: " << std::setprecision(5) << features_.temp_res_corr.mean
       << " | std: " << features_.temp_res_corr.stddev
       << " | min: " << features_.temp_res_corr.min_val
       << " (kare " << features_.temp_res_corr.min_idx << "->" << (features_.temp_res_corr.min_idx + 1) << ")"
       << " | min_z: " << features_.temp_res_corr.min_zscore << "\n\n";
}

void ResidualAnalysisModule::exportFeatures(
    std::vector<std::pair<std::string, double>>& out) const {
    out.emplace_back("ra_energy_mean", features_.res_energy.mean);
    out.emplace_back("ra_energy_std", features_.res_energy.stddev);
    out.emplace_back("ra_energy_cv", features_.res_energy_cv);
    out.emplace_back("ra_energy_max_z", features_.res_energy.max_zscore);

    out.emplace_back("ra_std_mean", features_.res_std.mean);
    out.emplace_back("ra_kurtosis_mean", features_.res_kurtosis.mean);
    out.emplace_back("ra_kurtosis_std", features_.res_kurtosis.stddev);

    out.emplace_back("ra_energy_step_mean", features_.energy_step.mean);
    out.emplace_back("ra_energy_step_max", features_.energy_step.max_val);
    out.emplace_back("ra_energy_step_max_z", features_.energy_step.max_zscore);

    out.emplace_back("ra_temp_diff_mean", features_.temp_res_diff.mean);
    out.emplace_back("ra_temp_diff_std", features_.temp_res_diff.stddev);
    out.emplace_back("ra_temp_diff_max_z", features_.temp_res_diff.max_zscore);

    out.emplace_back("ra_temp_corr_mean", features_.temp_res_corr.mean);
    out.emplace_back("ra_temp_corr_std", features_.temp_res_corr.stddev);
    out.emplace_back("ra_temp_corr_min", features_.temp_res_corr.min_val);
    out.emplace_back("ra_temp_corr_min_z", features_.temp_res_corr.min_zscore);
}

} // namespace forgery
