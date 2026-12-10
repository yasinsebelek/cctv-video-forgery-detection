#include "features/frame_similarity.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <opencv2/imgproc.hpp>

namespace forgery {

namespace {

// Genislik 640 pikselden buyukse SSIM hesabini hizlandirmak icin yalnizca gecici kopyayi kucultur.
// Orijinal packet.y_frame bellegine asla dokunulmaz.
cv::Mat prepareForSSIM(const cv::Mat& src) {
    constexpr int kMaxSsimWidth = 640;
    if (src.cols <= kMaxSsimWidth) {
        return src;
    }
    const double scale = static_cast<double>(kMaxSsimWidth) / static_cast<double>(src.cols);
    const int new_h = std::max(16, static_cast<int>(std::round(src.rows * scale)));
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(kMaxSsimWidth, new_h), 0, 0, cv::INTER_AREA);
    return resized;
}

// Her kareyi 16x16 boyutunda, sifir-ortalamali ve birim uzunluklu (1x256 float) parmak izine cevirir.
// Boylece ardisik olmayan kopya ve dongu aramasi tek matris carpimiyla (D * D^T) milisaniyelerde biter.
cv::Mat buildCompactDescriptor(const cv::Mat& y_frame) {
    cv::Mat small_img;
    cv::resize(y_frame, small_img, cv::Size(16, 16), 0, 0, cv::INTER_AREA);

    cv::Mat vec;
    small_img.reshape(1, 1).convertTo(vec, CV_32F);
    vec -= cv::mean(vec)[0];

    const double norm = cv::norm(vec);
    if (norm > 1e-12) {
        vec /= static_cast<float>(norm);
    } else {
        vec.setTo(0.0f);
    }
    return vec;
}

} // namespace

FrameSimilarityModule::FrameSimilarityModule(int min_non_adjacent_gap, size_t max_descriptors)
    : min_non_adjacent_gap_(min_non_adjacent_gap), max_descriptors_(max_descriptors) {}

// 1) MAE (Mean Absolute Error): Ortalama mutlak piksel farki [0..255] -> benzerse DUSUK
double FrameSimilarityModule::computeMAE(const cv::Mat& img1, const cv::Mat& img2) {
    cv::Mat diff;
    cv::absdiff(img1, img2, diff);
    return cv::mean(diff)[0];
}

// 2) MSE (Mean Squared Error): Ortalama karesel piksel farki -> benzerse DUSUK
double FrameSimilarityModule::computeMSE(const cv::Mat& img1, const cv::Mat& img2) {
    cv::Mat f1, f2, diff;
    img1.convertTo(f1, CV_32F);
    img2.convertTo(f2, CV_32F);
    cv::subtract(f1, f2, diff);
    cv::Mat sq_diff = diff.mul(diff);
    return cv::mean(sq_diff)[0];
}

// 3) PSNR (Peak Signal-to-Noise Ratio): Hata miktarinin logaritmik (dB) ifadesi -> benzerse YUKSEK
double FrameSimilarityModule::computePSNRFromMSE(double mse) {
    if (mse <= 1e-12) {
        return kMaxPsnrDb;
    }
    const double psnr = 10.0 * std::log10((255.0 * 255.0) / mse);
    return std::min(psnr, kMaxPsnrDb);
}

// 4) SSIM (Structural Similarity Index): 11x11 Gauss penceresiyle yerel yapisal benzerlik [0..1]
double FrameSimilarityModule::computeSSIM(const cv::Mat& img1, const cv::Mat& img2) {
    constexpr float C1 = (0.01f * 255.0f) * (0.01f * 255.0f); // 6.5025
    constexpr float C2 = (0.03f * 255.0f) * (0.03f * 255.0f); // 58.5225

    const cv::Mat s1 = prepareForSSIM(img1);
    const cv::Mat s2 = prepareForSSIM(img2);

    cv::Mat I1, I2;
    s1.convertTo(I1, CV_32F);
    s2.convertTo(I2, CV_32F);

    cv::Mat I1_2 = I1.mul(I1);
    cv::Mat I2_2 = I2.mul(I2);
    cv::Mat I1_I2 = I1.mul(I2);

    cv::Mat mu1, mu2;
    cv::GaussianBlur(I1, mu1, cv::Size(11, 11), 1.5);
    cv::GaussianBlur(I2, mu2, cv::Size(11, 11), 1.5);

    cv::Mat mu1_2 = mu1.mul(mu1);
    cv::Mat mu2_2 = mu2.mul(mu2);
    cv::Mat mu1_mu2 = mu1.mul(mu2);

    cv::Mat sigma1_2, sigma2_2, sigma12;
    cv::GaussianBlur(I1_2, sigma1_2, cv::Size(11, 11), 1.5);
    sigma1_2 -= mu1_2;

    cv::GaussianBlur(I2_2, sigma2_2, cv::Size(11, 11), 1.5);
    sigma2_2 -= mu2_2;

    cv::GaussianBlur(I1_I2, sigma12, cv::Size(11, 11), 1.5);
    sigma12 -= mu1_mu2;

    cv::Mat t1 = 2.0f * mu1_mu2 + C1;
    cv::Mat t2 = 2.0f * sigma12 + C2;
    cv::Mat numerator = t1.mul(t2);

    cv::Mat t3 = mu1_2 + mu2_2 + C1;
    cv::Mat t4 = sigma1_2 + sigma2_2 + C2;
    cv::Mat denominator = t3.mul(t4);

    cv::Mat ssim_map;
    cv::divide(numerator, denominator, ssim_map);

    return cv::mean(ssim_map)[0];
}

// 5) NCC (Normalized Cross-Correlation): Parlaklik/kontrast bagimsiz korelasyon [-1..1]
double FrameSimilarityModule::computeNCC(const cv::Mat& img1, const cv::Mat& img2) {
    cv::Mat f1, f2;
    img1.convertTo(f1, CV_64F);
    img2.convertTo(f2, CV_64F);

    const double mean1 = cv::mean(f1)[0];
    const double mean2 = cv::mean(f2)[0];

    f1 -= mean1;
    f2 -= mean2;

    const double num = f1.dot(f2);
    const double den = std::sqrt(f1.dot(f1) * f2.dot(f2));

    if (den < 1e-12) {
        return (std::abs(mean1 - mean2) < 1e-6) ? 1.0 : 0.0;
    }
    return num / den;
}

void FrameSimilarityModule::init(const VideoMeta& meta) {
    prev_y_.release();
    prev_frame_idx_ = -1;

    mae_stats_.reset();
    mse_stats_.reset();
    psnr_stats_.reset();
    ssim_stats_.reset();
    ncc_stats_.reset();

    exact_dup_count_ = 0;
    near_dup_count_ = 0;
    descriptors_.clear();
    descriptor_frame_indices_.clear();
    descriptor_is_dynamic_.clear();
    features_ = FrameSimilarityFeatures{};

    descriptor_stride_ = 1;
    if (max_descriptors_ > 0 && meta.estimated_frames > static_cast<int64_t>(max_descriptors_)) {
        descriptor_stride_ = static_cast<int>(
            std::ceil(static_cast<double>(meta.estimated_frames) /
                      static_cast<double>(max_descriptors_))
        );
    }
}

void FrameSimilarityModule::processFrame(const FramePacket& packet) {
    bool is_dynamic_frame = false;

    // 1. Bir onceki kare (prev_y_) ile mevcut kareyi (packet.y_frame) karsilastir
    if (!prev_y_.empty()) {
        const double mae = computeMAE(prev_y_, packet.y_frame);
        const double mse = computeMSE(prev_y_, packet.y_frame);
        const double psnr = computePSNRFromMSE(mse);
        const double ssim = computeSSIM(prev_y_, packet.y_frame);
        const double ncc = computeNCC(prev_y_, packet.y_frame);

        mae_stats_.push(mae, prev_frame_idx_);
        mse_stats_.push(mse, prev_frame_idx_);
        psnr_stats_.push(psnr, prev_frame_idx_);
        ssim_stats_.push(ssim, prev_frame_idx_);
        ncc_stats_.push(ncc, prev_frame_idx_);

        // Gercek hareket iceren dinamik kare isareti (bos CCTV sahnesiyle donguyu ayirmak icin)
        if (mae > 0.25 && ssim < 0.9985) {
            is_dynamic_frame = true;
        }

        if (mse < 1e-4) {
            ++exact_dup_count_;
        }
        if (ssim > 0.999 || mae < 0.25) {
            ++near_dup_count_;
        }
    }

    // 2. Uzak kare kopya & dongu aramasi icin 16x16 kompakt parmak izini kaydet
    if (max_descriptors_ > 0 &&
        (packet.index % descriptor_stride_ == 0) &&
        descriptors_.size() < max_descriptors_) {
        descriptors_.push_back(buildCompactDescriptor(packet.y_frame));
        descriptor_frame_indices_.push_back(packet.index);
        descriptor_is_dynamic_.push_back(is_dynamic_frame ? 1 : 0);
    }

    // 3. Yalnizca son kareyi tut; onceki karenin referans sayaci dusup RAM'den otomatik silinir
    prev_y_ = packet.y_frame;
    prev_frame_idx_ = packet.index;
}

void FrameSimilarityModule::finalize() {
    features_.transitions = mae_stats_.count();
    features_.mae = mae_stats_.finalize();
    features_.mse = mse_stats_.finalize();
    features_.psnr = psnr_stats_.finalize();
    features_.ssim = ssim_stats_.finalize();
    features_.ncc = ncc_stats_.finalize();

    if (features_.transitions > 0) {
        const double total = static_cast<double>(features_.transitions);
        features_.exact_duplicate_ratio = static_cast<double>(exact_dup_count_) / total;
        features_.near_duplicate_ratio = static_cast<double>(near_dup_count_) / total;
    }

    // Hizli matris carpimi (S = D * D^T) ile:
    // (a) Ardisik olmayan en benzer kare cifti
    // (b) Ileri dongu (forward temporal loop) paralel kosegen analizi
    // (c) Geri-ileri dongu (ping-pong temporal loop) ters kosegen analizi
    const size_t m = descriptors_.size();
    if (m >= 2) {
        cv::Mat D(static_cast<int>(m), 256, CV_32F);
        for (size_t i = 0; i < m; ++i) {
            descriptors_[i].copyTo(D.row(static_cast<int>(i)));
        }

        cv::Mat sim_matrix = D * D.t();

        // (a) Ardisik olmayan en yuksek korelasyon
        double best_corr = -2.0;
        int best_i = -1;
        int best_j = -1;

        for (size_t i = 0; i < m; ++i) {
            const float* row_ptr = sim_matrix.ptr<float>(static_cast<int>(i));
            const int frame_i = descriptor_frame_indices_[i];
            for (size_t j = i + 1; j < m; ++j) {
                const int frame_j = descriptor_frame_indices_[j];
                if (frame_j - frame_i < min_non_adjacent_gap_) {
                    continue;
                }
                const double corr = static_cast<double>(row_ptr[j]);
                if (corr > best_corr) {
                    best_corr = corr;
                    best_i = frame_i;
                    best_j = frame_j;
                }
            }
        }

        if (best_i >= 0 && best_j >= 0) {
            features_.non_adjacent_max_corr = best_corr;
            features_.non_adjacent_best_pair = {best_i, best_j};
        }

        // Hareketli kare dongu esigi (16x16 normalize korelasyon > 0.996 = neredeyse birebir sahne)
        constexpr float kLoopMatchThresh = 0.996f;
        const size_t min_loop_lag = 15; // En az ~0.6 sn uzunlugunda dongu periyodu

        // (b) Ileri dongu (forward loop): her d gecikmesi icin (i, i+d) paralel kosegenini tara
        // Yalnizca her iki kare de hareketli (is_dynamic) olan eslesmeleri sayarak bos sahneyi ele
        int best_fwd_dyn_run = 0;
        int best_fwd_lag = 0;
        for (size_t lag = min_loop_lag; lag < m; ++lag) {
            int curr_dyn_run = 0;
            for (size_t i = 0; i + lag < m; ++i) {
                const size_t j = i + lag;
                const float sim_val = sim_matrix.at<float>(static_cast<int>(i), static_cast<int>(j));
                if (sim_val >= kLoopMatchThresh) {
                    if (descriptor_is_dynamic_[i] && descriptor_is_dynamic_[j]) {
                        ++curr_dyn_run;
                        if (curr_dyn_run > best_fwd_dyn_run) {
                            best_fwd_dyn_run = curr_dyn_run;
                            best_fwd_lag = descriptor_frame_indices_[j] - descriptor_frame_indices_[i];
                        }
                    }
                } else {
                    curr_dyn_run = 0;
                }
            }
        }

        features_.loop_forward_dyn_run = best_fwd_dyn_run;
        features_.loop_forward_dyn_ratio =
            static_cast<double>(best_fwd_dyn_run) / static_cast<double>(m);
        features_.loop_forward_best_lag = best_fwd_lag;

        // (c) Ping-pong dongu (anti-diagonal): i + j = sum sabitken (i azalir, j artar)
        // Gercek dunyada hareket zaman icinde simetrik geri sarmaz; ping-pong dongude uzun ters kosegen olusur
        int best_pp_dyn_run = 0;
        int best_pp_center = -1;
        for (size_t sum = 4; sum <= 2 * (m - 1) - 4; ++sum) {
            int curr_dyn_run = 0;
            // Merkezden disari dogru yuru: i = (sum - 1)/2 geriye, j = sum - i ileriye
            int i = static_cast<int>((sum - 1) / 2);
            int j = static_cast<int>(sum) - i;
            // Cok yakin komsu (j - i < 3) kareleri atla (dogal benzerlikten kacinmak icin)
            while (i >= 0 && j < static_cast<int>(m)) {
                if (j - i >= 3) {
                    const float sim_val = sim_matrix.at<float>(i, j);
                    if (sim_val >= kLoopMatchThresh) {
                        if (descriptor_is_dynamic_[static_cast<size_t>(i)] &&
                            descriptor_is_dynamic_[static_cast<size_t>(j)]) {
                            ++curr_dyn_run;
                            if (curr_dyn_run > best_pp_dyn_run) {
                                best_pp_dyn_run = curr_dyn_run;
                                const size_t mid = sum / 2;
                                best_pp_center = (mid < m) ? descriptor_frame_indices_[mid] : -1;
                            }
                        }
                    } else {
                        curr_dyn_run = 0;
                    }
                }
                --i;
                ++j;
            }
        }

        features_.loop_pingpong_dyn_run = best_pp_dyn_run;
        features_.loop_pingpong_dyn_ratio =
            static_cast<double>(best_pp_dyn_run) / static_cast<double>(m);
        features_.loop_pingpong_center_frame = best_pp_center;
    }

    // Analiz bittigi anda tutulan tum kare ve parmak izi bellegini serbest birak
    prev_y_.release();
    descriptors_.clear();
    descriptors_.shrink_to_fit();
    descriptor_frame_indices_.clear();
    descriptor_frame_indices_.shrink_to_fit();
    descriptor_is_dynamic_.clear();
    descriptor_is_dynamic_.shrink_to_fit();
}

void FrameSimilarityModule::printSummary(std::ostream& os) const {
    os << "=== [1/7] Frame Similarity (Kare Benzerligi & Dongu Tespiti) ===\n";
    os << std::fixed << std::setprecision(5);
    os << "Gecis Sayisi : " << features_.transitions << "\n";

    os << "MAE  (dusuk=benzer)  -> mean: " << features_.mae.mean
       << " | std: " << features_.mae.stddev
       << " | min: " << features_.mae.min_val
       << " | max: " << features_.mae.max_val
       << " (kare " << features_.mae.max_idx << "->" << (features_.mae.max_idx + 1) << ")"
       << " | max_z: " << features_.mae.max_zscore << "\n";

    os << "MSE  (dusuk=benzer)  -> mean: " << features_.mse.mean
       << " | std: " << features_.mse.stddev
       << " | min: " << features_.mse.min_val
       << " | max: " << features_.mse.max_val
       << " (kare " << features_.mse.max_idx << "->" << (features_.mse.max_idx + 1) << ")"
       << " | max_z: " << features_.mse.max_zscore << "\n";

    os << "PSNR (yuksek=benzer) -> mean: " << std::setprecision(2) << features_.psnr.mean << " dB"
       << " | std: " << features_.psnr.stddev << " dB"
       << " | min: " << features_.psnr.min_val << " dB"
       << " (kare " << features_.psnr.min_idx << "->" << (features_.psnr.min_idx + 1) << ")"
       << " | max: " << features_.psnr.max_val << " dB"
       << " | min_z: " << features_.psnr.min_zscore << "\n";

    os << std::setprecision(5);
    os << "SSIM (yuksek=benzer) -> mean: " << features_.ssim.mean
       << " | std: " << features_.ssim.stddev
       << " | min: " << features_.ssim.min_val
       << " (kare " << features_.ssim.min_idx << "->" << (features_.ssim.min_idx + 1) << ")"
       << " | min_z: " << features_.ssim.min_zscore << "\n";

    os << "NCC  (yuksek=benzer) -> mean: " << features_.ncc.mean
       << " | std: " << features_.ncc.stddev
       << " | min: " << features_.ncc.min_val
       << " (kare " << features_.ncc.min_idx << "->" << (features_.ncc.min_idx + 1) << ")"
       << " | min_z: " << features_.ncc.min_zscore << "\n";

    os << "Birebir Kopya Orani (MSE<1e-4)  : " << features_.exact_duplicate_ratio << "\n";
    os << "Yakin-Kopya Orani (SSIM>0.999)  : " << features_.near_duplicate_ratio << "\n";
    if (features_.non_adjacent_best_pair.first >= 0) {
        os << "Ardisik-Olmayan Max Corr        : " << features_.non_adjacent_max_corr
           << " (kare " << features_.non_adjacent_best_pair.first
           << " <-> kare " << features_.non_adjacent_best_pair.second << ")\n";
    }
    os << "Ileri Dongu (Forward Loop)      : " << features_.loop_forward_dyn_run
       << " dinamik kare (oran: " << features_.loop_forward_dyn_ratio
       << " | periyot: " << features_.loop_forward_best_lag << " kare)\n";
    os << "Ping-Pong Dongu (Ters Kosegen)  : " << features_.loop_pingpong_dyn_run
       << " dinamik kare (oran: " << features_.loop_pingpong_dyn_ratio
       << " | merkez kare: " << features_.loop_pingpong_center_frame << ")\n\n";
}

void FrameSimilarityModule::exportFeatures(std::vector<std::pair<std::string, double>>& out) const {
    out.emplace_back("fs_mae_mean", features_.mae.mean);
    out.emplace_back("fs_mae_std", features_.mae.stddev);
    out.emplace_back("fs_mae_min", features_.mae.min_val);
    out.emplace_back("fs_mae_max", features_.mae.max_val);
    out.emplace_back("fs_mae_max_z", features_.mae.max_zscore);

    out.emplace_back("fs_mse_mean", features_.mse.mean);
    out.emplace_back("fs_mse_std", features_.mse.stddev);
    out.emplace_back("fs_mse_min", features_.mse.min_val);
    out.emplace_back("fs_mse_max", features_.mse.max_val);
    out.emplace_back("fs_mse_max_z", features_.mse.max_zscore);

    out.emplace_back("fs_psnr_mean", features_.psnr.mean);
    out.emplace_back("fs_psnr_std", features_.psnr.stddev);
    out.emplace_back("fs_psnr_min", features_.psnr.min_val);
    out.emplace_back("fs_psnr_max", features_.psnr.max_val);
    out.emplace_back("fs_psnr_min_z", features_.psnr.min_zscore);

    out.emplace_back("fs_ssim_mean", features_.ssim.mean);
    out.emplace_back("fs_ssim_std", features_.ssim.stddev);
    out.emplace_back("fs_ssim_min", features_.ssim.min_val);
    out.emplace_back("fs_ssim_min_z", features_.ssim.min_zscore);

    out.emplace_back("fs_ncc_mean", features_.ncc.mean);
    out.emplace_back("fs_ncc_std", features_.ncc.stddev);
    out.emplace_back("fs_ncc_min", features_.ncc.min_val);
    out.emplace_back("fs_ncc_min_z", features_.ncc.min_zscore);

    out.emplace_back("fs_exact_dup_ratio", features_.exact_duplicate_ratio);
    out.emplace_back("fs_near_dup_ratio", features_.near_duplicate_ratio);
    out.emplace_back("fs_non_adj_max_corr", features_.non_adjacent_max_corr);

    out.emplace_back("fs_loop_forward_dyn_run", static_cast<double>(features_.loop_forward_dyn_run));
    out.emplace_back("fs_loop_forward_dyn_ratio", features_.loop_forward_dyn_ratio);
    out.emplace_back("fs_loop_pingpong_dyn_run",
                     static_cast<double>(features_.loop_pingpong_dyn_run));
    out.emplace_back("fs_loop_pingpong_dyn_ratio", features_.loop_pingpong_dyn_ratio);
}

} // namespace forgery
