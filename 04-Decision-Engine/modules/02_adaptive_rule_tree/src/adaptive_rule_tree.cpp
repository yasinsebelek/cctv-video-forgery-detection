#include "adaptive_rule_tree.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace decision {

namespace {

enum class BoundType {
    UnitUpper, // Upper-bounded in [0, 1] (NCC, near_dup_ratio, struct_ratio)
    PosLower,  // Lower-bounded >= 0 (coherence_std, coherence_mean, va_lag1, cn_std)
    PosUpper   // Unbounded above >= 0 (strict_sec)
};

double computeBoundaryThreshold(const std::vector<double>& vals,
                                BoundType btype,
                                double base_margin,
                                double scale) {
    if (vals.empty()) return 0.0;
    std::vector<double> s = vals;
    std::sort(s.begin(), s.end());
    const double eff_m = std::min(0.60, base_margin * scale);

    if (btype == BoundType::UnitUpper) {
        const double gap = std::max(0.0, 1.0 - s.back());
        return 1.0 - gap * (1.0 - eff_m);
    }
    if (btype == BoundType::PosLower) {
        return std::max(0.0, s.front() * (1.0 - eff_m));
    }
    return s.back() * (1.0 + eff_m);
}

std::vector<double> collectFeature(const std::vector<VideoSample>& auth, const std::string& col) {
    std::vector<double> out;
    out.reserve(auth.size());
    for (const auto& s : auth) {
        out.push_back(s.getFeature(col, 0.0));
    }
    return out;
}

std::string fmt(double v, int p = 5) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(p) << v;
    return oss.str();
}

} // namespace

bool AdaptiveTreeConfig::saveToFile(const std::string& filepath) const {
    fs::path p(filepath);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return false;

    ofs << std::fixed << std::setprecision(6);
    ofs << "# ==============================================================================\n";
    ofs << "# MODULE 02: IMPROVED 8-BRANCH AUTOMATIC ADAPTIVE RULE TREE THRESHOLDS\n";
    ofs << "# Training Cameras: " << n_train_cameras << " (" << n_train_videos << " videos)\n";
    ofs << "# Margin Scale    : x" << margin_scale
        << (adaptive_margin ? " (Adaptive sqrt(20/N))" : " (Fixed)") << "\n";
    ofs << "# ==============================================================================\n\n";
    ofs << "d1_fs_ncc_mean_min=" << d1_fs_ncc_mean_min << "\n";
    ofs << "d2_fs_near_dup_ratio_min=" << d2_fs_near_dup_ratio_min << "\n";
    ofs << "d3_ma_coherence_std_max=" << d3_ma_coherence_std_max << "\n";
    ofs << "d4_ma_coherence_mean_max=" << d4_ma_coherence_mean_max << "\n";
    ofs << "d5_va_temp_lag1_mean_max=" << d5_va_temp_lag1_mean_max << "\n";
    ofs << "d6_si_longest_strict_sec_min=" << d6_si_longest_strict_sec_min << "\n";
    ofs << "d7_si_longest_struct_ratio_min=" << d7_si_longest_struct_ratio_min << "\n";
    ofs << "d8_cn_consec_corr_std_max=" << d8_cn_consec_corr_std_max << "\n";
    return true;
}

AdaptiveRuleTree::AdaptiveRuleTree(bool adaptive_margin)
    : adaptive_margin_(adaptive_margin) {}

void AdaptiveRuleTree::fit(const std::vector<VideoSample>& train_samples) {
    std::vector<VideoSample> auth;
    for (const auto& s : train_samples) {
        if (s.isAuthentic()) auth.push_back(s);
    }
    if (auth.empty()) {
        throw std::runtime_error("No authentic samples available in AdaptiveRuleTree::fit!");
    }

    cfg_ = AdaptiveTreeConfig{};
    cfg_.n_train_cameras = static_cast<int>(DatasetLoader::uniqueCameras(train_samples).size());
    cfg_.n_train_videos = static_cast<int>(train_samples.size());
    cfg_.adaptive_margin = adaptive_margin_;

    const double n_auth = static_cast<double>(auth.size());
    cfg_.margin_scale = adaptive_margin_ ? std::max(1.0, std::sqrt(20.0 / n_auth)) : 1.0;

    cfg_.d1_fs_ncc_mean_min = computeBoundaryThreshold(
        collectFeature(auth, "fs_ncc_mean"), BoundType::UnitUpper, 0.10, cfg_.margin_scale);
    cfg_.d2_fs_near_dup_ratio_min = computeBoundaryThreshold(
        collectFeature(auth, "fs_near_dup_ratio"), BoundType::UnitUpper, 0.10, cfg_.margin_scale);
    cfg_.d3_ma_coherence_std_max = computeBoundaryThreshold(
        collectFeature(auth, "ma_coherence_std"), BoundType::PosLower, 0.08, cfg_.margin_scale);
    cfg_.d4_ma_coherence_mean_max = computeBoundaryThreshold(
        collectFeature(auth, "ma_coherence_mean"), BoundType::PosLower, 0.08, cfg_.margin_scale);
    cfg_.d5_va_temp_lag1_mean_max = computeBoundaryThreshold(
        collectFeature(auth, "va_temp_lag1_mean"), BoundType::PosLower, 0.10, cfg_.margin_scale);
    cfg_.d6_si_longest_strict_sec_min = computeBoundaryThreshold(
        collectFeature(auth, "si_longest_strict_sec"), BoundType::PosUpper, 0.35, cfg_.margin_scale);
    cfg_.d7_si_longest_struct_ratio_min = computeBoundaryThreshold(
        collectFeature(auth, "si_longest_struct_ratio"), BoundType::UnitUpper, 0.05, cfg_.margin_scale);
    cfg_.d8_cn_consec_corr_std_max = computeBoundaryThreshold(
        collectFeature(auth, "cn_consec_corr_std"), BoundType::PosLower, 0.10, cfg_.margin_scale);
}

Prediction AdaptiveRuleTree::predict(const VideoSample& s) const {
    Prediction pr;

    const double ncc = s.getFeature("fs_ncc_mean", 0.0);
    if (ncc > cfg_.d1_fs_ncc_mean_min) {
        pr.triggered_rules.push_back(
            "Branch 1 [NCC Ceiling]: fs_ncc_mean=" + fmt(ncc, 6) + " > " + fmt(cfg_.d1_fs_ncc_mean_min, 6));
    }

    const double near_dup = s.getFeature("fs_near_dup_ratio", 0.0);
    if (near_dup > cfg_.d2_fs_near_dup_ratio_min) {
        pr.triggered_rules.push_back(
            "Branch 2 [Near Duplicate]: fs_near_dup_ratio=" + fmt(near_dup, 4) + " > " + fmt(cfg_.d2_fs_near_dup_ratio_min, 4));
    }

    const double coh_std = s.getFeature("ma_coherence_std", 1.0);
    if (coh_std < cfg_.d3_ma_coherence_std_max) {
        pr.triggered_rules.push_back(
            "Branch 3 [Coherence Std]: ma_coherence_std=" + fmt(coh_std, 4) + " < " + fmt(cfg_.d3_ma_coherence_std_max, 4));
    }

    const double coh_mean = s.getFeature("ma_coherence_mean", 1.0);
    if (coh_mean < cfg_.d4_ma_coherence_mean_max) {
        pr.triggered_rules.push_back(
            "Branch 4 [Coherence Mean]: ma_coherence_mean=" + fmt(coh_mean, 4) + " < " + fmt(cfg_.d4_ma_coherence_mean_max, 4));
    }

    const double va1 = s.getFeature("va_temp_lag1_mean", 100.0);
    if (va1 < cfg_.d5_va_temp_lag1_mean_max) {
        pr.triggered_rules.push_back(
            "Branch 5 [Variogram Lag1]: va_temp_lag1_mean=" + fmt(va1, 4) + " < " + fmt(cfg_.d5_va_temp_lag1_mean_max, 4));
    }

    const double strict_sec = s.getFeature("si_longest_strict_sec", 0.0);
    if (strict_sec > cfg_.d6_si_longest_strict_sec_min) {
        pr.triggered_rules.push_back(
            "Branch 6 [Pure Freeze]: si_longest_strict_sec=" + fmt(strict_sec, 2) + "s > " + fmt(cfg_.d6_si_longest_strict_sec_min, 2) + "s");
    }

    const double struct_ratio = s.getFeature("si_longest_struct_ratio", 0.0);
    if (struct_ratio > cfg_.d7_si_longest_struct_ratio_min) {
        pr.triggered_rules.push_back(
            "Branch 7 [Structural Freeze]: si_longest_struct_ratio=" + fmt(struct_ratio, 4) + " > " + fmt(cfg_.d7_si_longest_struct_ratio_min, 4));
    }

    const double cn_std = s.getFeature("cn_consec_corr_std", 1.0);
    if (cn_std < cfg_.d8_cn_consec_corr_std_max) {
        pr.triggered_rules.push_back(
            "Branch 8 [Sensor Std]: cn_consec_corr_std=" + fmt(cn_std, 5) + " < " + fmt(cfg_.d8_cn_consec_corr_std_max, 5));
    }

    pr.is_forged = !pr.triggered_rules.empty();
    pr.score = static_cast<double>(pr.triggered_rules.size()) / static_cast<double>(kBranchCount);
    return pr;
}

void AdaptiveRuleTree::printConfig(std::ostream& os, const AdaptiveTreeConfig& cfg) {
    os << "  [Auto Thresholds | " << cfg.n_train_cameras << " cameras | Margin x"
       << std::fixed << std::setprecision(3) << cfg.margin_scale << "]\n";
    os << "    D1 fs_ncc_mean > " << std::setprecision(6) << cfg.d1_fs_ncc_mean_min
       << " | D2 fs_near_dup_ratio > " << std::setprecision(4) << cfg.d2_fs_near_dup_ratio_min << "\n";
    os << "    D3 ma_coherence_std < " << cfg.d3_ma_coherence_std_max
       << " | D4 ma_coherence_mean < " << cfg.d4_ma_coherence_mean_max << "\n";
    os << "    D5 va_temp_lag1_mean < " << cfg.d5_va_temp_lag1_mean_max
       << " | D6 si_longest_strict_sec > " << std::setprecision(3) << cfg.d6_si_longest_strict_sec_min << "s\n";
    os << "    D7 si_longest_struct_ratio > " << std::setprecision(4) << cfg.d7_si_longest_struct_ratio_min
       << " | D8 cn_consec_corr_std < " << std::setprecision(5) << cfg.d8_cn_consec_corr_std_max << "\n";
}

} // namespace decision
