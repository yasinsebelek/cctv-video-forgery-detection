#include "baseline_rule_tree.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace fs = std::filesystem;

namespace decision {

namespace {

std::string trim(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string fmt(double v, int p = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(p) << v;
    return oss.str();
}

const char* kBranchLabels[8] = {
    "Branch 1 [Pure Freeze: si_longest_strict_sec]",
    "Branch 2 [Sensor Noise Z-Score: cn_consec_corr_min_z]",
    "Branch 3 [Residual Corr Z-Score: ra_temp_corr_min_z]",
    "Branch 4 [Locked Sensor + SSIM: cn_std & fs_ssim]",
    "Branch 5 [Coherence Collapse: ma_coherence_mean]",
    "Branch 6 [GOP I-Frame Ratio: ta_iframe_diff_ratio]",
    "Branch 7 [4x4 Regional Freeze: si_region_struct & contrast]",
    "Branch 8 [Partial Freeze/Loop Composite: ssim & cn & coh]"
};

} // namespace

BaselineConfig BaselineConfig::loadFromFile(const std::string& filepath) {
    BaselineConfig cfg;
    std::ifstream ifs(filepath);
    if (!ifs.is_open()) return cfg;

    std::string line;
    while (std::getline(ifs, line)) {
        std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        size_t eq = t.find('=');
        if (eq == std::string::npos) continue;

        std::string key = trim(t.substr(0, eq));
        std::string val = trim(t.substr(eq + 1));
        try {
            double v = std::stod(val);
            if (key == "d1_strict_static_sec_min") cfg.d1_strict_static_sec_min = v;
            else if (key == "d2_cn_consec_min_z_min") cfg.d2_cn_consec_min_z_min = v;
            else if (key == "d3_ra_temp_min_z_min") cfg.d3_ra_temp_min_z_min = v;
            else if (key == "d4_cn_consec_std_max") cfg.d4_cn_consec_std_max = v;
            else if (key == "d4_ssim_mean_min") cfg.d4_ssim_mean_min = v;
            else if (key == "d5_coherence_mean_max") cfg.d5_coherence_mean_max = v;
            else if (key == "d6_iframe_diff_ratio_min") cfg.d6_iframe_diff_ratio_min = v;
            else if (key == "d7_region_max_struct_min") cfg.d7_region_max_struct_min = v;
            else if (key == "d7_region_contrast_min") cfg.d7_region_contrast_min = v;
            else if (key == "d8_ssim_mean_min") cfg.d8_ssim_mean_min = v;
            else if (key == "d8_cn_consec_corr_min") cfg.d8_cn_consec_corr_min = v;
            else if (key == "d8_coherence_mean_max") cfg.d8_coherence_mean_max = v;
        } catch (...) {
        }
    }
    return cfg;
}

BaselineRuleTree::BaselineRuleTree(const BaselineConfig& cfg) : cfg_(cfg) {}

bool BaselineRuleTree::evalBranch(int idx, const VideoSample& s, std::string* reason_out) const {
    switch (idx) {
        case 0: {
            double v = s.getFeature("si_longest_strict_sec", 0.0);
            if (v >= cfg_.d1_strict_static_sec_min) {
                if (reason_out) {
                    *reason_out = "Branch 1 [Pure Freeze]: si_longest_strict_sec=" + fmt(v) +
                                  " >= " + fmt(cfg_.d1_strict_static_sec_min);
                }
                return true;
            }
            return false;
        }
        case 1: {
            double v = s.getFeature("cn_consec_corr_min_z", 0.0);
            if (v >= cfg_.d2_cn_consec_min_z_min) {
                if (reason_out) {
                    *reason_out = "Branch 2 [Sensor Noise Z]: cn_consec_corr_min_z=" + fmt(v) +
                                  " >= " + fmt(cfg_.d2_cn_consec_min_z_min);
                }
                return true;
            }
            return false;
        }
        case 2: {
            double v = s.getFeature("ra_temp_corr_min_z", 0.0);
            if (v >= cfg_.d3_ra_temp_min_z_min) {
                if (reason_out) {
                    *reason_out = "Branch 3 [Residual Corr Z]: ra_temp_corr_min_z=" + fmt(v) +
                                  " >= " + fmt(cfg_.d3_ra_temp_min_z_min);
                }
                return true;
            }
            return false;
        }
        case 3: {
            double cn_std = s.getFeature("cn_consec_corr_std", 1.0);
            double ssim = s.getFeature("fs_ssim_mean", 0.0);
            if (cn_std <= cfg_.d4_cn_consec_std_max && ssim >= cfg_.d4_ssim_mean_min) {
                if (reason_out) {
                    *reason_out = "Branch 4 [Locked Sensor+SSIM]: cn_std=" + fmt(cn_std, 4) +
                                  ", ssim=" + fmt(ssim, 5);
                }
                return true;
            }
            return false;
        }
        case 4: {
            double coh = s.getFeature("ma_coherence_mean", 1.0);
            if (coh <= cfg_.d5_coherence_mean_max) {
                if (reason_out) {
                    *reason_out = "Branch 5 [Coherence]: ma_coherence_mean=" + fmt(coh, 4) +
                                  " <= " + fmt(cfg_.d5_coherence_mean_max, 3);
                }
                return true;
            }
            return false;
        }
        case 5: {
            double ifr = s.getFeature("ta_iframe_diff_ratio", 0.0);
            if (ifr >= cfg_.d6_iframe_diff_ratio_min) {
                if (reason_out) {
                    *reason_out = "Branch 6 [GOP I-Frame Ratio]: ta_iframe_diff_ratio=" + fmt(ifr) +
                                  " >= " + fmt(cfg_.d6_iframe_diff_ratio_min);
                }
                return true;
            }
            return false;
        }
        case 6: {
            double reg_s = s.getFeature("si_region_max_struct_ratio", 0.0);
            double reg_c = s.getFeature("si_region_static_contrast", 0.0);
            if (reg_s >= cfg_.d7_region_max_struct_min && reg_c >= cfg_.d7_region_contrast_min) {
                if (reason_out) {
                    *reason_out = "Branch 7 [Regional Freeze]: struct=" + fmt(reg_s, 3) +
                                  ", contrast=" + fmt(reg_c, 3);
                }
                return true;
            }
            return false;
        }
        case 7: {
            double ssim = s.getFeature("fs_ssim_mean", 0.0);
            double cn = s.getFeature("cn_consec_corr_mean", 0.0);
            double coh = s.getFeature("ma_coherence_mean", 1.0);
            if (ssim >= cfg_.d8_ssim_mean_min &&
                cn >= cfg_.d8_cn_consec_corr_min &&
                coh <= cfg_.d8_coherence_mean_max) {
                if (reason_out) {
                    *reason_out = "Branch 8 [Composite Rule]: ssim=" + fmt(ssim, 5) +
                                  ", cn=" + fmt(cn, 4) + ", coh=" + fmt(coh, 4);
                }
                return true;
            }
            return false;
        }
        default:
            return false;
    }
}

Prediction BaselineRuleTree::predict(const VideoSample& sample) const {
    Prediction pred;
    for (int i = 0; i < kBranchCount; ++i) {
        std::string reason;
        if (evalBranch(i, sample, &reason)) {
            pred.triggered_rules.push_back(std::move(reason));
        }
    }
    pred.is_forged = !pred.triggered_rules.empty();
    pred.score = static_cast<double>(pred.triggered_rules.size()) / static_cast<double>(kBranchCount);
    return pred;
}

std::vector<BranchAuditRow> BaselineRuleTree::auditBranches(
    const std::vector<VideoSample>& samples) const {
    std::vector<BranchAuditRow> rows(kBranchCount);
    for (int i = 0; i < kBranchCount; ++i) {
        rows[i].branch_id = i + 1;
        rows[i].branch_name = kBranchLabels[i];
    }

    int total_auth = 0;
    int total_forg = 0;
    for (const auto& s : samples) {
        bool hits[kBranchCount] = {};
        int hit_count = 0;
        for (int i = 0; i < kBranchCount; ++i) {
            hits[i] = evalBranch(i, s, nullptr);
            if (hits[i]) ++hit_count;
        }

        if (s.isAuthentic()) {
            ++total_auth;
            for (int i = 0; i < kBranchCount; ++i) {
                if (hits[i]) ++rows[i].auth_fp;
            }
        } else {
            ++total_forg;
            for (int i = 0; i < kBranchCount; ++i) {
                if (hits[i]) {
                    ++rows[i].forg_tp;
                    if (hit_count == 1) ++rows[i].unique_forg_tp;
                }
            }
        }
    }

    for (auto& r : rows) {
        r.auth_total = total_auth;
        r.forg_total = total_forg;
    }
    return rows;
}

void BaselineRuleTree::printBranchAudit(std::ostream& os,
                                        const std::vector<BranchAuditRow>& rows) {
    os << "\n=== PER-BRANCH ERROR AUDIT (WHY FALSE ALARMS OCCURRED) ===\n";
    os << std::left
       << std::setw(58) << "Branch Name"
       << std::setw(14) << "Auth FP"
       << std::setw(14) << "Forged TP"
       << "Unique TP\n";
    os << std::string(96, '-') << "\n";

    for (const auto& r : rows) {
        std::string fp_str = std::to_string(r.auth_fp) + " / " + std::to_string(r.auth_total);
        std::string tp_str = std::to_string(r.forg_tp) + " / " + std::to_string(r.forg_total);
        os << std::left
           << std::setw(58) << r.branch_name
           << std::setw(14) << fp_str
           << std::setw(14) << tp_str
           << r.unique_forg_tp << "\n";
    }
}

bool BaselineRuleTree::saveBranchAuditCsv(const std::string& filepath,
                                          const std::vector<BranchAuditRow>& rows) {
    fs::path p(filepath);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return false;

    ofs << "branch_id,branch_name,auth_fp,auth_total,forg_tp,forg_total,unique_forg_tp\n";
    for (const auto& r : rows) {
        ofs << r.branch_id << ",\"" << r.branch_name << "\","
            << r.auth_fp << "," << r.auth_total << ","
            << r.forg_tp << "," << r.forg_total << ","
            << r.unique_forg_tp << "\n";
    }
    return true;
}

} // namespace decision
