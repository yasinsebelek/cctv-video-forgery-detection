#include "adaptive_tree.h"
#include "dataset.h"
#include "metrics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --data <dir>          Camera CSV directory (default: ../Dataset/features/cameras)\n"
              << "  --out-dir <dir>       Output directory (default: ../Dataset/evaluation/03_loco_25fold_cv)\n"
              << "  --help                Show this help message\n";
}

} // namespace

int main(int argc, char* argv[]) {
    std::string data_dir = "../Dataset/features/cameras";
    std::string out_dir = "../Dataset/evaluation/03_loco_25fold_cv";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--data" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (arg == "--out-dir" && i + 1 < argc) {
            out_dir = argv[++i];
        } else {
            std::cerr << "[ERROR] Unknown parameter: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    int file_count = 0;
    const auto all_samples = decision::DatasetLoader::loadDirectory(data_dir, &file_count);
    if (all_samples.empty()) {
        std::cerr << "[ERROR] Failed to load CSV data: " << data_dir << "\n";
        return 1;
    }
    const auto all_cams = decision::DatasetLoader::uniqueCameras(all_samples);
    const int n_cams = static_cast<int>(all_cams.size());

    std::cout << "====================================================================\n";
    std::cout << " MODULE 03: 25-FOLD LEAVE-ONE-CAMERA-OUT CV (LOCO-CV)\n";
    std::cout << "====================================================================\n";
    std::cout << "Data Dir     : " << data_dir << " (" << file_count << " files | "
              << n_cams << " cameras | " << all_samples.size() << " videos)\n";
    std::cout << "Protocol     : 1 camera is held out per fold; thresholds are computed from\n"
              << "               scratch on the remaining " << (n_cams - 1)
              << " cameras and blind-tested on the held-out camera.\n";

    fs::create_directories(out_dir);
    std::ofstream cam_csv(out_dir + "/per_camera_results.csv");
    cam_csv << "fold,camera,fps,total_videos,tn,fp,tp,fn,specificity,recall,balanced_accuracy,"
            << "d1_ncc,d2_near_dup,d3_coh_std,d4_coh_mean,d5_va_lag1,d6_strict_sec,d7_struct_ratio,d8_cn_std,fp_reason\n";

    decision::EvalMetrics total_m;
    std::array<std::vector<double>, 8> thr_history;

    std::cout << "\n=== PER-CAMERA BLIND TEST SCORECARD (25 FOLDS) ===\n";
    std::cout << std::left
              << std::setw(5) << "Fold"
              << std::setw(11) << "Camera"
              << std::setw(7) << "FPS"
              << std::setw(12) << "Auth"
              << std::setw(15) << "Forged(TP/P)"
              << std::setw(9) << "BalAcc"
              << "Status / FP Reason\n";
    std::cout << std::string(106, '-') << "\n";

    for (size_t i = 0; i < all_cams.size(); ++i) {
        const std::string& holdout = all_cams[i];
        std::vector<decision::VideoSample> tr;
        std::vector<decision::VideoSample> te;
        double cam_fps = 0.0;

        for (const auto& s : all_samples) {
            if (s.video_group == holdout) {
                if (s.isAuthentic()) cam_fps = s.fps;
                te.push_back(s);
            } else {
                tr.push_back(s);
            }
        }

        decision::LocoAdaptiveTree model(true);
        model.fit(tr);
        const auto fm = decision::Evaluator::evaluateModel(model, te);

        // Write each camera's fold result to summary.csv and all_stages_details.csv
        std::ostringstream ftag_oss;
        ftag_oss << "fold" << std::setw(2) << std::setfill('0') << (i + 1) << "_" << holdout;
        decision::Evaluator::saveSummaryCsv(
            out_dir + "/summary.csv", "03_loco_25fold_cv", ftag_oss.str(), fm, i > 0);
        decision::Evaluator::saveSummaryCsv(
            "../Dataset/evaluation/all_stages_details.csv", "03_loco_25fold_cv", ftag_oss.str(), fm, true);

        const auto arr = model.config().toArray();
        for (size_t k = 0; k < 8; ++k) thr_history[k].push_back(arr[k]);

        std::string fp_reason = fm.fp_details.empty() ? "" : fm.fp_details[0];
        std::string g_str = (fm.tn == 1 ? "PASS (1/1)" : "FP (0/1)");
        std::ostringstream s_oss, ba_oss, fps_oss;
        s_oss << fm.tp << "/" << (fm.tp + fm.fn) << " (" << std::fixed << std::setprecision(0) << fm.recall << "%)";
        ba_oss << std::fixed << std::setprecision(1) << fm.balanced_accuracy << "%";
        fps_oss << std::fixed << std::setprecision(1) << cam_fps;

        std::cout << std::left
                  << std::setw(5) << ("#" + std::to_string(i + 1))
                  << std::setw(11) << holdout
                  << std::setw(7) << fps_oss.str()
                  << std::setw(12) << g_str
                  << std::setw(15) << s_oss.str()
                  << std::setw(9) << ba_oss.str()
                  << (fp_reason.empty() ? "OK" : fp_reason) << "\n";

        cam_csv << (i + 1) << "," << holdout << "," << std::fixed << std::setprecision(1) << cam_fps << ","
                << fm.total << "," << fm.tn << "," << fm.fp << "," << fm.tp << "," << fm.fn << ","
                << std::setprecision(2) << fm.specificity << "," << fm.recall << "," << fm.balanced_accuracy;
        for (size_t k = 0; k < 8; ++k) {
            cam_csv << "," << std::setprecision(6) << arr[k];
        }
        cam_csv << ",\"" << fp_reason << "\"\n";

        // Accumulate into aggregate 321-video metrics
        total_m.tp += fm.tp;
        total_m.tn += fm.tn;
        total_m.fp += fm.fp;
        total_m.fn += fm.fn;
        total_m.ff_correct += fm.ff_correct;
        total_m.ff_total += fm.ff_total;
        total_m.tl_correct += fm.tl_correct;
        total_m.tl_total += fm.tl_total;
        total_m.rf_correct += fm.rf_correct;
        total_m.rf_total += fm.rf_total;
        for (const auto& c : fm.fp_cameras) total_m.fp_cameras.push_back(c);
        for (const auto& d : fm.fp_details) total_m.fp_details.push_back(d);
        for (const auto& d : fm.fn_details) total_m.fn_details.push_back(d);
        for (const auto& p : fm.predictions) total_m.predictions.push_back(p);
    }
    cam_csv.close();
    total_m.computeRates();

    // Stability table for the 8 thresholds across 25 folds (min / mean / max / std)
    const auto names = decision::LocoTreeConfig::thresholdNames();
    std::ofstream stab_csv(out_dir + "/threshold_stability.csv");
    stab_csv << "threshold_name,min,mean,max,std\n";

    std::cout << "\n=== STABILITY TABLE OF 8 THRESHOLDS ACROSS 25 FOLDS ===\n";
    std::cout << std::left
              << std::setw(32) << "Threshold Name"
              << std::setw(14) << "Min"
              << std::setw(14) << "Mean"
              << std::setw(14) << "Max"
              << "Std Dev\n";
    std::cout << std::string(86, '-') << "\n";

    for (size_t k = 0; k < 8; ++k) {
        const auto& v = thr_history[k];
        double mn = *std::min_element(v.begin(), v.end());
        double mx = *std::max_element(v.begin(), v.end());
        double sum = 0.0;
        for (double x : v) sum += x;
        double mean = sum / static_cast<double>(v.size());
        double var = 0.0;
        for (double x : v) var += (x - mean) * (x - mean);
        double sd = std::sqrt(var / static_cast<double>(v.size()));

        std::cout << std::left << std::setw(32) << names[k]
                  << std::fixed << std::setprecision(6)
                  << std::setw(14) << mn
                  << std::setw(14) << mean
                  << std::setw(14) << mx
                  << sd << "\n";
        stab_csv << names[k] << "," << std::fixed << std::setprecision(6)
                 << mn << "," << mean << "," << mx << "," << sd << "\n";
    }
    stab_csv.close();

    // Aggregate 321-video final report
    decision::Evaluator::printReport(
        std::cout, "25-FOLD LOCO-CV AGGREGATE RESULT (321 VIDEOS — UNBIASED BENCHMARK)", total_m, true);

    decision::Evaluator::saveSummaryCsv(
        out_dir + "/summary.csv", "03_loco_25fold_cv", "25fold_loco_total", total_m, true);
    decision::Evaluator::savePredictionsCsv(
        out_dir + "/all_321_predictions.csv", total_m);
    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/benchmark_summary.csv", "03_loco_25fold_cv", "25fold_loco_cv", total_m, true);
    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/all_stages_details.csv", "03_loco_25fold_cv", "25fold_loco_total", total_m, true);

    std::cout << "\n[SAVED] Module 03 outputs written:\n"
              << "  - " << out_dir << "/per_camera_results.csv\n"
              << "  - " << out_dir << "/threshold_stability.csv\n"
              << "  - " << out_dir << "/all_321_predictions.csv\n"
              << "  - " << out_dir << "/summary.csv (25 folds + total)\n"
              << "  - ../Dataset/evaluation/benchmark_summary.csv\n"
              << "  - ../Dataset/evaluation/all_stages_details.csv (25 folds + total appended)\n";
    return 0;
}
