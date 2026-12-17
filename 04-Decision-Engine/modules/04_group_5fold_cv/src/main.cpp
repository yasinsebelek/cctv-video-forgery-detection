#include "adaptive_tree.h"
#include "dataset.h"
#include "metrics.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace {

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --data <dir>          Camera CSV directory (default: ../Dataset/features/cameras)\n"
              << "  --out-dir <dir>       Output directory (default: ../Dataset/evaluation/04_group_5fold_cv)\n"
              << "  --folds <K>           Number of folds (default: 5)\n"
              << "  --help                Show this help message\n";
}

} // namespace

int main(int argc, char* argv[]) {
    std::string data_dir = "../Dataset/features/cameras";
    std::string out_dir = "../Dataset/evaluation/04_group_5fold_cv";
    int k_folds = 5;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--data" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (arg == "--out-dir" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--folds" && i + 1 < argc) {
            k_folds = std::stoi(argv[++i]);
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
    const auto folds = decision::DatasetLoader::makeGroupKFolds(all_cams, k_folds);

    std::cout << "====================================================================\n";
    std::cout << " MODULE 04: " << k_folds << "-FOLD CAMERA-DISJOINT GROUP CROSS-VALIDATION (GROUP CV)\n";
    std::cout << "====================================================================\n";
    std::cout << "Data Dir     : " << data_dir << " (" << file_count << " files | "
              << all_cams.size() << " cameras | " << all_samples.size() << " videos)\n";
    std::cout << "Protocol     : 25 cameras are partitioned into " << k_folds << " equal camera groups;\n"
              << "               thresholds are computed on 20 cameras and blind-tested on 5 unseen cameras.\n";

    fs::create_directories(out_dir + "/folds");
    std::ofstream fold_csv(out_dir + "/per_fold_results.csv");
    fold_csv << "fold,train_cams,test_cams,total_test_videos,tn,fp,tp,fn,"
             << "specificity,recall,balanced_accuracy,precision,f1_score,"
             << "d1_ncc,d2_near_dup,d3_coh_std,d4_coh_mean,d5_va_lag1,d6_strict_sec,d7_struct_ratio,d8_cn_std,"
             << "fp_cameras,test_camera_list,train_camera_list\n";

    decision::EvalMetrics total_m;

    for (size_t fi = 0; fi < folds.size(); ++fi) {
        const std::unordered_set<std::string> test_set_cams(folds[fi].begin(), folds[fi].end());
        std::vector<decision::VideoSample> tr;
        std::vector<decision::VideoSample> te;
        for (const auto& s : all_samples) {
            if (test_set_cams.count(s.video_group) > 0) te.push_back(s);
            else tr.push_back(s);
        }

        const auto tr_cams = decision::DatasetLoader::uniqueCameras(tr);
        const auto te_cams = decision::DatasetLoader::uniqueCameras(te);

        decision::Group5AdaptiveTree model(true);
        model.fit(tr);
        const auto fm = decision::Evaluator::evaluateModel(model, te);

        const int fold_num = static_cast<int>(fi + 1);
        std::string ftag = "fold_0" + std::to_string(fold_num);
        model.config().saveToFile(out_dir + "/folds/" + ftag + "_thresholds.cfg", fold_num);
        decision::Evaluator::savePredictionsCsv(out_dir + "/folds/" + ftag + "_test_predictions.csv", fm);
        decision::Evaluator::saveSummaryCsv(
            out_dir + "/summary.csv", "04_group_5fold_cv", ftag, fm, fi > 0);
        decision::Evaluator::saveSummaryCsv(
            "../Dataset/evaluation/all_stages_details.csv", "04_group_5fold_cv", ftag, fm, true);

        const auto arr = model.config().toArray();
        std::string fp_cams_str = decision::DatasetLoader::joinStrings(fm.fp_cameras, ";");

        std::cout << "\n--------------------------------------------------------------------\n";
        std::cout << " FOLD #" << fold_num << " | Train: " << tr_cams.size() << " cameras (" << tr.size()
                  << " videos) -> Blind Test: " << te_cams.size() << " cameras (" << te.size() << " videos)\n";
        std::cout << "   Test Cameras    : " << decision::DatasetLoader::joinStrings(te_cams, ", ") << "\n";
        std::cout << "--------------------------------------------------------------------\n";
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "   Authentic (Spec): " << fm.specificity << "% (" << fm.tn << "/" << (fm.tn + fm.fp) << ")\n";
        std::cout << "   Forged    (Rec) : " << fm.recall << "% (" << fm.tp << "/" << (fm.tp + fm.fn) << ")\n";
        std::cout << "   Balanced Acc    : " << fm.balanced_accuracy << "%"
                  << " | Prec: " << fm.precision << "% | F1: " << fm.f1_score << "%\n";
        if (!fm.fp_details.empty()) {
            std::cout << "   False Alarms    :\n";
            for (const auto& d : fm.fp_details) std::cout << "     - " << d << "\n";
        } else {
            std::cout << "   False Alarms    : None (0 FP — 100% Specificity!)\n";
        }

        fold_csv << fold_num << "," << tr_cams.size() << "," << te_cams.size() << "," << fm.total << ","
                 << fm.tn << "," << fm.fp << "," << fm.tp << "," << fm.fn << ","
                 << std::fixed << std::setprecision(2)
                 << fm.specificity << "," << fm.recall << "," << fm.balanced_accuracy << ","
                 << fm.precision << "," << fm.f1_score;
        for (size_t k = 0; k < 8; ++k) {
            fold_csv << "," << std::setprecision(6) << arr[k];
        }
        fold_csv << ",\"" << fp_cams_str << "\",\""
                 << decision::DatasetLoader::joinStrings(te_cams, ";") << "\",\""
                 << decision::DatasetLoader::joinStrings(tr_cams, ";") << "\"\n";

        decision::FoldSummary fsum;
        fsum.fold_index = fold_num;
        fsum.test_cameras = decision::DatasetLoader::joinStrings(te_cams, ", ");
        fsum.tn = fm.tn; fsum.fp = fm.fp; fsum.tp = fm.tp; fsum.fn = fm.fn;
        fsum.specificity = fm.specificity;
        fsum.recall = fm.recall;
        fsum.balanced_accuracy = fm.balanced_accuracy;
        fsum.fp_reason = fm.fp_details.empty() ? "" : fm.fp_details[0];
        total_m.fold_summaries.push_back(std::move(fsum));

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
    fold_csv.close();
    total_m.computeRates();

    decision::Evaluator::printFoldTable(
        std::cout, "5-FOLD GROUP CV SUMMARY TABLE", total_m);
    decision::Evaluator::printReport(
        std::cout, "5-FOLD GROUP CV AGGREGATE RESULT (321 VIDEOS — UNBIASED BENCHMARK)", total_m, true);

    decision::Evaluator::saveSummaryCsv(
        out_dir + "/summary.csv", "04_group_5fold_cv", "5fold_group_total", total_m, true);
    decision::Evaluator::savePredictionsCsv(
        out_dir + "/all_321_predictions.csv", total_m);
    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/benchmark_summary.csv", "04_group_5fold_cv", "5fold_group_cv", total_m, true);
    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/all_stages_details.csv", "04_group_5fold_cv", "5fold_group_total", total_m, true);

    std::cout << "\n[SAVED] Module 04 outputs written:\n"
              << "  - " << out_dir << "/per_fold_results.csv\n"
              << "  - " << out_dir << "/folds/fold_01..05_{thresholds.cfg, test_predictions.csv}\n"
              << "  - " << out_dir << "/all_321_predictions.csv\n"
              << "  - " << out_dir << "/summary.csv (5 folds + total)\n"
              << "  - ../Dataset/evaluation/benchmark_summary.csv\n"
              << "  - ../Dataset/evaluation/all_stages_details.csv (5 folds + total appended)\n";
    return 0;
}
