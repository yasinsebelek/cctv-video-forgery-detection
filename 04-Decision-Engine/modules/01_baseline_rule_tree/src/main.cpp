#include "baseline_rule_tree.h"
#include "dataset.h"
#include "metrics.h"

#include <iostream>
#include <string>
#include <unordered_set>

namespace {

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --data <dir>          Camera CSV directory (default: ../Dataset/features/cameras)\n"
              << "  --config <file>       Threshold config file (default: modules/01_baseline_rule_tree/config/baseline_thresholds.cfg)\n"
              << "  --out-dir <dir>       Output directory (default: ../Dataset/evaluation/01_baseline_rule_tree)\n"
              << "  --help                Show this help message\n";
}

} // namespace

int main(int argc, char* argv[]) {
    std::string data_dir = "../Dataset/features/cameras";
    std::string cfg_path = "modules/01_baseline_rule_tree/config/baseline_thresholds.cfg";
    std::string out_dir = "../Dataset/evaluation/01_baseline_rule_tree";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--data" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            cfg_path = argv[++i];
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

    // Original 7 training cameras used in the baseline experiment
    const std::unordered_set<std::string> orig_train_cams = {
        "video-1", "video-5", "video-9", "video-16", "video-17", "video-18", "video-24"
    };
    const auto split = decision::DatasetLoader::splitByCameras(all_samples, orig_train_cams);
    const auto& train_samples = split.first;
    const auto& test_samples = split.second;

    const auto train_cam_list = decision::DatasetLoader::uniqueCameras(train_samples);
    const auto test_cam_list = decision::DatasetLoader::uniqueCameras(test_samples);

    const auto cfg = decision::BaselineConfig::loadFromFile(cfg_path);
    const decision::BaselineRuleTree model(cfg);

    std::cout << "====================================================================\n";
    std::cout << " MODULE 01: BASELINE — 8-BRANCH MANUALLY CALIBRATED RULE TREE\n";
    std::cout << "====================================================================\n";
    std::cout << "Data Directory   : " << data_dir << " (" << file_count << " files | "
              << all_cams.size() << " cameras | " << all_samples.size() << " videos)\n";
    std::cout << "Config File      : " << cfg_path << "\n";
    std::cout << "Training Cameras (" << train_cam_list.size() << " cameras / "
              << train_samples.size() << " videos):\n  "
              << decision::DatasetLoader::joinStrings(train_cam_list, ", ") << "\n";
    std::cout << "Blind Test Cameras (" << test_cam_list.size() << " cameras / "
              << test_samples.size() << " videos):\n  "
              << decision::DatasetLoader::joinStrings(test_cam_list, ", ") << "\n";

    // 1. Original 7 Training Cameras (Why did it initially look so strong?)
    const auto train_m = decision::Evaluator::evaluateModel(model, train_samples);
    decision::Evaluator::printReport(
        std::cout, "1) ORIGINAL 7 TRAINING CAMERAS (TRAIN CSV RESULTS)", train_m, false);

    // 2. Unseen 18 Blind Test Cameras (Why did it fail?)
    const auto test_m = decision::Evaluator::evaluateModel(model, test_samples);
    decision::Evaluator::printReport(
        std::cout, "2) UNSEEN 18 BLIND TEST CAMERAS (TEST CSV RESULTS)", test_m, true);

    // 3. Per-Branch Error Audit (Which 3 branches caused the false alarm spike?)
    const auto audit = model.auditBranches(test_samples);
    decision::BaselineRuleTree::printBranchAudit(std::cout, audit);

    // 4. All 25 Cameras Overall Evaluation
    const auto all_m = decision::Evaluator::evaluateModel(model, all_samples);
    decision::Evaluator::printReport(
        std::cout, "3) ALL 25 CAMERAS OVERALL SUMMARY (321 VIDEOS)", all_m, false);

    // Save results to the module's output directory
    decision::Evaluator::saveSummaryCsv(
        out_dir + "/summary.csv", model.name(), "7k_train", train_m, false);
    decision::Evaluator::saveSummaryCsv(
        out_dir + "/summary.csv", model.name(), "18k_blind_test", test_m, true);
    decision::Evaluator::saveSummaryCsv(
        out_dir + "/summary.csv", model.name(), "25k_all", all_m, true);
    decision::BaselineRuleTree::saveBranchAuditCsv(out_dir + "/branch_audit_18k_test.csv", audit);
    decision::Evaluator::savePredictionsCsv(out_dir + "/train_predictions.csv", train_m);
    decision::Evaluator::savePredictionsCsv(out_dir + "/test_predictions.csv", test_m);

    // Write to shared benchmark table (Dataset/evaluation/benchmark_summary.csv) and all-stages CSV
    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/benchmark_summary.csv", model.name(), "18k_blind_test", test_m, false);
    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/all_stages_details.csv", model.name(), "stage01_18k_blind_test", test_m, false);

    std::cout << "\n[SAVED] Module 01 outputs written:\n"
              << "  - " << out_dir << "/summary.csv\n"
              << "  - " << out_dir << "/train_predictions.csv  (91 training videos)\n"
              << "  - " << out_dir << "/test_predictions.csv   (230 blind test videos)\n"
              << "  - " << out_dir << "/branch_audit_18k_test.csv\n"
              << "  - ../Dataset/evaluation/benchmark_summary.csv\n"
              << "  - ../Dataset/evaluation/all_stages_details.csv\n";
    return 0;
}
