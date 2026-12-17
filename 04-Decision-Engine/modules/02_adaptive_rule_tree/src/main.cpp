#include "adaptive_rule_tree.h"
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
              << "  --out-dir <dir>       Output directory (default: ../Dataset/evaluation/02_adaptive_rule_tree)\n"
              << "  --fixed-margin        Use fixed margin instead of adaptive sqrt(20/N)\n"
              << "  --help                Show this help message\n";
}

} // namespace

int main(int argc, char* argv[]) {
    std::string data_dir = "../Dataset/features/cameras";
    std::string out_dir = "../Dataset/evaluation/02_adaptive_rule_tree";
    bool adaptive_margin = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--data" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (arg == "--out-dir" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--fixed-margin") {
            adaptive_margin = false;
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

    std::cout << "====================================================================\n";
    std::cout << " MODULE 02: IMPROVED 8-BRANCH RULE TREE & PROGRESSIVE DATA SCALING\n";
    std::cout << "====================================================================\n";
    std::cout << "Data Dir     : " << data_dir << " (" << file_count << " files | "
              << all_cams.size() << " cameras | " << all_samples.size() << " videos)\n";
    std::cout << "Margin Mode  : "
              << (adaptive_margin ? "Sample-Adaptive sqrt(20/N)" : "Fixed Margin") << "\n";
    std::cout << "Description  : The 3 fragile branches causing false alarms in Module 01 were\n"
              << "               removed; training cameras were scaled one by one from 7 to 13,\n"
              << "               recomputing thresholds and re-evaluating blind tests at each step.\n";

    // Initial 7 training cameras + cameras added step by step (7 -> 8 -> 9 -> 10 -> 11 -> 12 -> 13)
    const std::vector<std::string> base_7 = {
        "video-1", "video-5", "video-9", "video-16", "video-17", "video-18", "video-24"
    };
    const std::vector<std::string> progressive_additions = {
        "video-2", "video-25", "video-19", "video-11", "video-20", "video-10"
    };

    fs::create_directories(out_dir + "/steps");
    std::ofstream lc_csv(out_dir + "/learning_curve.csv");
    lc_csv << "step,added_camera,train_cams,train_videos,test_cams,test_videos,margin_scale,"
           << "train_spec,train_rec,train_bal_acc,"
           << "test_tn,test_fp,test_tp,test_fn,test_spec,test_rec,test_bal_acc,test_prec,test_f1,"
           << "test_ff_rec,test_tl_rec,test_rf_rec,fp_cameras,train_camera_list,test_camera_list\n";

    std::unordered_set<std::string> cur_train_cams(base_7.begin(), base_7.end());

    // Store per-step results for the summary table
    struct StepRow {
        int step_num;
        std::string added;
        int n_tr_cams, n_tr_vids, n_te_cams, n_te_vids;
        decision::EvalMetrics tr_m;
        decision::EvalMetrics te_m;
        decision::AdaptiveTreeConfig cfg;
    };
    std::vector<StepRow> history;

    for (size_t step = 0; step <= progressive_additions.size(); ++step) {
        std::string added = (step == 0) ? "base(7c)" : ("+" + progressive_additions[step - 1]);
        if (step > 0) {
            cur_train_cams.insert(progressive_additions[step - 1]);
        }

        const auto sp = decision::DatasetLoader::splitByCameras(all_samples, cur_train_cams);
        const auto& tr = sp.first;
        const auto& te = sp.second;
        const auto tr_cam_list = decision::DatasetLoader::uniqueCameras(tr);
        const auto te_cam_list = decision::DatasetLoader::uniqueCameras(te);
        const int n_tr_cams = static_cast<int>(tr_cam_list.size());
        const int n_te_cams = static_cast<int>(te_cam_list.size());

        // Recompute thresholds from scratch and re-evaluate at each increment
        decision::AdaptiveRuleTree model(adaptive_margin);
        model.fit(tr);

        const auto tr_m = decision::Evaluator::evaluateModel(model, tr);
        const auto te_m = decision::Evaluator::evaluateModel(model, te);

        std::string step_tag = "step_0" + std::to_string(step + 1) + "_" + std::to_string(n_tr_cams) + "k";
        model.config().saveToFile(out_dir + "/steps/" + step_tag + "_thresholds.cfg");
        decision::Evaluator::savePredictionsCsv(out_dir + "/steps/" + step_tag + "_train_predictions.csv", tr_m);
        decision::Evaluator::savePredictionsCsv(out_dir + "/steps/" + step_tag + "_test_predictions.csv", te_m);

        std::cout << "\n--------------------------------------------------------------------\n";
        std::cout << " STEP #" << (step + 1) << " [" << added << "] | Train: "
                  << n_tr_cams << " cameras (" << tr.size() << " videos) -> Blind Test: "
                  << n_te_cams << " cameras (" << te.size() << " videos)\n";
        std::cout << "--------------------------------------------------------------------\n";
        decision::AdaptiveRuleTree::printConfig(std::cout, model.config());
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  Train Summary  : Spec=" << tr_m.specificity << "% (" << tr_m.tn << "/" << (tr_m.tn + tr_m.fp)
                  << ") | Rec=" << tr_m.recall << "% | BalAcc=" << tr_m.balanced_accuracy << "%\n";
        std::cout << "  Blind Test     : Spec=" << te_m.specificity << "% (" << te_m.tn << "/" << (te_m.tn + te_m.fp)
                  << ") | Rec=" << te_m.recall << "% | BalAcc=" << te_m.balanced_accuracy
                  << "% | Prec=" << te_m.precision << "% | F1=" << te_m.f1_score << "%\n";
        std::cout << std::setprecision(1);
        std::cout << "  Per-Attack Rec : FF=" << te_m.ffRecall()
                  << "% | TL=" << te_m.tlRecall()
                  << "% | RF=" << te_m.rfRecall() << "%\n";
        if (!te_m.fp_details.empty()) {
            std::cout << "  False Alarms (FP - " << te_m.fp_details.size() << "):\n";
            for (const auto& d : te_m.fp_details) {
                std::cout << "    - " << d << "\n";
            }
        } else {
            std::cout << "  False Alarms   : None (0 FP — 100% Specificity!)\n";
        }

        std::string fp_list = decision::DatasetLoader::joinStrings(te_m.fp_cameras, ";");
        lc_csv << (step + 1) << "," << added << ","
               << n_tr_cams << "," << tr.size() << "," << n_te_cams << "," << te.size() << ","
               << std::fixed << std::setprecision(4) << model.config().margin_scale << ","
               << std::setprecision(2)
               << tr_m.specificity << "," << tr_m.recall << "," << tr_m.balanced_accuracy << ","
               << te_m.tn << "," << te_m.fp << "," << te_m.tp << "," << te_m.fn << ","
               << te_m.specificity << "," << te_m.recall << "," << te_m.balanced_accuracy << ","
               << te_m.precision << "," << te_m.f1_score << ","
               << te_m.ffRecall() << "," << te_m.tlRecall() << "," << te_m.rfRecall() << ",\""
               << fp_list << "\",\""
               << decision::DatasetLoader::joinStrings(tr_cam_list, ";") << "\",\""
               << decision::DatasetLoader::joinStrings(te_cam_list, ";") << "\"\n";

        history.push_back({static_cast<int>(step + 1), added, n_tr_cams,
                           static_cast<int>(tr.size()), n_te_cams, static_cast<int>(te.size()),
                           tr_m, te_m, model.config()});
    }
    lc_csv.close();

    // Aggregate comparison table across all steps
    std::cout << "\n====================================================================\n";
    std::cout << " PROGRESSIVE DATA SCALING SUMMARY TABLE (STEP #1 -> STEP #7)\n";
    std::cout << "====================================================================\n";
    std::cout << std::left
              << std::setw(6) << "Step"
              << std::setw(11) << "Added"
              << std::setw(11) << "Train"
              << std::setw(11) << "BlindTest"
              << std::setw(17) << "Test_Spec"
              << std::setw(10) << "Test_Rec"
              << std::setw(10) << "Test_BA"
              << std::setw(10) << "Test_F1"
              << "FP Cameras\n";
    std::cout << std::string(106, '-') << "\n";

    for (const auto& h : history) {
        std::ostringstream sp_oss, rec_oss, ba_oss, f1_oss;
        sp_oss << std::fixed << std::setprecision(2) << h.te_m.specificity << "%"
               << " (" << h.te_m.tn << "/" << (h.te_m.tn + h.te_m.fp) << ")";
        rec_oss << std::fixed << std::setprecision(2) << h.te_m.recall << "%";
        ba_oss << std::fixed << std::setprecision(2) << h.te_m.balanced_accuracy << "%";
        f1_oss << std::fixed << std::setprecision(2) << h.te_m.f1_score << "%";
        std::string fp_list = decision::DatasetLoader::joinStrings(h.te_m.fp_cameras, ";");

        std::cout << std::left
                  << std::setw(6) << ("#" + std::to_string(h.step_num))
                  << std::setw(11) << h.added
                  << std::setw(11) << (std::to_string(h.n_tr_cams) + "c/" + std::to_string(h.n_tr_vids) + "v")
                  << std::setw(11) << (std::to_string(h.n_te_cams) + "c/" + std::to_string(h.n_te_vids) + "v")
                  << std::setw(17) << sp_oss.str()
                  << std::setw(10) << rec_oss.str()
                  << std::setw(10) << ba_oss.str()
                  << std::setw(10) << f1_oss.str()
                  << (fp_list.empty() ? "None (0 FP)" : fp_list) << "\n";
    }

    // Save results to module summary.csv and shared benchmark_summary.csv
    const auto& first_step = history.front();
    const auto& last_step = history.back();

    decision::Evaluator::saveSummaryCsv(
        out_dir + "/summary.csv", "02_adaptive_rule_tree", "step01_7k_to_18k", first_step.te_m, false);
    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/all_stages_details.csv", "02_adaptive_rule_tree", "step01_7k_to_18k_base", first_step.te_m, true);

    for (size_t i = 1; i < history.size(); ++i) {
        std::string proto = "step0" + std::to_string(history[i].step_num) + "_" +
                            std::to_string(history[i].n_tr_cams) + "k_to_" +
                            std::to_string(history[i].n_te_cams) + "k";
        decision::Evaluator::saveSummaryCsv(
            out_dir + "/summary.csv", "02_adaptive_rule_tree", proto, history[i].te_m, true);
        decision::Evaluator::saveSummaryCsv(
            "../Dataset/evaluation/all_stages_details.csv", "02_adaptive_rule_tree",
            proto + "_" + history[i].added, history[i].te_m, true);
    }

    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/benchmark_summary.csv", "02_adaptive_rule_tree", "step01_7k_to_18k", first_step.te_m, true);
    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/benchmark_summary.csv", "02_adaptive_rule_tree", "step07_13k_to_12k", last_step.te_m, true);

    std::cout << "\n[SAVED] Module 02 outputs written:\n"
              << "  - " << out_dir << "/learning_curve.csv\n"
              << "  - " << out_dir << "/steps/step_01..07_{thresholds.cfg, train_predictions.csv, test_predictions.csv}\n"
              << "  - " << out_dir << "/summary.csv (all 7 steps)\n"
              << "  - ../Dataset/evaluation/benchmark_summary.csv\n"
              << "  - ../Dataset/evaluation/all_stages_details.csv (all 7 steps appended)\n";
    return 0;
}
