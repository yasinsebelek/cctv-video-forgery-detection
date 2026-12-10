#include "baseline_rule_tree.h"
#include "dataset.h"
#include "metrics.h"

#include <iostream>
#include <string>
#include <unordered_set>

namespace {

void printUsage(const char* prog) {
    std::cout << "Kullanim: " << prog << " [secenekler]\n"
              << "  --data <klasor>       Kamera CSV klasoru (varsayilan: ../Dataset/features/cameras)\n"
              << "  --config <dosya>      Esik dosyasi (varsayilan: modules/01_baseline_rule_tree/config/baseline_thresholds.cfg)\n"
              << "  --out-dir <klasor>    Sonuc klasoru (varsayilan: ../Dataset/evaluation/01_baseline_rule_tree)\n"
              << "  --help                Bu yardim mesajini gosterir\n";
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
            std::cerr << "[HATA] Bilinmeyen parametre: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    int file_count = 0;
    const auto all_samples = decision::DatasetLoader::loadDirectory(data_dir, &file_count);
    if (all_samples.empty()) {
        std::cerr << "[HATA] CSV verisi yuklenemedi: " << data_dir << "\n";
        return 1;
    }
    const auto all_cams = decision::DatasetLoader::uniqueCameras(all_samples);

    // Ilk deneyde kullanilan orijinal 7 egitim kamerasi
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
    std::cout << " MODUL 01: ILK DENEY — 8 DALLI ELLE KALIBRE KARAR AGACI (BASELINE)\n";
    std::cout << "====================================================================\n";
    std::cout << "Veri Klasoru     : " << data_dir << " (" << file_count << " dosya | "
              << all_cams.size() << " kamera | " << all_samples.size() << " video)\n";
    std::cout << "Esik Dosyasi     : " << cfg_path << "\n";
    std::cout << "Egitim Kameralari (" << train_cam_list.size() << " kamera / "
              << train_samples.size() << " video):\n  "
              << decision::DatasetLoader::joinStrings(train_cam_list, ", ") << "\n";
    std::cout << "Kor Test Kameralari (" << test_cam_list.size() << " kamera / "
              << test_samples.size() << " video):\n  "
              << decision::DatasetLoader::joinStrings(test_cam_list, ", ") << "\n";

    // 1. Orijinal 7 Egitim Kamerasi (Neden basta cok iyi gorundu?)
    const auto train_m = decision::Evaluator::evaluateModel(model, train_samples);
    decision::Evaluator::printReport(
        std::cout, "1) ORIJINAL 7 EGITIM KAMERASI (EGITIM CSV SONUCLARI)", train_m, false);

    // 2. Hic Gorulmemis 18 Kor Test Kamerasi (Neden patladi?)
    const auto test_m = decision::Evaluator::evaluateModel(model, test_samples);
    decision::Evaluator::printReport(
        std::cout, "2) HIC GORULMEMIS 18 KOR TEST KAMERASI (TEST CSV SONUCLARI)", test_m, true);

    // 3. Dal Bazli Hata Otopsisi (Hangi 3 dal yanlis alarm patlatti?)
    const auto audit = model.auditBranches(test_samples);
    decision::BaselineRuleTree::printBranchAudit(std::cout, audit);

    // 4. Tum 25 Kamera Toplu Degerlendirme
    const auto all_m = decision::Evaluator::evaluateModel(model, all_samples);
    decision::Evaluator::printReport(
        std::cout, "3) TUM 25 KAMERA GENEL OZET (321 VIDEO)", all_m, false);

    // Sonuclari modulun kendi results/01_baseline_rule_tree klasorune kaydet
    decision::Evaluator::saveSummaryCsv(
        out_dir + "/summary.csv", model.name(), "7k_train", train_m, false);
    decision::Evaluator::saveSummaryCsv(
        out_dir + "/summary.csv", model.name(), "18k_blind_test", test_m, true);
    decision::Evaluator::saveSummaryCsv(
        out_dir + "/summary.csv", model.name(), "25k_all", all_m, true);
    decision::BaselineRuleTree::saveBranchAuditCsv(out_dir + "/branch_audit_18k_test.csv", audit);
    decision::Evaluator::savePredictionsCsv(out_dir + "/train_predictions.csv", train_m);
    decision::Evaluator::savePredictionsCsv(out_dir + "/test_predictions.csv", test_m);

    // Ortak karsilastirma tablosuna (Dataset/evaluation/benchmark_summary.csv) ve tum asamalar CSV'sine yaz
    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/benchmark_summary.csv", model.name(), "18k_blind_test", test_m, false);
    decision::Evaluator::saveSummaryCsv(
        "../Dataset/evaluation/all_stages_details.csv", model.name(), "stage01_18k_blind_test", test_m, false);

    std::cout << "\n[KAYIT TAMAM] Modul 01 ciktilari kaydedildi:\n"
              << "  - " << out_dir << "/summary.csv\n"
              << "  - " << out_dir << "/train_predictions.csv  (91 egitim videosu)\n"
              << "  - " << out_dir << "/test_predictions.csv   (230 kor test videosu)\n"
              << "  - " << out_dir << "/branch_audit_18k_test.csv\n"
              << "  - ../Dataset/evaluation/benchmark_summary.csv\n"
              << "  - ../Dataset/evaluation/all_stages_details.csv\n";
    return 0;
}
