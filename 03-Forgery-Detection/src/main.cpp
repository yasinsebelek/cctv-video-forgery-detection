#include "core/csv_writer.h"
#include "core/dataset_scanner.h"
#include "core/pipeline.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char* kDefaultCamerasDir = "../Dataset/features/cameras";
constexpr const char* kDefaultMasterCsv = "../Dataset/features/all_features.csv";

void printUsage(const char* prog) {
    std::cout
        << "Kullanim (7 Modullu Adli Bilisim Ozellik Cikarma Motoru - 133 Ozellik):\n"
        << "  1) Tek Video Ozellik Cikarimi:\n"
        << "     " << prog << " <video.mp4> [--out <dosya.csv>] [--append]\n\n"
        << "  2) Toplu Veri Seti CSV Cikarma (Varsayilan: Dataset/features/cameras/<video>.csv + Dataset/features/all_features.csv):\n"
        << "     " << prog << " --split <train|test|all> [secenekler]\n"
        << "       --dataset <dizin>       Veri seti kok dizini (varsayilan: config/dataset.cfg)\n"
        << "       --config <dosya>        Yapilandirma dosyasi (varsayilan: config/dataset.cfg)\n"
        << "       --group <ad>            Sadece tek bir video grubunu isle (ornek: video-26)\n"
        << "       --cameras-dir <dizin>   Kamera bazli CSV klasoru (varsayilan: ../Dataset/features/cameras)\n"
        << "       --master-csv <dosya>    Birlesik ana CSV yolu (varsayilan: ../Dataset/features/all_features.csv)\n"
        << "       --out <dosya.csv>       Opsiyonel: tek ozel bir CSV dosyasina yaz (kamera klasoru yerine)\n"
        << "       --append                --out ile mevcut CSV dosyasinin sonuna ekle\n"
        << "       --merge-only            Video islemeden mevcut kamera CSV'lerini all_features.csv'de birlestir\n"
        << "       --threads <N>           Paralel isci thread sayisi (varsayilan: 4)\n"
        << "       --limit <N>             Hizli deneme icin en fazla N video isle (0 = hepsi)\n";
}

int runSingleVideoMode(int argc, char* argv[]) {
    const std::string video_path = argv[1];
    std::string out_csv;
    bool append_mode = false;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--out") {
            if (i + 1 >= argc) throw std::runtime_error("Eksik parametre degeri: --out");
            out_csv = argv[++i];
        } else if (arg == "--append") {
            append_mode = true;
        } else {
            throw std::runtime_error("Bilinmeyen parametre (tek video modu): " + arg);
        }
    }

    const auto result = forgery::AnalysisPipeline::analyzeVideo(video_path, true);
    if (!result.ok) {
        throw std::runtime_error(result.error_msg);
    }

    if (!out_csv.empty()) {
        const auto entry = forgery::DatasetScanner::inferFromPath(video_path);
        forgery::CsvWriter::writeSingle(out_csv, append_mode, entry, result);
        std::cout << "\nCSV Kaydedildi         : " << out_csv << "\n";
    }
    return 0;
}

int runBatchMode(int argc, char* argv[]) {
    std::string config_path = "config/dataset.cfg";
    std::string dataset_root;
    std::string split_str = "all";
    std::string group_filter;
    std::string cameras_dir = kDefaultCamerasDir;
    std::string master_csv = kDefaultMasterCsv;
    std::string custom_out_csv;
    bool append_mode = false;
    bool merge_only = false;
    int num_threads = 4;
    int limit_videos = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto nextVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Eksik parametre degeri: " + flag);
            }
            return argv[++i];
        };

        if (arg == "--dataset") {
            dataset_root = nextVal(arg);
        } else if (arg == "--config") {
            config_path = nextVal(arg);
        } else if (arg == "--split") {
            split_str = nextVal(arg);
        } else if (arg == "--group") {
            group_filter = nextVal(arg);
        } else if (arg == "--cameras-dir") {
            cameras_dir = nextVal(arg);
        } else if (arg == "--master-csv") {
            master_csv = nextVal(arg);
        } else if (arg == "--append") {
            append_mode = true;
        } else if (arg == "--merge-only") {
            merge_only = true;
        } else if (arg == "--out") {
            custom_out_csv = nextVal(arg);
        } else if (arg == "--threads") {
            num_threads = std::max(1, std::stoi(nextVal(arg)));
        } else if (arg == "--limit") {
            limit_videos = std::max(0, std::stoi(nextVal(arg)));
        } else {
            throw std::runtime_error("Bilinmeyen parametre: " + arg);
        }
    }

    if (merge_only) {
        const size_t merged = forgery::CsvWriter::mergeCameraCsvs(cameras_dir, master_csv);
        std::cout << "=== Birlesik Ana CSV Guncellendi ===\n";
        std::cout << "Kamera Klasoru : " << cameras_dir << "\n";
        std::cout << "Ana CSV        : " << master_csv << " (" << merged << " satir)\n";
        return 0;
    }

    if (dataset_root.empty()) {
        dataset_root = forgery::DatasetScanner::loadDatasetRootFromConfig(config_path);
    }

    forgery::DatasetSplit split = forgery::DatasetSplit::All;
    if (!group_filter.empty()) {
        split = forgery::DatasetSplit::All;
    } else if (split_str == "train") {
        split = forgery::DatasetSplit::Train;
    } else if (split_str == "test") {
        split = forgery::DatasetSplit::Test;
    } else if (split_str == "all") {
        split = forgery::DatasetSplit::All;
    } else {
        throw std::runtime_error("Gecersiz --split degeri (train|test|all): " + split_str);
    }

    std::vector<std::string> selected_groups;
    auto entries = forgery::DatasetScanner::scan(dataset_root, split, &selected_groups);

    if (!group_filter.empty()) {
        std::vector<forgery::DatasetEntry> filtered;
        for (auto& e : entries) {
            if (e.video_group == group_filter) {
                filtered.push_back(std::move(e));
            }
        }
        entries = std::move(filtered);
        selected_groups = {group_filter};
        split_str = "group:" + group_filter;
    }

    if (limit_videos > 0 && static_cast<int>(entries.size()) > limit_videos) {
        entries.resize(static_cast<size_t>(limit_videos));
    }
    if (entries.empty()) {
        throw std::runtime_error("Islenecek .mp4 video bulunamadi");
    }

    std::cout << "=== Toplu Ozellik Cikarma (Batch CSV) ===\n";
    std::cout << "Veri Seti Koku : " << dataset_root << "\n";
    std::cout << "Bolum (Split)  : " << split_str << " (";
    for (size_t i = 0; i < selected_groups.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << selected_groups[i];
    }
    std::cout << ")\n";
    std::cout << "Video Sayisi   : " << entries.size() << "\n";
    std::cout << "Paralel Thread : " << num_threads << "\n";
    if (!custom_out_csv.empty()) {
        std::cout << "Cikti CSV      : " << custom_out_csv << "\n\n";
    } else {
        std::cout << "Kamera CSV'ler : " << cameras_dir << "/<video>.csv\n";
        std::cout << "Birlesik CSV   : " << master_csv << "\n\n";
    }

    const auto batch_start = std::chrono::steady_clock::now();
    const auto results = forgery::AnalysisPipeline::analyzeBatch(entries, num_threads);

    size_t ok_count = 0;
    size_t master_rows = 0;
    if (!custom_out_csv.empty()) {
        ok_count = forgery::CsvWriter::writeBatch(custom_out_csv, append_mode, entries, results);
    } else {
        ok_count = forgery::CsvWriter::writePerCamera(cameras_dir, entries, results);
        master_rows = forgery::CsvWriter::mergeCameraCsvs(cameras_dir, master_csv);
    }
    const auto batch_end = std::chrono::steady_clock::now();

    const double total_sec = std::chrono::duration<double>(batch_end - batch_start).count();
    std::cout << "\n=== Tamamlandi ===\n";
    std::cout << "Basarili Video : " << ok_count << "/" << entries.size() << "\n";
    std::cout << "Toplam Sure    : " << std::fixed << std::setprecision(1) << total_sec << " sn\n";
    if (!custom_out_csv.empty()) {
        std::cout << "CSV Kaydedildi : " << custom_out_csv << "\n";
    } else {
        std::cout << "Kamera Klasoru : " << cameras_dir << "\n";
        std::cout << "Birlesik CSV   : " << master_csv << " (" << master_rows << " toplam satir)\n";
    }
    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }

    const std::string first_arg = argv[1];
    if (first_arg == "-h" || first_arg == "--help") {
        printUsage(argv[0]);
        return 0;
    }

    try {
        if (first_arg.rfind("--", 0) != 0) {
            return runSingleVideoMode(argc, argv);
        }
        return runBatchMode(argc, argv);
    } catch (const std::exception& ex) {
        std::cerr << "Hata: " << ex.what() << "\n";
        return 1;
    }
}
