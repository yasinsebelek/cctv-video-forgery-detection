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
        << "Usage (7-Module Forensic Feature Extraction Engine - 133 Features):\n"
        << "  1) Single Video Feature Extraction:\n"
        << "     " << prog << " <video.mp4> [--out <file.csv>] [--append]\n\n"
        << "  2) Batch Dataset CSV Extraction (Default: Dataset/features/cameras/<video>.csv + Dataset/features/all_features.csv):\n"
        << "     " << prog << " --split <train|test|all> [options]\n"
        << "       --dataset <dir>         Dataset root directory (default: config/dataset.cfg)\n"
        << "       --config <file>         Configuration file (default: config/dataset.cfg)\n"
        << "       --group <name>          Process only a single video group (e.g., video-26)\n"
        << "       --cameras-dir <dir>     Per-camera CSV directory (default: ../Dataset/features/cameras)\n"
        << "       --master-csv <file>     Merged master CSV path (default: ../Dataset/features/all_features.csv)\n"
        << "       --out <file.csv>        Optional: write to a single custom CSV file (instead of cameras dir)\n"
        << "       --append                With --out, append to an existing CSV file\n"
        << "       --merge-only            Merge existing camera CSVs into all_features.csv without processing videos\n"
        << "       --threads <N>           Number of parallel worker threads (default: 4)\n"
        << "       --limit <N>             Process at most N videos for quick testing (0 = all)\n";
}

int runSingleVideoMode(int argc, char* argv[]) {
    const std::string video_path = argv[1];
    std::string out_csv;
    bool append_mode = false;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--out") {
            if (i + 1 >= argc) throw std::runtime_error("Missing parameter value: --out");
            out_csv = argv[++i];
        } else if (arg == "--append") {
            append_mode = true;
        } else {
            throw std::runtime_error("Unknown parameter (single video mode): " + arg);
        }
    }

    const auto result = forgery::AnalysisPipeline::analyzeVideo(video_path, true);
    if (!result.ok) {
        throw std::runtime_error(result.error_msg);
    }

    if (!out_csv.empty()) {
        const auto entry = forgery::DatasetScanner::inferFromPath(video_path);
        forgery::CsvWriter::writeSingle(out_csv, append_mode, entry, result);
        std::cout << "\nCSV Saved              : " << out_csv << "\n";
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
                throw std::runtime_error("Missing parameter value: " + flag);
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
            throw std::runtime_error("Unknown parameter: " + arg);
        }
    }

    if (merge_only) {
        const size_t merged = forgery::CsvWriter::mergeCameraCsvs(cameras_dir, master_csv);
        std::cout << "=== Merged Master CSV Updated ===\n";
        std::cout << "Cameras Dir    : " << cameras_dir << "\n";
        std::cout << "Master CSV     : " << master_csv << " (" << merged << " rows)\n";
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
        throw std::runtime_error("Invalid --split value (train|test|all): " + split_str);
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
        throw std::runtime_error("No .mp4 videos found to process");
    }

    std::cout << "=== Batch Feature Extraction (Batch CSV) ===\n";
    std::cout << "Dataset Root   : " << dataset_root << "\n";
    std::cout << "Split          : " << split_str << " (";
    for (size_t i = 0; i < selected_groups.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << selected_groups[i];
    }
    std::cout << ")\n";
    std::cout << "Video Count    : " << entries.size() << "\n";
    std::cout << "Worker Threads : " << num_threads << "\n";
    if (!custom_out_csv.empty()) {
        std::cout << "Output CSV     : " << custom_out_csv << "\n\n";
    } else {
        std::cout << "Camera CSVs    : " << cameras_dir << "/<video>.csv\n";
        std::cout << "Master CSV     : " << master_csv << "\n\n";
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
    std::cout << "\n=== Completed ===\n";
    std::cout << "Succeeded      : " << ok_count << "/" << entries.size() << "\n";
    std::cout << "Total Time     : " << std::fixed << std::setprecision(1) << total_sec << " s\n";
    if (!custom_out_csv.empty()) {
        std::cout << "CSV Saved      : " << custom_out_csv << "\n";
    } else {
        std::cout << "Cameras Dir    : " << cameras_dir << "\n";
        std::cout << "Master CSV     : " << master_csv << " (" << master_rows << " total rows)\n";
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
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
