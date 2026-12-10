#include "core/dataset_scanner.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;

namespace forgery {

namespace {

std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

// "video-12" gibi klasor adindan 12 sayisini cikarir (dogal sayisal siralama icin)
int parseGroupNumber(const std::string& group_name) {
    size_t pos = group_name.find_last_not_of("0123456789");
    if (pos == std::string::npos) {
        return std::stoi(group_name);
    }
    if (pos + 1 < group_name.size()) {
        return std::stoi(group_name.substr(pos + 1));
    }
    return -1;
}

// Dosya adindan alt saldiri tipini (subtype) cikarir:
// Ornek: "video-1_freeze_partial_noisy.mp4" -> "partial_noisy"
std::string parseSubtype(const std::string& filename_stem, const std::string& attack_type) {
    if (attack_type == "authentic") {
        return "authentic";
    }

    // Bilinen anahtar kelimelerden sonrasini temiz alt-tip olarak al
    const std::vector<std::string> markers = {"_freeze_", "_region_", "_loop_"};
    for (const auto& marker : markers) {
        const size_t idx = filename_stem.find(marker);
        if (idx != std::string::npos) {
            return filename_stem.substr(idx + marker.size());
        }
    }
    return filename_stem;
}

} // namespace

std::string DatasetScanner::loadDatasetRootFromConfig(const std::string& config_path) {
    std::ifstream in(config_path);
    if (!in.is_open()) {
        throw std::runtime_error("Yapilandirma dosyasi acilamadi: " + config_path);
    }

    std::string line;
    while (std::getline(in, line)) {
        const std::string cleaned = trim(line);
        if (cleaned.empty() || cleaned[0] == '#') {
            continue;
        }
        const size_t eq = cleaned.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string key = trim(cleaned.substr(0, eq));
        const std::string val = trim(cleaned.substr(eq + 1));
        if (key == "dataset_root" && !val.empty()) {
            return val;
        }
    }

    throw std::runtime_error("dataset_root anahtari bulunamadi: " + config_path);
}

std::vector<DatasetEntry> DatasetScanner::scan(const std::string& dataset_root,
                                               DatasetSplit split,
                                               std::vector<std::string>* selected_groups_out) {
    const fs::path root_path(dataset_root);
    if (!fs::exists(root_path) || !fs::is_directory(root_path)) {
        throw std::runtime_error("Veri seti kok dizini bulunamadi: " + dataset_root);
    }

    // 1. Kok dizindeki tum "video-X" klasorlerini bul ve sayisal sirala (video-1 .. video-14)
    struct GroupDir {
        std::string name;
        int number = 0;
        fs::path videos_dir;
    };

    std::vector<GroupDir> groups;
    for (const auto& dir_entry : fs::directory_iterator(root_path)) {
        if (!dir_entry.is_directory()) {
            continue;
        }
        const std::string g_name = dir_entry.path().filename().string();
        const fs::path videos_path = dir_entry.path() / "videos";
        if (!fs::exists(videos_path) || !fs::is_directory(videos_path)) {
            continue;
        }
        groups.push_back({g_name, parseGroupNumber(g_name), videos_path});
    }

    if (groups.empty()) {
        throw std::runtime_error("Gecerli video-X/videos klasoru bulunamadi: " + dataset_root);
    }

    std::sort(groups.begin(), groups.end(), [](const GroupDir& a, const GroupDir& b) {
        if (a.number != b.number) {
            return a.number < b.number;
        }
        return a.name < b.name;
    });

    // 2. Sifir veri sizintisi (zero data leakage) icin video grubu bazli %50 / %50 bolme
    const size_t total_groups = groups.size();
    const size_t half = total_groups / 2;

    size_t start_idx = 0;
    size_t end_idx = total_groups;
    if (split == DatasetSplit::Train) {
        start_idx = 0;
        end_idx = (half > 0) ? half : total_groups;
    } else if (split == DatasetSplit::Test) {
        start_idx = half;
        end_idx = total_groups;
    }

    if (selected_groups_out) {
        selected_groups_out->clear();
    }

    // 3. Secilen gruplarin altindaki tum kategori klasorlerini ve .mp4 dosyalarini topla
    std::vector<DatasetEntry> entries;
    for (size_t gi = start_idx; gi < end_idx; ++gi) {
        const auto& grp = groups[gi];
        if (selected_groups_out) {
            selected_groups_out->push_back(grp.name);
        }

        std::vector<fs::path> category_dirs;
        for (const auto& cat_entry : fs::directory_iterator(grp.videos_dir)) {
            if (cat_entry.is_directory()) {
                category_dirs.push_back(cat_entry.path());
            }
        }
        std::sort(category_dirs.begin(), category_dirs.end());

        for (const auto& cat_path : category_dirs) {
            const std::string attack_type = cat_path.filename().string();
            const int label = (attack_type == "authentic") ? 0 : 1;

            std::vector<fs::path> mp4_files;
            for (const auto& f_entry : fs::directory_iterator(cat_path)) {
                if (!f_entry.is_regular_file()) {
                    continue;
                }
                std::string ext = f_entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (ext == ".mp4") {
                    mp4_files.push_back(f_entry.path());
                }
            }
            std::sort(mp4_files.begin(), mp4_files.end());

            for (const auto& mp4_path : mp4_files) {
                DatasetEntry item;
                item.video_group = grp.name;
                item.group_number = grp.number;
                item.filepath = mp4_path.string();
                item.filename = mp4_path.filename().string();
                item.label = label;
                item.attack_type = attack_type;
                item.subtype = parseSubtype(mp4_path.stem().string(), attack_type);
                entries.push_back(std::move(item));
            }
        }
    }

    return entries;
}

DatasetEntry DatasetScanner::inferFromPath(const std::string& video_path) {
    const fs::path p(video_path);

    DatasetEntry e;
    e.filepath = video_path;
    e.filename = p.filename().string();
    e.video_group = "single";
    e.attack_type = "unknown";
    e.subtype = "unknown";
    e.label = -1;

    // Beklenen veri seti yolu: .../video-X/videos/<attack_type>/<filename>.mp4
    if (p.has_parent_path()) {
        const fs::path cat_dir = p.parent_path();
        const std::string cat_name = cat_dir.filename().string();
        if (cat_name == "authentic" || cat_name == "frame_freezing" ||
            cat_name == "region_freezing" || cat_name == "temporal_looping") {
            e.attack_type = cat_name;
            e.label = (cat_name == "authentic") ? 0 : 1;
            e.subtype = parseSubtype(p.stem().string(), cat_name);

            if (cat_dir.has_parent_path() && cat_dir.parent_path().has_parent_path()) {
                e.video_group = cat_dir.parent_path().parent_path().filename().string();
                e.group_number = parseGroupNumber(e.video_group);
            }
        }
    }

    return e;
}

} // namespace forgery
