#include "dataset.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

namespace decision {

namespace {

// Quote-aware CSV line splitter
std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char ch = line[i];
        if (ch == '\r') continue;
        if (ch == '"') {
            if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                cur.push_back('"');
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
        } else if (ch == ',' && !in_quotes) {
            fields.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    fields.push_back(cur);
    return fields;
}

std::string makeDedupeKey(const VideoSample& s) {
    return s.video_group + "|" + s.attack_type + "|" + s.subtype + "|" + s.filename;
}

} // namespace

double VideoSample::getFeature(const std::string& name, double fallback) const {
    auto it = features.find(name);
    return (it != features.end()) ? it->second : fallback;
}

int DatasetLoader::extractCameraNumber(const std::string& cam) {
    size_t pos = cam.find_last_of('-');
    if (pos != std::string::npos && pos + 1 < cam.size()) {
        try {
            return std::stoi(cam.substr(pos + 1));
        } catch (...) {
        }
    }
    return 999999;
}

std::string DatasetLoader::joinStrings(const std::vector<std::string>& items,
                                       const std::string& sep) {
    std::ostringstream oss;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) oss << sep;
        oss << items[i];
    }
    return oss.str();
}

std::vector<VideoSample> DatasetLoader::loadCsvFile(const std::string& file_path) {
    std::vector<VideoSample> samples;
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        std::cerr << "[WARN] Failed to open CSV file: " << file_path << "\n";
        return samples;
    }

    std::string header_line;
    if (!std::getline(ifs, header_line)) {
        return samples;
    }
    // Strip UTF-8 BOM if present
    if (header_line.size() >= 3 &&
        static_cast<unsigned char>(header_line[0]) == 0xEF &&
        static_cast<unsigned char>(header_line[1]) == 0xBB &&
        static_cast<unsigned char>(header_line[2]) == 0xBF) {
        header_line.erase(0, 3);
    }

    const std::vector<std::string> headers = splitCsvLine(header_line);
    if (headers.size() < 10) {
        return samples;
    }

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        const std::vector<std::string> cols = splitCsvLine(line);
        if (cols.size() != headers.size()) continue;

        VideoSample sample;
        for (size_t i = 0; i < headers.size(); ++i) {
            const std::string& col = headers[i];
            const std::string& val = cols[i];

            if (col == "video_group") {
                sample.video_group = val;
            } else if (col == "filename") {
                sample.filename = val;
            } else if (col == "label") {
                try {
                    sample.label = std::stoi(val);
                } catch (...) {
                    sample.label = (val == "authentic" || val == "0") ? 0 : 1;
                }
            } else if (col == "attack_type") {
                sample.attack_type = val;
            } else if (col == "subtype") {
                sample.subtype = val;
            } else if (col == "width") {
                try { sample.width = std::stoi(val); } catch (...) {}
            } else if (col == "height") {
                try { sample.height = std::stoi(val); } catch (...) {}
            } else if (col == "fps") {
                try { sample.fps = std::stod(val); } catch (...) {}
            } else if (col == "actual_frames") {
                try { sample.actual_frames = std::stoi(val); } catch (...) {}
            } else {
                try {
                    sample.features[col] = std::stod(val);
                } catch (...) {
                }
            }
        }

        if (!sample.video_group.empty() && !sample.features.empty()) {
            samples.push_back(std::move(sample));
        }
    }

    return samples;
}

std::vector<VideoSample> DatasetLoader::loadDirectory(const std::string& dir_path,
                                                      int* loaded_file_count) {
    std::vector<VideoSample> all_samples;
    if (loaded_file_count) *loaded_file_count = 0;

    if (!fs::exists(dir_path) || !fs::is_directory(dir_path)) {
        std::cerr << "[ERROR] Data directory not found: " << dir_path << "\n";
        return all_samples;
    }

    std::vector<fs::path> csv_files;
    for (const auto& entry : fs::directory_iterator(dir_path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".csv") {
            csv_files.push_back(entry.path());
        }
    }

    std::sort(csv_files.begin(), csv_files.end(), [](const fs::path& a, const fs::path& b) {
        int na = extractCameraNumber(a.stem().string());
        int nb = extractCameraNumber(b.stem().string());
        if (na != nb) return na < nb;
        return a.filename().string() < b.filename().string();
    });

    std::unordered_set<std::string> seen;
    int file_count = 0;
    for (const auto& path : csv_files) {
        auto rows = loadCsvFile(path.string());
        if (!rows.empty()) {
            ++file_count;
            for (auto& s : rows) {
                if (seen.insert(makeDedupeKey(s)).second) {
                    all_samples.push_back(std::move(s));
                }
            }
        }
    }

    if (loaded_file_count) *loaded_file_count = file_count;
    return all_samples;
}

std::vector<std::string> DatasetLoader::uniqueCameras(const std::vector<VideoSample>& samples) {
    std::unordered_set<std::string> set;
    for (const auto& s : samples) {
        set.insert(s.video_group);
    }
    std::vector<std::string> cams(set.begin(), set.end());
    std::sort(cams.begin(), cams.end(), [](const std::string& a, const std::string& b) {
        int na = extractCameraNumber(a);
        int nb = extractCameraNumber(b);
        if (na != nb) return na < nb;
        return a < b;
    });
    return cams;
}

std::pair<std::vector<VideoSample>, std::vector<VideoSample>> DatasetLoader::splitByCameras(
    const std::vector<VideoSample>& all_samples,
    const std::unordered_set<std::string>& train_cameras) {
    std::vector<VideoSample> train_set;
    std::vector<VideoSample> test_set;
    for (const auto& s : all_samples) {
        if (train_cameras.count(s.video_group) > 0) {
            train_set.push_back(s);
        } else {
            test_set.push_back(s);
        }
    }
    return {std::move(train_set), std::move(test_set)};
}

std::vector<std::vector<std::string>> DatasetLoader::makeGroupKFolds(
    const std::vector<std::string>& cameras, int k) {
    if (k < 2) k = 2;
    if (k > static_cast<int>(cameras.size())) k = static_cast<int>(cameras.size());

    std::vector<std::vector<std::string>> folds(static_cast<size_t>(k));
    for (size_t i = 0; i < cameras.size(); ++i) {
        folds[i % static_cast<size_t>(k)].push_back(cameras[i]);
    }
    return folds;
}

std::vector<std::vector<std::string>> DatasetLoader::makeLocoFolds(
    const std::vector<std::string>& cameras) {
    std::vector<std::vector<std::string>> folds;
    folds.reserve(cameras.size());
    for (const auto& cam : cameras) {
        folds.push_back({cam});
    }
    return folds;
}

} // namespace decision
