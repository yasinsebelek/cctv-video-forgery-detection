#include "core/csv_writer.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <unordered_set>

namespace fs = std::filesystem;

namespace forgery {

namespace {

int extractCameraNumber(const std::string& name) {
    const size_t pos = name.find_last_not_of("0123456789");
    if (pos == std::string::npos) {
        try { return std::stoi(name); } catch (...) { return 999999; }
    }
    if (pos + 1 < name.size()) {
        try { return std::stoi(name.substr(pos + 1)); } catch (...) { return 999999; }
    }
    return 999999;
}

std::string extractDedupeKey(const std::string& csv_line) {
    // First 5 columns: video_group,filename,label,attack_type,subtype
    size_t commas = 0;
    for (size_t i = 0; i < csv_line.size(); ++i) {
        if (csv_line[i] == ',') {
            ++commas;
            if (commas == 5) {
                return csv_line.substr(0, i);
            }
        }
    }
    return csv_line;
}

void writeHeader(std::ostream& os, const std::vector<std::pair<std::string, double>>& features) {
    os << "video_group,filename,label,attack_type,subtype,width,height,fps,actual_frames";
    for (const auto& kv : features) {
        os << "," << kv.first;
    }
    os << "\n";
}

void writeRow(std::ostream& os, const DatasetEntry& e, const VideoRunResult& r) {
    os << e.video_group << ","
       << e.filename << ","
       << e.label << ","
       << e.attack_type << ","
       << e.subtype << ","
       << r.meta.width << ","
       << r.meta.height << ","
       << r.meta.fps << ","
       << r.total_frames;

    for (const auto& kv : r.features) {
        os << "," << kv.second;
    }
    os << "\n";
}

std::ofstream openCsvStream(const std::string& out_csv,
                            bool append_mode,
                            bool& needs_header_out) {
    const fs::path out_path(out_csv);
    if (out_path.has_parent_path()) {
        fs::create_directories(out_path.parent_path());
    }

    const bool has_existing_content =
        append_mode && fs::exists(out_path) && fs::file_size(out_path) > 0;
    needs_header_out = !has_existing_content;

    std::ofstream csv(out_csv, append_mode ? (std::ios::out | std::ios::app) : std::ios::out);
    if (!csv.is_open()) {
        throw std::runtime_error("Failed to write CSV file: " + out_csv);
    }
    csv << std::fixed << std::setprecision(6);
    return csv;
}

} // namespace

void CsvWriter::writeSingle(const std::string& out_csv,
                            bool append_mode,
                            const DatasetEntry& entry,
                            const VideoRunResult& result) {
    if (!result.ok) {
        throw std::runtime_error("Cannot write failed analysis result to CSV: " + result.error_msg);
    }

    bool needs_header = true;
    std::ofstream csv = openCsvStream(out_csv, append_mode, needs_header);
    if (needs_header) {
        writeHeader(csv, result.features);
    }
    writeRow(csv, entry, result);
}

size_t CsvWriter::writeBatch(const std::string& out_csv,
                             bool append_mode,
                             const std::vector<DatasetEntry>& entries,
                             const std::vector<VideoRunResult>& results) {
    if (entries.size() != results.size()) {
        throw std::runtime_error("Input and result counts mismatch during CSV export");
    }

    size_t first_ok = results.size();
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].ok) {
            first_ok = i;
            break;
        }
    }
    if (first_ok == results.size()) {
        throw std::runtime_error("No video was processed successfully; CSV could not be created");
    }

    bool needs_header = true;
    std::ofstream csv = openCsvStream(out_csv, append_mode, needs_header);
    if (needs_header) {
        writeHeader(csv, results[first_ok].features);
    }

    size_t written = 0;
    for (size_t i = 0; i < results.size(); ++i) {
        if (!results[i].ok) {
            continue;
        }
        writeRow(csv, entries[i], results[i]);
        ++written;
    }
    return written;
}

size_t CsvWriter::writePerCamera(const std::string& cameras_dir,
                                 const std::vector<DatasetEntry>& entries,
                                 const std::vector<VideoRunResult>& results) {
    if (entries.size() != results.size()) {
        throw std::runtime_error("Input and result counts mismatch during CSV export");
    }

    fs::create_directories(cameras_dir);

    std::map<std::string, std::vector<size_t>> grouped;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (results[i].ok) {
            grouped[entries[i].video_group].push_back(i);
        }
    }
    if (grouped.empty()) {
        throw std::runtime_error("No video was processed successfully; camera CSV could not be created");
    }

    size_t total_written = 0;
    for (const auto& kv : grouped) {
        const std::string& group = kv.first;
        const auto& idxs = kv.second;
        const fs::path cam_csv = fs::path(cameras_dir) / (group + ".csv");

        bool needs_header = true;
        std::ofstream csv = openCsvStream(cam_csv.string(), false, needs_header);
        writeHeader(csv, results[idxs.front()].features);
        for (size_t idx : idxs) {
            writeRow(csv, entries[idx], results[idx]);
            ++total_written;
        }
    }
    return total_written;
}

size_t CsvWriter::mergeCameraCsvs(const std::string& cameras_dir,
                                  const std::string& master_csv) {
    if (!fs::exists(cameras_dir) || !fs::is_directory(cameras_dir)) {
        throw std::runtime_error("Camera CSV directory not found: " + cameras_dir);
    }

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(cameras_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".csv") {
            files.push_back(entry.path());
        }
    }

    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        const int na = extractCameraNumber(a.stem().string());
        const int nb = extractCameraNumber(b.stem().string());
        if (na != nb) return na < nb;
        return a.filename().string() < b.filename().string();
    });

    const fs::path master_path(master_csv);
    if (master_path.has_parent_path()) {
        fs::create_directories(master_path.parent_path());
    }

    std::ofstream out(master_csv, std::ios::out);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to write merged master CSV: " + master_csv);
    }

    bool header_written = false;
    std::unordered_set<std::string> seen_keys;
    size_t total_rows = 0;

    for (const auto& file_path : files) {
        std::ifstream in(file_path);
        if (!in.is_open()) {
            continue;
        }

        std::string header;
        if (!std::getline(in, header)) {
            continue;
        }
        if (!header.empty() && header.back() == '\r') {
            header.pop_back();
        }
        if (!header_written) {
            out << header << "\n";
            header_written = true;
        }

        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }
            const std::string key = extractDedupeKey(line);
            if (seen_keys.insert(key).second) {
                out << line << "\n";
                ++total_rows;
            }
        }
    }

    return total_rows;
}

} // namespace forgery
