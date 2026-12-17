#pragma once

#include "core/dataset_scanner.h"
#include "core/pipeline.h"

#include <cstddef>
#include <string>
#include <vector>

namespace forgery {

// Utility class that writes analysis results to disk in a unified standard CSV format
class CsvWriter {
public:
    // Writes features of a single video to CSV (appends to end if append_mode = true)
    static void writeSingle(const std::string& out_csv,
                            bool append_mode,
                            const DatasetEntry& entry,
                            const VideoRunResult& result);

    // Writes batch analysis results in deterministic order to a single CSV; returns number of successful rows
    static size_t writeBatch(const std::string& out_csv,
                             bool append_mode,
                             const std::vector<DatasetEntry>& entries,
                             const std::vector<VideoRunResult>& results);

    // Writes each video group (video-1, video-2, ...) to its own CSV file (<cameras_dir>/<group>.csv)
    static size_t writePerCamera(const std::string& cameras_dir,
                                 const std::vector<DatasetEntry>& entries,
                                 const std::vector<VideoRunResult>& results);

    // Merges all per-camera CSVs under <cameras_dir> in natural order into a single master CSV (<master_csv>)
    static size_t mergeCameraCsvs(const std::string& cameras_dir,
                                  const std::string& master_csv);
};

} // namespace forgery
