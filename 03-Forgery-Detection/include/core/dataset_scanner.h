#pragma once

#include <string>
#include <vector>

namespace forgery {

// A single video record scanned from the dataset
struct DatasetEntry {
    std::string video_group; // Example: "video-1", "video-2", ..., "video-14"
    int group_number = 0;    // Numeric order: 1, 2, ..., 14
    std::string filepath;    // Full .mp4 file path
    std::string filename;    // Filename only (e.g., "video-1_freeze_full_noisy.mp4")
    int label = 0;           // 0 = authentic, 1 = forged
    std::string attack_type; // "authentic", "frame_freezing", "region_freezing", "temporal_looping"
    std::string subtype;     // "authentic", "full_pure", "partial_noisy", "full_pingpong", etc.
};

enum class DatasetSplit {
    Train, // First 50% of video groups (video-1 .. video-(N/2)) -> Calibration / thresholding
    Test,  // Second 50% of video groups (video-(N/2+1) .. video-N) -> Blind test
    All    // All video groups
};

class DatasetScanner {
public:
    // Reads "dataset_root=..." path from config/dataset.cfg
    static std::string loadDatasetRootFromConfig(const std::string& config_path);

    // Scans video-X/videos/<attack_type>/*.mp4 under the root directory,
    // sorts video groups numerically, and splits 50%/50% BY GROUP for zero data leakage.
    static std::vector<DatasetEntry> scan(const std::string& dataset_root,
                                          DatasetSplit split,
                                          std::vector<std::string>* selected_groups_out = nullptr);

    // Infers video_group, attack_type, subtype, and label from a single .mp4 file path when possible
    static DatasetEntry inferFromPath(const std::string& video_path);
};

} // namespace forgery
