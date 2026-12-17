#pragma once

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace decision {

// Metadata and 133 numeric forensic features for a single CCTV video
struct VideoSample {
    std::string video_group; // Example: "video-1"
    std::string filename;    // Example: "authentic.mp4"
    int label = 0;           // 0 = AUTHENTIC, 1 = FORGED
    std::string attack_type; // authentic, frame_freezing, region_freezing, temporal_looping
    std::string subtype;     // full_pure, partial_noisy, etc.
    int width = 0;
    int height = 0;
    double fps = 0.0;
    int actual_frames = 0;

    // All numeric features (column_name -> value)
    std::unordered_map<std::string, double> features;

    // Safely reads a specific feature by name
    double getFeature(const std::string& name, double fallback = 0.0) const;

    // Returns true if the video is authentic (unmanipulated)
    bool isAuthentic() const { return attack_type == "authentic" || label == 0; }
};

// Utility class that loads and deduplicates camera CSVs and creates camera-disjoint CV splits
class DatasetLoader {
public:
    // Reads all .csv files in the given directory and removes duplicate records
    static std::vector<VideoSample> loadDirectory(const std::string& dir_path,
                                                  int* loaded_file_count = nullptr);

    // Reads a single CSV file
    static std::vector<VideoSample> loadCsvFile(const std::string& file_path);

    // Returns unique camera names in numeric order (video-1, video-2, ...)
    static std::vector<std::string> uniqueCameras(const std::vector<VideoSample>& samples);

    // Splits samples into train (given camera set) and blind test (remaining cameras) with zero leakage
    static std::pair<std::vector<VideoSample>, std::vector<VideoSample>> splitByCameras(
        const std::vector<VideoSample>& all_samples,
        const std::unordered_set<std::string>& train_cameras);

    // Generates camera-disjoint Group K-Fold cross-validation splits
    static std::vector<std::vector<std::string>> makeGroupKFolds(
        const std::vector<std::string>& cameras, int k);

    // Generates 25-Fold Leave-One-Camera-Out (LOCO-CV) splits (1 blind test camera per fold)
    static std::vector<std::vector<std::string>> makeLocoFolds(
        const std::vector<std::string>& cameras);

    // Extracts numeric ID from camera name for natural sorting ("video-12" -> 12)
    static int extractCameraNumber(const std::string& cam);

    // Joins a list of strings with the given separator
    static std::string joinStrings(const std::vector<std::string>& items,
                                   const std::string& sep = ", ");
};

} // namespace decision
