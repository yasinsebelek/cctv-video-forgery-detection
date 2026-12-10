#pragma once

#include <string>
#include <vector>

namespace forgery {

// Veri setinden taranan tek bir video kaydi
struct DatasetEntry {
    std::string video_group; // Ornek: "video-1", "video-2", ..., "video-14"
    int group_number = 0;    // Sayisal sira: 1, 2, ..., 14
    std::string filepath;    // Tam .mp4 dosya yolu
    std::string filename;    // Sadece dosya adi (ornek: "video-1_freeze_full_noisy.mp4")
    int label = 0;           // 0 = gercek (authentic), 1 = sahte (forged)
    std::string attack_type; // "authentic", "frame_freezing", "region_freezing", "temporal_looping"
    std::string subtype;     // "authentic", "full_pure", "partial_noisy", "full_pingpong" vb.
};

enum class DatasetSplit {
    Train, // Ilk %50 video grubu (video-1 .. video-(N/2)) -> Kalibrasyon / esik belirleme
    Test,  // Ikinci %50 video grubu (video-(N/2+1) .. video-N) -> Kor test
    All    // Tum video gruplari
};

class DatasetScanner {
public:
    // config/dataset.cfg dosyasindan "dataset_root=..." yolunu okur
    static std::string loadDatasetRootFromConfig(const std::string& config_path);

    // Kok klasordeki video-X/videos/<saldiri_turu>/*.mp4 yapisini tarar,
    // video gruplarini sayisal siralar ve sifir veri sizintisi icin GRUP BAZLI %50/%50 boler.
    static std::vector<DatasetEntry> scan(const std::string& dataset_root,
                                          DatasetSplit split,
                                          std::vector<std::string>* selected_groups_out = nullptr);

    // Tek bir .mp4 dosya yolundan mumkunse video_group, attack_type, subtype ve label cikarir
    static DatasetEntry inferFromPath(const std::string& video_path);
};

} // namespace forgery
