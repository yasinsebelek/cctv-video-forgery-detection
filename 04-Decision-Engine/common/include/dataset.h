#pragma once

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace decision {

// Tek bir CCTV videosunun meta verisi ve 133 sayisal adli bilisim ozelligi
struct VideoSample {
    std::string video_group; // Ornek: "video-1"
    std::string filename;    // Ornek: "authentic.mp4"
    int label = 0;           // 0 = GERCEK, 1 = SAHTE
    std::string attack_type; // authentic, frame_freezing, region_freezing, temporal_looping
    std::string subtype;     // full_pure, partial_noisy vb.
    int width = 0;
    int height = 0;
    double fps = 0.0;
    int actual_frames = 0;

    // Tum sayisal ozellikler (sutun_adi -> deger)
    std::unordered_map<std::string, double> features;

    // Belirli bir ozelligi guvenli sekilde okur
    double getFeature(const std::string& name, double fallback = 0.0) const;

    // Video gercek (manipule edilmemis) mi?
    bool isAuthentic() const { return attack_type == "authentic" || label == 0; }
};

// Kamera CSV'lerini yukleyen, tekillestiren ve kamera-ayrik capraz dogrulama kumeleri ureten yardimci sinif
class DatasetLoader {
public:
    // Verilen klasordeki tum .csv dosyalarini okur ve duplicate kayitlari eler
    static std::vector<VideoSample> loadDirectory(const std::string& dir_path,
                                                  int* loaded_file_count = nullptr);

    // Tek bir CSV dosyasini okur
    static std::vector<VideoSample> loadCsvFile(const std::string& file_path);

    // Orneklerdeki benzersiz kamera adlarini sayisal sirayla dondurur (video-1, video-2, ...)
    static std::vector<std::string> uniqueCameras(const std::vector<VideoSample>& samples);

    // Verilen kamera listesini egitim, geri kalanini kor test olarak ayirir (0 sizinti)
    static std::pair<std::vector<VideoSample>, std::vector<VideoSample>> splitByCameras(
        const std::vector<VideoSample>& all_samples,
        const std::unordered_set<std::string>& train_cameras);

    // Kamera-Ayrik K-Katli Grup Capraz Dogrulama (Group K-Fold) bolmeleri uretir
    static std::vector<std::vector<std::string>> makeGroupKFolds(
        const std::vector<std::string>& cameras, int k);

    // 25-Katli Leave-One-Camera-Out (LOCO-CV) bolmeleri uretir (her turda 1 kamera kor test)
    static std::vector<std::vector<std::string>> makeLocoFolds(
        const std::vector<std::string>& cameras);

    // Kamera adindaki numarayi cikarir (siralama icin: "video-12" -> 12)
    static int extractCameraNumber(const std::string& cam);

    // Kamera listesini ayirac ile birlestirir
    static std::string joinStrings(const std::vector<std::string>& items,
                                   const std::string& sep = ", ");
};

} // namespace decision
