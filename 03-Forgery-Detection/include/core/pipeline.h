#pragma once

#include "core/dataset_scanner.h"
#include "core/feature_module.h"
#include "core/frame_packet.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace forgery {

// Tek bir video uzerinde 7 adli bilisim modulunun birlesik calistirma sonucu
struct VideoRunResult {
    bool ok = false;
    std::string error_msg;
    VideoMeta meta;
    int total_frames = 0;
    int count_i = 0;
    int count_p = 0;
    int count_b = 0;
    int missing_pts = 0;
    int non_monotonic_pts = 0;
    double elapsed_ms = 0.0;
    std::vector<std::pair<std::string, double>> features;
};

// 7 modulu tek gecisli streaming dongusunde calistiran analiz hatti (Pipeline)
class AnalysisPipeline {
public:
    // Her video (veya her paralel thread) icin bagimsiz 7 ozellik modulu olusturur
    static std::vector<std::unique_ptr<IFeatureModule>> createAllModules();

    // Tek bir .mp4 videosunu analiz eder (verbose_report = true ise terminale ozet yazar)
    static VideoRunResult analyzeVideo(const std::string& video_path,
                                       bool verbose_report = true,
                                       int decoder_threads = 0);

    // Birden fazla videoyu C++ isci thread havuzuyla paralel olarak analiz eder
    static std::vector<VideoRunResult> analyzeBatch(const std::vector<DatasetEntry>& entries,
                                                    int num_threads);
};

} // namespace forgery
