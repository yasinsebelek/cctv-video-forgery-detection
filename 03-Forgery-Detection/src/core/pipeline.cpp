#include "core/pipeline.h"
#include "core/video_loader.h"
#include "features/camera_noise.h"
#include "features/frame_similarity.h"
#include "features/motion_analysis.h"
#include "features/residual_analysis.h"
#include "features/static_interval.h"
#include "features/temporal_analysis.h"
#include "features/variogram_analysis.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <opencv2/core/utility.hpp>
#include <thread>

namespace forgery {

std::vector<std::unique_ptr<IFeatureModule>> AnalysisPipeline::createAllModules() {
    std::vector<std::unique_ptr<IFeatureModule>> modules;
    modules.push_back(std::make_unique<FrameSimilarityModule>());   // 1/7
    modules.push_back(std::make_unique<TemporalAnalysisModule>());  // 2/7
    modules.push_back(std::make_unique<MotionAnalysisModule>());    // 3/7
    modules.push_back(std::make_unique<StaticIntervalModule>());    // 4/7
    modules.push_back(std::make_unique<VariogramAnalysisModule>()); // 5/7
    modules.push_back(std::make_unique<ResidualAnalysisModule>());  // 6/7
    modules.push_back(std::make_unique<CameraNoiseModule>());       // 7/7
    return modules;
}

VideoRunResult AnalysisPipeline::analyzeVideo(const std::string& video_path,
                                              bool verbose_report,
                                              int decoder_threads) {
    VideoRunResult res;
    const auto t_start = std::chrono::steady_clock::now();

    try {
        VideoLoader loader(video_path, decoder_threads);
        res.meta = loader.meta();

        auto modules = createAllModules();
        for (auto& mod : modules) {
            mod->init(res.meta);
        }

        bool has_prev_pts = false;
        int64_t prev_pts = 0;

        // Tek gecisli streaming dongusu: Packet 0 -> Packet 1 -> Packet 2 ...
        res.total_frames = loader.streamAll([&](const FramePacket& packet) {
            if (packet.pict_type == 'I') {
                ++res.count_i;
            } else if (packet.pict_type == 'P') {
                ++res.count_p;
            } else if (packet.pict_type == 'B') {
                ++res.count_b;
            }

            if (!packet.has_pts) {
                ++res.missing_pts;
            } else {
                if (has_prev_pts && packet.pts <= prev_pts) {
                    ++res.non_monotonic_pts;
                }
                prev_pts = packet.pts;
                has_prev_pts = true;
            }

            for (auto& mod : modules) {
                mod->processFrame(packet);
            }
        });

        for (auto& mod : modules) {
            mod->finalize();
            mod->exportFeatures(res.features);
        }

        const auto t_end = std::chrono::steady_clock::now();
        res.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        res.ok = true;

        if (verbose_report) {
            std::cout << "=== Video Metadata (FFmpeg) ===\n";
            std::cout << "Dosya      : " << res.meta.filepath << "\n";
            std::cout << "Kodek      : " << res.meta.codec_name << "\n";
            std::cout << "Cozunurluk : " << res.meta.width << "x" << res.meta.height << "\n";
            std::cout << std::fixed << std::setprecision(2);
            std::cout << "FPS        : " << res.meta.fps << "\n";
            std::cout << "Time Base  : " << res.meta.time_base_num << "/" << res.meta.time_base_den
                      << " (" << std::setprecision(6) << res.meta.time_base_sec << " s)\n";
            std::cout << std::setprecision(2);
            std::cout << "Sure (sn)  : " << res.meta.duration_sec << "\n";
            std::cout << "Tahmini Kr.: " << res.meta.estimated_frames << "\n\n";

            for (const auto& mod : modules) {
                mod->printSummary(std::cout);
            }

            std::cout << "=== Streaming Altyapi & Ozet ===\n";
            std::cout << "Okunan Kare Sayisi     : " << res.total_frames << "\n";
            std::cout << "Kare Tipleri (GOP)     : I=" << res.count_i
                      << " | P=" << res.count_p
                      << " | B=" << res.count_b << "\n";
            std::cout << "Eksik / Hatali PTS     : " << res.missing_pts
                      << " / " << res.non_monotonic_pts << "\n";
            std::cout << "Cikarilan Ozellik Adedi: " << res.features.size()
                      << " sayisal metrik\n";
            std::cout << "Toplam Sure            : " << res.elapsed_ms << " ms ("
                      << (res.elapsed_ms > 0.0 ? (res.total_frames * 1000.0 / res.elapsed_ms) : 0.0)
                      << " FPS hizinda)\n";
        }
    } catch (const std::exception& ex) {
        res.ok = false;
        res.error_msg = ex.what();
    }

    return res;
}

std::vector<VideoRunResult> AnalysisPipeline::analyzeBatch(const std::vector<DatasetEntry>& entries,
                                                           int num_threads) {
    const size_t total = entries.size();
    std::vector<VideoRunResult> results(total);
    if (total == 0) {
        return results;
    }

    // Paralel isci havuzu: her thread kendi VideoLoader + 7 moduluyle bagimsiz calisir
    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> done_count{0};
    std::mutex log_mtx;

    const int worker_count = std::min(std::max(1, num_threads), static_cast<int>(total));

    // Birden fazla video paralel islenirken OpenCV ve FFmpeg'in kendi ic thread havuzlarini
    // 1'e sabitlemek cekirdek yarisini (oversubscription) onleyip gercek paralel hizlanma saglar.
    const int prev_cv_threads = cv::getNumThreads();
    const int dec_threads = (worker_count > 1) ? 1 : 0;
    if (worker_count > 1) {
        cv::setNumThreads(1);
    }

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(worker_count));

    for (int w = 0; w < worker_count; ++w) {
        const int worker_id = w + 1;
        workers.emplace_back([&, worker_id]() {
            while (true) {
                const size_t idx = next_idx.fetch_add(1);
                if (idx >= total) {
                    break;
                }
                const auto& entry = entries[idx];
                {
                    std::lock_guard<std::mutex> lock(log_mtx);
                    std::cout << "[T" << worker_id << " BASLADI] " << entry.video_group
                              << " | " << entry.attack_type << "/" << entry.subtype << "\n";
                    std::cout.flush();
                }

                VideoRunResult r = analyzeVideo(entry.filepath, false, dec_threads);

                const size_t completed = done_count.fetch_add(1) + 1;
                {
                    std::lock_guard<std::mutex> lock(log_mtx);
                    std::cout << "[" << std::setw(3) << completed << "/" << total << "] [T"
                              << worker_id << " BITTI]   " << entry.video_group
                              << " | " << entry.attack_type << "/" << entry.subtype;
                    if (r.ok) {
                        std::cout << " -> OK (" << std::fixed << std::setprecision(1)
                                  << (r.elapsed_ms / 1000.0) << " sn, "
                                  << r.total_frames << " kare)\n";
                    } else {
                        std::cout << " -> HATA: " << r.error_msg << "\n";
                    }
                    std::cout.flush();
                }

                results[idx] = std::move(r);
            }
        });
    }

    for (auto& th : workers) {
        th.join();
    }

    if (worker_count > 1) {
        cv::setNumThreads(prev_cv_threads);
    }

    return results;
}

} // namespace forgery
