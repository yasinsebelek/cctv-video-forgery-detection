#pragma once

#include "core/dataset_scanner.h"
#include "core/pipeline.h"

#include <cstddef>
#include <string>
#include <vector>

namespace forgery {

// Analiz sonuclarini tek noktadan standart CSV formatinda diske yazan yardimci sinif
class CsvWriter {
public:
    // Tek bir videonun ozelliklerini CSV'ye yazar (append_mode = true ise sona ekler)
    static void writeSingle(const std::string& out_csv,
                            bool append_mode,
                            const DatasetEntry& entry,
                            const VideoRunResult& result);

    // Toplu analiz sonuclarini deterministik sirada tek bir CSV'ye yazar; basarili satir sayisini dondurur
    static size_t writeBatch(const std::string& out_csv,
                             bool append_mode,
                             const std::vector<DatasetEntry>& entries,
                             const std::vector<VideoRunResult>& results);

    // Her video grubunu (video-1, video-2, ...) kendi ayri CSV dosyasina (<cameras_dir>/<group>.csv) yazar
    static size_t writePerCamera(const std::string& cameras_dir,
                                 const std::vector<DatasetEntry>& entries,
                                 const std::vector<VideoRunResult>& results);

    // <cameras_dir> altindaki tum kamera CSV'lerini dogal sirayla tek bir ana CSV'de (<master_csv>) birlestirir
    static size_t mergeCameraCsvs(const std::string& cameras_dir,
                                  const std::string& master_csv);
};

} // namespace forgery
