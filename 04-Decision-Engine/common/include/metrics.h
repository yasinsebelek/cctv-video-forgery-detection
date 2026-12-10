#pragma once

#include "dataset.h"
#include "model_interface.h"

#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace decision {

// Tek bir fold / kamera turunun ozet karnesi
struct FoldSummary {
    int fold_index = 0;
    std::string test_cameras;
    int tn = 0, fp = 0, tp = 0, fn = 0;
    double specificity = 0.0;
    double recall = 0.0;
    double balanced_accuracy = 0.0;
    std::string fp_reason;
};

// Toplu degerlendirme ve Confusion Matrix metrik raporu
struct EvalMetrics {
    int total = 0;
    int tp = 0; // Dogru yakalanan sahte
    int tn = 0; // Dogru taninan gercek
    int fp = 0; // Yanlis alarm (gercek iken sahte dendi)
    int fn = 0; // Kacirilan sahte (sahte iken gercek dendi)

    double accuracy = 0.0;
    double balanced_accuracy = 0.0;
    double specificity = 0.0; // Gercek dogrulugu (TNR)
    double recall = 0.0;      // Sahte yakalama orani (TPR)
    double precision = 0.0;
    double f1_score = 0.0;

    // Saldiri turu bazli yakalama sayaclari
    int ff_correct = 0, ff_total = 0; // frame_freezing
    int tl_correct = 0, tl_total = 0; // temporal_looping
    int rf_correct = 0, rf_total = 0; // region_freezing

    std::vector<std::string> fp_cameras;
    std::vector<std::string> fp_details;
    std::vector<std::string> fn_details;

    // Tur/kamera bazli ayrintilar (LOCO-CV veya K-Fold icin)
    std::vector<FoldSummary> fold_summaries;

    // Video bazli ham tahmin listesi (CSV disa aktarimi icin)
    std::vector<std::pair<VideoSample, Prediction>> predictions;

    double ffRecall() const { return ff_total > 0 ? 100.0 * ff_correct / ff_total : 0.0; }
    double tlRecall() const { return tl_total > 0 ? 100.0 * tl_correct / tl_total : 0.0; }
    double rfRecall() const { return rf_total > 0 ? 100.0 * rf_correct / rf_total : 0.0; }

    // Sayaclardan tum yuzdelik oranlari hesaplar
    void computeRates();
};

// Capraz dogrulama, raporlama ve CSV kaydetme araclari
class Evaluator {
public:
    using ModelFactory = std::function<std::unique_ptr<IClassifierModel>()>;

    // Hazir (sabit veya egitilmis) bir modeli verilen ornek listesinde degerlendirir
    static EvalMetrics evaluateModel(const IClassifierModel& model,
                                     const std::vector<VideoSample>& samples);

    // Sifir veri sizintili Kamera-Ayrik Grup Capraz Dogrulama (5-Fold veya 25-Fold LOCO-CV)
    static EvalMetrics runGroupCv(const ModelFactory& factory,
                                  const std::vector<VideoSample>& all_samples,
                                  const std::vector<std::vector<std::string>>& folds);

    // Metrik ozetini terminale okunakli sekilde yazdirir
    static void printReport(std::ostream& os,
                            const std::string& title,
                            const EvalMetrics& m,
                            bool show_fp_details = true);

    // Fold / kamera bazli karneyi tablo halinde yazdirir
    static void printFoldTable(std::ostream& os,
                               const std::string& title,
                               const EvalMetrics& m);

    // Video bazli tahminleri CSV dosyasina kaydeder
    static bool savePredictionsCsv(const std::string& filepath, const EvalMetrics& m);

    // Modullerin genel ozetini tek satirda summary CSV dosyasina yazar
    static bool saveSummaryCsv(const std::string& filepath,
                               const std::string& module_name,
                               const std::string& protocol_name,
                               const EvalMetrics& m,
                               bool append = false);
};

} // namespace decision
