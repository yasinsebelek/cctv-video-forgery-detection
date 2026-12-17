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

// Summary scorecard for a single CV fold / camera round
struct FoldSummary {
    int fold_index = 0;
    std::string test_cameras;
    int tn = 0, fp = 0, tp = 0, fn = 0;
    double specificity = 0.0;
    double recall = 0.0;
    double balanced_accuracy = 0.0;
    std::string fp_reason;
};

// Aggregate evaluation and confusion matrix metric report
struct EvalMetrics {
    int total = 0;
    int tp = 0; // Correctly detected forged videos
    int tn = 0; // Correctly recognized authentic videos
    int fp = 0; // False alarms (authentic predicted as forged)
    int fn = 0; // Missed forgeries (forged predicted as authentic)

    double accuracy = 0.0;
    double balanced_accuracy = 0.0;
    double specificity = 0.0; // Authentic recognition rate (TNR)
    double recall = 0.0;      // Forgery detection rate (TPR)
    double precision = 0.0;
    double f1_score = 0.0;

    // Per-attack-type detection counters
    int ff_correct = 0, ff_total = 0; // frame_freezing
    int tl_correct = 0, tl_total = 0; // temporal_looping
    int rf_correct = 0, rf_total = 0; // region_freezing

    std::vector<std::string> fp_cameras;
    std::vector<std::string> fp_details;
    std::vector<std::string> fn_details;

    // Per-fold / per-camera details (for LOCO-CV or K-Fold)
    std::vector<FoldSummary> fold_summaries;

    // Raw per-video prediction list (for CSV export)
    std::vector<std::pair<VideoSample, Prediction>> predictions;

    double ffRecall() const { return ff_total > 0 ? 100.0 * ff_correct / ff_total : 0.0; }
    double tlRecall() const { return tl_total > 0 ? 100.0 * tl_correct / tl_total : 0.0; }
    double rfRecall() const { return rf_total > 0 ? 100.0 * rf_correct / rf_total : 0.0; }

    // Computes all percentage rates from confusion matrix counters
    void computeRates();
};

// Cross-validation, reporting, and CSV export utilities
class Evaluator {
public:
    using ModelFactory = std::function<std::unique_ptr<IClassifierModel>()>;

    // Evaluates a ready (fixed or trained) model on the given sample list
    static EvalMetrics evaluateModel(const IClassifierModel& model,
                                     const std::vector<VideoSample>& samples);

    // Zero-leakage camera-disjoint Group Cross-Validation (5-Fold or 25-Fold LOCO-CV)
    static EvalMetrics runGroupCv(const ModelFactory& factory,
                                  const std::vector<VideoSample>& all_samples,
                                  const std::vector<std::vector<std::string>>& folds);

    // Prints a formatted metric summary report to stdout/stream
    static void printReport(std::ostream& os,
                            const std::string& title,
                            const EvalMetrics& m,
                            bool show_fp_details = true);

    // Prints a per-fold / per-camera scorecard table
    static void printFoldTable(std::ostream& os,
                               const std::string& title,
                               const EvalMetrics& m);

    // Exports per-video predictions to a CSV file
    static bool savePredictionsCsv(const std::string& filepath, const EvalMetrics& m);

    // Writes a single-row module summary to the benchmark summary CSV file
    static bool saveSummaryCsv(const std::string& filepath,
                               const std::string& module_name,
                               const std::string& protocol_name,
                               const EvalMetrics& m,
                               bool append = false);
};

} // namespace decision
