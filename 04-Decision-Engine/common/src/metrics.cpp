#include "metrics.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_set>

namespace fs = std::filesystem;

namespace decision {

namespace {

std::string csvEscape(const std::string& s) {
    bool need_quotes = s.find_first_of(",\"\n\r") != std::string::npos;
    if (!need_quotes) return s;
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\"\"";
        else out.push_back(c);
    }
    out += "\"";
    return out;
}

} // namespace

void EvalMetrics::computeRates() {
    const int n_auth = tn + fp;
    const int n_forg = tp + fn;
    total = n_auth + n_forg;
    accuracy = total > 0 ? 100.0 * (tp + tn) / total : 0.0;
    specificity = n_auth > 0 ? 100.0 * tn / n_auth : 0.0;
    recall = n_forg > 0 ? 100.0 * tp / n_forg : 0.0;
    balanced_accuracy = 0.5 * (specificity + recall);
    precision = (tp + fp) > 0 ? 100.0 * tp / (tp + fp) : 0.0;
    f1_score = (precision + recall) > 0.0
                   ? 2.0 * precision * recall / (precision + recall)
                   : 0.0;
}

EvalMetrics Evaluator::evaluateModel(const IClassifierModel& model,
                                     const std::vector<VideoSample>& samples) {
    EvalMetrics m;
    m.predictions.reserve(samples.size());

    for (const auto& s : samples) {
        Prediction pred = model.predict(s);
        const bool actual_forged = !s.isAuthentic();

        if (actual_forged && pred.is_forged) {
            ++m.tp;
        } else if (!actual_forged && !pred.is_forged) {
            ++m.tn;
        } else if (!actual_forged && pred.is_forged) {
            ++m.fp;
            m.fp_cameras.push_back(s.video_group);
            m.fp_details.push_back(
                s.video_group + " | authentic | " +
                (pred.triggered_rules.empty() ? "-" : pred.triggered_rules[0]));
        } else {
            ++m.fn;
            m.fn_details.push_back(
                s.video_group + " | " + s.attack_type + "/" + s.subtype);
        }

        if (s.attack_type == "frame_freezing") {
            ++m.ff_total;
            if (pred.is_forged) ++m.ff_correct;
        } else if (s.attack_type == "temporal_looping") {
            ++m.tl_total;
            if (pred.is_forged) ++m.tl_correct;
        } else if (s.attack_type == "region_freezing") {
            ++m.rf_total;
            if (pred.is_forged) ++m.rf_correct;
        }

        m.predictions.emplace_back(s, std::move(pred));
    }

    m.computeRates();
    return m;
}

EvalMetrics Evaluator::runGroupCv(const ModelFactory& factory,
                                  const std::vector<VideoSample>& all_samples,
                                  const std::vector<std::vector<std::string>>& folds) {
    EvalMetrics total;

    for (size_t fi = 0; fi < folds.size(); ++fi) {
        std::unordered_set<std::string> test_cams(folds[fi].begin(), folds[fi].end());
        std::vector<VideoSample> train_set;
        std::vector<VideoSample> test_set;
        for (const auto& s : all_samples) {
            if (test_cams.count(s.video_group) > 0) {
                test_set.push_back(s);
            } else {
                train_set.push_back(s);
            }
        }
        if (train_set.empty() || test_set.empty()) continue;

        auto model = factory();
        model->fit(train_set);
        EvalMetrics fm = evaluateModel(*model, test_set);

        FoldSummary fs_row;
        fs_row.fold_index = static_cast<int>(fi + 1);
        fs_row.test_cameras = DatasetLoader::joinStrings(folds[fi], ", ");
        fs_row.tn = fm.tn;
        fs_row.fp = fm.fp;
        fs_row.tp = fm.tp;
        fs_row.fn = fm.fn;
        fs_row.specificity = fm.specificity;
        fs_row.recall = fm.recall;
        fs_row.balanced_accuracy = fm.balanced_accuracy;
        if (!fm.fp_details.empty()) {
            fs_row.fp_reason = fm.fp_details[0];
        }
        total.fold_summaries.push_back(std::move(fs_row));

        total.tp += fm.tp;
        total.tn += fm.tn;
        total.fp += fm.fp;
        total.fn += fm.fn;
        total.ff_correct += fm.ff_correct;
        total.ff_total += fm.ff_total;
        total.tl_correct += fm.tl_correct;
        total.tl_total += fm.tl_total;
        total.rf_correct += fm.rf_correct;
        total.rf_total += fm.rf_total;
        for (const auto& c : fm.fp_cameras) total.fp_cameras.push_back(c);
        for (const auto& d : fm.fp_details) total.fp_details.push_back(d);
        for (const auto& d : fm.fn_details) total.fn_details.push_back(d);
        for (auto& p : fm.predictions) total.predictions.push_back(std::move(p));
    }

    total.computeRates();
    return total;
}

void Evaluator::printReport(std::ostream& os,
                            const std::string& title,
                            const EvalMetrics& m,
                            bool show_fp_details) {
    os << "\n=== " << title << " ===\n";
    os << "Total Videos      : " << m.total
       << " (Authentic: " << (m.tn + m.fp)
       << " | Forged: " << (m.tp + m.fn) << ")\n";
    os << "Confusion Matrix  : TN=" << m.tn << " | FP=" << m.fp
       << " | TP=" << m.tp << " | FN=" << m.fn << "\n";

    os << std::fixed << std::setprecision(2);
    os << "Specificity (TNR) : " << m.specificity << "%"
       << " (" << m.tn << "/" << (m.tn + m.fp) << " authentic correct)\n";
    os << "Recall      (TPR) : " << m.recall << "%"
       << " (" << m.tp << "/" << (m.tp + m.fn) << " forged detected)\n";
    os << "Balanced Accuracy : " << m.balanced_accuracy << "%\n";
    os << "Precision / F1    : " << m.precision << "% / " << m.f1_score << "%"
       << "  (Overall Acc: " << m.accuracy << "%)\n";

    os << std::setprecision(1);
    os << "Per-Attack Recall : frame_freezing=" << m.ff_correct << "/" << m.ff_total
       << " (" << m.ffRecall() << "%)"
       << " | temporal_looping=" << m.tl_correct << "/" << m.tl_total
       << " (" << m.tlRecall() << "%)"
       << " | region_freezing=" << m.rf_correct << "/" << m.rf_total
       << " (" << m.rfRecall() << "%)\n";

    if (show_fp_details && !m.fp_details.empty()) {
        os << "False Alarms (FP - " << m.fp_details.size() << "):\n";
        for (const auto& d : m.fp_details) {
            os << "  - " << d << "\n";
        }
    }
}

void Evaluator::printFoldTable(std::ostream& os,
                               const std::string& title,
                               const EvalMetrics& m) {
    if (m.fold_summaries.empty()) return;
    size_t cam_w = 18;
    for (const auto& f : m.fold_summaries) {
        if (f.test_cameras.size() + 2 > cam_w) cam_w = f.test_cameras.size() + 2;
    }

    os << "\n=== " << title << " ===\n";
    os << std::left
       << std::setw(6) << "Fold"
       << std::setw(static_cast<int>(cam_w)) << "Blind Test Camera"
       << std::setw(14) << "Auth(TN/N)"
       << std::setw(15) << "Forged(TP/P)"
       << std::setw(10) << "BalAcc"
       << "Note / FP Reason\n";
    os << std::string(cam_w + 68, '-') << "\n";

    os << std::fixed << std::setprecision(1);
    for (const auto& f : m.fold_summaries) {
        std::string g_str = std::to_string(f.tn) + "/" + std::to_string(f.tn + f.fp);
        std::string s_str = std::to_string(f.tp) + "/" + std::to_string(f.tp + f.fn) +
                            " (" + std::to_string(static_cast<int>(f.recall + 0.5)) + "%)";
        std::ostringstream ba_oss;
        ba_oss << std::fixed << std::setprecision(1) << f.balanced_accuracy << "%";
        os << std::left
           << std::setw(6) << ("#" + std::to_string(f.fold_index))
           << std::setw(static_cast<int>(cam_w)) << f.test_cameras
           << std::setw(14) << g_str
           << std::setw(15) << s_str
           << std::setw(10) << ba_oss.str()
           << (f.fp_reason.empty() ? "OK" : f.fp_reason) << "\n";
    }
}

bool Evaluator::savePredictionsCsv(const std::string& filepath, const EvalMetrics& m) {
    fs::path p(filepath);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return false;

    ofs << "video_group,attack_type,subtype,filename,actual_label,predicted_label,correct,score,triggered_rules\n";
    for (const auto& item : m.predictions) {
        const VideoSample& s = item.first;
        const Prediction& pr = item.second;
        const bool actual_forged = !s.isAuthentic();
        const bool correct = (actual_forged == pr.is_forged);

        std::ostringstream rules;
        for (size_t i = 0; i < pr.triggered_rules.size(); ++i) {
            if (i > 0) rules << " ; ";
            rules << pr.triggered_rules[i];
        }

        ofs << csvEscape(s.video_group) << ","
            << csvEscape(s.attack_type) << ","
            << csvEscape(s.subtype) << ","
            << csvEscape(s.filename) << ","
            << (actual_forged ? "FORGED" : "AUTHENTIC") << ","
            << pr.verdictLabel() << ","
            << (correct ? "1" : "0") << ","
            << std::fixed << std::setprecision(4) << pr.score << ","
            << csvEscape(rules.str()) << "\n";
    }
    return true;
}

bool Evaluator::saveSummaryCsv(const std::string& filepath,
                               const std::string& module_name,
                               const std::string& protocol_name,
                               const EvalMetrics& m,
                               bool append) {
    fs::path p(filepath);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    const bool write_header = !append || !fs::exists(p) || fs::file_size(p) == 0;
    std::ofstream ofs(filepath, append ? std::ios::app : std::ios::trunc);
    if (!ofs.is_open()) return false;

    if (write_header) {
        ofs << "module,protocol,total_videos,tn,fp,tp,fn,"
            << "specificity,recall,balanced_accuracy,precision,f1_score,accuracy,"
            << "ff_recall,tl_recall,rf_recall,fp_cameras\n";
    }

    ofs << csvEscape(module_name) << ","
        << csvEscape(protocol_name) << ","
        << m.total << ","
        << m.tn << "," << m.fp << "," << m.tp << "," << m.fn << ","
        << std::fixed << std::setprecision(2)
        << m.specificity << ","
        << m.recall << ","
        << m.balanced_accuracy << ","
        << m.precision << ","
        << m.f1_score << ","
        << m.accuracy << ","
        << m.ffRecall() << ","
        << m.tlRecall() << ","
        << m.rfRecall() << ","
        << csvEscape(DatasetLoader::joinStrings(m.fp_cameras, ";")) << "\n";
    return true;
}

} // namespace decision
