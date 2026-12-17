#pragma once

#include "dataset.h"

#include <string>
#include <vector>

namespace decision {

// Decision / score output for a single video
struct Prediction {
    bool is_forged = false;                   // true = FORGED, false = AUTHENTIC
    double score = 0.0;                       // Optional continuous score / probability [0,1] or triggered branch count
    std::vector<std::string> triggered_rules; // Explainable decision rationales

    std::string verdictLabel() const {
        return is_forged ? "FORGED" : "AUTHENTIC";
    }
};

// Common interface implemented by all independent decision-tree and ML modules
class IClassifierModel {
public:
    virtual ~IClassifierModel() = default;

    // Short module display name for reports
    virtual std::string name() const = 0;

    // Trains the model / thresholds using only the provided training samples
    virtual void fit(const std::vector<VideoSample>& train_samples) = 0;

    // Produces a FORGED / AUTHENTIC prediction for a single video sample
    virtual Prediction predict(const VideoSample& sample) const = 0;
};

} // namespace decision
