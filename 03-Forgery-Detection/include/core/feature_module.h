#pragma once

#include "core/frame_packet.h"

#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace forgery {

// Common streaming lifecycle interface implemented by all 7 feature modules.
class IFeatureModule {
public:
    virtual ~IFeatureModule() = default;

    // Human-readable module name (e.g., "FrameSimilarity")
    virtual std::string name() const = 0;

    // Called once before streaming frames with video-level metadata
    virtual void init(const VideoMeta& meta) = 0;

    // Called sequentially for each decoded FramePacket (packet 0, 1, 2, ...)
    virtual void processFrame(const FramePacket& packet) = 0;

    // Called once after the last frame to compute final summary statistics
    virtual void finalize() = 0;

    // Prints a concise human-readable summary to an output stream
    virtual void printSummary(std::ostream& os) const = 0;

    // Appends (feature_name, value) pairs for unified CSV export & thresholding
    virtual void exportFeatures(std::vector<std::pair<std::string, double>>& out) const = 0;
};

} // namespace forgery
