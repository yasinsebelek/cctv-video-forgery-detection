#pragma once

#include "core/frame_packet.h"

#include <functional>
#include <string>

struct AVFormatContext;
struct AVCodecContext;
struct AVFrame;
struct AVPacket;
struct SwsContext;

namespace forgery {

// Read-only, single-pass FFmpeg streaming video decoder.
// Produces self-owned FramePackets containing raw luminance (Y) planes without
// loading the entire video into RAM.
class VideoLoader {
public:
    // decoder_threads: 0 = FFmpeg automatic multi-threading (ideal for single video),
    //                  1 = single-threaded (avoids thread oversubscription in parallel --threads batch mode)
    explicit VideoLoader(const std::string& filepath, int decoder_threads = 0);
    ~VideoLoader();

    // Non-copyable (owns raw FFmpeg C contexts)
    VideoLoader(const VideoLoader&) = delete;
    VideoLoader& operator=(const VideoLoader&) = delete;

    // Video-level metadata read from container & stream headers
    const VideoMeta& meta() const { return meta_; }

    // Decodes the next video frame into out_packet.
    // Returns true if a frame was produced, false at end-of-stream.
    bool nextFrame(FramePacket& out_packet);

    // Streams frames sequentially to a callback until EOF (or max_frames if > 0).
    // Returns total number of frames streamed.
    int streamAll(const std::function<void(const FramePacket&)>& callback, int max_frames = 0);

private:
    void cleanup();
    void extractYPlane(const AVFrame* src, cv::Mat& dst_y);

    VideoMeta meta_;
    int video_stream_idx_ = -1;
    int frame_counter_ = 0;

    // Robust send/receive/flush decoder state flags
    bool has_pending_packet_ = false; // True when av_packet_ was read but decoder returned EAGAIN
    bool eof_reached_ = false;        // True when av_read_frame returned AVERROR_EOF
    bool eof_sent_ = false;           // True once flush packet (nullptr) was accepted by decoder
    bool stream_finished_ = false;    // True once avcodec_receive_frame returned AVERROR_EOF

    AVFormatContext* fmt_ctx_ = nullptr;
    AVCodecContext* codec_ctx_ = nullptr;
    AVFrame* av_frame_ = nullptr;
    AVPacket* av_packet_ = nullptr;
    SwsContext* sws_ctx_ = nullptr;
    int sws_src_pix_fmt_ = -1;
};

} // namespace forgery
