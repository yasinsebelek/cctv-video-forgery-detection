#include "core/video_loader.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>
}

#include <cstring>
#include <stdexcept>

namespace forgery {

namespace {

// Returns true if AVFrame->data[0] already holds an 8-bit full-resolution Y (luminance) plane.
bool hasNative8BitYPlane(int pix_fmt) {
    switch (pix_fmt) {
        case AV_PIX_FMT_YUV420P:
        case AV_PIX_FMT_YUVJ420P:
        case AV_PIX_FMT_YUV422P:
        case AV_PIX_FMT_YUVJ422P:
        case AV_PIX_FMT_YUV444P:
        case AV_PIX_FMT_YUVJ444P:
        case AV_PIX_FMT_YUV410P:
        case AV_PIX_FMT_YUV411P:
        case AV_PIX_FMT_YUVJ411P:
        case AV_PIX_FMT_YUV440P:
        case AV_PIX_FMT_YUVJ440P:
        case AV_PIX_FMT_NV12:
        case AV_PIX_FMT_NV21:
        case AV_PIX_FMT_GRAY8:
            return true;
        default:
            return false;
    }
}

std::string avErrToString(int errnum) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(errnum, buf, sizeof(buf));
    return std::string(buf);
}

} // namespace

VideoLoader::VideoLoader(const std::string& filepath, int decoder_threads) {
    meta_.filepath = filepath;

    // 1. Open container strictly read-only
    int ret = avformat_open_input(&fmt_ctx_, filepath.c_str(), nullptr, nullptr);
    if (ret < 0) {
        cleanup();
        throw std::runtime_error("Failed to open video (" + filepath + "): " + avErrToString(ret));
    }

    ret = avformat_find_stream_info(fmt_ctx_, nullptr);
    if (ret < 0) {
        cleanup();
        throw std::runtime_error("Failed to read stream info: " + avErrToString(ret));
    }

    // 2. Locate best video stream & decoder
    const AVCodec* decoder = nullptr;
    video_stream_idx_ = av_find_best_stream(fmt_ctx_, AVMEDIA_TYPE_VIDEO, -1, -1, &decoder, 0);
    if (video_stream_idx_ < 0 || decoder == nullptr) {
        cleanup();
        throw std::runtime_error("Video stream or decoder not found: " + filepath);
    }

    AVStream* video_stream = fmt_ctx_->streams[video_stream_idx_];

    codec_ctx_ = avcodec_alloc_context3(decoder);
    if (!codec_ctx_) {
        cleanup();
        throw std::runtime_error("Failed to allocate AVCodecContext");
    }

    ret = avcodec_parameters_to_context(codec_ctx_, video_stream->codecpar);
    if (ret < 0) {
        cleanup();
        throw std::runtime_error("Failed to copy codec parameters: " + avErrToString(ret));
    }

    // In parallel batch mode, decoder_threads=1 avoids thread oversubscription;
    // in single-video mode, 0 (FFmpeg automatic multi-threaded decoding) is used.
    codec_ctx_->thread_count = (decoder_threads >= 0) ? decoder_threads : 0;

    ret = avcodec_open2(codec_ctx_, decoder, nullptr);
    if (ret < 0) {
        cleanup();
        throw std::runtime_error("Failed to open codec: " + avErrToString(ret));
    }

    av_frame_ = av_frame_alloc();
    av_packet_ = av_packet_alloc();
    if (!av_frame_ || !av_packet_) {
        cleanup();
        throw std::runtime_error("Failed to allocate AVFrame / AVPacket");
    }

    // 3. Populate VideoMeta (including exact rational time_base)
    meta_.codec_name = decoder->name ? decoder->name : "unknown";
    meta_.width = codec_ctx_->width;
    meta_.height = codec_ctx_->height;
    meta_.time_base_num = video_stream->time_base.num;
    meta_.time_base_den = (video_stream->time_base.den != 0) ? video_stream->time_base.den : 1;
    meta_.time_base_sec = av_q2d(video_stream->time_base);

    const AVRational avg_rate = av_guess_frame_rate(fmt_ctx_, video_stream, nullptr);
    if (avg_rate.num > 0 && avg_rate.den > 0) {
        meta_.fps = av_q2d(avg_rate);
    }

    if (video_stream->duration != AV_NOPTS_VALUE) {
        meta_.duration_sec = static_cast<double>(video_stream->duration) * meta_.time_base_sec;
    } else if (fmt_ctx_->duration != AV_NOPTS_VALUE) {
        meta_.duration_sec =
            static_cast<double>(fmt_ctx_->duration) / static_cast<double>(AV_TIME_BASE);
    }

    if (video_stream->nb_frames > 0) {
        meta_.estimated_frames = video_stream->nb_frames;
    } else if (meta_.duration_sec > 0.0 && meta_.fps > 0.0) {
        meta_.estimated_frames = static_cast<int64_t>(meta_.duration_sec * meta_.fps);
    }
}

VideoLoader::~VideoLoader() {
    cleanup();
}

void VideoLoader::cleanup() {
    if (sws_ctx_) {
        sws_freeContext(sws_ctx_);
        sws_ctx_ = nullptr;
    }
    if (av_frame_) {
        av_frame_free(&av_frame_);
    }
    if (av_packet_) {
        if (has_pending_packet_) {
            av_packet_unref(av_packet_);
            has_pending_packet_ = false;
        }
        av_packet_free(&av_packet_);
    }
    if (codec_ctx_) {
        avcodec_free_context(&codec_ctx_);
    }
    if (fmt_ctx_) {
        avformat_close_input(&fmt_ctx_);
    }
}

void VideoLoader::extractYPlane(const AVFrame* src, cv::Mat& dst_y) {
    const int w = src->width;
    const int h = src->height;

    // Allocate a brand-new, self-owned contiguous cv::Mat so previous packets
    // held by feature modules remain 100% safe when FFmpeg reuses AVFrame buffers.
    dst_y = cv::Mat(h, w, CV_8UC1);

    if (hasNative8BitYPlane(src->format)) {
        // Fast path: zero color conversion, copy row-by-row stripping any linesize padding
        const uint8_t* src_row = src->data[0];
        const int src_stride = src->linesize[0];
        for (int y = 0; y < h; ++y) {
            std::memcpy(dst_y.ptr<uint8_t>(y), src_row + static_cast<size_t>(y) * src_stride,
                        static_cast<size_t>(w));
        }
        return;
    }

    // Fallback path for non-YUV / 10-bit / RGB pixel formats: convert to GRAY8 via libswscale
    if (!sws_ctx_ || sws_src_pix_fmt_ != src->format) {
        if (sws_ctx_) {
            sws_freeContext(sws_ctx_);
        }
        sws_ctx_ = sws_getContext(
            w, h, static_cast<AVPixelFormat>(src->format),
            w, h, AV_PIX_FMT_GRAY8,
            SWS_BILINEAR, nullptr, nullptr, nullptr
        );
        if (!sws_ctx_) {
            throw std::runtime_error("Failed to create SwsContext (unsupported pixel format)");
        }
        sws_src_pix_fmt_ = src->format;
    }

    uint8_t* dst_data[4] = {dst_y.data, nullptr, nullptr, nullptr};
    int dst_linesize[4] = {static_cast<int>(dst_y.step[0]), 0, 0, 0};
    sws_scale(sws_ctx_, src->data, src->linesize, 0, h, dst_data, dst_linesize);
}

bool VideoLoader::nextFrame(FramePacket& out_packet) {
    if (stream_finished_) {
        return false;
    }

    while (true) {
        // Step 1: Always attempt to drain a decoded frame from the decoder first
        int ret = avcodec_receive_frame(codec_ctx_, av_frame_);
        if (ret == 0) {
            out_packet.index = frame_counter_++;
            const int64_t best_pts = av_frame_->best_effort_timestamp;
            if (best_pts != AV_NOPTS_VALUE) {
                out_packet.has_pts = true;
                out_packet.pts = best_pts;
                out_packet.timestamp_sec = static_cast<double>(best_pts) * meta_.time_base_sec;
            } else {
                out_packet.has_pts = false;
                out_packet.pts = 0;
                out_packet.timestamp_sec =
                    (meta_.fps > 0.0) ? (static_cast<double>(out_packet.index) / meta_.fps) : 0.0;
            }
            out_packet.pict_type = av_get_picture_type_char(av_frame_->pict_type);
            out_packet.is_keyframe = (av_frame_->flags & AV_FRAME_FLAG_KEY) != 0;

            extractYPlane(av_frame_, out_packet.y_frame);

            // Release FFmpeg's internal buffer reference immediately after our copy
            av_frame_unref(av_frame_);
            return true;
        }

        if (ret == AVERROR_EOF) {
            stream_finished_ = true;
            return false;
        }

        if (ret != AVERROR(EAGAIN)) {
            throw std::runtime_error("Frame decoding error: " + avErrToString(ret));
        }

        // Step 2: Decoder needs more input (ret == AVERROR(EAGAIN))
        if (eof_sent_) {
            // Flush was already sent and decoder returned EAGAIN (unusual) -> done
            stream_finished_ = true;
            return false;
        }

        // Step 3: If we do not have an unsent pending packet and haven't hit EOF, read next video packet
        while (!has_pending_packet_ && !eof_reached_) {
            int read_ret = av_read_frame(fmt_ctx_, av_packet_);
            if (read_ret == AVERROR_EOF) {
                eof_reached_ = true;
                break;
            }
            if (read_ret < 0) {
                throw std::runtime_error("Packet read (I/O) error: " + avErrToString(read_ret));
            }

            if (av_packet_->stream_index == video_stream_idx_) {
                has_pending_packet_ = true;
            } else {
                // Non-video stream packet (audio, subtitle, etc.) -> discard
                av_packet_unref(av_packet_);
            }
        }

        // Step 4: Send either the pending video packet or the EOF flush signal (nullptr)
        if (has_pending_packet_) {
            int send_ret = avcodec_send_packet(codec_ctx_, av_packet_);
            if (send_ret == 0) {
                // Packet accepted by decoder -> safe to release
                av_packet_unref(av_packet_);
                has_pending_packet_ = false;
            } else if (send_ret == AVERROR(EAGAIN)) {
                // Decoder input buffer full -> KEEP av_packet_ intact (do NOT unref!)
                // Loop back to Step 1 to drain decoded frames before retrying this packet.
            } else if (send_ret == AVERROR_EOF) {
                av_packet_unref(av_packet_);
                has_pending_packet_ = false;
                eof_sent_ = true;
            } else {
                av_packet_unref(av_packet_);
                has_pending_packet_ = false;
                throw std::runtime_error("Packet send error: " + avErrToString(send_ret));
            }
        } else if (eof_reached_) {
            int flush_ret = avcodec_send_packet(codec_ctx_, nullptr);
            if (flush_ret == 0 || flush_ret == AVERROR_EOF) {
                eof_sent_ = true;
            } else if (flush_ret == AVERROR(EAGAIN)) {
                // Drain buffered frames first, then retry sending flush packet
            } else {
                throw std::runtime_error("Decoder EOF flush error: " + avErrToString(flush_ret));
            }
        }
    }
}

int VideoLoader::streamAll(const std::function<void(const FramePacket&)>& callback,
                           int max_frames) {
    FramePacket packet;
    int count = 0;
    while (nextFrame(packet)) {
        callback(packet);
        ++count;
        if (max_frames > 0 && count >= max_frames) {
            break;
        }
    }
    return count;
}

} // namespace forgery
