#include <omp.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <jpeglib.h>
#include <openssl/sha.h>

namespace {

struct VideoInfo {
    int width = 0;
    int height = 0;
    int frame_count = 0;
    double fps = 0.0;
    double duration_seconds = 0.0;
};

struct Frame {
    int width = 0;
    int height = 0;
    int padded_width = 0;
    int padded_height = 0;
    std::vector<unsigned char> data;
};

struct RunResult {
    std::string bench;
    std::string path;
    std::string parallelism;
    int workers = 0;
    int frame_count = 0;
    double duration_seconds = 0.0;
    double load_seconds = 0.0;
    double motion_seconds = 0.0;
    double split_seconds = 0.0;
    double motion_plus_split_seconds = 0.0;
    double seconds_per_frame = 0.0;
    int num_iframes_raw = 0;
    int num_iframes_final = 0;
    std::vector<int> raw_iframes;
    std::vector<int> final_iframes;
};

struct FrameMotion {
    int frame_idx = 0;
    double inter_cost = 0.0;
    std::vector<int32_t> mv_values;       // x,y int32 pairs, block order; matches Python detail hash.
    std::vector<int16_t> residual_values; // block-major residual pixels, RGB order.
    int mv_count = 0;
    int residual_value_count = 0;
};

struct FrameDetail {
    int frame_idx = 0;
    double inter_cost = 0.0;
    std::string mv_hash;
    std::string residual_hash;
    int mv_count = 0;
    int residual_value_count = 0;
    std::vector<int> mv_preview;
    std::vector<int> mv_full;
};

struct VideoEntry {
    std::string path;
    std::string relative_path;
    std::string bench = "video";
    double duration_seconds = 0.0;
};

struct PreprocessOptions {
    bool enabled = false;
    std::string mode = "file";
    std::string output_dir;
    double fps = 0.0;
    int width = 0;
    int height = 0;
    std::string video_codec = "libx264";
    std::string preset = "medium";
    int crf = 20;
    std::string scale_flags = "bicubic";
    bool set_sar = true;
    bool remove_audio_if_fps = true;
    int ffmpeg_threads = 0;
    std::string mapping_path;
    bool overwrite_outputs = false;
};

struct PreprocessResult {
    std::string input_path;
    std::string input_relative_path;
    std::string output_path;
    std::string output_relative_path;
    double elapsed_seconds = 0.0;
};

struct ErrorHandlingOptions {
    bool continue_on_error = false;
    bool overwrite_outputs = false;
    std::string bad_video_list;
};

struct VideoPayload {
    std::string bench;
    std::string path;
    std::string source_path;
    std::string relative_path;
    std::string video_id;
    VideoInfo info;
    std::vector<Frame> frames;
    std::vector<FrameMotion> motions;
    std::vector<double> inter_costs;
    std::vector<int> raw_iframes;
    std::vector<int> final_iframes;
    int block_size = 16;
    int me_range = 32;
    int min_p = 0;
    int max_p = 16;
    double pcost_threshold = 31566629.0;
    int workers = 0;
    std::string parallelism;
    double preprocess_seconds = 0.0;
    double load_seconds = 0.0;
    double motion_seconds = 0.0;
    double split_seconds = 0.0;
};

struct SaveResult {
    std::string video_id;
    std::string relative_path;
    std::string source_path;
    std::string processed_path;
    std::string tar_file;
    std::string index_file;
    std::string tar_path;
    std::string index_path;
    int width = 0;
    int height = 0;
    double fps = 0.0;
    int frame_count = 0;
    double duration_seconds = 0.0;
    int num_gops = 0;
    std::vector<int> selected_i_frame_indices;
    std::vector<int> raw_i_frame_indices;
    double save_seconds = 0.0;
    double preprocess_seconds = 0.0;
    double load_seconds = 0.0;
    double motion_seconds = 0.0;
    double split_seconds = 0.0;
    int workers = 0;
    std::string parallelism;
};

struct BlockMatch {
    int mv_x = 0;
    int mv_y = 0;
    double cost = 0.0;
};

constexpr int kHex2[8][2] = {
    {-1, -2}, {-2, 0}, {-1, 2}, {1, 2}, {2, 0}, {1, -2}, {-1, -2}, {-2, 0},
};
constexpr int kMod6m1[8] = {5, 0, 1, 2, 3, 4, 5, 0};
constexpr int kSquare1[9][2] = {
    {0, 0},  {0, -1}, {0, 1}, {-1, 0}, {1, 0},
    {-1, -1}, {-1, 1}, {1, -1}, {1, 1},
};

std::string shell_join(const std::vector<std::string>& args);

std::string shell_escape(const std::string& text) {
    std::string out = "'";
    for (char c : text) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    out += "'";
    return out;
}

std::string trim(std::string text) {
    auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
    return text;
}

double parse_fps(const std::string& text) {
    auto pos = text.find('/');
    if (pos == std::string::npos) {
        return std::stod(text);
    }
    double num = std::stod(text.substr(0, pos));
    double den = std::stod(text.substr(pos + 1));
    if (den == 0.0) {
        return 0.0;
    }
    return num / den;
}

VideoInfo probe_video(const std::string& path) {
    const std::string command =
        "ffprobe -v error -select_streams v:0 "
        "-show_entries stream=width,height,avg_frame_rate,nb_frames:format=duration "
        "-of default=nw=1:nk=1 " +
        shell_escape(path);

    FILE* pipe = popen(command.c_str(), "r");
    if (pipe == nullptr) {
        throw std::runtime_error("Failed to run ffprobe.");
    }

    std::vector<std::string> lines;
    char buffer[4096];
    while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        std::string line = trim(buffer);
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    const int rc = pclose(pipe);
    if (rc != 0) {
        throw std::runtime_error("ffprobe returned non-zero exit code.");
    }
    if (lines.size() < 5) {
        throw std::runtime_error("Unexpected ffprobe output.");
    }

    VideoInfo info;
    info.width = std::stoi(lines[0]);
    info.height = std::stoi(lines[1]);
    info.fps = parse_fps(lines[2]);
    info.frame_count = (lines[3] == "N/A") ? 0 : std::stoi(lines[3]);
    info.duration_seconds = std::stod(lines[4]);
    return info;
}

Frame pad_frame_edge(const std::vector<unsigned char>& raw, int width, int height, int block_size) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.padded_width = ((width + block_size - 1) / block_size) * block_size;
    frame.padded_height = ((height + block_size - 1) / block_size) * block_size;
    frame.data.resize(static_cast<size_t>(frame.padded_width) * frame.padded_height * 3);

    if (frame.padded_width == width && frame.padded_height == height) {
        frame.data = raw;
        return frame;
    }

    for (int y = 0; y < frame.padded_height; ++y) {
        const int src_y = std::min(y, height - 1);
        for (int x = 0; x < frame.padded_width; ++x) {
            const int src_x = std::min(x, width - 1);
            for (int c = 0; c < 3; ++c) {
                frame.data[(static_cast<size_t>(y) * frame.padded_width + x) * 3 + c] =
                    raw[(static_cast<size_t>(src_y) * width + src_x) * 3 + c];
            }
        }
    }
    return frame;
}

std::vector<Frame> load_frames_ffmpeg(
    const std::string& path,
    int width,
    int height,
    int block_size,
    double* load_seconds_out) {
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
    const std::string command =
        "ffmpeg -v error -nostdin -i " + shell_escape(path) + " -f rawvideo -pix_fmt rgb24 -";

    FILE* pipe = popen(command.c_str(), "r");
    if (pipe == nullptr) {
        throw std::runtime_error("Failed to run ffmpeg.");
    }

    const auto start = std::chrono::steady_clock::now();
    std::vector<Frame> frames;
    std::vector<unsigned char> raw(frame_bytes);
    while (true) {
        const size_t nread = fread(raw.data(), 1, frame_bytes, pipe);
        if (nread == 0) {
            break;
        }
        if (nread != frame_bytes) {
            pclose(pipe);
            throw std::runtime_error("Incomplete rawvideo frame from ffmpeg.");
        }
        frames.push_back(pad_frame_edge(raw, width, height, block_size));
    }

    const int rc = pclose(pipe);
    if (rc != 0) {
        throw std::runtime_error("ffmpeg returned non-zero exit code.");
    }

    const auto end = std::chrono::steady_clock::now();
    *load_seconds_out =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
    return frames;
}

std::vector<Frame> load_filtered_frames_ffmpeg(
    const std::string& path,
    const std::string& filters,
    int width,
    int height,
    int block_size,
    int ffmpeg_threads,
    double* load_seconds_out) {
    if (width <= 0 || height <= 0) {
        throw std::runtime_error("Filtered rawvideo load requires known width/height.");
    }
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
    std::vector<std::string> cmd = {"ffmpeg", "-v", "error", "-nostdin", "-i", path};
    if (!filters.empty()) {
        cmd.push_back("-vf");
        cmd.push_back(filters);
    }
    if (ffmpeg_threads > 0) {
        cmd.push_back("-threads");
        cmd.push_back(std::to_string(ffmpeg_threads));
    }
    cmd.push_back("-f");
    cmd.push_back("rawvideo");
    cmd.push_back("-pix_fmt");
    cmd.push_back("rgb24");
    cmd.push_back("-");

    FILE* pipe = popen(shell_join(cmd).c_str(), "r");
    if (pipe == nullptr) {
        throw std::runtime_error("Failed to run ffmpeg filtered rawvideo.");
    }

    const auto start = std::chrono::steady_clock::now();
    std::vector<Frame> frames;
    std::vector<unsigned char> raw(frame_bytes);
    while (true) {
        const size_t nread = fread(raw.data(), 1, frame_bytes, pipe);
        if (nread == 0) {
            break;
        }
        if (nread != frame_bytes) {
            pclose(pipe);
            throw std::runtime_error("Incomplete filtered rawvideo frame from ffmpeg.");
        }
        frames.push_back(pad_frame_edge(raw, width, height, block_size));
    }

    const int rc = pclose(pipe);
    if (rc != 0) {
        throw std::runtime_error("ffmpeg filtered rawvideo returned non-zero exit code.");
    }

    const auto end = std::chrono::steady_clock::now();
    *load_seconds_out =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
    return frames;
}

double estimate_cpp_payload_mib(int width, int height, double fps, double duration_seconds) {
    if (width <= 0 || height <= 0 || fps <= 0.0 || duration_seconds <= 0.0) {
        return 0.0;
    }
    const double frames = fps * duration_seconds;
    // Long-lived per-video payload is roughly RGB frames plus int16 residuals.
    const double bytes = frames * static_cast<double>(width) * height * 3.0 * 3.0;
    return bytes / (1024.0 * 1024.0);
}

std::string format_duration(double seconds) {
    long long total = static_cast<long long>(std::llround(std::max(0.0, seconds)));
    const long long hours = total / 3600;
    total %= 3600;
    const long long minutes = total / 60;
    const long long secs = total % 60;
    std::ostringstream os;
    os << hours << ":";
    os << std::setfill('0') << std::setw(2) << minutes << ":";
    os << std::setfill('0') << std::setw(2) << secs;
    return os.str();
}

void print_pipeline_progress(
    size_t processed_videos,
    size_t total_videos,
    const std::chrono::steady_clock::time_point& start_time,
    double processed_duration,
    double total_duration) {
    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration_cast<std::chrono::duration<double>>(now - start_time).count();
    double eta_seconds = 0.0;
    if (processed_duration > 0.0 && total_duration > processed_duration && elapsed > 0.0) {
        const double speed = processed_duration / elapsed;
        if (speed > 0.0) {
            eta_seconds = (total_duration - processed_duration) / speed;
        }
    } else if (processed_videos > 0 && total_videos > processed_videos && elapsed > 0.0) {
        const double rate = static_cast<double>(processed_videos) / elapsed;
        if (rate > 0.0) {
            eta_seconds = static_cast<double>(total_videos - processed_videos) / rate;
        }
    }

    const double percent = total_videos > 0
        ? 100.0 * static_cast<double>(processed_videos) / static_cast<double>(total_videos)
        : 100.0;
    std::cerr << "[progress] " << processed_videos << "/" << total_videos
              << " (" << std::fixed << std::setprecision(2) << percent << "%)"
              << " elapsed=" << format_duration(elapsed)
              << " eta=" << (eta_seconds > 0.0 ? format_duration(eta_seconds) : std::string("calculating"));
    if (total_duration > 0.0) {
        std::cerr << " video_duration="
                  << std::fixed << std::setprecision(1) << processed_duration
                  << "/" << total_duration << "s";
    }
    std::cerr << "\n";
}

inline double sad_block(
    const unsigned char* current,
    const unsigned char* reference,
    int stride_bytes,
    int cur_x,
    int cur_y,
    int ref_x,
    int ref_y,
    int block_size) {
    long long sad = 0;
    const int row_bytes = block_size * 3;
    const unsigned char* cur_ptr = current + static_cast<size_t>(cur_y) * stride_bytes + cur_x * 3;
    const unsigned char* ref_ptr = reference + static_cast<size_t>(ref_y) * stride_bytes + ref_x * 3;
    for (int row = 0; row < block_size; ++row) {
        const unsigned char* cur_row = cur_ptr + static_cast<size_t>(row) * stride_bytes;
        const unsigned char* ref_row = ref_ptr + static_cast<size_t>(row) * stride_bytes;
        for (int col = 0; col < row_bytes; ++col) {
            sad += std::abs(static_cast<int>(cur_row[col]) - static_cast<int>(ref_row[col]));
        }
    }
    return static_cast<double>(sad);
}

inline double cost_mv(
    const unsigned char* current,
    const unsigned char* reference,
    int stride_bytes,
    int width,
    int height,
    int cur_x,
    int cur_y,
    int mv_x,
    int mv_y,
    int block_size) {
    const int ref_x = cur_x + mv_x;
    const int ref_y = cur_y + mv_y;
    if (ref_x < 0 || ref_y < 0 || ref_x + block_size > width || ref_y + block_size > height) {
        return std::numeric_limits<double>::infinity();
    }
    const double sad = sad_block(
        current, reference, stride_bytes, cur_x, cur_y, ref_x, ref_y, block_size);
    const double mv_cost = (std::abs(mv_x) + std::abs(mv_y)) * 0.5;
    return sad + mv_cost;
}

BlockMatch search_block_hex(
    const unsigned char* current,
    const unsigned char* reference,
    int width,
    int height,
    int cur_x,
    int cur_y,
    int block_size,
    int search_range) {
    const int stride_bytes = width * 3;
    int best_x = 0;
    int best_y = 0;
    double best_cost = cost_mv(
        current, reference, stride_bytes, width, height, cur_x, cur_y, 0, 0, block_size);

    const int mv_x_min = std::max(-search_range, -cur_x);
    const int mv_x_max = std::min(search_range, width - cur_x - block_size);
    const int mv_y_min = std::max(-search_range, -cur_y);
    const int mv_y_max = std::min(search_range, height - cur_y - block_size);

    auto in_range = [&](int mv_x, int mv_y) {
        return mv_x_min <= mv_x && mv_x <= mv_x_max && mv_y_min <= mv_y && mv_y <= mv_y_max;
    };

    int best_dir = -1;
    const int base_x = best_x;
    const int base_y = best_y;
    for (int i = 0; i < 6; ++i) {
        const int mv_x = base_x + kHex2[i][0];
        const int mv_y = base_y + kHex2[i][1];
        if (!in_range(mv_x, mv_y)) {
            continue;
        }
        const double cost = cost_mv(
            current, reference, stride_bytes, width, height, cur_x, cur_y, mv_x, mv_y, block_size);
        if (cost < best_cost) {
            best_cost = cost;
            best_x = mv_x;
            best_y = mv_y;
            best_dir = i;
        }
    }

    if (best_dir >= 0) {
        int direction = best_dir;
        const int max_iterations = (search_range >> 1) - 1;
        for (int iter = 0; iter < max_iterations; ++iter) {
            bool found_better = false;
            for (int j = 0; j < 3; ++j) {
                const int idx = direction + j;
                const int mv_x = best_x + kHex2[idx][0];
                const int mv_y = best_y + kHex2[idx][1];
                if (!in_range(mv_x, mv_y)) {
                    continue;
                }
                const double cost = cost_mv(
                    current, reference, stride_bytes, width, height, cur_x, cur_y, mv_x, mv_y, block_size);
                if (cost < best_cost) {
                    best_cost = cost;
                    best_x = mv_x;
                    best_y = mv_y;
                    found_better = true;
                    direction += (j - 1);
                    direction = kMod6m1[direction + 1];
                }
            }
            if (!found_better) {
                break;
            }
        }
    }

    for (int i = 1; i < 9; ++i) {
        const int mv_x = best_x + kSquare1[i][0];
        const int mv_y = best_y + kSquare1[i][1];
        if (!in_range(mv_x, mv_y)) {
            continue;
        }
        const double cost = cost_mv(
            current, reference, stride_bytes, width, height, cur_x, cur_y, mv_x, mv_y, block_size);
        if (cost < best_cost) {
            best_cost = cost;
            best_x = mv_x;
            best_y = mv_y;
        }
    }

    BlockMatch match;
    match.mv_x = best_x;
    match.mv_y = best_y;
    match.cost = best_cost;
    return match;
}

uint64_t fnv1a64_bytes(const unsigned char* data, size_t size) {
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<uint64_t>(data[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string hash_to_hex(uint64_t hash) {
    std::ostringstream os;
    os << std::hex << std::setfill('0') << std::setw(16) << hash;
    return os.str();
}

FrameMotion compute_frame_motion(
    const Frame& current,
    const Frame& reference,
    int block_size,
    int search_range,
    int workers,
    int frame_idx) {
    const int mb_width = current.padded_width / block_size;
    const int mb_height = current.padded_height / block_size;
    const int total_blocks = mb_width * mb_height;
    const unsigned char* current_ptr = current.data.data();
    const unsigned char* reference_ptr = reference.data.data();
    const int block_value_count = block_size * block_size * 3;

    std::vector<int32_t> mv_values(static_cast<size_t>(total_blocks) * 2);
    std::vector<int16_t> residual_values(static_cast<size_t>(total_blocks) * block_value_count);
    std::vector<double> block_costs(total_blocks);

#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int block_idx = 0; block_idx < total_blocks; ++block_idx) {
        const int mb_y = block_idx / mb_width;
        const int mb_x = block_idx % mb_width;
        const int cur_x = mb_x * block_size;
        const int cur_y = mb_y * block_size;
        const BlockMatch match = search_block_hex(
            current_ptr,
            reference_ptr,
            current.padded_width,
            current.padded_height,
            cur_x,
            cur_y,
            block_size,
            search_range);
        mv_values[static_cast<size_t>(block_idx) * 2] = match.mv_x;
        mv_values[static_cast<size_t>(block_idx) * 2 + 1] = match.mv_y;
        block_costs[block_idx] = match.cost;

        const int ref_x = cur_x + match.mv_x;
        const int ref_y = cur_y + match.mv_y;
        const unsigned char* cur_block_ptr =
            current_ptr + static_cast<size_t>(cur_y) * current.padded_width * 3 + cur_x * 3;
        const unsigned char* ref_block_ptr =
            reference_ptr + static_cast<size_t>(ref_y) * current.padded_width * 3 + ref_x * 3;
        int16_t* residual_ptr = residual_values.data() + static_cast<size_t>(block_idx) * block_value_count;
        for (int row = 0; row < block_size; ++row) {
            const unsigned char* cur_row = cur_block_ptr + static_cast<size_t>(row) * current.padded_width * 3;
            const unsigned char* ref_row = ref_block_ptr + static_cast<size_t>(row) * current.padded_width * 3;
            for (int col = 0; col < block_size * 3; ++col) {
                residual_ptr[row * block_size * 3 + col] =
                    static_cast<int16_t>(static_cast<int>(cur_row[col]) - static_cast<int>(ref_row[col]));
            }
        }
    }

    double inter_cost = 0.0;
    for (double cost : block_costs) {
        inter_cost += cost;
    }

    FrameMotion motion;
    motion.frame_idx = frame_idx;
    motion.inter_cost = inter_cost;
    motion.mv_values = std::move(mv_values);
    motion.residual_values = std::move(residual_values);
    motion.mv_count = total_blocks;
    motion.residual_value_count = static_cast<int>(motion.residual_values.size());
    return motion;
}

FrameDetail make_frame_detail(const FrameMotion& motion, bool include_full_mvs) {
    FrameDetail detail;
    detail.frame_idx = motion.frame_idx;
    detail.inter_cost = motion.inter_cost;
    detail.mv_hash = hash_to_hex(fnv1a64_bytes(
        reinterpret_cast<const unsigned char*>(motion.mv_values.data()),
        motion.mv_values.size() * sizeof(int32_t)));
    detail.residual_hash = hash_to_hex(fnv1a64_bytes(
        reinterpret_cast<const unsigned char*>(motion.residual_values.data()),
        motion.residual_values.size() * sizeof(int16_t)));
    detail.mv_count = motion.mv_count;
    detail.residual_value_count = motion.residual_value_count;
    const int preview_blocks = std::min(10, motion.mv_count);
    for (int i = 0; i < preview_blocks; ++i) {
        detail.mv_preview.push_back(motion.mv_values[static_cast<size_t>(i) * 2]);
        detail.mv_preview.push_back(motion.mv_values[static_cast<size_t>(i) * 2 + 1]);
    }
    if (include_full_mvs) {
        detail.mv_full.reserve(motion.mv_values.size());
        for (int32_t value : motion.mv_values) {
            detail.mv_full.push_back(static_cast<int>(value));
        }
    }
    return detail;
}

std::vector<FrameMotion> compute_motions_for_frames(
    const std::vector<Frame>& frames,
    int block_size,
    int search_range,
    int workers,
    const std::string& parallelism) {
    if (frames.empty()) {
        throw std::runtime_error("No frames loaded.");
    }
    if (workers <= 0) {
        throw std::runtime_error("workers must be > 0.");
    }

    std::vector<FrameMotion> motions(frames.size());
    motions[0].frame_idx = 0;
    motions[0].inter_cost = 0.0;

    if (parallelism == "block") {
        for (size_t frame_idx = 1; frame_idx < frames.size(); ++frame_idx) {
            motions[frame_idx] = compute_frame_motion(
                frames[frame_idx],
                frames[frame_idx - 1],
                block_size,
                search_range,
                workers,
                static_cast<int>(frame_idx));
        }
        return motions;
    }

    if (parallelism == "frame") {
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
        for (int frame_idx = 1; frame_idx < static_cast<int>(frames.size()); ++frame_idx) {
            motions[frame_idx] = compute_frame_motion(
                frames[frame_idx],
                frames[static_cast<size_t>(frame_idx - 1)],
                block_size,
                search_range,
                1,
                frame_idx);
        }
        return motions;
    }

    throw std::runtime_error("Unknown --parallelism value: " + parallelism);
}

std::vector<FrameMotion> compute_motions_for_frame_chunk(
    const std::vector<Frame>& frames,
    const Frame* previous_frame,
    int global_start_idx,
    int block_size,
    int search_range,
    int workers,
    const std::string& parallelism) {
    if (frames.empty()) {
        return {};
    }
    if (workers <= 0) {
        throw std::runtime_error("workers must be > 0.");
    }
    if (global_start_idx < 0) {
        throw std::runtime_error("global_start_idx must be >= 0.");
    }
    if (global_start_idx > 0 && previous_frame == nullptr) {
        throw std::runtime_error("previous_frame is required for non-zero chunk start.");
    }

    std::vector<FrameMotion> motions(frames.size());
    auto compute_one = [&](int local_idx) {
        const int global_idx = global_start_idx + local_idx;
        if (global_idx == 0) {
            motions[static_cast<size_t>(local_idx)].frame_idx = 0;
            motions[static_cast<size_t>(local_idx)].inter_cost = 0.0;
            return;
        }
        const Frame& reference =
            (local_idx == 0) ? *previous_frame : frames[static_cast<size_t>(local_idx - 1)];
        motions[static_cast<size_t>(local_idx)] = compute_frame_motion(
            frames[static_cast<size_t>(local_idx)],
            reference,
            block_size,
            search_range,
            parallelism == "block" ? workers : 1,
            global_idx);
    };

    if (parallelism == "block") {
        for (int local_idx = 0; local_idx < static_cast<int>(frames.size()); ++local_idx) {
            compute_one(local_idx);
        }
        return motions;
    }

    if (parallelism == "frame") {
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
        for (int local_idx = 0; local_idx < static_cast<int>(frames.size()); ++local_idx) {
            compute_one(local_idx);
        }
        return motions;
    }

    throw std::runtime_error("Unknown --parallelism value: " + parallelism);
}

std::vector<int> select_iframes_by_pcost_threshold(
    const std::vector<double>& inter_costs, double threshold) {
    if (inter_costs.empty()) {
        throw std::runtime_error("inter_costs must be non-empty.");
    }
    std::vector<int> indices = {0};
    for (int i = 1; i < static_cast<int>(inter_costs.size()); ++i) {
        if (inter_costs[i] > threshold) {
            indices.push_back(i);
        }
    }
    return indices;
}

std::vector<int> enforce_min_max_p_frames_per_gop(
    const std::vector<int>& iframe_indices,
    int num_frames,
    int min_p_frames_per_gop,
    int max_p_frames_per_gop) {
    if (iframe_indices.empty() || iframe_indices.front() != 0) {
        throw std::runtime_error("iframe_indices must start with 0.");
    }
    if (min_p_frames_per_gop < 0 || max_p_frames_per_gop < 0) {
        throw std::runtime_error("min/max P frames per GOP must be >= 0.");
    }
    if (min_p_frames_per_gop > max_p_frames_per_gop) {
        throw std::runtime_error("min P frames per GOP cannot exceed max P frames per GOP.");
    }
    const int max_span = max_p_frames_per_gop + 1;
    std::vector<int> enforced = {0};
    int cur_i = 0;
    int raw_pos = 1;
    while (cur_i < num_frames) {
        while (raw_pos < static_cast<int>(iframe_indices.size()) && iframe_indices[raw_pos] <= cur_i) {
            ++raw_pos;
        }

        int next_i = num_frames;
        bool found_raw_split = false;
        while (raw_pos < static_cast<int>(iframe_indices.size())) {
            const int candidate = iframe_indices[raw_pos];
            if ((candidate - cur_i - 1) < min_p_frames_per_gop) {
                ++raw_pos;
                continue;
            }
            if ((candidate - cur_i - 1) > max_p_frames_per_gop) {
                next_i = cur_i + max_span;
            } else {
                next_i = candidate;
                ++raw_pos;
            }
            found_raw_split = true;
            break;
        }

        if (!found_raw_split) {
            while ((num_frames - cur_i - 1) > max_p_frames_per_gop) {
                cur_i += max_span;
                enforced.push_back(cur_i);
            }
            break;
        }

        if (next_i >= num_frames) {
            break;
        }
        enforced.push_back(next_i);
        cur_i = next_i;
    }
    return enforced;
}

std::string json_escape(const std::string& text) {
    std::ostringstream os;
    for (unsigned char c : text) {
        switch (c) {
            case '"':
                os << "\\\"";
                break;
            case '\\':
                os << "\\\\";
                break;
            case '\b':
                os << "\\b";
                break;
            case '\f':
                os << "\\f";
                break;
            case '\n':
                os << "\\n";
                break;
            case '\r':
                os << "\\r";
                break;
            case '\t':
                os << "\\t";
                break;
            default:
                if (c < 0x20) {
                    os << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                       << static_cast<int>(c) << std::dec << std::setfill(' ');
                } else {
                    os << static_cast<char>(c);
                }
        }
    }
    return os.str();
}

std::string int_array_to_json(const std::vector<int>& values) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        os << values[i];
        if (i + 1 != values.size()) {
            os << ",";
        }
    }
    os << "]";
    return os.str();
}

std::string double_array_to_json(const std::vector<double>& values) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        os << values[i];
        if (i + 1 != values.size()) {
            os << ",";
        }
    }
    os << "]";
    return os.str();
}

std::string basename_no_ext(const std::string& path) {
    std::filesystem::path fs_path(path);
    return fs_path.stem().string();
}

std::string basename_path(const std::string& path) {
    return std::filesystem::path(path).filename().string();
}

std::string make_video_id(const std::string& video_path, const std::string& relative_path, const std::string& mode) {
    const std::string stem = basename_no_ext(video_path);
    if (mode == "stem") {
        return stem;
    }
    if (mode == "relpath_hash") {
        const std::string rel = relative_path.empty() ? basename_path(video_path) : relative_path;
        unsigned char digest[SHA_DIGEST_LENGTH];
        SHA1(reinterpret_cast<const unsigned char*>(rel.data()), rel.size(), digest);
        std::ostringstream os;
        os << stem << "-";
        for (int i = 0; i < 4; ++i) {
            os << std::hex << std::setfill('0') << std::setw(2)
               << static_cast<int>(digest[i]);
        }
        return os.str();
    }
    throw std::runtime_error("Unknown --video-id-mode value: " + mode);
}

std::string replace_extension_mp4(const std::string& relative_path) {
    std::filesystem::path rel(relative_path);
    rel.replace_extension(".mp4");
    return rel.generic_string();
}

std::string shell_join(const std::vector<std::string>& args) {
    std::ostringstream os;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) {
            os << " ";
        }
        os << shell_escape(args[i]);
    }
    return os.str();
}

void append_line_atomic(const std::string& path, const std::string& line) {
    if (path.empty()) {
        return;
    }
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    std::ofstream out(path, std::ios::app);
    if (!out) {
        throw std::runtime_error("Failed to append: " + path);
    }
    out << line << "\n";
}

void remove_existing_file_or_throw(const std::string& path) {
    if (path.empty() || !std::filesystem::exists(path)) {
        return;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (ec) {
        throw std::runtime_error("Failed to remove existing output: " + path + ": " + ec.message());
    }
}

std::string bad_video_to_json(
    const VideoEntry& entry,
    size_t input_index,
    const std::string& error_message) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "{"
       << "\"type\":\"bad_video\","
       << "\"input_index\":" << input_index << ","
       << "\"path\":\"" << json_escape(entry.path) << "\","
       << "\"relative_path\":\"" << json_escape(entry.relative_path) << "\","
       << "\"bench\":\"" << json_escape(entry.bench) << "\","
       << "\"duration_seconds\":" << entry.duration_seconds << ","
       << "\"error\":\"" << json_escape(error_message) << "\""
       << "}";
    return os.str();
}

void record_bad_video(
    const ErrorHandlingOptions& options,
    const VideoEntry& entry,
    size_t input_index,
    const std::string& error_message) {
    if (options.bad_video_list.empty()) {
        return;
    }
    append_line_atomic(options.bad_video_list, bad_video_to_json(entry, input_index, error_message));
}

std::string preprocess_result_to_json(const PreprocessResult& result) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "{"
       << "\"type\":\"preprocess\","
       << "\"input_path\":\"" << json_escape(result.input_path) << "\","
       << "\"input_relative_path\":\"" << json_escape(result.input_relative_path) << "\","
       << "\"output_path\":\"" << json_escape(result.output_path) << "\","
       << "\"output_relative_path\":\"" << json_escape(result.output_relative_path) << "\","
       << "\"output_ext\":\".mp4\","
       << "\"elapsed_seconds\":" << result.elapsed_seconds
       << "}";
    return os.str();
}

std::string build_preprocess_filter(const PreprocessOptions& opts) {
    std::vector<std::string> filters;
    if (opts.fps > 0.0) {
        std::ostringstream fps_os;
        fps_os << std::setprecision(12) << opts.fps;
        filters.push_back("fps=" + fps_os.str());
    }
    if (opts.width > 0 && opts.height > 0) {
        filters.push_back(
            "scale=" + std::to_string(opts.width) + ":" + std::to_string(opts.height) +
            ":flags=" + opts.scale_flags);
        if (opts.set_sar) {
            filters.push_back("setsar=1");
        }
    }

    std::ostringstream filter_os;
    for (size_t i = 0; i < filters.size(); ++i) {
        if (i > 0) {
            filter_os << ",";
        }
        filter_os << filters[i];
    }
    return filter_os.str();
}

PreprocessResult preprocess_video_ffmpeg(const VideoEntry& entry, const PreprocessOptions& opts) {
    if (!opts.enabled) {
        throw std::runtime_error("preprocess_video_ffmpeg called while preprocess is disabled.");
    }
    if (opts.output_dir.empty()) {
        throw std::runtime_error("--preprocess-output-dir is required when --run-preprocess.");
    }
    if (opts.fps <= 0.0 && (opts.width <= 0 || opts.height <= 0)) {
        throw std::runtime_error("Preprocess requires --fps and/or --width/--height.");
    }
    if ((opts.width <= 0) != (opts.height <= 0)) {
        throw std::runtime_error("--width and --height must be specified together.");
    }

    const std::string input_rel =
        entry.relative_path.empty() ? basename_path(entry.path) : entry.relative_path;
    const std::string output_rel = replace_extension_mp4(input_rel);
    const std::string output_path = (std::filesystem::path(opts.output_dir) / output_rel).string();
    if (std::filesystem::exists(output_path)) {
        if (!opts.overwrite_outputs) {
            throw std::runtime_error("Refusing to overwrite existing preprocess output: " + output_path);
        }
        remove_existing_file_or_throw(output_path);
    }
    std::filesystem::create_directories(std::filesystem::path(output_path).parent_path());

    const std::string filters = build_preprocess_filter(opts);

    std::vector<std::string> cmd = {"ffmpeg", "-nostdin", "-v", "error", "-i", entry.path};
    if (!filters.empty()) {
        cmd.push_back("-vf");
        cmd.push_back(filters);
    }
    cmd.push_back("-c:v");
    cmd.push_back(opts.video_codec);
    cmd.push_back("-preset");
    cmd.push_back(opts.preset);
    cmd.push_back("-crf");
    cmd.push_back(std::to_string(opts.crf));
    if (opts.ffmpeg_threads > 0) {
        cmd.push_back("-threads");
        cmd.push_back(std::to_string(opts.ffmpeg_threads));
    }
    if (opts.fps > 0.0 && opts.remove_audio_if_fps) {
        cmd.push_back("-an");
    } else {
        cmd.push_back("-c:a");
        cmd.push_back("copy");
    }
    cmd.push_back("-y");
    cmd.push_back(output_path);

    const auto start = std::chrono::steady_clock::now();
    const int rc = std::system(shell_join(cmd).c_str());
    if (rc != 0) {
        throw std::runtime_error("ffmpeg preprocess failed for: " + entry.path);
    }
    const auto end = std::chrono::steady_clock::now();

    PreprocessResult result;
    result.input_path = entry.path;
    result.input_relative_path = input_rel;
    result.output_path = output_path;
    result.output_relative_path = output_rel;
    result.elapsed_seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
    append_line_atomic(opts.mapping_path, preprocess_result_to_json(result));
    return result;
}

std::vector<unsigned char> extract_original_rgb(const Frame& frame) {
    std::vector<unsigned char> rgb(static_cast<size_t>(frame.width) * frame.height * 3);
    for (int y = 0; y < frame.height; ++y) {
        const unsigned char* src =
            frame.data.data() + static_cast<size_t>(y) * frame.padded_width * 3;
        unsigned char* dst = rgb.data() + static_cast<size_t>(y) * frame.width * 3;
        std::memcpy(dst, src, static_cast<size_t>(frame.width) * 3);
    }
    return rgb;
}

std::vector<unsigned char> encode_jpeg_rgb(
    const std::vector<unsigned char>& rgb,
    int width,
    int height,
    int quality) {
    if (width <= 0 || height <= 0) {
        throw std::runtime_error("Invalid JPEG dimensions.");
    }
    if (rgb.size() != static_cast<size_t>(width) * height * 3) {
        throw std::runtime_error("RGB buffer size does not match JPEG dimensions.");
    }

    jpeg_compress_struct cinfo;
    jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);

    unsigned char* outbuffer = nullptr;
    unsigned long outsize = 0;
    jpeg_mem_dest(&cinfo, &outbuffer, &outsize);

    cinfo.image_width = static_cast<JDIMENSION>(width);
    cinfo.image_height = static_cast<JDIMENSION>(height);
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_RGB;

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, std::max(1, std::min(100, quality)), TRUE);
    jpeg_start_compress(&cinfo, TRUE);

    while (cinfo.next_scanline < cinfo.image_height) {
        JSAMPROW row_pointer[1];
        row_pointer[0] = const_cast<unsigned char*>(
            rgb.data() + static_cast<size_t>(cinfo.next_scanline) * width * 3);
        jpeg_write_scanlines(&cinfo, row_pointer, 1);
    }

    jpeg_finish_compress(&cinfo);
    std::vector<unsigned char> encoded(outbuffer, outbuffer + outsize);
    jpeg_destroy_compress(&cinfo);
    std::free(outbuffer);
    return encoded;
}

std::vector<unsigned char> encode_frame_jpeg(const Frame& frame, int quality) {
    return encode_jpeg_rgb(extract_original_rgb(frame), frame.width, frame.height, quality);
}

std::vector<unsigned char> encode_residual_jpeg(
    const FrameMotion& motion,
    int width,
    int height,
    int block_size,
    int quality) {
    const int mb_width = (width + block_size - 1) / block_size;
    const int mb_height = (height + block_size - 1) / block_size;
    const int block_value_count = block_size * block_size * 3;
    const size_t expected_values = static_cast<size_t>(mb_width) * mb_height * block_value_count;
    if (motion.residual_values.size() != expected_values) {
        throw std::runtime_error("Residual buffer size does not match frame dimensions.");
    }

    std::vector<unsigned char> residual_rgb(static_cast<size_t>(width) * height * 3);
    for (int mb_y = 0; mb_y < mb_height; ++mb_y) {
        for (int mb_x = 0; mb_x < mb_width; ++mb_x) {
            const int block_idx = mb_y * mb_width + mb_x;
            const int y0 = mb_y * block_size;
            const int x0 = mb_x * block_size;
            const int ymax = std::min(block_size, height - y0);
            const int xmax = std::min(block_size, width - x0);
            const int16_t* block =
                motion.residual_values.data() + static_cast<size_t>(block_idx) * block_value_count;
            for (int y = 0; y < ymax; ++y) {
                for (int x = 0; x < xmax; ++x) {
                    for (int c = 0; c < 3; ++c) {
                        const int src_idx = (y * block_size + x) * 3 + c;
                        const int dst_idx = ((y0 + y) * width + (x0 + x)) * 3 + c;
                        int value = (static_cast<int>(block[src_idx]) + 255) / 2;
                        value = std::max(0, std::min(255, value));
                        residual_rgb[static_cast<size_t>(dst_idx)] = static_cast<unsigned char>(value);
                    }
                }
            }
        }
    }

    return encode_jpeg_rgb(residual_rgb, width, height, quality);
}

std::vector<unsigned char> encode_motion_vectors_bin(const FrameMotion& motion) {
    if (motion.mv_values.size() % 2 != 0) {
        throw std::runtime_error("Motion vector buffer length must be even.");
    }
    std::vector<unsigned char> out(motion.mv_values.size() * sizeof(int16_t));
    for (size_t i = 0; i < motion.mv_values.size(); ++i) {
        const int value_i32 = motion.mv_values[i];
        if (value_i32 < std::numeric_limits<int16_t>::min() ||
            value_i32 > std::numeric_limits<int16_t>::max()) {
            throw std::runtime_error("Motion vector value is outside int16 range.");
        }
        const int16_t value = static_cast<int16_t>(value_i32);
        out[i * 2] = static_cast<unsigned char>(value & 0xff);
        out[i * 2 + 1] = static_cast<unsigned char>((value >> 8) & 0xff);
    }
    return out;
}

void write_octal(char* dest, size_t len, uint64_t value) {
    std::snprintf(dest, len, "%0*llo", static_cast<int>(len - 1), static_cast<unsigned long long>(value));
}

struct TarFileInfo {
    uint64_t offset = 0;
    uint64_t size = 0;
};

class SimpleTarWriter {
   public:
    explicit SimpleTarWriter(const std::string& path) : out_(path, std::ios::binary), pos_(0) {
        if (!out_) {
            throw std::runtime_error("Failed to open tar output: " + path);
        }
    }

    TarFileInfo add_file(const std::string& name, const std::vector<unsigned char>& payload) {
        if (name.size() > 100) {
            throw std::runtime_error("Tar member name is too long for ustar header: " + name);
        }

        char header[512];
        std::memset(header, 0, sizeof(header));
        std::memcpy(header, name.data(), name.size());
        write_octal(header + 100, 8, 0644);
        write_octal(header + 108, 8, 0);
        write_octal(header + 116, 8, 0);
        write_octal(header + 124, 12, payload.size());
        write_octal(header + 136, 12, 0);
        std::memset(header + 148, ' ', 8);
        header[156] = '0';
        std::memcpy(header + 257, "ustar", 5);
        std::memcpy(header + 263, "00", 2);

        unsigned int checksum = 0;
        for (unsigned char c : header) {
            checksum += c;
        }
        std::snprintf(header + 148, 8, "%06o", checksum);
        header[154] = '\0';
        header[155] = ' ';

        const uint64_t data_offset = pos_ + 512;
        out_.write(header, sizeof(header));
        pos_ += 512;
        if (!payload.empty()) {
            out_.write(reinterpret_cast<const char*>(payload.data()), payload.size());
            pos_ += payload.size();
        }
        const size_t padding = (512 - (payload.size() % 512)) % 512;
        if (padding > 0) {
            char zero[512];
            std::memset(zero, 0, sizeof(zero));
            out_.write(zero, padding);
            pos_ += padding;
        }
        if (!out_) {
            throw std::runtime_error("Failed while writing tar payload.");
        }
        return TarFileInfo{data_offset, static_cast<uint64_t>(payload.size())};
    }

    void close() {
        if (closed_) {
            return;
        }
        char zero[1024];
        std::memset(zero, 0, sizeof(zero));
        out_.write(zero, sizeof(zero));
        pos_ += sizeof(zero);
        out_.close();
        closed_ = true;
    }

    ~SimpleTarWriter() {
        if (!closed_) {
            try {
                close();
            } catch (...) {
            }
        }
    }

   private:
    std::ofstream out_;
    uint64_t pos_;
    bool closed_ = false;
};

std::string gop_entry_to_json(
    int gop_idx,
    int num_frames,
    int i_frame_idx,
    const TarFileInfo& i_info,
    const std::vector<int>& p_frame_indices,
    const std::vector<TarFileInfo>& mv_infos,
    const std::vector<TarFileInfo>& res_infos) {
    std::ostringstream gop_prefix_stream;
    gop_prefix_stream << "gop_" << std::setfill('0') << std::setw(6) << gop_idx;
    const std::string gop_prefix = gop_prefix_stream.str();
    std::ostringstream os;
    os << "{\"type\":\"gop\","
       << "\"gop_idx\":" << gop_idx << ","
       << "\"num_frames\":" << num_frames << ","
       << "\"i_frame_idx\":" << i_frame_idx << ","
       << "\"i_frame_path\":\"" << gop_prefix << "/i_frame.jpg\","
       << "\"i_frame_offset\":" << i_info.offset << ","
       << "\"i_frame_size\":" << i_info.size << ","
       << "\"p_frames\":[";
    for (size_t p_idx = 0; p_idx < p_frame_indices.size(); ++p_idx) {
        if (p_idx > 0) {
            os << ",";
        }
        std::ostringstream p_name;
        p_name << gop_prefix << "/p_" << std::setfill('0') << std::setw(4) << p_idx;
        os << "{\"p_idx\":" << p_idx << ","
           << "\"frame_idx\":" << p_frame_indices[p_idx] << ","
           << "\"mv_path\":\"" << p_name.str() << "_mv.bin\","
           << "\"mv_offset\":" << mv_infos[p_idx].offset << ","
           << "\"mv_size\":" << mv_infos[p_idx].size << ","
           << "\"res_path\":\"" << p_name.str() << "_res.jpg\","
           << "\"res_offset\":" << res_infos[p_idx].offset << ","
           << "\"res_size\":" << res_infos[p_idx].size << "}";
    }
    os << "]}";
    return os.str();
}

std::string metadata_to_json_values(
    const std::string& video_id,
    const std::string& relative_path,
    const VideoInfo& info,
    int frame_count,
    int num_gops,
    int me_range,
    int block_size,
    const std::vector<double>& inter_costs,
    const std::vector<int>& raw_iframes,
    const std::vector<int>& final_iframes,
    int min_p,
    int max_p,
    double pcost_threshold,
    const std::string& parallelism,
    const std::string& source_path,
    double preprocess_seconds) {
    std::vector<double> zeros(static_cast<size_t>(frame_count), 0.0);
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "{\"type\":\"metadata\","
       << "\"video_id\":\"" << json_escape(video_id) << "\","
       << "\"relative_path\":\"" << json_escape(relative_path) << "\","
       << "\"width\":" << info.width << ","
       << "\"height\":" << info.height << ","
       << "\"fps\":" << info.fps << ","
       << "\"frame_count\":" << frame_count << ","
       << "\"duration_seconds\":" << info.duration_seconds << ","
       << "\"num_gops\":" << num_gops << ","
       << "\"encoder_params\":{"
       << "\"keyint_max\":250000000,"
       << "\"keyint_min\":0,"
       << "\"scenecut\":40,"
       << "\"me_range\":" << me_range << ","
       << "\"block_size\":" << block_size << ","
       << "\"scenecut_inter_cost_scale\":1.0},"
       << "\"intra_frame_costs\":" << double_array_to_json(zeros) << ","
       << "\"inter_frame_costs\":" << double_array_to_json(inter_costs) << ","
       << "\"iframe_selection\":\"pcost_threshold\","
       << "\"pcost_threshold\":" << pcost_threshold << ","
       << "\"selected_i_frame_indices\":" << int_array_to_json(final_iframes) << ","
       << "\"selected_i_frame_indices_pcost_threshold_raw\":" << int_array_to_json(raw_iframes) << ","
       << "\"min_p_frames_per_gop\":" << min_p << ","
       << "\"max_p_frames_per_gop\":" << max_p << ","
       << "\"iframe_selection_postprocess\":\"enforce_min_max_p_frames_per_gop\","
       << "\"implementation\":\"cpp_motion_split_bench\","
       << "\"parallelism\":\"" << json_escape(parallelism) << "\","
       << "\"source_path\":\"" << json_escape(source_path) << "\","
       << "\"preprocess_seconds\":" << preprocess_seconds << "}";
    return os.str();
}

std::string metadata_to_json(const VideoPayload& payload, int num_gops) {
    return metadata_to_json_values(
        payload.video_id,
        payload.relative_path,
        payload.info,
        static_cast<int>(payload.frames.size()),
        num_gops,
        payload.me_range,
        payload.block_size,
        payload.inter_costs,
        payload.raw_iframes,
        payload.final_iframes,
        payload.min_p,
        payload.max_p,
        payload.pcost_threshold,
        payload.parallelism,
        payload.source_path,
        payload.preprocess_seconds);
}

SaveResult save_payload_to_gop(
    VideoPayload payload,
    const std::string& output_dir,
    int jpeg_quality,
    int residual_jpeg_quality,
    bool overwrite_outputs) {
    const auto start = std::chrono::steady_clock::now();
    std::filesystem::create_directories(output_dir);
    const std::string tar_file = payload.video_id + ".tar";
    const std::string index_file = payload.video_id + "_index.jsonl";
    const std::string tar_path = (std::filesystem::path(output_dir) / tar_file).string();
    const std::string index_path = (std::filesystem::path(output_dir) / index_file).string();
    if (std::filesystem::exists(tar_path) || std::filesystem::exists(index_path)) {
        if (!overwrite_outputs) {
            throw std::runtime_error("Refusing to overwrite existing GOP output for video_id=" + payload.video_id);
        }
        remove_existing_file_or_throw(tar_path);
        remove_existing_file_or_throw(index_path);
    }

    SimpleTarWriter tar(tar_path);
    std::vector<std::string> gop_json_rows;
    int gop_count = 0;

    for (size_t gop_idx = 0; gop_idx < payload.final_iframes.size(); ++gop_idx) {
        const int i_frame_idx = payload.final_iframes[gop_idx];
        const int next_i = (gop_idx + 1 < payload.final_iframes.size())
            ? payload.final_iframes[gop_idx + 1]
            : static_cast<int>(payload.frames.size());
        if (i_frame_idx < 0 || next_i <= i_frame_idx || next_i > static_cast<int>(payload.frames.size())) {
            throw std::runtime_error("Invalid GOP frame range during save.");
        }

        std::ostringstream gop_prefix_os;
        gop_prefix_os << "gop_" << std::setfill('0') << std::setw(6) << gop_idx;
        const std::string gop_prefix = gop_prefix_os.str();

        const std::vector<unsigned char> i_jpeg = encode_frame_jpeg(payload.frames[i_frame_idx], jpeg_quality);
        const TarFileInfo i_info = tar.add_file(gop_prefix + "/i_frame.jpg", i_jpeg);

        std::vector<int> p_frame_indices;
        std::vector<TarFileInfo> mv_infos;
        std::vector<TarFileInfo> res_infos;
        for (int frame_idx = i_frame_idx + 1; frame_idx < next_i; ++frame_idx) {
            const FrameMotion& motion = payload.motions[frame_idx];
            std::ostringstream p_name;
            p_name << gop_prefix << "/p_" << std::setfill('0') << std::setw(4)
                   << (frame_idx - i_frame_idx - 1);
            const std::vector<unsigned char> mv_bytes = encode_motion_vectors_bin(motion);
            const std::vector<unsigned char> res_jpeg = encode_residual_jpeg(
                motion,
                payload.info.width,
                payload.info.height,
                payload.block_size,
                residual_jpeg_quality);

            p_frame_indices.push_back(frame_idx);
            mv_infos.push_back(tar.add_file(p_name.str() + "_mv.bin", mv_bytes));
            res_infos.push_back(tar.add_file(p_name.str() + "_res.jpg", res_jpeg));
        }

        gop_json_rows.push_back(gop_entry_to_json(
            static_cast<int>(gop_idx),
            next_i - i_frame_idx,
            i_frame_idx,
            i_info,
            p_frame_indices,
            mv_infos,
            res_infos));
        ++gop_count;
    }

    tar.close();

    std::ofstream index_out(index_path);
    if (!index_out) {
        throw std::runtime_error("Failed to open index output: " + index_path);
    }
    index_out << metadata_to_json(payload, gop_count) << "\n";
    for (const std::string& row : gop_json_rows) {
        index_out << row << "\n";
    }
    index_out.close();

    const auto end = std::chrono::steady_clock::now();
    SaveResult result;
    result.video_id = payload.video_id;
    result.relative_path = payload.relative_path;
    result.source_path = payload.source_path;
    result.processed_path = payload.path;
    result.tar_file = tar_file;
    result.index_file = index_file;
    result.tar_path = tar_path;
    result.index_path = index_path;
    result.width = payload.info.width;
    result.height = payload.info.height;
    result.fps = payload.info.fps;
    result.frame_count = static_cast<int>(payload.frames.size());
    result.duration_seconds = payload.info.duration_seconds;
    result.num_gops = gop_count;
    result.selected_i_frame_indices = payload.final_iframes;
    result.raw_i_frame_indices = payload.raw_iframes;
    result.save_seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
    result.preprocess_seconds = payload.preprocess_seconds;
    result.load_seconds = payload.load_seconds;
    result.motion_seconds = payload.motion_seconds;
    result.split_seconds = payload.split_seconds;
    result.workers = payload.workers;
    result.parallelism = payload.parallelism;
    return result;
}

SaveResult save_streaming_video_to_gop(
    const VideoEntry& entry,
    VideoInfo info,
    const std::string& output_dir,
    const std::string& source_path,
    const std::string& processed_path,
    const std::string& video_id_path,
    double preprocess_seconds,
    const std::string& filters,
    int ffmpeg_threads,
    int workers,
    const std::string& parallelism,
    int block_size,
    int me_range,
    double pcost_threshold,
    int min_p,
    int max_p,
    const std::string& video_id_mode,
    int jpeg_quality,
    int residual_jpeg_quality,
    int stream_chunk_frames,
    bool overwrite_outputs) {
    if (stream_chunk_frames <= 0) {
        throw std::runtime_error("--stream-chunk-frames must be > 0.");
    }
    if (info.width <= 0 || info.height <= 0) {
        throw std::runtime_error("Streaming GOP save requires known width/height.");
    }

    const auto total_start = std::chrono::steady_clock::now();
    std::filesystem::create_directories(output_dir);
    const std::string rel_path = entry.relative_path.empty() ? basename_path(entry.path) : entry.relative_path;
    const std::string source_path_for_meta = source_path.empty() ? entry.path : source_path;
    const std::string video_id =
        make_video_id(video_id_path.empty() ? entry.path : video_id_path, rel_path, video_id_mode);
    const std::string tar_file = video_id + ".tar";
    const std::string index_file = video_id + "_index.jsonl";
    const std::string tar_path = (std::filesystem::path(output_dir) / tar_file).string();
    const std::string index_path = (std::filesystem::path(output_dir) / index_file).string();
    if (std::filesystem::exists(tar_path) || std::filesystem::exists(index_path)) {
        if (!overwrite_outputs) {
            throw std::runtime_error("Refusing to overwrite existing GOP output for video_id=" + video_id);
        }
        remove_existing_file_or_throw(tar_path);
        remove_existing_file_or_throw(index_path);
    }

    const size_t frame_bytes = static_cast<size_t>(info.width) * info.height * 3;
    std::vector<std::string> cmd = {"ffmpeg", "-v", "error", "-nostdin", "-i", entry.path};
    if (!filters.empty()) {
        cmd.push_back("-vf");
        cmd.push_back(filters);
    }
    if (ffmpeg_threads > 0) {
        cmd.push_back("-threads");
        cmd.push_back(std::to_string(ffmpeg_threads));
    }
    cmd.push_back("-f");
    cmd.push_back("rawvideo");
    cmd.push_back("-pix_fmt");
    cmd.push_back("rgb24");
    cmd.push_back("-");

    FILE* pipe = popen(shell_join(cmd).c_str(), "r");
    if (pipe == nullptr) {
        throw std::runtime_error("Failed to run ffmpeg streaming rawvideo.");
    }

    const double estimated_chunk_payload_mib =
        static_cast<double>(stream_chunk_frames) * info.width * info.height * 3.0 * 3.0 / (1024.0 * 1024.0);
    std::cerr << "[stream] " << entry.path
              << " chunk_frames=" << stream_chunk_frames
              << " estimated_chunk_payload_mib=" << std::fixed << std::setprecision(1)
              << estimated_chunk_payload_mib << "\n";

    double load_seconds = 0.0;
    double motion_seconds = 0.0;
    double split_seconds = 0.0;
    double save_seconds = 0.0;

    SimpleTarWriter tar(tar_path);
    std::vector<std::string> gop_json_rows;
    std::vector<double> inter_costs;
    if (info.frame_count > 0) {
        inter_costs.reserve(static_cast<size_t>(info.frame_count));
    }
    std::vector<int> raw_iframes;
    std::vector<int> final_iframes;

    int current_gop_idx = 0;
    int current_i_frame_idx = -1;
    TarFileInfo current_i_info;
    std::vector<int> current_p_frame_indices;
    std::vector<TarFileInfo> current_mv_infos;
    std::vector<TarFileInfo> current_res_infos;

    auto gop_prefix_for_idx = [](int gop_idx) {
        std::ostringstream os;
        os << "gop_" << std::setfill('0') << std::setw(6) << gop_idx;
        return os.str();
    };

    auto flush_current_gop = [&]() {
        if (current_i_frame_idx < 0) {
            return;
        }
        const auto save_start = std::chrono::steady_clock::now();
        gop_json_rows.push_back(gop_entry_to_json(
            current_gop_idx,
            1 + static_cast<int>(current_p_frame_indices.size()),
            current_i_frame_idx,
            current_i_info,
            current_p_frame_indices,
            current_mv_infos,
            current_res_infos));
        const auto save_end = std::chrono::steady_clock::now();
        save_seconds +=
            std::chrono::duration_cast<std::chrono::duration<double>>(save_end - save_start).count();
        ++current_gop_idx;
        current_i_frame_idx = -1;
        current_p_frame_indices.clear();
        current_mv_infos.clear();
        current_res_infos.clear();
    };

    auto start_new_gop = [&](int frame_idx, const Frame& frame) {
        const auto save_start = std::chrono::steady_clock::now();
        const std::string gop_prefix = gop_prefix_for_idx(current_gop_idx);
        const std::vector<unsigned char> i_jpeg = encode_frame_jpeg(frame, jpeg_quality);
        current_i_info = tar.add_file(gop_prefix + "/i_frame.jpg", i_jpeg);
        current_i_frame_idx = frame_idx;
        const auto save_end = std::chrono::steady_clock::now();
        save_seconds +=
            std::chrono::duration_cast<std::chrono::duration<double>>(save_end - save_start).count();
    };

    auto add_p_frame = [&](int frame_idx, const FrameMotion& motion) {
        const auto save_start = std::chrono::steady_clock::now();
        const std::string gop_prefix = gop_prefix_for_idx(current_gop_idx);
        std::ostringstream p_name;
        p_name << gop_prefix << "/p_" << std::setfill('0') << std::setw(4)
               << current_p_frame_indices.size();
        const std::vector<unsigned char> mv_bytes = encode_motion_vectors_bin(motion);
        const std::vector<unsigned char> res_jpeg = encode_residual_jpeg(
            motion,
            info.width,
            info.height,
            block_size,
            residual_jpeg_quality);
        current_p_frame_indices.push_back(frame_idx);
        current_mv_infos.push_back(tar.add_file(p_name.str() + "_mv.bin", mv_bytes));
        current_res_infos.push_back(tar.add_file(p_name.str() + "_res.jpg", res_jpeg));
        const auto save_end = std::chrono::steady_clock::now();
        save_seconds +=
            std::chrono::duration_cast<std::chrono::duration<double>>(save_end - save_start).count();
    };

    Frame previous_frame;
    bool has_previous_frame = false;
    int next_frame_idx = 0;
    int chunk_start_idx = 0;
    std::vector<Frame> chunk;
    chunk.reserve(static_cast<size_t>(stream_chunk_frames));

    auto process_chunk = [&](std::vector<Frame>& frames, int global_start_idx) {
        if (frames.empty()) {
            return;
        }
        const auto motion_start = std::chrono::steady_clock::now();
        std::vector<FrameMotion> motions = compute_motions_for_frame_chunk(
            frames,
            has_previous_frame ? &previous_frame : nullptr,
            global_start_idx,
            block_size,
            me_range,
            workers,
            parallelism);
        const auto motion_end = std::chrono::steady_clock::now();
        motion_seconds +=
            std::chrono::duration_cast<std::chrono::duration<double>>(motion_end - motion_start).count();

        for (int local_idx = 0; local_idx < static_cast<int>(frames.size()); ++local_idx) {
            FrameMotion motion = std::move(motions[static_cast<size_t>(local_idx)]);
            const int global_idx = global_start_idx + local_idx;
            const double inter_cost = (global_idx == 0) ? 0.0 : motion.inter_cost;
            inter_costs.push_back(inter_cost);

            const auto split_start = std::chrono::steady_clock::now();
            const bool first_frame = global_idx == 0;
            const bool raw_iframe = !first_frame && inter_cost > pcost_threshold;
            const bool split_due_to_scene =
                raw_iframe && current_p_frame_indices.size() >= static_cast<size_t>(min_p);
            const bool split_due_to_cap =
                !first_frame && current_p_frame_indices.size() >= static_cast<size_t>(max_p);
            if (first_frame) {
                raw_iframes.push_back(0);
                final_iframes.push_back(0);
            } else if (raw_iframe) {
                raw_iframes.push_back(global_idx);
            }
            if (!first_frame && (split_due_to_scene || split_due_to_cap)) {
                final_iframes.push_back(global_idx);
            }
            const auto split_end = std::chrono::steady_clock::now();
            split_seconds +=
                std::chrono::duration_cast<std::chrono::duration<double>>(split_end - split_start).count();

            if (first_frame) {
                start_new_gop(global_idx, frames[static_cast<size_t>(local_idx)]);
            } else if (split_due_to_scene || split_due_to_cap) {
                flush_current_gop();
                start_new_gop(global_idx, frames[static_cast<size_t>(local_idx)]);
            } else {
                add_p_frame(global_idx, motion);
            }
        }
    };

    std::vector<unsigned char> raw(frame_bytes);
    while (true) {
        if (chunk.empty()) {
            chunk_start_idx = next_frame_idx;
        }
        const auto read_start = std::chrono::steady_clock::now();
        const size_t nread = fread(raw.data(), 1, frame_bytes, pipe);
        const auto read_end = std::chrono::steady_clock::now();
        load_seconds +=
            std::chrono::duration_cast<std::chrono::duration<double>>(read_end - read_start).count();
        if (nread == 0) {
            break;
        }
        if (nread != frame_bytes) {
            pclose(pipe);
            throw std::runtime_error("Incomplete streaming rawvideo frame from ffmpeg.");
        }
        const auto pad_start = std::chrono::steady_clock::now();
        chunk.push_back(pad_frame_edge(raw, info.width, info.height, block_size));
        const auto pad_end = std::chrono::steady_clock::now();
        load_seconds +=
            std::chrono::duration_cast<std::chrono::duration<double>>(pad_end - pad_start).count();
        ++next_frame_idx;

        if (static_cast<int>(chunk.size()) >= stream_chunk_frames) {
            process_chunk(chunk, chunk_start_idx);
            previous_frame = std::move(chunk.back());
            has_previous_frame = true;
            chunk.clear();
        }
    }

    if (!chunk.empty()) {
        process_chunk(chunk, chunk_start_idx);
        previous_frame = std::move(chunk.back());
        has_previous_frame = true;
        chunk.clear();
    }

    const int rc = pclose(pipe);
    if (rc != 0) {
        throw std::runtime_error("ffmpeg streaming rawvideo returned non-zero exit code.");
    }
    if (next_frame_idx == 0) {
        throw std::runtime_error("No frames loaded.");
    }

    flush_current_gop();
    if (info.frame_count <= 0) {
        info.frame_count = next_frame_idx;
    }
    if (info.duration_seconds <= 0.0 && info.fps > 0.0) {
        info.duration_seconds = static_cast<double>(next_frame_idx) / info.fps;
    }

    const auto save_tail_start = std::chrono::steady_clock::now();
    tar.close();

    std::ofstream index_out(index_path);
    if (!index_out) {
        throw std::runtime_error("Failed to open index output: " + index_path);
    }
    index_out << metadata_to_json_values(
                     video_id,
                     rel_path,
                     info,
                     next_frame_idx,
                     current_gop_idx,
                     me_range,
                     block_size,
                     inter_costs,
                     raw_iframes,
                     final_iframes,
                     min_p,
                     max_p,
                     pcost_threshold,
                     parallelism,
                     source_path_for_meta,
                     preprocess_seconds)
              << "\n";
    for (const std::string& row : gop_json_rows) {
        index_out << row << "\n";
    }
    index_out.close();
    const auto save_tail_end = std::chrono::steady_clock::now();
    save_seconds +=
        std::chrono::duration_cast<std::chrono::duration<double>>(save_tail_end - save_tail_start).count();

    const auto total_end = std::chrono::steady_clock::now();
    std::cerr << "[stream] completed " << video_id
              << " frames=" << next_frame_idx
              << " load_seconds=" << std::fixed << std::setprecision(3) << load_seconds
              << " motion_seconds=" << motion_seconds
              << " save_seconds=" << save_seconds
              << " total_seconds="
              << std::chrono::duration_cast<std::chrono::duration<double>>(total_end - total_start).count()
              << "\n";

    SaveResult result;
    result.video_id = video_id;
    result.relative_path = rel_path;
    result.source_path = source_path_for_meta;
    result.processed_path = processed_path;
    result.tar_file = tar_file;
    result.index_file = index_file;
    result.tar_path = tar_path;
    result.index_path = index_path;
    result.width = info.width;
    result.height = info.height;
    result.fps = info.fps;
    result.frame_count = next_frame_idx;
    result.duration_seconds = info.duration_seconds;
    result.num_gops = current_gop_idx;
    result.selected_i_frame_indices = final_iframes;
    result.raw_i_frame_indices = raw_iframes;
    result.save_seconds = save_seconds;
    result.preprocess_seconds = preprocess_seconds;
    result.load_seconds = load_seconds;
    result.motion_seconds = motion_seconds;
    result.split_seconds = split_seconds;
    result.workers = workers;
    result.parallelism = parallelism;
    return result;
}

std::vector<int> parse_workers_list(const std::string& text) {
    std::vector<int> values;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim(item);
        if (item.empty()) {
            continue;
        }
        values.push_back(std::stoi(item));
    }
    if (values.empty()) {
        throw std::runtime_error("workers list must be non-empty.");
    }
    return values;
}

void write_json_array(const std::string& path, const std::vector<std::string>& rows) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open json_out path.");
    }
    out << "[\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        out << rows[i];
        if (i + 1 != rows.size()) {
            out << ",";
        }
        out << "\n";
    }
    out << "]\n";
}

std::string to_json(const RunResult& result) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "{"
       << "\"bench\":\"" << json_escape(result.bench) << "\","
       << "\"path\":\"" << json_escape(result.path) << "\","
       << "\"parallelism\":\"" << json_escape(result.parallelism) << "\","
       << "\"workers\":" << result.workers << ","
       << "\"frame_count\":" << result.frame_count << ","
       << "\"duration_seconds\":" << result.duration_seconds << ","
       << "\"load_seconds\":" << result.load_seconds << ","
       << "\"motion_seconds\":" << result.motion_seconds << ","
       << "\"split_seconds\":" << result.split_seconds << ","
       << "\"motion_plus_split_seconds\":" << result.motion_plus_split_seconds << ","
       << "\"seconds_per_frame\":" << result.seconds_per_frame << ","
       << "\"num_iframes_raw\":" << result.num_iframes_raw << ","
       << "\"num_iframes_final\":" << result.num_iframes_final << ","
       << "\"raw_iframes\":" << int_array_to_json(result.raw_iframes) << ","
       << "\"final_iframes\":" << int_array_to_json(result.final_iframes)
       << "}";
    return os.str();
}

VideoPayload compute_video_payload_from_frames(
    const VideoEntry& entry,
    VideoInfo info,
    std::vector<Frame> frames,
    double load_seconds,
    int workers,
    const std::string& parallelism,
    int block_size,
    int me_range,
    double pcost_threshold,
    int min_p,
    int max_p,
    const std::string& video_id_mode,
    const std::string& source_path,
    const std::string& processed_path,
    const std::string& video_id_path,
    double preprocess_seconds) {
    if (frames.empty()) {
        throw std::runtime_error("No frames loaded.");
    }
    if (info.frame_count <= 0) {
        info.frame_count = static_cast<int>(frames.size());
    }
    if (info.duration_seconds <= 0.0 && info.fps > 0.0) {
        info.duration_seconds = static_cast<double>(frames.size()) / info.fps;
    }

    const auto motion_start = std::chrono::steady_clock::now();
    std::vector<FrameMotion> motions =
        compute_motions_for_frames(frames, block_size, me_range, workers, parallelism);
    const auto motion_end = std::chrono::steady_clock::now();

    std::vector<double> inter_costs(frames.size(), 0.0);
    for (size_t i = 1; i < motions.size(); ++i) {
        inter_costs[i] = motions[i].inter_cost;
    }

    const auto split_start = std::chrono::steady_clock::now();
    const std::vector<int> raw_iframes = select_iframes_by_pcost_threshold(inter_costs, pcost_threshold);
    const std::vector<int> final_iframes =
        enforce_min_max_p_frames_per_gop(raw_iframes, static_cast<int>(frames.size()), min_p, max_p);
    const auto split_end = std::chrono::steady_clock::now();

    const std::string rel_path = entry.relative_path.empty() ? basename_path(entry.path) : entry.relative_path;

    VideoPayload payload;
    payload.bench = entry.bench;
    payload.path = processed_path;
    payload.source_path = source_path.empty() ? entry.path : source_path;
    payload.relative_path = rel_path;
    payload.video_id = make_video_id(video_id_path.empty() ? entry.path : video_id_path, rel_path, video_id_mode);
    payload.info = info;
    payload.frames = std::move(frames);
    payload.motions = std::move(motions);
    payload.inter_costs = std::move(inter_costs);
    payload.raw_iframes = raw_iframes;
    payload.final_iframes = final_iframes;
    payload.block_size = block_size;
    payload.me_range = me_range;
    payload.min_p = min_p;
    payload.max_p = max_p;
    payload.pcost_threshold = pcost_threshold;
    payload.workers = workers;
    payload.parallelism = parallelism;
    payload.preprocess_seconds = preprocess_seconds;
    payload.load_seconds = load_seconds;
    payload.motion_seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(motion_end - motion_start).count();
    payload.split_seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(split_end - split_start).count();
    return payload;
}

VideoPayload compute_video_payload(
    const VideoEntry& entry,
    int workers,
    const std::string& parallelism,
    int block_size,
    int me_range,
    double pcost_threshold,
    int min_p,
    int max_p,
    const std::string& video_id_mode,
    const std::string& source_path,
    double preprocess_seconds) {
    const VideoInfo info = probe_video(entry.path);
    const double estimated_payload_mib =
        estimate_cpp_payload_mib(info.width, info.height, info.fps, info.duration_seconds);
    std::cerr << "[load] " << entry.bench << " " << entry.path << " width=" << info.width
              << " height=" << info.height << " duration=" << info.duration_seconds
              << " fps=" << info.fps
              << " estimated_cpp_payload_mib=" << std::fixed << std::setprecision(1)
              << estimated_payload_mib << "\n";

    double load_seconds = 0.0;
    std::vector<Frame> frames = load_frames_ffmpeg(entry.path, info.width, info.height, block_size, &load_seconds);
    return compute_video_payload_from_frames(
        entry,
        info,
        std::move(frames),
        load_seconds,
        workers,
        parallelism,
        block_size,
        me_range,
        pcost_threshold,
        min_p,
        max_p,
        video_id_mode,
        source_path,
        entry.path,
        entry.path,
        preprocess_seconds);
}

RunResult make_run_result(const VideoPayload& payload) {
    RunResult result;
    result.bench = payload.bench;
    result.path = payload.path;
    result.parallelism = payload.parallelism;
    result.workers = payload.workers;
    result.frame_count = static_cast<int>(payload.frames.size());
    result.duration_seconds = payload.info.duration_seconds;
    result.load_seconds = payload.load_seconds;
    result.motion_seconds = payload.motion_seconds;
    result.split_seconds = payload.split_seconds;
    result.motion_plus_split_seconds = payload.motion_seconds + payload.split_seconds;
    result.seconds_per_frame = result.motion_plus_split_seconds / std::max(1, result.frame_count);
    result.num_iframes_raw = static_cast<int>(payload.raw_iframes.size());
    result.num_iframes_final = static_cast<int>(payload.final_iframes.size());
    result.raw_iframes = payload.raw_iframes;
    result.final_iframes = payload.final_iframes;
    return result;
}

std::string parse_json_string_field(const std::string& line, const std::string& field) {
    const std::string key = "\"" + field + "\"";
    size_t pos = line.find(key);
    if (pos == std::string::npos) {
        return "";
    }
    pos = line.find(':', pos + key.size());
    if (pos == std::string::npos) {
        return "";
    }
    pos = line.find('"', pos + 1);
    if (pos == std::string::npos) {
        return "";
    }
    std::string out;
    bool escaped = false;
    for (size_t i = pos + 1; i < line.size(); ++i) {
        const char c = line[i];
        if (escaped) {
            switch (c) {
                case '"':
                case '\\':
                case '/':
                    out.push_back(c);
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                default:
                    out.push_back(c);
                    break;
            }
            escaped = false;
            continue;
        }
        if (c == '\\') {
            escaped = true;
            continue;
        }
        if (c == '"') {
            return out;
        }
        out.push_back(c);
    }
    throw std::runtime_error("Unterminated JSON string for field: " + field);
}

double parse_json_number_field(const std::string& line, const std::string& field, double default_value = 0.0) {
    const std::string key = "\"" + field + "\"";
    size_t pos = line.find(key);
    if (pos == std::string::npos) {
        return default_value;
    }
    pos = line.find(':', pos + key.size());
    if (pos == std::string::npos) {
        return default_value;
    }
    ++pos;
    while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) {
        ++pos;
    }
    const size_t start = pos;
    while (pos < line.size()) {
        const char c = line[pos];
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
            ++pos;
            continue;
        }
        break;
    }
    if (pos == start) {
        return default_value;
    }
    try {
        return std::stod(line.substr(start, pos - start));
    } catch (...) {
        return default_value;
    }
}

std::vector<VideoEntry> read_input_entries(const std::string& input_list_path, const std::string& default_bench) {
    std::ifstream in(input_list_path);
    if (!in) {
        throw std::runtime_error("Failed to open input list: " + input_list_path);
    }
    std::vector<VideoEntry> entries;
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty()) {
            continue;
        }
        VideoEntry entry;
        if (!line.empty() && line[0] == '{') {
            entry.path = parse_json_string_field(line, "path");
            entry.relative_path = parse_json_string_field(line, "relative_path");
            entry.bench = parse_json_string_field(line, "bench");
            entry.duration_seconds = parse_json_number_field(line, "duration_seconds", 0.0);
            if (entry.bench.empty()) {
                entry.bench = default_bench;
            }
        } else {
            entry.path = line;
            entry.relative_path = basename_path(line);
            entry.bench = default_bench;
        }
        if (entry.path.empty()) {
            throw std::runtime_error("Input list row is missing path: " + line);
        }
        if (entry.relative_path.empty()) {
            entry.relative_path = basename_path(entry.path);
        }
        entries.push_back(entry);
    }
    return entries;
}

std::string save_result_to_dataset_json(const SaveResult& result) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "{"
       << "\"video_id\":\"" << json_escape(result.video_id) << "\","
       << "\"relative_path\":\"" << json_escape(result.relative_path) << "\","
       << "\"source_path\":\"" << json_escape(result.source_path) << "\","
       << "\"processed_path\":\"" << json_escape(result.processed_path) << "\","
       << "\"tar_file\":\"" << json_escape(result.tar_file) << "\","
       << "\"index_file\":\"" << json_escape(result.index_file) << "\","
       << "\"width\":" << result.width << ","
       << "\"height\":" << result.height << ","
       << "\"fps\":" << result.fps << ","
       << "\"frame_count\":" << result.frame_count << ","
       << "\"duration_seconds\":" << result.duration_seconds << ","
       << "\"num_gops\":" << result.num_gops << ","
       << "\"selected_i_frame_indices\":" << int_array_to_json(result.selected_i_frame_indices) << ","
       << "\"selected_i_frame_indices_pcost_threshold_raw\":" << int_array_to_json(result.raw_i_frame_indices) << ","
       << "\"cpp_preprocess_seconds\":" << result.preprocess_seconds << ","
       << "\"cpp_load_seconds\":" << result.load_seconds << ","
       << "\"cpp_motion_seconds\":" << result.motion_seconds << ","
       << "\"cpp_split_seconds\":" << result.split_seconds << ","
       << "\"cpp_save_seconds\":" << result.save_seconds << ","
       << "\"workers\":" << result.workers << ","
       << "\"parallelism\":\"" << json_escape(result.parallelism) << "\""
       << "}";
    return os.str();
}

void write_dataset_index(
    const std::string& output_dir,
    const std::vector<SaveResult>& results,
    bool overwrite_outputs) {
    std::filesystem::create_directories(output_dir);
    const std::string path = (std::filesystem::path(output_dir) / "dataset_index.json").string();
    if (std::filesystem::exists(path)) {
        if (!overwrite_outputs) {
            throw std::runtime_error("Refusing to overwrite existing dataset index: " + path);
        }
        remove_existing_file_or_throw(path);
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open dataset index: " + path);
    }
    out << "{\n  \"num_videos\": " << results.size() << ",\n  \"videos\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        out << "    " << save_result_to_dataset_json(results[i]);
        if (i + 1 != results.size()) {
            out << ",";
        }
        out << "\n";
    }
    out << "  ]\n}\n";
}

std::vector<SaveResult> run_save_pipeline(
    const std::vector<VideoEntry>& entries,
    const std::string& output_dir,
    const PreprocessOptions& preprocess_options,
    int workers,
    const std::string& parallelism,
    int block_size,
    int me_range,
    double pcost_threshold,
    int min_p,
    int max_p,
    const std::string& video_id_mode,
    int jpeg_quality,
    int residual_jpeg_quality,
    const std::string& save_mode,
    int stream_chunk_frames,
    const ErrorHandlingOptions& error_options) {
    const std::string dataset_index_path = (std::filesystem::path(output_dir) / "dataset_index.json").string();
    if (std::filesystem::exists(dataset_index_path)) {
        if (!error_options.overwrite_outputs) {
            throw std::runtime_error("Refusing to overwrite existing dataset index: " + dataset_index_path);
        }
        remove_existing_file_or_throw(dataset_index_path);
    }

    std::vector<SaveResult> results;
    std::future<SaveResult> pending_save;
    size_t skipped_count = 0;
    double total_duration = 0.0;
    for (const VideoEntry& entry : entries) {
        if (entry.duration_seconds > 0.0) {
            total_duration += entry.duration_seconds;
        }
    }
    double processed_duration = 0.0;
    const auto pipeline_start = std::chrono::steady_clock::now();

    std::cerr << "[pipeline] total_videos=" << entries.size();
    if (total_duration > 0.0) {
        std::cerr << " total_duration_seconds=" << std::fixed << std::setprecision(1)
                  << total_duration;
    }
    std::cerr << " workers=" << workers
              << " parallelism=" << parallelism
              << " save_mode=" << save_mode;
    if (save_mode == "stream") {
        std::cerr << " stream_chunk_frames=" << stream_chunk_frames;
    }
    std::cerr
              << " preprocess_mode="
              << (preprocess_options.enabled ? preprocess_options.mode : std::string("none"))
              << "\n";

    for (size_t i = 0; i < entries.size(); ++i) {
        try {
        std::cerr << "[compute] " << (i + 1) << "/" << entries.size()
                  << " duration_seconds=" << std::fixed << std::setprecision(3)
                  << entries[i].duration_seconds << " " << entries[i].path << "\n";
        VideoEntry me_entry = entries[i];
        std::string source_path = entries[i].path;
        double preprocess_seconds = 0.0;

        if (save_mode == "stream") {
            SaveResult saved;
            if (preprocess_options.enabled) {
                if (preprocess_options.mode == "file") {
                    std::cerr << "[preprocess] " << entries[i].path << "\n";
                    PreprocessResult preprocessed = preprocess_video_ffmpeg(entries[i], preprocess_options);
                    me_entry.path = preprocessed.output_path;
                    me_entry.relative_path = preprocessed.output_relative_path;
                    me_entry.bench = entries[i].bench;
                    preprocess_seconds = preprocessed.elapsed_seconds;
                    std::cerr << "[preprocess] completed " << preprocessed.output_path
                              << " preprocess_seconds=" << std::fixed << std::setprecision(3)
                              << preprocess_seconds << "\n";

                    const VideoInfo info = probe_video(me_entry.path);
                    const double estimated_payload_mib =
                        estimate_cpp_payload_mib(info.width, info.height, info.fps, info.duration_seconds);
                    std::cerr << "[load] " << me_entry.bench << " " << me_entry.path
                              << " width=" << info.width
                              << " height=" << info.height
                              << " duration=" << info.duration_seconds
                              << " fps=" << info.fps
                              << " estimated_cpp_payload_mib=" << std::fixed << std::setprecision(1)
                              << estimated_payload_mib << "\n";

                    saved = save_streaming_video_to_gop(
                        me_entry,
                        info,
                        output_dir,
                        source_path,
                        me_entry.path,
                        me_entry.path,
                        preprocess_seconds,
                        "",
                        0,
                        workers,
                        parallelism,
                        block_size,
                        me_range,
                        pcost_threshold,
                        min_p,
                        max_p,
                        video_id_mode,
                        jpeg_quality,
                        residual_jpeg_quality,
                        stream_chunk_frames,
                        error_options.overwrite_outputs);
                } else if (preprocess_options.mode == "pipe") {
                    const std::string input_rel =
                        entries[i].relative_path.empty() ? basename_path(entries[i].path) : entries[i].relative_path;
                    const std::string output_rel = replace_extension_mp4(input_rel);
                    VideoEntry pipe_entry{entries[i].path, output_rel, entries[i].bench, entries[i].duration_seconds};
                    const std::string filters = build_preprocess_filter(preprocess_options);
                    const double estimated_payload_mib = estimate_cpp_payload_mib(
                        preprocess_options.width,
                        preprocess_options.height,
                        preprocess_options.fps,
                        entries[i].duration_seconds);
                    std::cerr << "[load-pipe] " << entries[i].path
                              << " width=" << preprocess_options.width
                              << " height=" << preprocess_options.height
                              << " fps=" << preprocess_options.fps
                              << " estimated_cpp_payload_mib=" << std::fixed << std::setprecision(1)
                              << estimated_payload_mib << "\n";

                    VideoInfo pipe_info;
                    pipe_info.width = preprocess_options.width;
                    pipe_info.height = preprocess_options.height;
                    pipe_info.fps = preprocess_options.fps;
                    saved = save_streaming_video_to_gop(
                        pipe_entry,
                        pipe_info,
                        output_dir,
                        source_path,
                        "",
                        entries[i].path,
                        0.0,
                        filters,
                        preprocess_options.ffmpeg_threads,
                        workers,
                        parallelism,
                        block_size,
                        me_range,
                        pcost_threshold,
                        min_p,
                        max_p,
                        video_id_mode,
                        jpeg_quality,
                        residual_jpeg_quality,
                        stream_chunk_frames,
                        error_options.overwrite_outputs);
                } else {
                    throw std::runtime_error("Unsupported preprocess mode: " + preprocess_options.mode);
                }
            } else {
                const VideoInfo info = probe_video(me_entry.path);
                const double estimated_payload_mib =
                    estimate_cpp_payload_mib(info.width, info.height, info.fps, info.duration_seconds);
                std::cerr << "[load] " << me_entry.bench << " " << me_entry.path
                          << " width=" << info.width
                          << " height=" << info.height
                          << " duration=" << info.duration_seconds
                          << " fps=" << info.fps
                          << " estimated_cpp_payload_mib=" << std::fixed << std::setprecision(1)
                          << estimated_payload_mib << "\n";
                saved = save_streaming_video_to_gop(
                    me_entry,
                    info,
                    output_dir,
                    source_path,
                    me_entry.path,
                    me_entry.path,
                    preprocess_seconds,
                    "",
                    0,
                    workers,
                    parallelism,
                    block_size,
                    me_range,
                    pcost_threshold,
                    min_p,
                    max_p,
                    video_id_mode,
                    jpeg_quality,
                    residual_jpeg_quality,
                    stream_chunk_frames,
                    error_options.overwrite_outputs);
            }

            std::cerr << "[save] completed " << saved.tar_file
                      << " save_seconds=" << std::fixed << std::setprecision(3)
                      << saved.save_seconds << "\n";
            results.push_back(std::move(saved));
            if (entries[i].duration_seconds > 0.0) {
                processed_duration += entries[i].duration_seconds;
            }
            print_pipeline_progress(i + 1, entries.size(), pipeline_start, processed_duration, total_duration);
            continue;
        }

        VideoPayload payload;
        if (preprocess_options.enabled) {
            if (preprocess_options.mode == "file") {
                std::cerr << "[preprocess] " << entries[i].path << "\n";
                PreprocessResult preprocessed = preprocess_video_ffmpeg(entries[i], preprocess_options);
                me_entry.path = preprocessed.output_path;
                me_entry.relative_path = preprocessed.output_relative_path;
                me_entry.bench = entries[i].bench;
                preprocess_seconds = preprocessed.elapsed_seconds;
                std::cerr << "[preprocess] completed " << preprocessed.output_path
                          << " preprocess_seconds=" << std::fixed << std::setprecision(3)
                          << preprocess_seconds << "\n";
                payload = compute_video_payload(
                    me_entry,
                    workers,
                    parallelism,
                    block_size,
                    me_range,
                    pcost_threshold,
                    min_p,
                    max_p,
                    video_id_mode,
                    source_path,
                    preprocess_seconds);
            } else if (preprocess_options.mode == "pipe") {
                const std::string input_rel =
                    entries[i].relative_path.empty() ? basename_path(entries[i].path) : entries[i].relative_path;
                const std::string output_rel = replace_extension_mp4(input_rel);
                VideoEntry pipe_entry{entries[i].path, output_rel, entries[i].bench};
                const std::string filters = build_preprocess_filter(preprocess_options);
                double load_seconds = 0.0;
                const double estimated_payload_mib = estimate_cpp_payload_mib(
                    preprocess_options.width,
                    preprocess_options.height,
                    preprocess_options.fps,
                    entries[i].duration_seconds);
                std::cerr << "[load-pipe] " << entries[i].path
                          << " width=" << preprocess_options.width
                          << " height=" << preprocess_options.height
                          << " fps=" << preprocess_options.fps
                          << " estimated_cpp_payload_mib=" << std::fixed << std::setprecision(1)
                          << estimated_payload_mib << "\n";
                std::vector<Frame> frames = load_filtered_frames_ffmpeg(
                    entries[i].path,
                    filters,
                    preprocess_options.width,
                    preprocess_options.height,
                    block_size,
                    preprocess_options.ffmpeg_threads,
                    &load_seconds);
                VideoInfo pipe_info;
                pipe_info.width = preprocess_options.width;
                pipe_info.height = preprocess_options.height;
                pipe_info.fps = preprocess_options.fps;
                pipe_info.frame_count = static_cast<int>(frames.size());
                pipe_info.duration_seconds = preprocess_options.fps > 0.0
                    ? static_cast<double>(frames.size()) / preprocess_options.fps
                    : 0.0;
                payload = compute_video_payload_from_frames(
                    pipe_entry,
                    pipe_info,
                    std::move(frames),
                    load_seconds,
                    workers,
                    parallelism,
                    block_size,
                    me_range,
                    pcost_threshold,
                    min_p,
                    max_p,
                    video_id_mode,
                    source_path,
                    "",
                    entries[i].path,
                    0.0);
            } else {
                throw std::runtime_error("Unsupported preprocess mode: " + preprocess_options.mode);
            }
        } else {
            payload = compute_video_payload(
                me_entry,
                workers,
                parallelism,
                block_size,
                me_range,
                pcost_threshold,
                min_p,
                max_p,
                video_id_mode,
                source_path,
                preprocess_seconds);
        }

        if (pending_save.valid()) {
            SaveResult saved = pending_save.get();
            std::cerr << "[save] completed " << saved.tar_file
                      << " save_seconds=" << std::fixed << std::setprecision(3)
                      << saved.save_seconds << "\n";
            results.push_back(std::move(saved));
        }

        std::cerr << "[save] dispatch " << payload.video_id << ".tar\n";
        pending_save = std::async(
            std::launch::async,
            save_payload_to_gop,
            std::move(payload),
            output_dir,
            jpeg_quality,
            residual_jpeg_quality,
            error_options.overwrite_outputs);
        if (entries[i].duration_seconds > 0.0) {
            processed_duration += entries[i].duration_seconds;
        }
        print_pipeline_progress(i + 1, entries.size(), pipeline_start, processed_duration, total_duration);
        } catch (const std::exception& ex) {
            if (!error_options.continue_on_error) {
                throw;
            }
            ++skipped_count;
            std::cerr << "[skip-bad-video] " << (i + 1) << "/" << entries.size()
                      << " " << entries[i].path
                      << " error=\"" << ex.what() << "\"\n";
            record_bad_video(error_options, entries[i], i, ex.what());
            if (entries[i].duration_seconds > 0.0) {
                processed_duration += entries[i].duration_seconds;
            }
            print_pipeline_progress(i + 1, entries.size(), pipeline_start, processed_duration, total_duration);
        }
    }

    if (pending_save.valid()) {
        SaveResult saved = pending_save.get();
        std::cerr << "[save] completed " << saved.tar_file
                  << " save_seconds=" << std::fixed << std::setprecision(3)
                  << saved.save_seconds << "\n";
        results.push_back(std::move(saved));
    }

    std::cerr << "[pipeline] completed saved_videos=" << results.size()
              << " skipped_videos=" << skipped_count << "\n";
    write_dataset_index(output_dir, results, error_options.overwrite_outputs);
    return results;
}

}  // namespace

// Public CLI helpers. The preprocessing, ME, GOP and storage code above is unchanged.
void adacodec_print_help(std::ostream& out) {
    out << R"HELP(AdaCodec C++ video preprocessing 0.1.0
Usage: adacodec_preprocess (--video FILE | --input-list MANIFEST) [OPTIONS]

Raw video to preprocessed MP4 + GOP tar/index:
  --run-preprocess --preprocess-mode file --fps 2 --width 512 --height 512
  --preprocess-output-dir DIR --output-dir DIR

Main options:
  --workers-list N                OpenMP ME workers per lane (default: 8)
  --parallelism frame|block       Parallel scheduling (default: frame)
  --video-id-mode relpath_hash|stem  Stable output IDs (default: relpath_hash)
  --save-mode stream|full         Saving implementation (default: stream)
  --stream-chunk-frames N         Streaming chunk size (default: 2048)
  --block-size N                  Motion macroblock size (default: 16)
  --me-range N                    Motion search range (default: 32)
  --pcost-threshold X             I-frame splitting threshold (default: 31566629)
  --min-p N --max-p N             Minimum/maximum P frames per GOP (defaults: 0,16)
  --jpeg-quality N               I-frame JPEG quality (default: 95)
  --residual-jpeg-quality N       Residual JPEG quality (default: 85)
  --ffmpeg-threads N              Optional preprocessing thread count
  --preprocess-mapping FILE       Optional input/output mapping JSONL
  --continue-on-error             Skip bad videos and continue processing
  --bad-video-list FILE           Record skipped videos as JSONL
  --overwrite-outputs            Explicitly replace existing outputs
  --json-out FILE                Write per-video result JSON
  --detail-json-out FILE         Diagnostic details in benchmark mode
  --help                         Show this help
  --version                      Show the release version

Use scripts/prepare_jobs.py and scripts/run_node.py for per-FPS, balanced
multi-node jobs (default 16 lanes/node x 8 workers/lane, file/stream/2048).
)HELP";
}

void adacodec_validate_relative_path(const std::string& name) {
    const std::filesystem::path path(name);
    if (name.empty() || path.is_absolute() || path.filename().empty()) {
        throw std::runtime_error("relative_path must be a nonempty relative video path: " + name);
    }
    for (const auto& part : path) {
        if (part == "..") {
            throw std::runtime_error("relative_path must not contain '..': " + name);
        }
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 1) { adacodec_print_help(std::cerr); return 2; }
        std::string bench = "video";
        std::string video_path;
        std::string input_list_path;
        std::string workers_list_text = "8";
        std::string json_out_path;
        std::string output_dir;
        std::string parallelism = "frame";
        std::string video_id_mode = "relpath_hash";
        std::string save_mode = "stream";
        int block_size = 16;
        int me_range = 32;
        int min_p = 0;
        int max_p = 16;
        int jpeg_quality = 95;
        int residual_jpeg_quality = 85;
        int stream_chunk_frames = 2048;
        double pcost_threshold = 31566629.0;
        std::string detail_json_out_path;
        int debug_frame_idx = -1;
        PreprocessOptions preprocess_options;
        ErrorHandlingOptions error_options;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto require_value = [&](const char* name) -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error(std::string("Missing value for ") + name);
                }
                return argv[++i];
            };

            if (arg == "--help" || arg == "-h") {
                adacodec_print_help(std::cout); return 0;
            } else if (arg == "--version") {
                std::cout << "adacodec_preprocess 0.1.0\n"; return 0;
            } else if (arg == "--bench") {
                bench = require_value("--bench");
            } else if (arg == "--video") {
                video_path = require_value("--video");
            } else if (arg == "--input-list") {
                input_list_path = require_value("--input-list");
            } else if (arg == "--workers-list") {
                workers_list_text = require_value("--workers-list");
            } else if (arg == "--block-size") {
                block_size = std::stoi(require_value("--block-size"));
            } else if (arg == "--me-range") {
                me_range = std::stoi(require_value("--me-range"));
            } else if (arg == "--pcost-threshold") {
                pcost_threshold = std::stod(require_value("--pcost-threshold"));
            } else if (arg == "--min-p") {
                min_p = std::stoi(require_value("--min-p"));
            } else if (arg == "--max-p") {
                max_p = std::stoi(require_value("--max-p"));
            } else if (arg == "--json-out") {
                json_out_path = require_value("--json-out");
            } else if (arg == "--detail-json-out") {
                detail_json_out_path = require_value("--detail-json-out");
            } else if (arg == "--debug-frame-idx") {
                debug_frame_idx = std::stoi(require_value("--debug-frame-idx"));
            } else if (arg == "--output-dir") {
                output_dir = require_value("--output-dir");
            } else if (arg == "--parallelism") {
                parallelism = require_value("--parallelism");
            } else if (arg == "--jpeg-quality") {
                jpeg_quality = std::stoi(require_value("--jpeg-quality"));
            } else if (arg == "--residual-jpeg-quality") {
                residual_jpeg_quality = std::stoi(require_value("--residual-jpeg-quality"));
            } else if (arg == "--video-id-mode") {
                video_id_mode = require_value("--video-id-mode");
            } else if (arg == "--save-mode") {
                save_mode = require_value("--save-mode");
            } else if (arg == "--stream-chunk-frames") {
                stream_chunk_frames = std::stoi(require_value("--stream-chunk-frames"));
            } else if (arg == "--run-preprocess") {
                preprocess_options.enabled = true;
            } else if (arg == "--preprocess-mode") {
                preprocess_options.mode = require_value("--preprocess-mode");
            } else if (arg == "--preprocess-output-dir") {
                preprocess_options.output_dir = require_value("--preprocess-output-dir");
            } else if (arg == "--fps") {
                preprocess_options.fps = std::stod(require_value("--fps"));
            } else if (arg == "--width") {
                preprocess_options.width = std::stoi(require_value("--width"));
            } else if (arg == "--height") {
                preprocess_options.height = std::stoi(require_value("--height"));
            } else if (arg == "--ffmpeg-threads") {
                preprocess_options.ffmpeg_threads = std::stoi(require_value("--ffmpeg-threads"));
            } else if (arg == "--preprocess-mapping") {
                preprocess_options.mapping_path = require_value("--preprocess-mapping");
            } else if (arg == "--continue-on-error") {
                error_options.continue_on_error = true;
            } else if (arg == "--bad-video-list") {
                error_options.bad_video_list = require_value("--bad-video-list");
            } else if (arg == "--overwrite-output" || arg == "--overwrite-outputs") {
                error_options.overwrite_outputs = true;
            } else {
                throw std::runtime_error("Unknown argument: " + arg);
            }
        }
        preprocess_options.overwrite_outputs = error_options.overwrite_outputs;

        if (block_size <= 0 || me_range < 0 || !std::isfinite(pcost_threshold) || pcost_threshold < 0.0) {
            throw std::runtime_error("Block size must be positive; ME range and finite PCost threshold must be nonnegative.");
        }
        if (jpeg_quality < 1 || jpeg_quality > 100 || residual_jpeg_quality < 1 || residual_jpeg_quality > 100) {
            throw std::runtime_error("JPEG qualities must be in [1, 100].");
        }
        if (!std::isfinite(preprocess_options.fps) || preprocess_options.fps < 0.0 || preprocess_options.ffmpeg_threads < 0) {
            throw std::runtime_error("FPS must be finite and nonnegative; ffmpeg threads must be nonnegative.");
        }

        if (video_path.empty() == input_list_path.empty()) {
            throw std::runtime_error("Specify exactly one of --video or --input-list.");
        }
        if (workers_list_text.empty()) {
            throw std::runtime_error("--workers-list is required.");
        }
        if (parallelism != "frame" && parallelism != "block") {
            throw std::runtime_error("--parallelism must be 'frame' or 'block'.");
        }
        if (save_mode != "full" && save_mode != "stream") {
            throw std::runtime_error("--save-mode must be 'full' or 'stream'.");
        }
        if (stream_chunk_frames <= 0) {
            throw std::runtime_error("--stream-chunk-frames must be > 0.");
        }
        if (min_p < 0) {
            throw std::runtime_error("--min-p must be >= 0.");
        }
        if (max_p < 0) {
            throw std::runtime_error("--max-p must be >= 0.");
        }
        if (min_p > max_p) {
            throw std::runtime_error("--min-p cannot be greater than --max-p.");
        }
        if (preprocess_options.enabled) {
            if (preprocess_options.mode != "file" && preprocess_options.mode != "pipe") {
                throw std::runtime_error("--preprocess-mode must be 'file' or 'pipe'.");
            }
            if (preprocess_options.mode == "file") {
                if (preprocess_options.output_dir.empty()) {
                    throw std::runtime_error("--preprocess-output-dir is required with --run-preprocess.");
                }
                if (preprocess_options.mapping_path.empty()) {
                    preprocess_options.mapping_path =
                        (std::filesystem::path(preprocess_options.output_dir) / "preprocess_mapping.jsonl").string();
                }
            } else {
                if (preprocess_options.width <= 0 || preprocess_options.height <= 0 || preprocess_options.fps <= 0.0) {
                    throw std::runtime_error("--preprocess-mode pipe requires --fps, --width, and --height.");
                }
            }
            if (!preprocess_options.mapping_path.empty() && std::filesystem::exists(preprocess_options.mapping_path)) {
                if (!error_options.overwrite_outputs) {
                    throw std::runtime_error(
                        "Refusing to append to existing preprocess mapping: " + preprocess_options.mapping_path);
                }
                remove_existing_file_or_throw(preprocess_options.mapping_path);
            }
        } else if (!preprocess_options.output_dir.empty() || preprocess_options.fps > 0.0 ||
                   preprocess_options.width > 0 || preprocess_options.height > 0) {
            throw std::runtime_error("Preprocess args require --run-preprocess.");
        }
        if (!error_options.bad_video_list.empty() &&
            error_options.overwrite_outputs &&
            std::filesystem::exists(error_options.bad_video_list)) {
            remove_existing_file_or_throw(error_options.bad_video_list);
        }

        const std::vector<int> workers_list = parse_workers_list(workers_list_text);
        if (workers_list.empty() || std::any_of(workers_list.begin(), workers_list.end(), [](int n) { return n <= 0; })) {
            throw std::runtime_error("Worker counts must be positive.");
        }

        if (!output_dir.empty()) {
            if (workers_list.size() != 1) {
                throw std::runtime_error("Save mode expects exactly one worker value in --workers-list.");
            }

            std::vector<VideoEntry> entries;
            if (!input_list_path.empty()) {
                entries = read_input_entries(input_list_path, bench);
            } else {
                entries.push_back(VideoEntry{video_path, basename_path(video_path), bench});
            }
            if (entries.empty()) { throw std::runtime_error("The input list is empty."); }
            for (const auto& entry : entries) { adacodec_validate_relative_path(entry.relative_path); }
            const std::vector<SaveResult> saved = run_save_pipeline(
                entries,
                output_dir,
                preprocess_options,
                workers_list.front(),
                parallelism,
                block_size,
                me_range,
                pcost_threshold,
                min_p,
                max_p,
                video_id_mode,
                jpeg_quality,
                residual_jpeg_quality,
                save_mode,
                stream_chunk_frames,
                error_options);

            std::vector<std::string> rows;
            for (const SaveResult& result : saved) {
                rows.push_back(save_result_to_dataset_json(result));
            }
            if (!json_out_path.empty()) {
                write_json_array(json_out_path, rows);
            }
            for (const std::string& row : rows) {
                std::cout << row << "\n";
            }
            return 0;
        }

        if (video_path.empty()) {
            throw std::runtime_error("--video is required unless --output-dir save mode is used.");
        }

        std::vector<std::string> json_rows;
        for (int workers : workers_list) {
            VideoEntry entry{video_path, basename_path(video_path), bench};
            VideoPayload payload = compute_video_payload(
                entry,
                workers,
                parallelism,
                block_size,
                me_range,
                pcost_threshold,
                min_p,
                max_p,
                "stem",
                video_path,
                0.0);
            RunResult result = make_run_result(payload);
            const std::string row = to_json(result);
            json_rows.push_back(row);
            std::cout << row << "\n";
            std::cout.flush();

            if (!detail_json_out_path.empty()) {
                std::vector<FrameDetail> frame_details;
                frame_details.reserve(payload.motions.size() > 0 ? payload.motions.size() - 1 : 0);
                for (size_t frame_idx = 1; frame_idx < payload.motions.size(); ++frame_idx) {
                    frame_details.push_back(make_frame_detail(
                        payload.motions[frame_idx],
                        debug_frame_idx == static_cast<int>(frame_idx)));
                }

                std::ofstream out(detail_json_out_path);
                if (!out) {
                    throw std::runtime_error("Failed to open detail_json_out path.");
                }
                out << "{\n";
                out << "  \"bench\": \"" << json_escape(bench) << "\",\n";
                out << "  \"path\": \"" << json_escape(video_path) << "\",\n";
                out << "  \"workers\": " << workers << ",\n";
                out << "  \"parallelism\": \"" << json_escape(parallelism) << "\",\n";
                out << "  \"frame_count\": " << payload.frames.size() << ",\n";
                out << "  \"raw_iframes\": " << int_array_to_json(payload.raw_iframes) << ",\n";
                out << "  \"final_iframes\": " << int_array_to_json(payload.final_iframes) << ",\n";
                out << "  \"frames\": [\n";
                for (size_t i = 0; i < frame_details.size(); ++i) {
                    const FrameDetail& detail = frame_details[i];
                    out << "    {\"frame_idx\": " << detail.frame_idx
                        << ", \"inter_cost\": " << std::fixed << std::setprecision(6) << detail.inter_cost
                        << ", \"mv_hash\": \"" << detail.mv_hash << "\""
                        << ", \"residual_hash\": \"" << detail.residual_hash << "\""
                        << ", \"mv_count\": " << detail.mv_count
                        << ", \"residual_value_count\": " << detail.residual_value_count
                        << ", \"mv_preview\": " << int_array_to_json(detail.mv_preview);
                    if (!detail.mv_full.empty()) {
                        out << ", \"mv_full\": " << int_array_to_json(detail.mv_full);
                    }
                    out << "}";
                    if (i + 1 != frame_details.size()) {
                        out << ",";
                    }
                    out << "\n";
                }
                out << "  ]\n";
                out << "}\n";
            }
        }

        if (!json_out_path.empty()) {
            write_json_array(json_out_path, json_rows);
        }

        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "error: " << exc.what() << "\n";
        return 1;
    }
}
