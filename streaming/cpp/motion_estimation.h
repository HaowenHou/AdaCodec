// AdaCodec motion-estimation kernel extracted from the training preprocessing implementation.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
#include <omp.h>

struct Frame {
    int width = 0;
    int height = 0;
    int padded_width = 0;
    int padded_height = 0;
    std::vector<unsigned char> data;
};

struct FrameMotion {
    int frame_idx = 0;
    double inter_cost = 0.0;
    std::vector<int32_t> mv_values;       // x,y int32 pairs, block order; matches Python detail hash.
    std::vector<int16_t> residual_values; // block-major residual pixels, RGB order.
    int mv_count = 0;
    int residual_value_count = 0;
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
