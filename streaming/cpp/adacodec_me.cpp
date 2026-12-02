#include "motion_estimation.h"
#include <algorithm>
#include <chrono>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;

static constexpr double MV_SCALE = 32.0;

static Frame frame_from_numpy(const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& arr,
                              int block_size, int& H, int& W) {
    auto buf = arr.request();
    if (buf.ndim != 3 || buf.shape[2] != 3) {
        throw std::runtime_error("expected uint8 array [H,W,3]");
    }
    if (buf.shape[0] <= 0 || buf.shape[1] <= 0) {
        throw std::invalid_argument("frame dimensions must be positive");
    }
    H = static_cast<int>(buf.shape[0]);
    W = static_cast<int>(buf.shape[1]);
    const uint8_t* p = static_cast<const uint8_t*>(buf.ptr);
    std::vector<unsigned char> raw(p, p + static_cast<size_t>(H) * W * 3);
    return pad_frame_edge(raw, W, H, block_size);
}

py::dict estimate(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> prev,
                  py::array_t<uint8_t, py::array::c_style | py::array::forcecast> cur,
                  int block_size = 16, int me_range = 32, int workers = 8) {
    int H = 0, W = 0, H2 = 0, W2 = 0;
    if (block_size <= 0 || me_range < 0 || workers <= 0) {
        throw std::invalid_argument("block_size/workers must be positive and me_range nonnegative");
    }
    Frame prevF = frame_from_numpy(prev, block_size, H, W);
    Frame curF = frame_from_numpy(cur, block_size, H2, W2);
    if (H != H2 || W != W2) {
        throw std::runtime_error("prev/cur shape mismatch");
    }

    // PURE C++ compute time: brackets ONLY the motion-estimation kernel, excluding
    // pybind input marshalling (frame_from_numpy above) and output numpy construction below.
    const auto _cpp_t0 = std::chrono::steady_clock::now();
    FrameMotion m;
    {
        py::gil_scoped_release release;
        m = compute_frame_motion(curF, prevF, block_size, me_range, workers, 0);
    }
    const auto _cpp_t1 = std::chrono::steady_clock::now();
    const double cpp_ms = std::chrono::duration<double, std::milli>(_cpp_t1 - _cpp_t0).count();

    const int mb_width = curF.padded_width / block_size;
    const int bvc = block_size * block_size * 3;  // 768 for bs=16

    py::array_t<float> residual({3, H, W});
    py::array_t<float> mv({2, H, W});
    float* rptr = static_cast<float*>(residual.request().ptr);
    float* mptr = static_cast<float*>(mv.request().ptr);
    const size_t plane = static_cast<size_t>(H) * W;

    // --- residual: block-major int16 -> training-codec float, scatter to raster
    const int16_t* res = m.residual_values.data();
    const int total_blocks = static_cast<int>(m.mv_values.size() / 2);
    for (int blk = 0; blk < total_blocks; ++blk) {
        const int mb_y = blk / mb_width;
        const int mb_x = blk % mb_width;
        const int16_t* rb = res + static_cast<size_t>(blk) * bvc;
        for (int row = 0; row < block_size; ++row) {
            const int y = mb_y * block_size + row;
            if (y >= H) break;
            for (int cp = 0; cp < block_size; ++cp) {
                const int x = mb_x * block_size + cp;
                if (x >= W) break;
                for (int c = 0; c < 3; ++c) {
                    int r = static_cast<int>(rb[row * block_size * 3 + cp * 3 + c]);
                    int u8 = (r + 255) / 2;  // integer div, training quantization
                    if (u8 < 0) u8 = 0; else if (u8 > 255) u8 = 255;
                    rptr[static_cast<size_t>(c) * plane + static_cast<size_t>(y) * W + x] =
                        static_cast<float>(u8) * 2.0f / 255.0f - 1.0f;
                }
            }
        }
    }

    // --- mv: per-MB int16 -> nearest upsample -> /MV_SCALE -> clip[-1,1]
    const int32_t* mvv = m.mv_values.data();
    for (int y = 0; y < H; ++y) {
        const int mb_y = y / block_size;
        for (int x = 0; x < W; ++x) {
            const int mb_x = x / block_size;
            const int blk = mb_y * mb_width + mb_x;
            float mvx = static_cast<float>(mvv[static_cast<size_t>(blk) * 2]) / static_cast<float>(MV_SCALE);
            float mvy = static_cast<float>(mvv[static_cast<size_t>(blk) * 2 + 1]) / static_cast<float>(MV_SCALE);
            mvx = std::max(-1.0f, std::min(1.0f, mvx));
            mvy = std::max(-1.0f, std::min(1.0f, mvy));
            mptr[static_cast<size_t>(0) * plane + static_cast<size_t>(y) * W + x] = mvx;
            mptr[static_cast<size_t>(1) * plane + static_cast<size_t>(y) * W + x] = mvy;
        }
    }

    py::dict out;
    out["inter_cost"] = m.inter_cost;
    out["cpp_ms"] = cpp_ms;          // pure C++ ME compute (excl. pybind marshalling)
    out["residual"] = residual;
    out["mv"] = mv;
    return out;
}

PYBIND11_MODULE(adacodec_me, mod) {
    mod.doc() = "AdaCodec online GOP motion estimation";
    mod.def("estimate", &estimate,
            py::arg("prev"), py::arg("cur"),
            py::arg("block_size") = 16, py::arg("me_range") = 32, py::arg("workers") = 8);
}
