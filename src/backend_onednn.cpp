// backend_onednn.cpp - oneDNN CPU backend
//
// The graph IR stays in NCHW/f32.  oneDNN owns the compute-heavy nodes
// (convolution, matmul and softmax); the small shape/copy/elementwise nodes
// use straightforward local kernels so the backend is complete from day one.
#include "graph.h"
#include "lowering.h"
#include "onednn_f16_simd.h"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sched.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace yolo {

namespace {

using dnnl::algorithm;
using dnnl::engine;
using dnnl::memory;
using data_type = memory::data_type;
using format_tag = memory::format_tag;
using dnnl::primitive;
using dnnl::primitive_attr;
using dnnl::prop_kind;
using dnnl::stream;

uint64_t parse_cpu_mask(const char* text, bool& ok) {
    ok = false;
    if (!text || !*text) return 0;
    char* end = nullptr;
    errno = 0;
    unsigned long long value = std::strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') {
        errno = 0;
        value = std::strtoull(text, &end, 16);
    }
    if (errno != 0 || end == text || *end != '\0' || value == 0) return 0;
    ok = true;
    return (uint64_t)value;
}

void apply_cpu_mask(uint64_t mask) {
#if defined(_WIN32)
    if (!SetProcessAffinityMask(GetCurrentProcess(), (DWORD_PTR)mask)) {
        const DWORD err = GetLastError();
        throw std::runtime_error(strfmt("YOLO_CPU_MASK=0x%llx rejected by Windows (error %lu)",
                (unsigned long long)mask, (unsigned long)err));
    }
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 64; ++i)
        if (mask & (uint64_t(1) << i)) CPU_SET(i, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0)
        throw std::runtime_error(strfmt("YOLO_CPU_MASK=0x%llx rejected by sched_setaffinity",
                (unsigned long long)mask));
#endif
}

uint16_t f32_to_f16(float value) {
    uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    const uint16_t sign = (uint16_t)((x >> 31) << 15);
    const int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127;
    const uint32_t mant = x & 0x7fffffu;
    if (((x >> 23) & 0xffu) == 0xffu)
        return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    if (exp > 15) return (uint16_t)(sign | 0x7c00u);
    if (exp >= -14) {
        uint32_t mh = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (mh & 1u))) ++mh;
        uint32_t h = ((uint32_t)(exp + 15) << 10) + mh;
        if ((h & 0x7c00u) >= 0x7c00u) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | h);
    }
    if (exp >= -25) {
        const uint32_t mm = mant | 0x800000u;
        const int shift = -1 - exp;
        uint32_t h = mm >> shift;
        const uint32_t rem = mm & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    return sign;
}

// Exact IEEE binary16 -> binary32 conversion. core.h's shared helper mis-scales
// half subnormals by 2^1; keep the oneDNN scalar fallback bit-identical to F16C.
float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int shift = 0;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; ++shift; }
            out = sign | ((uint32_t)(113 - shift) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1fu) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

void floats_to_half(const float* src, uint16_t* dst, int64_t n) {
    const int64_t simd_n = n & ~7LL;
    int64_t scalar_i = 0;
    if (simd_n > 0 && onednn_f16_simd_available()) {
        onednn_f16_f32_to_half(src, dst, simd_n);
        scalar_i = simd_n;
    }
    for (int64_t i = scalar_i; i < n; ++i) dst[i] = f32_to_f16(src[i]);
}

void halves_to_floats(const uint16_t* src, float* dst, int64_t n) {
    const int64_t simd_n = n & ~7LL;
    int64_t scalar_i = 0;
    if (simd_n > 0 && onednn_f16_simd_available()) {
        onednn_f16_half_to_f32(src, dst, simd_n);
        scalar_i = simd_n;
    }
    for (int64_t i = scalar_i; i < n; ++i) dst[i] = half_to_float(src[i]);
}

void quantize_roundtrip(const float* src, uint16_t* half, float* rounded, int64_t n) {
    const int64_t simd_n = n & ~7LL;
    int64_t scalar_i = 0;
    if (simd_n > 0 && onednn_f16_simd_available()) {
        onednn_f16_f32_roundtrip(src, half, rounded, simd_n);
        scalar_i = simd_n;
    }
    for (int64_t i = scalar_i; i < n; ++i) {
        const uint16_t h = f32_to_f16(src[i]);
        half[i] = h;
        rounded[i] = half_to_float(h);
    }
}

void round_to_f16_inplace(float* data, int64_t n) {
    const int64_t simd_n = n & ~7LL;
    int64_t scalar_i = 0;
    if (simd_n > 0 && onednn_f16_simd_available()) {
        onednn_f16_round_f32(data, simd_n);
        scalar_i = simd_n;
    }
    for (int64_t i = scalar_i; i < n; ++i) data[i] = half_to_float(f32_to_f16(data[i]));
}

memory::dims dims4(const TensorDesc& d) {
    return {d.n, d.c, d.h, d.w};
}

memory::desc md4(const TensorDesc& d, format_tag tag = format_tag::nchw,
        data_type dt = data_type::f32) {
    if (d.elems() <= 0) throw std::runtime_error("oneDNN: empty tensor");
    return memory::desc(dims4(d), dt, tag);
}

int64_t index4(int n, int c, int h, int w, const int dims[4]) {
    return (((int64_t)n * dims[1] + c) * dims[2] + h) * dims[3] + w;
}

void copy_4d(const float* src, const TensorDesc& sd, float* dst, const TensorDesc& dd) {
    int s[4] = {sd.n, sd.c, sd.h, sd.w};
    int d[4] = {dd.n, dd.c, dd.h, dd.w};
    for (int n = 0; n < sd.n; ++n)
        for (int c = 0; c < sd.c; ++c)
            for (int h = 0; h < sd.h; ++h)
                for (int w = 0; w < sd.w; ++w)
                    dst[index4(n, c, h, w, d)] = src[index4(n, c, h, w, s)];
}

void copy_concat(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act,
        const std::vector<char>& skip_mask) {
    if (nd.axis != 1) throw std::runtime_error("oneDNN concat: only channel axis is supported");
    const TensorDesc od = m.D(nd.out[0]);
    float* dst = const_cast<float*>(act[(size_t)nd.out[0]].data());
    const int64_t hw = (int64_t)od.h * od.w;
    int64_t total_elems = 0;
    for (size_t k = 0; k < nd.in.size(); ++k)
        if (!skip_mask[k]) total_elems += m.D(nd.in[k]).elems();
    if (total_elems * (int64_t)sizeof(float) >= 262144) {
        struct Piece { const float* src; float* dst; int64_t bytes; };
        std::vector<Piece> pieces;
        pieces.reserve((size_t)total_elems / (size_t)std::max<int64_t>(1, hw));
        int axis_off = 0;
        for (size_t k = 0; k < nd.in.size(); ++k) {
            const int tid = nd.in[k];
            const TensorDesc sd = m.D(tid);
            if (sd.n != od.n || sd.h != od.h || sd.w != od.w)
                throw std::runtime_error("oneDNN concat: input geometry mismatch");
            if (!skip_mask[k]) {
                const float* src = act[(size_t)tid].data();
                for (int n = 0; n < sd.n; ++n)
                    for (int c = 0; c < sd.c; ++c)
                        pieces.push_back({src + ((int64_t)n * sd.c + c) * hw,
                                dst + ((int64_t)n * od.c + axis_off + c) * hw,
                                hw * (int64_t)sizeof(float)});
            }
            axis_off += sd.c;
        }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (int64_t i = 0; i < (int64_t)pieces.size(); ++i)
            std::memcpy(pieces[(size_t)i].dst, pieces[(size_t)i].src, (size_t)pieces[(size_t)i].bytes);
        return;
    }
    int axis_off = 0;
    for (size_t k = 0; k < nd.in.size(); ++k) {
        const int tid = nd.in[k];
        const TensorDesc sd = m.D(tid);
        if (sd.n != od.n || sd.h != od.h || sd.w != od.w)
            throw std::runtime_error("oneDNN concat: input geometry mismatch");
        if (!skip_mask[k]) {
            const float* src = act[(size_t)tid].data();
            const int64_t block = (int64_t)sd.c * hw;
            for (int n = 0; n < sd.n; ++n)
                std::memcpy(dst + ((int64_t)n * od.c + axis_off) * hw,
                        src + (int64_t)n * block, sizeof(float) * (size_t)block);
        }
        axis_off += sd.c;
    }
}

void copy_split(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act) {
    const float* src = act[(size_t)nd.in[0]].data();
    const std::vector<CopyRun> runs = split_runs(m, nd);
    int64_t total_elems = 0;
    bool fine_grain = true;
    for (const CopyRun& r : runs) {
        total_elems += r.outer * r.count;
        if (r.inner < 256) fine_grain = false;
    }
    if (fine_grain && total_elems * (int64_t)sizeof(float) >= 262144) {
        struct Piece { const float* src; float* dst; int64_t bytes; };
        std::vector<Piece> pieces;
        for (const CopyRun& r : runs) {
            float* dst = const_cast<float*>(act[(size_t)r.dst].data());
            for (int64_t q = 0; q < r.outer; ++q)
                for (int64_t a = 0; a < r.axis; ++a)
                    pieces.push_back({src + r.src_base + q * r.src_stride + a * r.inner,
                            dst + r.dst_base + q * r.dst_stride + a * r.inner,
                            r.inner * (int64_t)sizeof(float)});
        }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (int64_t i = 0; i < (int64_t)pieces.size(); ++i)
            std::memcpy(pieces[(size_t)i].dst, pieces[(size_t)i].src, (size_t)pieces[(size_t)i].bytes);
        return;
    }
    for (const CopyRun& r : runs) {
        float* dst = const_cast<float*>(act[(size_t)r.dst].data());
        const size_t bytes = sizeof(float) * (size_t)r.count;
        for (int64_t q = 0; q < r.outer; ++q)
            std::memcpy(dst + r.dst_base + q * r.dst_stride,
                    src + r.src_base + q * r.src_stride, bytes);
    }
}

void copy_transpose(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act) {
    const TensorDesc sd = m.D(nd.in[0]);
    const TensorDesc dd = m.D(nd.out[0]);
    int s[4] = {sd.n, sd.c, sd.h, sd.w};
    int d[4] = {dd.n, dd.c, dd.h, dd.w};
    const float* src = act[(size_t)nd.in[0]].data();
    float* dst = const_cast<float*>(act[(size_t)nd.out[0]].data());
    if (nd.sizes.size() == 4 && nd.sizes[0] == 0 && nd.sizes[1] == 1
            && nd.sizes[2] == 3 && nd.sizes[3] == 2 && sd.n == dd.n && sd.c == dd.c
            && sd.h == dd.w && sd.w == dd.h) {
        constexpr int kTile = 32;
        const int th = (sd.h + kTile - 1) / kTile;
        const int tw = (sd.w + kTile - 1) / kTile;
        const int64_t tasks = (int64_t)sd.n * sd.c * th * tw;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(tasks >= 32)
#endif
        for (int64_t task = 0; task < tasks; ++task) {
            int64_t t = task;
            const int tile_w = (int)(t % tw); t /= tw;
            const int tile_h = (int)(t % th); t /= th;
            const int c = (int)(t % sd.c);
            const int n = (int)(t / sd.c);
            const int h0 = tile_h * kTile, h1 = std::min(sd.h, h0 + kTile);
            const int w0 = tile_w * kTile, w1 = std::min(sd.w, w0 + kTile);
            const float* sn = src + ((int64_t)n * sd.c + c) * sd.h * sd.w;
            float* dn = dst + ((int64_t)n * dd.c + c) * dd.h * dd.w;
            for (int iw = w0; iw < w1; ++iw) {
                float* dr = dn + (int64_t)iw * dd.w;
                for (int ih = h0; ih < h1; ++ih) dr[ih] = sn[(int64_t)ih * sd.w + iw];
            }
        }
        return;
    }
    int inv[4] = {0, 1, 2, 3};
    for (int k = 0; k < 4; ++k) inv[(size_t)nd.sizes[(size_t)k]] = k;
    const int64_t rows = (int64_t)d[0] * d[1] * d[2];
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if((int64_t)dd.elems() >= 32768)
#endif
    for (int64_t row = 0; row < rows; ++row) {
        int64_t r = row;
        const int ho = (int)(r % d[2]); r /= d[2];
        const int co = (int)(r % d[1]);
        const int no = (int)(r / d[1]);
        int o[4] = {no, co, ho, 0};
        for (int wo = 0; wo < d[3]; ++wo) {
            o[3] = wo;
            const int i[4] = {o[inv[0]], o[inv[1]], o[inv[2]], o[inv[3]]};
            dst[index4(no, co, ho, wo, d)] = src[index4(i[0], i[1], i[2], i[3], s)];
        }
    }
}

void upsample_nearest(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act) {
    const TensorDesc sd = m.D(nd.in[0]);
    const TensorDesc dd = m.D(nd.out[0]);
    int s[4] = {sd.n, sd.c, sd.h, sd.w};
    int d[4] = {dd.n, dd.c, dd.h, dd.w};
    const float* src = act[(size_t)nd.in[0]].data();
    float* dst = const_cast<float*>(act[(size_t)nd.out[0]].data());
    const int64_t rows = (int64_t)dd.n * dd.c * dd.h;
    if (dd.h == 2 * sd.h && dd.w == 2 * sd.w) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(rows * dd.w >= 32768)
#endif
        for (int64_t row = 0; row < rows; ++row) {
            int64_t r = row;
            const int h = (int)(r % dd.h); r /= dd.h;
            const int c = (int)(r % dd.c);
            const int n = (int)(r / dd.c);
            const int ih = h >> 1;
            const float* sr = src + index4(n, c, ih, 0, s);
            float* dr = dst + index4(n, c, h, 0, d);
            for (int w = 0; w < sd.w; ++w) {
                const float v = sr[w];
                dr[2 * w] = v;
                dr[2 * w + 1] = v;
            }
        }
        return;
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if((int64_t)dd.n * dd.c * dd.h * dd.w >= 32768)
#endif
    for (int64_t row = 0; row < rows; ++row) {
        int64_t r = row;
        const int h = (int)(r % dd.h); r /= dd.h;
        const int c = (int)(r % dd.c);
        const int n = (int)(r / dd.c);
        const int ih = std::min(sd.h - 1, h * sd.h / dd.h);
        const float* sr = src + index4(n, c, ih, 0, s);
        float* dr = dst + index4(n, c, h, 0, d);
        for (int w = 0; w < dd.w; ++w) {
            const int iw = std::min(sd.w - 1, w * sd.w / dd.w);
            dr[w] = sr[iw];
        }
    }
}

void maxpool_local(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act) {
    const TensorDesc sd = m.D(nd.in[0]);
    const TensorDesc dd = m.D(nd.out[0]);
    int s[4] = {sd.n, sd.c, sd.h, sd.w};
    int d[4] = {dd.n, dd.c, dd.h, dd.w};
    const float* src = act[(size_t)nd.in[0]].data();
    float* dst = const_cast<float*>(act[(size_t)nd.out[0]].data());
    const int pad = nd.p;
    for (int n = 0; n < dd.n; ++n) {
        for (int c = 0; c < dd.c; ++c) {
            for (int oh = 0; oh < dd.h; ++oh) {
                for (int ow = 0; ow < dd.w; ++ow) {
                    float best = -INFINITY;
                    for (int kh = 0; kh < nd.k; ++kh) {
                        const int ih = oh * nd.s - pad + kh;
                        if (ih < 0 || ih >= sd.h) continue;
                        for (int kw = 0; kw < nd.k; ++kw) {
                            const int iw = ow * nd.s - pad + kw;
                            if (iw < 0 || iw >= sd.w) continue;
                            best = std::max(best, src[index4(n, c, ih, iw, s)]);
                        }
                    }
                    dst[index4(n, c, oh, ow, d)] = best;
                }
            }
        }
    }
}

void local_unary(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act, int kind) {
    const int64_t n = m.D(nd.in[0]).elems();
    const float* src = act[(size_t)nd.in[0]].data();
    float* dst = const_cast<float*>(act[(size_t)nd.out[0]].data());
    if (kind == 0) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n >= 32768)
#endif
        for (int64_t i = 0; i < n; ++i) {
            const float x = src[i];
            dst[i] = x / (1.0f + std::exp(-x));
        }
    } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n >= 32768)
#endif
        for (int64_t i = 0; i < n; ++i) dst[i] = 1.0f / (1.0f + std::exp(-src[i]));
    }
}

void local_binary(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act, int kind) {
    const int64_t n = m.D(nd.out[0]).elems();
    float* dst = const_cast<float*>(act[(size_t)nd.out[0]].data());
    if (nd.in.size() == 1) {
        const float* src = act[(size_t)nd.in[0]].data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n >= 32768)
#endif
        for (int64_t i = 0; i < n; ++i) dst[i] = src[i] * nd.scale;
        return;
    }
    const float* a = act[(size_t)nd.in[0]].data();
    const float* b = act[(size_t)nd.in[1]].data();
    const int64_t na = m.D(nd.in[0]).elems();
    const int64_t nb = m.D(nd.in[1]).elems();
    if (na == n && nb == n) {
        if (kind == 0) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n >= 32768)
#endif
            for (int64_t i = 0; i < n; ++i) dst[i] = a[i] + b[i];
        } else if (kind == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n >= 32768)
#endif
            for (int64_t i = 0; i < n; ++i) dst[i] = a[i] - b[i];
        } else if (kind == 2) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n >= 32768)
#endif
            for (int64_t i = 0; i < n; ++i) dst[i] = a[i] * b[i];
        } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n >= 32768)
#endif
            for (int64_t i = 0; i < n; ++i) dst[i] = a[i] / b[i];
        }
        return;
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n >= 32768)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const float av = na == n ? a[i] : a[i % na];
        const float bv = nb == n ? b[i] : b[i % nb];
        switch (kind) {
            case 0: dst[i] = av + bv; break;
            case 1: dst[i] = av - bv; break;
            case 2: dst[i] = av * bv; break;
            default: dst[i] = av / bv; break;
        }
    }
}

}  // namespace

class OneDnnBackend : public Backend {
    struct ConvPlan {
        bool active = false;
        dnnl::convolution_forward::primitive_desc pd;
        memory::desc src_desc;
        memory::desc dst_desc;
    };
    struct F32Producer {
        int node = -1;
        memory::desc desc;
        float* data = nullptr;
    };
    struct NativeTensor {
        memory::desc desc;
        float* data = nullptr;
    };

public:
    explicit OneDnnBackend(int threads) : threads_(threads), engine_(), stream_() {
        const char* mask_text = getenv("YOLO_CPU_MASK");
        if (mask_text && *mask_text) {
            bool ok = false;
            const uint64_t mask = parse_cpu_mask(mask_text, ok);
            if (!ok) throw std::runtime_error(strfmt("invalid YOLO_CPU_MASK='%s'", mask_text));
            apply_cpu_mask(mask);
            cpu_mask_ = mask_text;
            int count = 0;
            for (uint64_t bits = mask; bits; bits &= bits - 1) ++count;
            threads_ = std::max(1, count);  // mask determines the OpenMP team size
        }
#if defined(_OPENMP)
        if (threads_ > 0) {
            const std::string omp_threads = std::to_string(threads_);
#if defined(_WIN32)
            _putenv_s("OMP_NUM_THREADS", omp_threads.c_str());
#else
            setenv("OMP_NUM_THREADS", omp_threads.c_str(), 1);
#endif
            omp_set_num_threads(threads_);
            if (getenv("YOLO_INFO")) fprintf(stderr, "oneDNN: omp_get_max_threads=%d\n", omp_get_max_threads());
        }
#else
        (void)threads_;
#endif
        engine_ = engine(engine::kind::cpu, 0);
        stream_ = stream(engine_);
    }

    const char* name() const override { return name_.c_str(); }

    void prepare(Model& m) override {
        model_ = &m;
        fp16_ = m.meta.fp16;
        steps_.assign(m.g.nodes.size(), {});
        direct_half_out_.assign(m.g.nodes.size(), 0);
        sink_conv_.assign(m.g.nodes.size(), 0);
        native_only_node_.assign(m.g.nodes.size(), 0);
        conv_needs_nchw_.assign(m.g.nodes.size(), 0);
        conv_plans_.assign(m.g.nodes.size(), {});
        sink_read_.clear();
        native_tensors_.clear();
        f32_producers_.clear();
        act_.assign(m.tensors.size(), {});
        half_.assign(m.tensors.size(), {});
        for (size_t i = 0; i < m.tensors.size(); ++i) {
            const Tensor& t = m.tensors[i];
            if (t.kind == TensorKind::Weight || t.kind == TensorKind::Bias) {
                if (fp16_ && t.kind == TensorKind::Weight) {
                    quant_weights_[(int)i].resize(t.host.size());
                    weights_h_[(int)i].resize(t.host.size());
                    for (size_t k = 0; k < t.host.size(); ++k) {
                        const uint16_t quantization_half = f32_to_f16(t.host[k]);
                        weights_h_[(int)i][k] = quantization_half;
                        quant_weights_[(int)i][k] = half_to_float(quantization_half);
                    }
                }
                continue;
            }
            act_[i].assign((size_t)t.desc.elems(), 0.0f);
            if (fp16_) half_[i].assign((size_t)t.desc.elems(), 0);
        }

        // Try the native fp16 Conv path first. On CPUs without an fp16 Conv
        // primitive this falls back to f32 compute with fp16-quantized storage.
        if (fp16_) {
            for (size_t i = 0; i < m.g.nodes.size(); ++i)
                if (m.g.nodes[i].op == Op::Conv) build_conv_f16(m, m.g.nodes[i], i);
        }
        // Plan all f32 Conv primitives before wiring them. This exposes the
        // producer/consumer memory descriptors so compatible Conv chains can
        // stay in oneDNN blocked layout across node boundaries.
        for (size_t i = 0; i < m.g.nodes.size(); ++i) {
            if (m.g.nodes[i].op == Op::Conv && !direct_half_out_[i])
                plan_conv_f32(m, m.g.nodes[i], i);
        }

        std::vector<std::vector<int>> consumers(m.tensors.size());
        std::vector<int> out_writers(m.tensors.size(), 0);
        for (size_t i = 0; i < m.g.nodes.size(); ++i)
            for (int tid : m.g.nodes[i].in) consumers[(size_t)tid].push_back((int)i);
        for (size_t i = 0; i < m.g.nodes.size(); ++i)
            for (int tid : m.g.nodes[i].out) out_writers[(size_t)tid]++;
        std::vector<char> must_nchw(m.tensors.size(), 0);
        for (int tid : m.g.outputs) if (tid >= 0) must_nchw[(size_t)tid] = 1;
        for (int tid : m.layer_out) if (tid >= 0) must_nchw[(size_t)tid] = 1;

        for (size_t i = 0; i < m.g.nodes.size(); ++i) {
            ConvPlan& plan = conv_plans_[i];
            if (!plan.active) continue;
            const Node& nd = m.g.nodes[i];
            const int out_tid = nd.out[0];
            const bool unique_writer = out_writers[(size_t)out_tid] == 1;
            bool need_nchw = !unique_writer || nd.sink_tid >= 0 || must_nchw[(size_t)out_tid]
                    || consumers[(size_t)out_tid].empty();
            if (!need_nchw) {
                for (int cj : consumers[(size_t)out_tid]) {
                    const Node& cn = m.g.nodes[(size_t)cj];
                    const ConvPlan& cp = conv_plans_[(size_t)cj];
                    if (cn.op != Op::Conv || !cp.active || !(cp.src_desc == plan.dst_desc)) {
                        need_nchw = true;
                        break;
                    }
                }
            }
            conv_needs_nchw_[i] = need_nchw ? 1 : 0;
            native_only_node_[i] = need_nchw ? 0 : 1;
            if (unique_writer) f32_producers_[out_tid] = F32Producer{(int)i, plan.dst_desc, nullptr};
        }

        for (size_t i = 0; i < m.g.nodes.size(); ++i) {
            const Op op = m.g.nodes[i].op;
            if (op == Op::Conv) {
                if (conv_plans_[i].active) connect_conv_f32(m, m.g.nodes[i], i);
                continue;
            }
            switch (op) {
                case Op::MatMul: build_matmul(m, m.g.nodes[i], i); break;
                case Op::Softmax: build_softmax(m, m.g.nodes[i], i); break;
                case Op::Silu: build_local(m, m.g.nodes[i], i, 0); break;
                case Op::Sigmoid: build_local(m, m.g.nodes[i], i, 1); break;
                case Op::Add: build_binary(m, m.g.nodes[i], i, 0); break;
                case Op::Sub: build_binary(m, m.g.nodes[i], i, 1); break;
                case Op::Mul: build_binary(m, m.g.nodes[i], i, 2); break;
                case Op::Div: build_binary(m, m.g.nodes[i], i, 3); break;
                case Op::Concat: build_concat(m, m.g.nodes[i], i); break;
                case Op::Split: build_split(m, m.g.nodes[i], i); break;
                case Op::MaxPool: build_maxpool(m, m.g.nodes[i], i); break;
                case Op::Upsample: build_upsample(m, m.g.nodes[i], i); break;
                case Op::Transpose: build_transpose(m, m.g.nodes[i], i); break;
                case Op::Reshape: build_reshape(m, m.g.nodes[i], i); break;
                case Op::Identity: build_identity(i); break;
                case Op::Conv: break;
            }
        }
        stream_.wait();
        name_ = fp16_ ? "onednn (fp16 storage, f32 compute" : "onednn (f32";
        if (!cpu_mask_.empty()) name_ += ", cpu-mask=" + cpu_mask_ + strfmt(", %d threads", threads_);
        else if (threads_ > 0) name_ += strfmt(", %d threads", threads_);
        name_ += ")";
    }

    void set_input(int tid, const float* data) override {
        const int64_t n = model_->D(tid).elems();
        if (fp16_) {
            quantize_roundtrip(data, half_[(size_t)tid].data(), act_[(size_t)tid].data(), n);
        } else std::memcpy(act_[(size_t)tid].data(), data, sizeof(float) * (size_t)n);
    }

    void run() override {
        timings_.clear();
        static const bool trace = getenv("YOLO_TRACE") != nullptr;
        for (size_t i = 0; i < steps_.size(); ++i) {
            const Node& nd = model_->g.nodes[i];
            if (trace) fprintf(stderr, "onednn %3zu %-9s %s\n", i, op_name(nd.op), nd.name.c_str());
            const double t0 = now_ms();
            try {
                if (steps_[i].run) steps_[i].run();
                stream_.wait();
                if (!direct_half_out_[i] && !sink_conv_[i] && !native_only_node_[i]) store_outputs(nd);
            } catch (const std::exception& e) {
                throw std::runtime_error(strfmt("oneDNN node %zu '%s' (%s): %s", i, nd.name.c_str(),
                        op_name(nd.op), e.what()));
            }
            timings_.push_back({op_name(nd.op), nd.name, now_ms() - t0});
        }
    }

    void get(int tid, float* dst) override {
        const int64_t n = model_->D(tid).elems();
        auto sr = sink_read_.find(tid);
        if (sr != sink_read_.end()) {
            const int src_tid = sr->second.first;
            const int64_t off = sr->second.second;
            if (fp16_) halves_to_floats(half_[(size_t)src_tid].data() + off, dst, n);
            else std::memcpy(dst, act_[(size_t)src_tid].data() + off, sizeof(float) * (size_t)n);
            return;
        }
        auto nt = native_tensors_.find(tid);
        if (nt != native_tensors_.end()) {
            const memory::desc plain_md = md4(model_->D(tid), format_tag::nchw, data_type::f32);
            memory src(nt->second.desc, engine_, nt->second.data);
            memory dst(plain_md, engine_, dst);
            dnnl::reorder reorder(src, dst);
            reorder.execute(stream_, src, dst);
            stream_.wait();
            return;
        }
        if (fp16_) halves_to_floats(half_[(size_t)tid].data(), dst, n);
        else std::memcpy(dst, act_[(size_t)tid].data(), sizeof(float) * (size_t)n);
    }

    void request_timings(bool on) override { want_timings_ = on; }
    std::vector<Timing> timings() const override { return timings_; }

private:
    struct Step {
        std::function<void()> run;
    };

    static double now_ms() {
        using clock = std::chrono::high_resolution_clock;
        return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
    }

    float* act(int tid) { return act_[(size_t)tid].data(); }
    const float* act(int tid) const { return act_[(size_t)tid].data(); }

    const float* weight_data(const Model& m, int tid) const {
        if (fp16_) {
            auto it = quant_weights_.find(tid);
            if (it != quant_weights_.end()) return it->second.data();
        }
        return m.T(tid).host.data();
    }

    void sync_inputs(const Node& nd) {
        if (!fp16_) return;
        for (int tid : nd.in) {
            if (half_[(size_t)tid].empty()) continue;
            const int64_t n = model_->D(tid).elems();
            halves_to_floats(half_[(size_t)tid].data(), act_[ (size_t)tid ].data(), n);
        }
    }

    void store_outputs(const Node& nd) {
        if (!fp16_) return;
        for (int tid : nd.out) {
            const int64_t n = model_->D(tid).elems();
            float* f = act_[(size_t)tid].data();
            uint16_t* h = half_[(size_t)tid].data();
            quantize_roundtrip(f, h, f, n);
        }
    }

    bool build_conv_f16(Model& m, const Node& nd, size_t node_index) {
        const ConvAttrs& a = nd.conv;
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc out = m.D(nd.out[0]);
        const int oc = out.c;
        const int icg = in.c / a.groups;

        const memory::desc plain_src_md = md4(in, format_tag::nchw, data_type::f16);
        const memory::desc plain_dst_md = md4(out, format_tag::nchw, data_type::f16);
        const memory::desc src_md = md4(in, format_tag::any, data_type::f16);
        const memory::desc dst_md = md4(out, format_tag::any, data_type::f16);
        const memory::desc wei_src_md = a.groups == 1
                ? memory::desc({oc, icg, a.kh, a.kw}, data_type::f16, format_tag::oihw)
                : memory::desc({a.groups, oc / a.groups, icg, a.kh, a.kw},
                               data_type::f16, format_tag::goihw);
        const memory::desc wei_any_md = a.groups == 1
                ? memory::desc({oc, icg, a.kh, a.kw}, data_type::f16, format_tag::any)
                : memory::desc({a.groups, oc / a.groups, icg, a.kh, a.kw},
                               data_type::f16, format_tag::any);
        const memory::desc bias_md({oc}, data_type::f32, format_tag::x);

        primitive_attr attr;
        if (a.act == 1) {
            dnnl::post_ops ops;
            ops.append_eltwise(algorithm::eltwise_swish, 1.0f, 0.0f);
            attr.set_post_ops(ops);
        }

        dnnl::convolution_forward::primitive_desc pd;
        try {
            pd = dnnl::convolution_forward::primitive_desc(
                    engine_, prop_kind::forward_inference, algorithm::convolution_direct,
                    src_md, wei_any_md, bias_md, dst_md, {a.sh, a.sw}, {a.dh - 1, a.dw - 1},
                    {a.ph, a.pw}, {a.ph, a.pw}, attr);
        } catch (const std::exception&) {
            return false;
        }

        const memory::desc wei_dst_md = pd.weights_desc();
        if (wei_dst_md.get_size() % sizeof(uint16_t) != 0
                || pd.bias_desc().get_size() % sizeof(float) != 0)
            return false;
        packed_h_[nd.in[1]].assign((size_t)(wei_dst_md.get_size() / sizeof(uint16_t)), 0);
        packed_bias_f16_[nd.in[2]].assign((size_t)(pd.bias_desc().get_size() / sizeof(float)), 0.0f);

        memory wei_src(wei_src_md, engine_, const_cast<uint16_t*>(weights_h_.at(nd.in[1]).data()));
        memory wei_dst(wei_dst_md, engine_, packed_h_[nd.in[1]].data());
        dnnl::reorder(wei_src, wei_dst).execute(stream_, wei_src, wei_dst);
        memory bias_src(bias_md, engine_, const_cast<float*>(m.T(nd.in[2]).host.data()));
        memory bias_dst(pd.bias_desc(), engine_, packed_bias_f16_[nd.in[2]].data());
        dnnl::reorder(bias_src, bias_dst).execute(stream_, bias_src, bias_dst);

        const memory::desc conv_src_md = pd.src_desc();
        const memory::desc conv_dst_md = pd.dst_desc();
        if (conv_src_md.get_size() % sizeof(uint16_t) != 0
                || conv_dst_md.get_size() % sizeof(uint16_t) != 0)
            return false;
        conv_src_h_tmp_[node_index].assign((size_t)(conv_src_md.get_size() / sizeof(uint16_t)), 0);
        conv_dst_h_tmp_[node_index].assign((size_t)(conv_dst_md.get_size() / sizeof(uint16_t)), 0);

        memory src_plain(plain_src_md, engine_, half_[(size_t)nd.in[0]].data());
        memory dst_plain(plain_dst_md, engine_, half_[(size_t)nd.out[0]].data());
        memory src_conv(conv_src_md, engine_, conv_src_h_tmp_[node_index].data());
        memory dst_conv(conv_dst_md, engine_, conv_dst_h_tmp_[node_index].data());
        dnnl::reorder rin(src_plain, src_conv);
        dnnl::reorder rout(dst_conv, dst_plain);
        direct_half_out_[node_index] = 1;
        dnnl::convolution_forward prim(pd);
        steps_[node_index].run = [this, rin, rout, prim, src_plain, src_conv,
                                  wei_dst, bias_dst, dst_conv, dst_plain]() mutable {
            rin.execute(stream_, src_plain, src_conv);
            prim.execute(stream_, {{DNNL_ARG_SRC, src_conv}, {DNNL_ARG_WEIGHTS, wei_dst},
                                   {DNNL_ARG_BIAS, bias_dst}, {DNNL_ARG_DST, dst_conv}});
            rout.execute(stream_, dst_conv, dst_plain);
        };
        return true;
    }

    void plan_conv_f32(Model& m, const Node& nd, size_t node_index) {
        const ConvAttrs& a = nd.conv;
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc out = m.D(nd.out[0]);
        const int oc = out.c;
        const int icg = in.c / a.groups;

        const data_type io_dt = data_type::f32;
        const memory::desc src_md = md4(in, format_tag::any);
        const memory::desc dst_md = md4(out, format_tag::any);
        const memory::desc wei_src_md = a.groups == 1
                ? memory::desc({oc, icg, a.kh, a.kw}, io_dt, format_tag::oihw)
                : memory::desc({a.groups, oc / a.groups, icg, a.kh, a.kw},
                               io_dt, format_tag::goihw);
        const memory::desc wei_any_md = a.groups == 1
                ? memory::desc({oc, icg, a.kh, a.kw}, data_type::f32, format_tag::any)
                : memory::desc({a.groups, oc / a.groups, icg, a.kh, a.kw},
                               data_type::f32, format_tag::any);
        const memory::desc bias_md = memory::desc({oc}, data_type::f32, format_tag::x);

        primitive_attr attr;
        if (a.act == 1) {
            dnnl::post_ops ops;
            ops.append_eltwise(algorithm::eltwise_swish, 1.0f, 0.0f);
            attr.set_post_ops(ops);
        }

        const memory::dims strides = {a.sh, a.sw};
        const memory::dims dilates = {a.dh - 1, a.dw - 1};
        const memory::dims pad_l = {a.ph, a.pw};
        const memory::dims pad_r = {a.ph, a.pw};

        ConvPlan& plan = conv_plans_[node_index];
        try {
            plan.pd = dnnl::convolution_forward::primitive_desc(
                    engine_, prop_kind::forward_inference, algorithm::convolution_direct,
                    src_md, wei_any_md, bias_md, dst_md, strides, dilates, pad_l, pad_r, attr);
        } catch (const std::exception& e) {
            throw std::runtime_error(strfmt("oneDNN conv '%s' in=%s out=%s k=%dx%d s=%dx%d p=%dx%d g=%d: %s",
                    nd.name.c_str(), in.str().c_str(), out.str().c_str(), a.kh, a.kw, a.sh, a.sw,
                    a.ph, a.pw, a.groups, e.what()));
        }

        const memory::desc wei_dst_md = plan.pd.weights_desc();
        if (wei_dst_md.get_size() % sizeof(float) != 0)
            throw std::runtime_error("oneDNN conv: packed weights are not float sized");
        packed_[nd.in[1]].assign((size_t)(wei_dst_md.get_size() / sizeof(float)), 0.0f);
        packed_[nd.in[2]].assign((size_t)(plan.pd.bias_desc().get_size() / sizeof(float)), 0.0f);

        memory wei_src(wei_src_md, engine_, const_cast<float*>(weight_data(m, nd.in[1])));
        memory wei_dst(wei_dst_md, engine_, packed_[nd.in[1]].data());
        dnnl::reorder(wei_src, wei_dst).execute(stream_, wei_src, wei_dst);

        memory bias_src(bias_md, engine_, const_cast<float*>(m.T(nd.in[2]).host.data()));
        memory bias_dst(plan.pd.bias_desc(), engine_, packed_[nd.in[2]].data());
        dnnl::reorder(bias_src, bias_dst).execute(stream_, bias_src, bias_dst);

        plan.src_desc = plan.pd.src_desc();
        plan.dst_desc = plan.pd.dst_desc();
        if (plan.src_desc.get_size() % sizeof(float) != 0
                || plan.dst_desc.get_size() % sizeof(float) != 0)
            throw std::runtime_error("oneDNN conv: blocked buffers are not float sized");
        plan.active = true;
    }

    void connect_conv_f32(Model& m, const Node& nd, size_t node_index) {
        const ConvPlan& plan = conv_plans_[node_index];
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc out = m.D(nd.out[0]);
        const int64_t dst_elems = (int64_t)(plan.dst_desc.get_size() / sizeof(float));
        conv_dst_tmp_[node_index].assign((size_t)dst_elems, 0.0f);
        float* dst_native_data = conv_dst_tmp_[node_index].data();
        memory dst_native(plan.dst_desc, engine_, dst_native_data);

        auto prod = f32_producers_.find(nd.in[0]);
        const bool reuse_native = prod != f32_producers_.end()
                && prod->second.node < (int)node_index && prod->second.data != nullptr
                && prod->second.desc == plan.src_desc;
        std::shared_ptr<dnnl::reorder> rin;
        memory src_plain;
        memory src_exec;
        if (reuse_native) {
            src_exec = memory(plan.src_desc, engine_, prod->second.data);
        } else {
            const int64_t src_elems = (int64_t)(plan.src_desc.get_size() / sizeof(float));
            conv_src_tmp_[node_index].assign((size_t)src_elems, 0.0f);
            src_plain = memory(md4(in, format_tag::nchw, data_type::f32), engine_, act(nd.in[0]));
            src_exec = memory(plan.src_desc, engine_, conv_src_tmp_[node_index].data());
            rin = std::make_shared<dnnl::reorder>(src_plain, src_exec);
        }
        auto own = f32_producers_.find(nd.out[0]);
        if (own != f32_producers_.end() && own->second.node == (int)node_index)
            own->second.data = dst_native_data;

        memory wei_dst(plan.pd.weights_desc(), engine_, packed_[nd.in[1]].data());
        memory bias_dst(plan.pd.bias_desc(), engine_, packed_[nd.in[2]].data());

        const bool sink = nd.sink_tid >= 0 && out.n == 1 && m.D(nd.sink_tid).n == 1;
        const int64_t sink_off = sink ? (int64_t)nd.sink_off * out.h * out.w : 0;
        std::shared_ptr<dnnl::reorder> rout;
        memory dst_plain;
        if (conv_needs_nchw_[node_index]) {
            const memory::desc plain_dst_md = md4(out, format_tag::nchw, data_type::f32);
            dst_plain = memory(plain_dst_md, engine_,
                    sink ? act(nd.sink_tid) + sink_off : act(nd.out[0]));
            rout = std::make_shared<dnnl::reorder>(dst_native, dst_plain);
            if (sink) {
                sink_conv_[node_index] = 1;
                sink_read_[nd.out[0]] = {nd.sink_tid, sink_off};
            }
        } else {
            // This tensor is consumed only by Conv nodes with the same blocked
            // descriptor; it never needs a materialized NCHW copy.
            native_tensors_[nd.out[0]] = NativeTensor{plan.dst_desc, dst_native_data};
        }

        dnnl::convolution_forward prim(plan.pd);
        const bool fp16 = fp16_;
        steps_[node_index].run = [this, prim, src_plain, src_exec, wei_dst, bias_dst,
                                   dst_native, dst_plain, rin, rout, fp16,
                                   dst_native_data, dst_elems]() mutable {
            if (rin) rin->execute(stream_, src_plain, src_exec);
            prim.execute(stream_, {{DNNL_ARG_SRC, src_exec}, {DNNL_ARG_WEIGHTS, wei_dst},
                                   {DNNL_ARG_BIAS, bias_dst}, {DNNL_ARG_DST, dst_native}});
            if (fp16) round_to_f16_inplace(dst_native_data, dst_elems);
            if (rout) rout->execute(stream_, dst_native, dst_plain);
        };
    }

    void build_matmul(Model& m, const Node& nd, size_t node_index) {
        const TensorDesc da = m.D(nd.in[0]);
        const TensorDesc db = m.D(nd.in[1]);
        const TensorDesc dc = m.D(nd.out[0]);
        const dnnl::memory::dim batch = (dnnl::memory::dim)da.n * da.c;
        const dnnl::memory::dim M = da.h;
        const dnnl::memory::dim K = da.w;
        const dnnl::memory::dim N = db.w;
        const memory::desc a_md({batch, M, K}, data_type::f32, format_tag::abc);
        const memory::desc b_md({batch, K, N}, data_type::f32, format_tag::abc);
        const memory::desc c_md({batch, M, N}, data_type::f32, format_tag::abc);
        dnnl::matmul::primitive_desc pd(engine_, a_md, b_md, c_md);
        const Tensor& tb = m.T(nd.in[1]);
        const float* bp = (tb.kind == TensorKind::Weight || tb.kind == TensorKind::Bias)
                ? weight_data(m, nd.in[1]) : act(nd.in[1]);
        memory a(a_md, engine_, act(nd.in[0]));
        memory b(b_md, engine_, const_cast<float*>(bp));
        memory c(c_md, engine_, act(nd.out[0]));
        dnnl::matmul prim(pd);
        (void)dc;
        steps_[node_index].run = [this, prim, a, b, c]() mutable {
            prim.execute(stream_, {{DNNL_ARG_SRC, a}, {DNNL_ARG_WEIGHTS, b}, {DNNL_ARG_DST, c}});
        };
    }

    void build_softmax(Model& m, const Node& nd, size_t node_index) {
        const memory::desc src_md = md4(m.D(nd.in[0]));
        const memory::desc dst_md = md4(m.D(nd.out[0]));
        dnnl::softmax_forward::primitive_desc pd(
                engine_, prop_kind::forward_inference, algorithm::softmax_accurate,
                src_md, dst_md, nd.axis);
        memory src(src_md, engine_, act(nd.in[0]));
        memory dst(dst_md, engine_, act(nd.out[0]));
        dnnl::softmax_forward prim(pd);
        steps_[node_index].run = [this, prim, src, dst]() mutable {
            prim.execute(stream_, {{DNNL_ARG_SRC, src}, {DNNL_ARG_DST, dst}});
        };
    }

    void build_local(Model& m, const Node& nd, size_t node_index, int kind) {
        steps_[node_index].run = [this, &m, &nd, kind]() { local_unary(m, nd, act_, kind); };
    }

    void build_binary(Model& m, const Node& nd, size_t node_index, int kind) {
        steps_[node_index].run = [this, &m, &nd, kind]() { local_binary(m, nd, act_, kind); };
    }

    void build_concat(Model& m, const Node& nd, size_t node_index) {
        std::vector<char> skip_mask(nd.in.size(), 0);
        for (size_t i = 0; i < m.g.nodes.size(); ++i) {
            const Node& pn = m.g.nodes[i];
            if (pn.sink_tid != nd.out[0] || !sink_conv_[i]) continue;
            for (size_t k = 0; k < nd.in.size(); ++k)
                if (has_index(nd.skip_in, (int)k)) {
                    // A sunk Conv writes the only consumer input; skip it only when this
                    // backend actually performed the in-place write (f32 compute path).
                    int off = 0;
                    for (size_t q = 0; q < k; ++q) off += m.D(nd.in[q]).c;
                    if (pn.sink_off == off) skip_mask[k] = 1;
                }
        }
        steps_[node_index].run = [this, &m, &nd, skip_mask]() { copy_concat(m, nd, act_, skip_mask); };
    }

    void build_split(Model& m, const Node& nd, size_t node_index) {
        steps_[node_index].run = [this, &m, &nd]() { copy_split(m, nd, act_); };
    }

    void build_maxpool(Model& m, const Node& nd, size_t node_index) {
        const memory::desc src_md = md4(m.D(nd.in[0]), format_tag::nchw, data_type::f32);
        const memory::desc dst_md = md4(m.D(nd.out[0]), format_tag::nchw, data_type::f32);
        try {
            dnnl::pooling_forward::primitive_desc pd(engine_, prop_kind::forward_inference,
                    algorithm::pooling_max, src_md, dst_md, {nd.s, nd.s}, {nd.k, nd.k},
                    {0, 0}, {nd.p, nd.p}, {nd.p, nd.p});
            memory src(src_md, engine_, act(nd.in[0]));
            memory dst(dst_md, engine_, act(nd.out[0]));
            dnnl::pooling_forward prim(pd);
            steps_[node_index].run = [this, prim, src, dst]() mutable {
                prim.execute(stream_, {{DNNL_ARG_SRC, src}, {DNNL_ARG_DST, dst}});
            };
        } catch (const std::exception&) {
            steps_[node_index].run = [this, &m, &nd]() { maxpool_local(m, nd, act_); };
        }
    }

    void build_upsample(Model& m, const Node& nd, size_t node_index) {
        steps_[node_index].run = [this, &m, &nd]() { upsample_nearest(m, nd, act_); };
    }

    void build_transpose(Model& m, const Node& nd, size_t node_index) {
        steps_[node_index].run = [this, &m, &nd]() { copy_transpose(m, nd, act_); };
    }

    void build_reshape(Model& m, const Node& nd, size_t node_index) {
        steps_[node_index].run = [this, &m, &nd]() {
            std::memcpy(act(nd.out[0]), act(nd.in[0]), sizeof(float) * (size_t)m.D(nd.out[0]).elems());
        };
    }

    void build_identity(size_t node_index) {
        steps_[node_index].run = [] {};
    }

    Model* model_ = nullptr;
    int threads_ = 0;
    std::string cpu_mask_;
    engine engine_;
    stream stream_;
    std::string name_ = "onednn";
    bool fp16_ = false;
    std::vector<std::vector<float>> act_;
    std::vector<std::vector<uint16_t>> half_;
    std::map<int, std::vector<float>> quant_weights_;
    std::map<int, std::vector<uint16_t>> weights_h_;
    std::map<int, std::vector<float>> packed_;
    std::map<int, std::vector<uint16_t>> packed_h_;
    std::map<int, std::vector<float>> packed_bias_f16_;
    std::map<size_t, std::vector<float>> conv_src_tmp_;
    std::map<size_t, std::vector<float>> conv_dst_tmp_;
    std::map<size_t, std::vector<uint16_t>> conv_src_h_tmp_;
    std::map<size_t, std::vector<uint16_t>> conv_dst_h_tmp_;
    std::vector<char> direct_half_out_;
    std::vector<char> sink_conv_;
    std::vector<char> native_only_node_;
    std::vector<char> conv_needs_nchw_;
    std::vector<ConvPlan> conv_plans_;
    std::map<int, NativeTensor> native_tensors_;
    std::map<int, F32Producer> f32_producers_;
    std::map<int, std::pair<int, int64_t>> sink_read_;
    std::vector<Step> steps_;
    std::vector<Timing> timings_;
    bool want_timings_ = false;
};

std::unique_ptr<Backend> make_onednn_backend(int threads) {
    return std::make_unique<OneDnnBackend>(threads);
}

}  // namespace yolo
