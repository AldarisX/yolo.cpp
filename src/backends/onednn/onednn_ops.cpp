#include "backends/onednn/onednn_backend.h"
#include "backends/onednn/onednn_common.h"
#include "core/base.h"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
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

void floats_to_half(const float* src, uint16_t* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_f16(src[i]);
}

void halves_to_floats(const uint16_t* src, float* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
}

memory::dims dims4(const TensorDesc& d) {
    return {d.n, d.c, d.h, d.w};
}

memory::desc md4(const TensorDesc& d, format_tag tag,
        data_type dt) {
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

void copy_concat(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act) {
    const TensorDesc od = m.D(nd.out[0]);
    int odims[4] = {od.n, od.c, od.h, od.w};
    float* dst = const_cast<float*>(act[(size_t)nd.out[0]].data());
    int axis_off = 0;
    for (int tid : nd.in) {
        const TensorDesc sd = m.D(tid);
        int sdims[4] = {sd.n, sd.c, sd.h, sd.w};
        const float* src = act[(size_t)tid].data();
        for (int n = 0; n < sd.n; ++n) {
            for (int c = 0; c < sd.c; ++c) {
                for (int h = 0; h < sd.h; ++h) {
                    for (int w = 0; w < sd.w; ++w) {
                        int o[4] = {n, c, h, w};
                        o[nd.axis] += axis_off;
                        dst[index4(o[0], o[1], o[2], o[3], odims)] =
                                src[index4(n, c, h, w, sdims)];
                    }
                }
            }
        }
        axis_off += sdims[nd.axis];
    }
}

void copy_split(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act) {
    const TensorDesc sd = m.D(nd.in[0]);
    int sdims[4] = {sd.n, sd.c, sd.h, sd.w};
    const float* src = act[(size_t)nd.in[0]].data();
    int axis_off = 0;
    for (size_t k = 0; k < nd.out.size(); ++k) {
        const TensorDesc dd = m.D(nd.out[k]);
        int ddims[4] = {dd.n, dd.c, dd.h, dd.w};
        float* dst = const_cast<float*>(act[(size_t)nd.out[k]].data());
        for (int n = 0; n < dd.n; ++n) {
            for (int c = 0; c < dd.c; ++c) {
                for (int h = 0; h < dd.h; ++h) {
                    for (int w = 0; w < dd.w; ++w) {
                        int i[4] = {n, c, h, w};
                        i[nd.axis] += axis_off;
                        dst[index4(n, c, h, w, ddims)] = src[index4(i[0], i[1], i[2], i[3], sdims)];
                    }
                }
            }
        }
        axis_off += ddims[nd.axis];
    }
}

void copy_transpose(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act) {
    const TensorDesc sd = m.D(nd.in[0]);
    const TensorDesc dd = m.D(nd.out[0]);
    int s[4] = {sd.n, sd.c, sd.h, sd.w};
    int d[4] = {dd.n, dd.c, dd.h, dd.w};
    const float* src = act[(size_t)nd.in[0]].data();
    float* dst = const_cast<float*>(act[(size_t)nd.out[0]].data());
    for (int no = 0; no < d[0]; ++no) {
        for (int co = 0; co < d[1]; ++co) {
            for (int ho = 0; ho < d[2]; ++ho) {
                for (int wo = 0; wo < d[3]; ++wo) {
                    int o[4] = {no, co, ho, wo};
                    int i[4] = {0, 0, 0, 0};
                    for (int k = 0; k < 4; ++k) i[(size_t)nd.sizes[(size_t)k]] = o[(size_t)k];
                    dst[index4(no, co, ho, wo, d)] = src[index4(i[0], i[1], i[2], i[3], s)];
                }
            }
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
    for (int n = 0; n < dd.n; ++n) {
        for (int c = 0; c < dd.c; ++c) {
            for (int h = 0; h < dd.h; ++h) {
                const int ih = std::min(sd.h - 1, h * sd.h / dd.h);
                for (int w = 0; w < dd.w; ++w) {
                    const int iw = std::min(sd.w - 1, w * sd.w / dd.w);
                    dst[index4(n, c, h, w, d)] = src[index4(n, c, ih, iw, s)];
                }
            }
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
        for (int64_t i = 0; i < n; ++i) {
            const float x = src[i];
            dst[i] = x / (1.0f + std::exp(-x));
        }
    } else {
        for (int64_t i = 0; i < n; ++i) dst[i] = 1.0f / (1.0f + std::exp(-src[i]));
    }
}

void local_binary(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act, int kind) {
    const int64_t n = m.D(nd.out[0]).elems();
    float* dst = const_cast<float*>(act[(size_t)nd.out[0]].data());
    if (nd.in.size() == 1) {
        const float* src = act[(size_t)nd.in[0]].data();
        for (int64_t i = 0; i < n; ++i) dst[i] = src[i] * nd.scale;
        return;
    }
    const float* a = act[(size_t)nd.in[0]].data();
    const float* b = act[(size_t)nd.in[1]].data();
    const int64_t na = m.D(nd.in[0]).elems();
    const int64_t nb = m.D(nd.in[1]).elems();
    for (int64_t i = 0; i < n; ++i) {
        const float av = a[i % na];
        const float bv = b[i % nb];
        switch (kind) {
            case 0: dst[i] = av + bv; break;
            case 1: dst[i] = av - bv; break;
            case 2: dst[i] = av * bv; break;
            default: dst[i] = av / bv; break;
        }
    }
}


void OneDnnBackend::build_matmul(Model& m, const Node& nd, size_t node_index) {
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

void OneDnnBackend::build_softmax(Model& m, const Node& nd, size_t node_index) {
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

void OneDnnBackend::build_local(Model& m, const Node& nd, size_t node_index, int kind) {
        steps_[node_index].run = [this, &m, &nd, kind]() { local_unary(m, nd, act_, kind); };
    }

void OneDnnBackend::build_binary(Model& m, const Node& nd, size_t node_index, int kind) {
        steps_[node_index].run = [this, &m, &nd, kind]() { local_binary(m, nd, act_, kind); };
    }

void OneDnnBackend::build_concat(Model& m, const Node& nd, size_t node_index) {
        steps_[node_index].run = [this, &m, &nd]() { copy_concat(m, nd, act_); };
    }

void OneDnnBackend::build_split(Model& m, const Node& nd, size_t node_index) {
        steps_[node_index].run = [this, &m, &nd]() { copy_split(m, nd, act_); };
    }

void OneDnnBackend::build_maxpool(Model& m, const Node& nd, size_t node_index) {
        steps_[node_index].run = [this, &m, &nd]() { maxpool_local(m, nd, act_); };
    }

void OneDnnBackend::build_upsample(Model& m, const Node& nd, size_t node_index) {
        steps_[node_index].run = [this, &m, &nd]() { upsample_nearest(m, nd, act_); };
    }

void OneDnnBackend::build_transpose(Model& m, const Node& nd, size_t node_index) {
        steps_[node_index].run = [this, &m, &nd]() { copy_transpose(m, nd, act_); };
    }

void OneDnnBackend::build_reshape(Model& m, const Node& nd, size_t node_index) {
        steps_[node_index].run = [this, &m, &nd]() {
            std::memcpy(act(nd.out[0]), act(nd.in[0]), sizeof(float) * (size_t)m.D(nd.out[0]).elems());
        };
    }

void OneDnnBackend::build_identity(size_t node_index) {
        steps_[node_index].run = [] {};
    }

}  // namespace yolo
