// cpu_int8.cpp - experimental W8A8 convolution path inside the built-in CPU backend.
//
// This is the test vehicle for the quantization work, not the final calibrated W8A8
// interface.  Eligible convolutions (groups == 1) quantize weights statically to INT8 per
// output channel and activations dynamically to UINT8 per tensor on every inference.  The
// convolution accumulates in INT32, then dequantizes to FP32 and applies the fused SiLU.
// Other operators and graph boundaries remain FP32.  No image or offline calibration is
// needed for this dynamic-activation test path.
#include "backends/cpu/cpu_backend.h"
#include "backends/cpu/cpu_int8_avx512.h"
#include "backends/cpu/cpu_int8_avx2.h"
#include "graph/layout.h"
#include "core/base.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace yolo {

void CpuBackend::prepare_cpu_int8(Model& m) {
    qconv_.clear();
    int quantized = 0;
    for (const Node& nd : m.g.nodes) {
        if (nd.op != Op::Conv) continue;
        const ConvAttrs& a = nd.conv;
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc od = m.D(nd.out[0]);
        // The Detect head is precision-sensitive.  W8A8 keeps it high precision for now;
        // a backend with a real FP16 compute path can replace this explicit FP32 policy.
        if (protect_sensitive_ && nd.name.find("Detect") != std::string::npos) continue;
        // For this CPU implementation a 1x1 convolution is faster in the tuned FP32 path
        // than through int8 transpose + VNNI; keep it FP32 unless explicitly asked to
        // exercise the all-int8 comparison path.
        if (protect_sensitive_ && a.kh == 1 && a.kw == 1 && !getenv("YOLO_CPU8_QUANT_1X1")) continue;
        if (a.groups != 1 || in.n != 1) continue;  // explicit FP32 fallback, never silently counted
        const std::vector<float>& w = m.T(nd.in[1]).host;
        const int oc = od.c;
        const int kg = in.c * a.kh * a.kw;
        if (oc <= 0 || kg <= 0 || (int64_t)w.size() != (int64_t)oc * kg)
            fail("cpu8: invalid Conv weight shape for node " + nd.name);
        QuantConv q;
        const int kpad = (kg + 3) & ~3;
        q.w.assign((size_t)oc * kpad, 0);
        q.scale.resize((size_t)oc);
        q.sum.resize((size_t)oc);
        for (int o = 0; o < oc; o++) {
            const float* src = w.data() + (size_t)o * kg;
            float amax = 0.f;
            for (int k = 0; k < kg; k++) amax = std::max(amax, std::fabs(src[k]));
            const float scale = amax > 0.f ? amax / 127.f : 1.f;
            q.scale[(size_t)o] = scale;
            int32_t sum = 0;
            for (int k = 0; k < kg; k++) {
                long qv = std::lround(src[k] / scale);
                qv = std::max<long>(-127, std::min<long>(127, qv));
                q.w[(size_t)o * kpad + k] = (int8_t)qv;
                sum += (int32_t)qv;
            }
            q.sum[(size_t)o] = sum;
        }
        if (int8_vnni_ && !getenv("YOLO_CPU8_NO_DIRECT3") &&
            a.kh == 3 && a.kw == 3 && a.sh == a.sw && (a.sh == 1 || a.sh == 2) &&
            a.ph == 1 && a.pw == 1 && a.dh == 1 && a.dw == 1) {
            q.direct3 = true;
            const int nb = (oc + 15) / 16;
            q.w3.assign((size_t)nb * (size_t)in.c * 3 * 64, 0);
            const int kpad = (kg + 3) & ~3;
            for (int ob = 0; ob < nb; ob++) {
                for (int ic = 0; ic < in.c; ic++) {
                    for (int ky = 0; ky < 3; ky++) {
                        const size_t dst_term = (size_t)ob * (size_t)in.c * 3 +
                                                (size_t)ic * 3 + (size_t)ky;
                        for (int lane = 0; lane < 16; lane++) {
                            const int o = ob * 16 + lane;
                            if (o >= oc) continue;
                            for (int kx = 0; kx < 4; kx++) {
                                const int8_t v = kx < 3
                                                     ? q.w[(size_t)o * kpad +
                                                           (size_t)(ic * 3 + ky) * 3 + (size_t)kx]
                                                     : 0;
                                q.w3[dst_term * 64 + (size_t)lane * 4 + (size_t)kx] = v;
                            }
                        }
                    }
                }
            }
        }
        if (int8_vnni_ && getenv("YOLO_CPU8_DIRECT1") &&
            a.kh == 1 && a.kw == 1 && a.sh == 1 && a.sw == 1 &&
            a.ph == 0 && a.pw == 0 && a.dh == 1 && a.dw == 1) {
            q.direct1 = true;
            const int nb = (oc + 15) / 16;
            const int kb = (in.c + 3) / 4;
            q.w1.assign((size_t)nb * kb * 64, 0);
            const int kpad = (kg + 3) & ~3;
            for (int ob = 0; ob < nb; ob++) {
                for (int kbi = 0; kbi < kb; kbi++) {
                    for (int lane = 0; lane < 16; lane++) {
                        const int o = ob * 16 + lane;
                        if (o >= oc) continue;
                        for (int kk = 0; kk < 4; kk++) {
                            const int k = kbi * 4 + kk;
                            if (k < in.c)
                                q.w1[((size_t)ob * kb + kbi) * 64 + (size_t)lane * 4 + kk] =
                                    q.w[(size_t)o * kpad + k];
                        }
                    }
                }
            }
        }
        qconv_.emplace(nd.in[1], std::move(q));
        quantized++;
    }
    if (getenv("YOLO_INFO"))
        fprintf(stderr, "cpu8: %d conv node(s) use UINT8xINT8, %lld use FP32 fallback (%s)\n",
                quantized, (long long)(std::count_if(m.g.nodes.begin(), m.g.nodes.end(),
                                                   [](const Node& n) { return n.op == Op::Conv; }) - quantized),
                int8_vnni_ ? "AVX-512 VNNI dots" : (int8_avx2_ ? "AVX2 dots" : "scalar dots"));
}

void CpuBackend::do_conv_cpu_int8(Model& m, const Node& nd) {
    auto found = qconv_.find(nd.in[1]);
    if (found == qconv_.end() || nd.conv.groups != 1) {
        do_conv(m, nd);
        return;
    }
    const QuantConv& qc = found->second;
    const TensorDesc in = m.D(nd.in[0]);
    const TensorDesc od = m.D(nd.out[0]);
    const ConvAttrs a = nd.conv;
    if (in.n != 1 || in.c * a.kh * a.kw <= 0) {
        do_conv(m, nd);
        return;
    }
    const bool profile = getenv("YOLO_CPU8_TIME") != nullptr;
    const auto pt0 = std::chrono::steady_clock::now();
    const float* X = act(nd.in[0]);
    const float* B = m.T(nd.in[2]).host.data();
    const WriteTarget wt = conv_write_target(m, nd, hints_);
    float* Y = act(wt.tid) + wt.elem_off;
    const int64_t total_in = (int64_t)in.c * in.h * in.w;

    // Dynamic per-tensor UINT8 activation quantisation.  [min, max] includes zero.
    const int qchunks = (int)std::min<int64_t>(
        pool_->size(), std::max<int64_t>(1, (total_in + 65535) / 65536));
    std::vector<float>& qmin = i8_qmin_;
    std::vector<float>& qmax = i8_qmax_;
    qmin.resize((size_t)qchunks);
    qmax.resize((size_t)qchunks);
    par(qchunks, [&](int c) {
        const int64_t b = total_in * c / qchunks, e = total_in * (c + 1) / qchunks;
        if (int8_vnni_) {
            cpu_int8_minmax_avx512(X + b, e - b, &qmin[(size_t)c], &qmax[(size_t)c]);
        } else {
            float mn = X[b], mx = X[b];
            for (int64_t i = b + 1; i < e; i++) {
                mn = std::min(mn, X[i]);
                mx = std::max(mx, X[i]);
            }
            qmin[(size_t)c] = mn;
            qmax[(size_t)c] = mx;
        }
    });
    float mn = qmin[0], mx = qmax[0];
    for (int c = 1; c < qchunks; c++) {
        mn = std::min(mn, qmin[(size_t)c]);
        mx = std::max(mx, qmax[(size_t)c]);
    }
    const float lo = std::min(0.f, mn);
    const float hi = std::max(0.f, mx);
    float ascale = (hi - lo) / 255.f;
    if (!(ascale > 1e-20f)) ascale = 1.f;
    int azp = (int)std::lround(-lo / ascale);
    azp = std::max(0, std::min(255, azp));
    const float inv_scale = 1.f / ascale;
    const float zp_f = (float)azp;
    const int M = od.h * od.w;
    const int Mpad = (M + 15) & ~15;
    const int K = in.c * a.kh * a.kw;
    const int Kpad = (K + 3) & ~3;
    if (qc.direct3 && int8_vnni_) {
        const int W = in.w, H = in.h, C = in.c, oc = od.c;
        const int row_stride = W + 4;
        const int plane = (H + 2) * row_stride;
        std::vector<uint8_t>& qpad = i8_qpad_;
        qpad.resize((size_t)C * plane);
        std::memset(qpad.data(), azp, qpad.size());
        const int rows = C * H;
        const int rchunks = std::max(1, std::min((int)pool_->size(), rows));
        par(rchunks, [&](int task) {
            const int r0 = rows * task / rchunks, r1 = rows * (task + 1) / rchunks;
            for (int r = r0; r < r1; r++) {
                const int c = r / H, y = r - c * H;
                cpu_int8_quant_avx512(X + (size_t)c * H * W + (size_t)y * W,
                                      qpad.data() + (size_t)c * plane +
                                          (size_t)(y + 1) * row_stride + 1,
                                      W, inv_scale, zp_f);
            }
        });
        const auto pt1 = std::chrono::steady_clock::now();
        i8_acc_.resize((size_t)oc * M);
        const int ntiles = (M + 7) / 8;
        const int nch = std::max(1, std::min(pool_->size(), ntiles));
        par(nch, [&](int task) {
            const int t0 = ntiles * task / nch, t1 = ntiles * (task + 1) / nch;
            cpu_int8_conv3x3_vnni(qpad.data(), H, W, od.h, od.w, a.sh, C, oc,
                                  qc.w3.data(), i8_acc_.data(), t0, t1);
            const int m0 = t0 * 8, m1 = std::min(M, t1 * 8);
            for (int o = 0; o < oc; o++) {
                const float scale = ascale * qc.scale[(size_t)o];
                const int32_t shift = (int32_t)azp * qc.sum[(size_t)o];
                const float bias = B ? B[o] : 0.f;
                float* dst = Y + (size_t)o * M;
                const int32_t* acc = i8_acc_.data() + (size_t)o * M;
                for (int m = m0; m < m1; m++) {
                    float v = (float)(acc[m] - shift) * scale + bias;
                    if (a.act == 1) v = v / (1.f + std::exp(-v));
                    dst[m] = v;
                }
            }
        });
        const auto pt2 = std::chrono::steady_clock::now();
        if (profile) {
            const auto ms = [](auto x, auto y) {
                return std::chrono::duration<double, std::milli>(y - x).count();
            };
            fprintf(stderr, "cpu8-time %-28s direct3 quant=%6.2f pad=%6.2f dot=%6.2f ms\n",
                    nd.name.c_str(), ms(pt0, pt1), 0.0, ms(pt1, pt2));
        }
        return;
    }
    std::vector<uint8_t>& qx = i8_qx_;
    qx.resize((size_t)total_in);
    par(qchunks, [&](int c) {
        const int64_t b = total_in * c / qchunks, e = total_in * (c + 1) / qchunks;
        if (int8_vnni_) {
            cpu_int8_quant_avx512(X + b, qx.data() + b, e - b, inv_scale, zp_f);
        } else {
            for (int64_t i = b; i < e; i++) {
                const float v = X[i] * inv_scale + zp_f;
                const int qv = (int)std::nearbyintf(v);
                qx[(size_t)i] = (uint8_t)std::max(0, std::min(255, qv));
            }
        }
    });
    const auto pt1 = std::chrono::steady_clock::now();

    if (qc.direct1 && int8_vnni_ && od.h == in.h && od.w == in.w) {
        const int oc = od.c;
        i8_acc_.resize((size_t)oc * M);
        const int ntiles = (M + 7) / 8;
        const int nch = std::max(1, std::min(pool_->size(), ntiles));
        par(nch, [&](int task) {
            const int t0 = ntiles * task / nch, t1 = ntiles * (task + 1) / nch;
            cpu_int8_conv1x1_vnni(qx.data(), in.c, M, oc, qc.w1.data(),
                                  i8_acc_.data(), t0, t1);
            const int m0 = t0 * 8, m1 = std::min(M, t1 * 8);
            for (int o = 0; o < oc; o++) {
                const float scale = ascale * qc.scale[(size_t)o];
                const int32_t shift = (int32_t)azp * qc.sum[(size_t)o];
                const float bias = B ? B[o] : 0.f;
                float* dst = Y + (size_t)o * M;
                const int32_t* acc = i8_acc_.data() + (size_t)o * M;
                for (int m = m0; m < m1; m++) {
                    float v = (float)(acc[m] - shift) * scale + bias;
                    if (a.act == 1) v = v / (1.f + std::exp(-v));
                    dst[m] = v;
                }
            }
        });
        const auto pt2 = std::chrono::steady_clock::now();
        if (profile) {
            const auto ms = [](auto x, auto y) {
                return std::chrono::duration<double, std::milli>(y - x).count();
            };
            fprintf(stderr, "cpu8-time %-28s direct1 quant=%6.2f col=%6.2f dot=%6.2f ms\n",
                    nd.name.c_str(), ms(pt0, pt1), 0.0, ms(pt1, pt2));
        }
        return;
    }

    std::vector<int>& kic = i8_kic_;
    std::vector<int>& kky = i8_kky_;
    std::vector<int>& kkx = i8_kkx_;
    kic.resize((size_t)K);
    kky.resize((size_t)K);
    kkx.resize((size_t)K);
    const int khkw = a.kh * a.kw;
    for (int k = 0; k < K; k++) {
        kic[(size_t)k] = k / khkw;
        const int rem = k - kic[(size_t)k] * khkw;
        kky[(size_t)k] = rem / a.kw;
        kkx[(size_t)k] = rem - kky[(size_t)k] * a.kw;
    }
    std::vector<uint8_t>& col = i8_col_;
    const uint8_t pad_value = (uint8_t)azp;  // effective zero after subtracting the zero point

    // Quantized im2col.  The AVX2 path stores [K][Mpad]; VNNI stores the packed
    // [Mpad/16][K/4][16 m][4 k] layout consumed by VPDPBUSD.
    const int MB = Mpad / 16, KB = Kpad / 4;
    col.resize(int8_vnni_ ? (size_t)Kpad * Mpad : (size_t)K * Mpad);
    const int cchunks = (int)std::min(pool_->size(), std::max(1, (int8_vnni_ ? MB : K)));
    if (int8_vnni_) {
        par(cchunks, [&](int task) {
            const int mb0 = MB * task / cchunks, mb1 = MB * (task + 1) / cchunks;
            for (int mb = mb0; mb < mb1; mb++) {
                int oy[16], ox[16];
                for (int lane = 0; lane < 16; lane++) {
                    const int m = mb * 16 + lane;
                    oy[lane] = m / od.w;
                    ox[lane] = m - oy[lane] * od.w;
                }
                uint8_t* dst = col.data() + (size_t)mb * KB * 64;
                for (int kb = 0; kb < KB; kb++) {
                    const int k0 = kb * 4;
                    int ic[4], ky[4], kx[4];
                    for (int kk = 0; kk < 4; kk++) {
                        const int k = k0 + kk;
                        if (k < K) {
                            ic[kk] = kic[(size_t)k];
                            ky[kk] = kky[(size_t)k];
                            kx[kk] = kkx[(size_t)k];
                        } else {
                            ic[kk] = ky[kk] = kx[kk] = -1;
                        }
                    }
                    uint8_t* block = dst + (size_t)kb * 64;
                    if (mb * 16 + 16 <= M && k0 + 4 <= K) {
                        for (int lane = 0; lane < 16; lane++) {
                            for (int kk = 0; kk < 4; kk++) {
                                const int iy = oy[lane] * a.sh - a.ph + ky[kk] * a.dh;
                                const int ix = ox[lane] * a.sw - a.pw + kx[kk] * a.dw;
                                block[lane * 4 + kk] = (iy >= 0 && iy < in.h && ix >= 0 && ix < in.w)
                                                           ? qx[((size_t)ic[kk] * in.h + iy) * in.w + ix]
                                                           : pad_value;
                            }
                        }
                    } else {
                        for (int lane = 0; lane < 16; lane++) {
                            const int m = mb * 16 + lane;
                            for (int kk = 0; kk < 4; kk++) {
                                if (m >= M || ic[kk] < 0) {
                                    block[lane * 4 + kk] = 0;
                                    continue;
                                }
                                const int iy = oy[lane] * a.sh - a.ph + ky[kk] * a.dh;
                                const int ix = ox[lane] * a.sw - a.pw + kx[kk] * a.dw;
                                block[lane * 4 + kk] = (iy >= 0 && iy < in.h && ix >= 0 && ix < in.w)
                                                           ? qx[((size_t)ic[kk] * in.h + iy) * in.w + ix]
                                                           : pad_value;
                            }
                        }
                    }
                }
            }
        });
    } else {
        par(cchunks, [&](int task) {
            const int k0 = K * task / cchunks, k1 = K * (task + 1) / cchunks;
            for (int k = k0; k < k1; k++) {
                const int ic = kic[(size_t)k], ky = kky[(size_t)k], kx = kkx[(size_t)k];
                const uint8_t* src = qx.data() + (size_t)ic * in.h * in.w;
                uint8_t* dst = col.data() + (size_t)k * Mpad;
                int m = 0;
                for (int oy = 0; oy < od.h; oy++) {
                    const int iy = oy * a.sh - a.ph + ky * a.dh;
                    for (int ox = 0; ox < od.w; ox++, m++) {
                        const int ix = ox * a.sw - a.pw + kx * a.dw;
                        dst[m] = (iy >= 0 && iy < in.h && ix >= 0 && ix < in.w)
                                     ? src[(size_t)iy * in.w + ix]
                                     : pad_value;
                    }
                }
                for (; m < Mpad; m++) dst[m] = 0;
            }
        });
    }
    const auto pt2 = std::chrono::steady_clock::now();

    const int oc = od.c;
    int unit = 1;
    if (int8_vnni_) {
        // Keep the pool busy on narrow layers; merge four output channels only once the
        // channel count is large enough to still feed every worker.
        int cap = std::max(1, std::min(16, oc / std::max(1, (int)pool_->size())));
        unit = 1;
        while (unit * 2 <= cap) unit *= 2;
    }
    const int nunits = (oc + unit - 1) / unit;
    const int nch = std::max(1, std::min(pool_->size(), nunits));
    i8_acc_.resize((size_t)nch * unit * Mpad);
    par(nch, [&](int task) {
        const int u0 = nunits * task / nch, u1 = nunits * (task + 1) / nch;
        auto emit = [&](int o, const int32_t* acc) {
            const float scale = ascale * qc.scale[(size_t)o];
            const int32_t shift = (int32_t)azp * qc.sum[(size_t)o];
            const float bias = B ? B[o] : 0.f;
            float* dst = Y + (size_t)o * M;
            for (int m = 0; m < M; m++) {
                float v = (float)(acc[m] - shift) * scale + bias;
                if (a.act == 1) v = v / (1.f + std::exp(-v));
                dst[m] = v;
            }
        };
        for (int u = u0; u < u1; u++) {
            const int o0 = u * unit, count = std::min(unit, oc - o0);
            if (int8_vnni_ && count == unit && unit >= 2) {
                const int8_t* wp[16];
                int32_t* ap[16];
                for (int t = 0; t < unit; t++) {
                    wp[t] = qc.w.data() + (size_t)(o0 + t) * Kpad;
                    ap[t] = i8_acc_.data() + ((size_t)task * unit + (size_t)t) * Mpad;
                }
                switch (unit) {
                    case 2: cpu_int8_dot_vnni2(col.data(), Kpad, Mpad, wp, ap); break;
                    case 4: cpu_int8_dot_vnni4(col.data(), Kpad, Mpad, wp, ap); break;
                    case 8: cpu_int8_dot_vnni8(col.data(), Kpad, Mpad, wp, ap); break;
                    default: cpu_int8_dot_vnni16(col.data(), Kpad, Mpad, wp, ap); break;
                }
                for (int t = 0; t < unit; t++) emit(o0 + t, ap[t]);
                continue;
            }
            for (int t = 0; t < count; t++) {
            const int o = o0 + t;
            int32_t* acc = i8_acc_.data() + ((size_t)task * unit + (size_t)t) * Mpad;
            const int8_t* w = qc.w.data() + (size_t)o * Kpad;
            if (int8_vnni_) {
                cpu_int8_dot_vnni(col.data(), Kpad, Mpad, w, acc);
            } else if (int8_avx2_) {
                cpu_int8_dot_avx2(col.data(), K, Mpad, w, acc);
            } else {
                for (int m = 0; m < M; m++) {
                    int32_t sum = 0;
                    for (int k = 0; k < K; k++)
                        sum += (int32_t)col[(size_t)k * Mpad + m] * (int32_t)w[k];
                    acc[m] = sum;
                }
            }
            emit(o, acc);
            }
        }
    });
    if (profile) {
        const auto pt3 = std::chrono::steady_clock::now();
        const auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        fprintf(stderr, "cpu8-time %-28s k%dx%d quant=%6.2f col=%6.2f dot=%6.2f ms\n",
                nd.name.c_str(), a.kh, a.kw, ms(pt0, pt1), ms(pt1, pt2), ms(pt2, pt3));
    }
}

static std::unique_ptr<Backend> create_cpu_int8_backend(const BackendOptions& o) {
    return std::make_unique<CpuBackend>(o.threads, o.cpu_target, true, o.quant == QuantMode::W8A8);
}

void register_cpu_int8_backend(BackendRegistry& reg) {
    reg.add(BackendDescriptor{"cpu8", {"cpu-int8", "int8"}, nullptr, create_cpu_int8_backend});
}

}  // namespace yolo
