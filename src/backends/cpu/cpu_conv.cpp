// cpu_conv.cpp - CPU convolution: implicit/im2col GEMM and Winograd F(2x3).
#include "backends/cpu/cpu_backend.h"
#include "backends/cpu/cpu_kernels.h"
#include "graph/layout.h"
#include "core/base.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace yolo {

bool CpuBackend::wino_ok(const ConvAttrs& a, const TensorDesc& in, const TensorDesc& od, int ntiles) {
        if (a.kh != 3 || a.kw != 3 || a.sh != 1 || a.sw != 1 || a.dh != 1 || a.dw != 1) return false;
        if (a.groups != 1 || in.n != 1) return false;
        if (a.ph > 1 || a.pw > 1) return false;
        if (od.h < 2 || od.w < 2 || in.c < 4 || od.c < 8) return false;
        if (ntiles < 32) return false;  // too small to pay for the transforms
        // F(2x3) turns one K = 9*IC GEMM into sixteen K = IC GEMMs. The reduction is 2.25x
        // in multiplies, but short-K GEMMs run at roughly half the throughput. Since the
        // im2col rewrite pushed the direct path to ~600 GFLOP/s the crossover moved up:
        // only IC >= 256 still comes out ahead (swept on v8n/s/m/l + v26n).
        static const int min_ic = [] {
            const char* v = getenv("YOLO_WINO_MIN_IC");
            return (v && *v) ? std::atoi(v) : 128;
        }();
        if (in.c < min_ic) return false;
        return wino_on_;
    }

void CpuBackend::wino_weight(const float* g, int oc, int ic, float* u) {
        const size_t oci = (size_t)oc * ic;
        for (int o = 0; o < oc; o++) {
            for (int i = 0; i < ic; i++) {
                const float* w = g + ((size_t)o * ic + i) * 9;
                float t[4][3];
                for (int c = 0; c < 3; c++) {
                    const float w0 = w[c], w1 = w[3 + c], w2 = w[6 + c];
                    t[0][c] = w0;
                    t[1][c] = 0.5f * (w0 + w1 + w2);
                    t[2][c] = 0.5f * (w0 - w1 + w2);
                    t[3][c] = w2;
                }
                for (int r = 0; r < 4; r++) {
                    const float a0 = t[r][0], a1 = t[r][1], a2 = t[r][2];
                    float* dst = u + (size_t)r * 4 * oci + (size_t)o * ic + i;
                    dst[0 * oci] = a0;
                    dst[1 * oci] = 0.5f * (a0 + a1 + a2);
                    dst[2 * oci] = 0.5f * (a0 - a1 + a2);
                    dst[3 * oci] = a2;
                }
            }
    }
}

// F(4,3) weight transform: U = G g G^T. G and the transform pair follow ncnn:
//   Copyright 2022 Tencent
//   SPDX-License-Identifier: BSD-3-Clause
// U layout is [r*6+c][oc][ic].
void CpuBackend::wino_weight4(const float* g, int oc, int ic, float* u) {
        const float sq2 = 1.4142135623730951f;
        const size_t oci = (size_t)oc * ic;
        for (int o = 0; o < oc; o++) {
            for (int i = 0; i < ic; i++) {
                const float* w = g + ((size_t)o * ic + i) * 9;
                float t[6][3];
                for (int c = 0; c < 3; c++) {
                    const float g0 = w[c], g1 = w[3 + c], g2 = w[6 + c];
                    t[0][c] = g0;
                    t[1][c] = (-2.0f / 3.0f) * g0 + (-sq2 / 3.0f) * g1 + (-1.0f / 3.0f) * g2;
                    t[2][c] = (-2.0f / 3.0f) * g0 + (sq2 / 3.0f) * g1 + (-1.0f / 3.0f) * g2;
                    t[3][c] = (1.0f / 6.0f) * g0 + (sq2 / 6.0f) * g1 + (1.0f / 3.0f) * g2;
                    t[4][c] = (1.0f / 6.0f) * g0 + (-sq2 / 6.0f) * g1 + (1.0f / 3.0f) * g2;
                    t[5][c] = g2;
                }
                for (int r = 0; r < 6; r++) {
                    const float a = t[r][0], b = t[r][1], c = t[r][2];
                    float v[6];
                    v[0] = a;
                    v[1] = (-2.0f / 3.0f) * a + (-sq2 / 3.0f) * b + (-1.0f / 3.0f) * c;
                    v[2] = (-2.0f / 3.0f) * a + (sq2 / 3.0f) * b + (-1.0f / 3.0f) * c;
                    v[3] = (1.0f / 6.0f) * a + (sq2 / 6.0f) * b + (1.0f / 3.0f) * c;
                    v[4] = (1.0f / 6.0f) * a + (-sq2 / 6.0f) * b + (1.0f / 3.0f) * c;
                    v[5] = c;
                    for (int cc = 0; cc < 6; cc++)
                        u[(size_t)(r * 6 + cc) * oci + (size_t)o * ic + i] = v[cc];
                }
            }
        }
}

void CpuBackend::prepare_winograd(Model& m) {
        wu_.clear();
        wu4_.clear();
        const char* cw = getenv("YOLO_CPU_WINO");
        const char* leg = getenv("YOLO_WINO");
        int mode = 1;  // 0 off, 1 auto (off), 2 force F(2,3), 3 force F(4,3), 4 legacy F(2,3)
        if (cw && *cw) {
            const std::string v(cw);
            if (v == "off" || v == "0") mode = 0;
            else if (v == "23") mode = 2;
            else if (v == "43") mode = 3;
        } else if (leg && *leg) {
            mode = std::atoi(leg) ? 4 : 0;
        }
        wino_on_ = mode != 0;
        const int minc_env = getenv("YOLO_CPU_WINO_MIN_C") ? std::atoi(getenv("YOLO_CPU_WINO_MIN_C")) : -1;
        const int mint_env = getenv("YOLO_CPU_WINO_MIN_T") ? std::atoi(getenv("YOLO_CPU_WINO_MIN_T")) : -1;
        size_t max_v = 0, max_m = 0, min_v = 0, min_m = 0, max_oc = 8;
        int ncand23 = 0, ncand43 = 0;
        for (auto& nd : m.g.nodes) {
            if (nd.op != Op::Conv) continue;
            const TensorDesc& in = m.D(nd.in[0]);
            const TensorDesc& od = m.D(nd.out[0]);
            const ConvAttrs a = nd.conv;
            if (a.kh != 3 || a.kw != 3 || a.sh != 1 || a.sw != 1 || a.dh != 1 || a.dw != 1) continue;
            if (a.groups != 1 || in.n != 1 || a.ph > 1 || a.pw > 1) continue;
            if (od.h < 2 || od.w < 2 || in.c < 4 || od.c < 8) continue;
            const int nt23 = ((od.h + 1) / 2) * ((od.w + 1) / 2);
            const int nt43 = ((od.h + 3) / 4) * ((od.w + 3) / 4);
            bool use23 = false, use43 = false;
            if (mode == 2) {
                use23 = in.c >= 8 && nt23 >= 16;
            } else if (mode == 4) {
                // Legacy YOLO_WINO=1 contract: F(2,3) only where it was enabled before.
                use23 = in.c >= 128 && nt23 >= 32;
            } else if (mode == 3) {
                use43 = in.c >= (minc_env > 0 ? minc_env : 8) && od.c >= (minc_env > 0 ? minc_env : 8) &&
                        nt43 >= (mint_env > 0 ? mint_env : 8);
            } else if (mode == 1) {
                // Auto is off on AVX2: measured F(4,3) is neutral to slightly slower than the
                // tuned implicit-GEMM path on Ryzen 7 5800X3D at every threshold swept
                // (MIN_C 16/32/64, MIN_T 8/64/100), while F(2,3) is 4-36% slower. Both remain
                // available through YOLO_CPU_WINO=43|23 for AVX-512 / larger-shape tuning.
            }
            if (!use23 && !use43) continue;
            if (use43) {
                const int ntpad = ((nt43 + 63) / 64) * 64;
                max_v = std::max<size_t>(max_v, (size_t)36 * in.c * ntpad);
                max_m = std::max<size_t>(max_m, (size_t)36 * od.c * ntpad);
                min_v = std::max<size_t>(min_v, (size_t)36 * in.c * 64);
                min_m = std::max<size_t>(min_m, (size_t)36 * od.c * 64);
                max_oc = std::max<size_t>(max_oc, (size_t)od.c);
                auto& u = wu4_[nd.in[1]];
                u.assign((size_t)36 * od.c * in.c, 0.f);
                wino_weight4(m.T(nd.in[1]).host.data(), od.c, in.c, u.data());
                ncand43++;
            } else {
                const int ntpad = ((nt23 + 63) / 64) * 64;
                max_v = std::max<size_t>(max_v, (size_t)16 * in.c * ntpad);
                max_m = std::max<size_t>(max_m, (size_t)16 * od.c * ntpad);
                min_v = std::max<size_t>(min_v, (size_t)16 * in.c * 64);
                min_m = std::max<size_t>(min_m, (size_t)16 * od.c * 64);
                max_oc = std::max<size_t>(max_oc, (size_t)od.c);
                auto& u = wu_[nd.in[1]];
                u.assign((size_t)16 * od.c * in.c, 0.f);
                wino_weight(m.T(nd.in[1]).host.data(), od.c, in.c, u.data());
                ncand23++;
            }
        }
        if (ncand23 + ncand43 == 0) {
            wv_.clear();
            wm_.clear();
            wzero_.clear();
            if (getenv("YOLO_INFO")) fprintf(stderr, "winograd: off (no eligible convs)\n");
            return;
        }
        // Sized for the group-blocked pipelining, but never smaller than one 64-tile block
        // for the widest layer (otherwise GB clamps to 1 and overflows).
        wv_.assign(std::max(min_v, std::min<size_t>(max_v, (size_t)1 << 18)) + 64, 0.f);
        wm_.assign(std::max(min_m, std::min<size_t>(max_m, (size_t)1 << 18)) + 64, 0.f);
        wzero_.assign(max_oc, 0.f);
        if (getenv("YOLO_INFO"))
            fprintf(stderr, "winograd: F43=%d F23=%d convs, scratch %.1f MB\n", ncand43, ncand23,
                    (double)(wv_.size() + wm_.size()) * sizeof(float) / 1048576.0);
}

void CpuBackend::do_conv_winograd(Model& m, const Node& nd, const TensorDesc& in, const TensorDesc& od) {
        const ConvAttrs a = nd.conv;
        const float* X = act(nd.in[0]);
        const float* B = m.T(nd.in[2]).host.data();
        const float* U = wu_.at(nd.in[1]).data();
        const int wM = od.h * od.w;
        const WriteTarget wt = conv_write_target(m, nd, hints_);  // Concat sink or own tensor
        float* Y = act(wt.tid) + wt.elem_off;
        const int IC = in.c, OC = od.c;
        const int th = (od.h + 1) / 2, tw = (od.w + 1) / 2;
        const int ntiles = th * tw;
        const int NB = (ntiles + 63) / 64;
        float* V = wv_.data();
        float* M = wm_.data();

        // The 16 pointwise planes are 4x the output volume, so materialising all of them
        // for the whole layer pushes V and M out to DRAM and eats the 2.25x multiply
        // saving. Process the layer in groups of tile blocks sized to keep both buffers
        // inside the shared L3 instead.
        const int nch = std::max(1, std::min(pool_->size(), NB * 4));
        // A group has to fit BOTH planes; a single 64-tile block is the floor.
        const int capV = (int)(wv_.size() / (16u * 64u)) / std::max(1, IC);
        const int capM = (int)(wm_.size() / (16u * 64u)) / std::max(1, OC);
        int GB = std::min(NB, std::min(capV, capM));
        if (GB < 1) GB = 1;

        for (int g0 = 0; g0 < NB; g0 += GB) {
            const int gb = std::min(GB, NB - g0);
            const int gtiles = gb * 64;             // tiles covered by this group (padded)
            const int pstride = gb * IC * 64;       // V: [p][local block][ic][64]
            const int mstride = OC * gtiles;        // M: [p][oc][local tile]
            const int nci = std::min(nch, IC), nco = std::min(nch, OC);

            // phase 1: input transform. Vectorised over tiles when 16 of them share a row,
            // fit inside the image and do not straddle a 64-tile block; otherwise scalar.
            const CpuKernels& kin = *kernels_;
            par(gb * nci, [&](int q) {
                const int bl = q / nci, ci = q % nci;
                const int b = g0 + bl;
                const int ic0 = ci * IC / nci, ic1 = (ci + 1) * IC / nci;
                const int t0 = b * 64;
                const int mn = std::min(64, ntiles - t0);
                int iy0a[64], ix0a[64];
                unsigned char ina[64], veca[64];
                for (int jj = 0; jj < mn; jj++) {
                    const int t = t0 + jj;
                    const int ty = t / tw;
                    const int tx = t - ty * tw;
                    const int iy0 = 2 * ty - a.ph, ix0 = 2 * tx - a.pw;
                    iy0a[jj] = iy0;
                    ix0a[jj] = ix0;
                    ina[jj] = (unsigned char)(iy0 >= 0 && iy0 + 3 < in.h && ix0 >= 0 && ix0 + 3 < in.w);
                    veca[jj] = (unsigned char)(kin.wino_in16 && jj + 16 <= mn && tx + 16 <= tw && iy0 >= 0 &&
                                               iy0 + 3 < in.h && ix0 >= 0 && ix0 + 34 < in.w);
                }
                for (int ic = ic0; ic < ic1; ic++) {
                    const float* src = X + (size_t)ic * in.h * in.w;
                    float* vp = V + ((size_t)bl * IC + ic) * 64;
                    for (int jj = 0; jj < mn;) {
                        if (veca[jj]) {
                            kin.wino_in16(src + (size_t)iy0a[jj] * in.w, in.w, ix0a[jj], vp, pstride, jj);
                            jj += 16;
                            continue;
                        }
                        const int iy0 = iy0a[jj], ix0 = ix0a[jj];
                        float d[4][4];
                        if (ina[jj]) {
                            for (int r = 0; r < 4; r++)
                                std::memcpy(&d[r][0], src + (size_t)(iy0 + r) * in.w + ix0, sizeof(float) * 4);
                        } else {
                            for (int r = 0; r < 4; r++) {
                                const int iy = iy0 + r;
                                const bool rok = (iy >= 0 && iy < in.h);
                                const float* row = src + (size_t)iy * in.w;
                                for (int c = 0; c < 4; c++) {
                                    const int ix = ix0 + c;
                                    d[r][c] = (rok && ix >= 0 && ix < in.w) ? row[ix] : 0.f;
                                }
                            }
                        }
                        float u[4][4];
                        for (int c = 0; c < 4; c++) {
                            const float d0 = d[0][c], d1 = d[1][c], d2 = d[2][c], d3 = d[3][c];
                            u[0][c] = d0 - d2;
                            u[1][c] = d1 + d2;
                            u[2][c] = d2 - d1;
                            u[3][c] = d1 - d3;
                        }
                        for (int r = 0; r < 4; r++) {
                            const float u0 = u[r][0], u1 = u[r][1], u2 = u[r][2], u3 = u[r][3];
                            float* base = vp + (size_t)(r * 4) * pstride + jj;
                            base[0 * pstride] = u0 - u2;
                            base[1 * pstride] = u1 + u2;
                            base[2 * pstride] = u2 - u1;
                            base[3 * pstride] = u1 - u3;
                        }
                        jj++;
                    }
                }
            });

            // phase 2: 16 pointwise GEMMs through the same kernel the direct path uses
            par(16 * gb, [&](int q) {
                const int p = q / gb, bl = q % gb;
                const int b = g0 + bl;
                const int t0 = b * 64;
                const int mn = std::min(64, ntiles - t0);
                const float* vt = V + ((size_t)(p * gb + bl) * IC) * 64;
                float* mt = M + (size_t)p * mstride;
                kin.gemm(U + (size_t)p * OC * IC, vt, mt, OC, gtiles, IC, wzero_.data(), bl * 64, mn, 0, 64);
            });

            // phase 3: inverse transform + bias, vectorised over 16 tiles of one output
            // channel (the M planes are linear in the tile index, so no block straddling)
            const CpuKernels& kout = *kernels_;
            par(gb * nco, [&](int q) {
                const int bl = q / nco, oi = q % nco;
                const int b = g0 + bl;
                const int oc0 = oi * OC / nco, oc1 = (oi + 1) * OC / nco;
                const int t0 = b * 64;
                const int mn = std::min(64, ntiles - t0);
                long long offa[64][2];
                unsigned char val[64][2], veco[64];
                for (int jj = 0; jj < mn; jj++) {
                    const int t = t0 + jj;
                    const int ty = t / tw;
                    const int tx = t - ty * tw;
                    for (int dy = 0; dy < 2; dy++) {
                        const int oy = 2 * ty + dy;
                        val[jj][dy] = (unsigned char)(oy < od.h);
                        offa[jj][dy] = (long long)oy * od.w + 2 * tx;
                    }
                    veco[jj] = (unsigned char)(kout.wino_out16 && jj + 16 <= mn && tx + 16 <= tw &&
                                               2 * tx + 31 < od.w && 2 * ty + 1 < od.h);
                }
                for (int oc = oc0; oc < oc1; oc++) {
                    const float bc = B[oc];
                    const float* mp = M + (size_t)oc * gtiles;
                    float* obase = Y + (size_t)oc * od.h * od.w;
                    for (int jj = 0; jj < mn;) {
                        if (veco[jj]) {
                            const int t = bl * 64 + jj;
                            const int ty = (t0 + jj) / tw;
                            const int tx = (t0 + jj) - ty * tw;
                            kout.wino_out16(mp, mstride, t, obase + (size_t)(2 * ty) * od.w + 2 * tx, od.w, bc);
                            jj += 16;
                            continue;
                        }
                        const int t = bl * 64 + jj;
                        float mm[4][4];
                        for (int p = 0; p < 16; p++) mm[p >> 2][p & 3] = mp[(size_t)p * mstride + t];
                        float tmp[4][2];
                        for (int r = 0; r < 4; r++) {
                            tmp[r][0] = mm[r][0] + mm[r][1] + mm[r][2];
                            tmp[r][1] = mm[r][1] - mm[r][2] - mm[r][3];
                        }
                        const float y0a = tmp[0][0] + tmp[1][0] + tmp[2][0];
                        const float y0b = tmp[0][1] + tmp[1][1] + tmp[2][1];
                        const float y1a = tmp[1][0] - tmp[2][0] - tmp[3][0];
                        const float y1b = tmp[1][1] - tmp[2][1] - tmp[3][1];
                        const int lt = t0 + jj;
                        const bool two = (2 * (lt - (lt / tw) * tw) + 1) < od.w;
                        if (val[jj][0]) {
                            float* p0 = obase + offa[jj][0];
                            p0[0] = y0a + bc;
                            if (two) p0[1] = y0b + bc;
                        }
                        if (val[jj][1]) {
                            float* p1 = obase + offa[jj][1];
                            p1[0] = y1a + bc;
                            if (two) p1[1] = y1b + bc;
                        }
                        jj++;
                    }
                }
            });
        }

        if (a.act == 1) {
            const int64_t total = (int64_t)OC * od.h * od.w;
            const int chunks = std::max(1, std::min(pool_->size() * 4, (int)(total / 4096) + 1));
            const int64_t per = (total + chunks - 1) / chunks;
            par(chunks, [&](int q) {
                const int64_t i0 = (int64_t)q * per;
                const int64_t i1 = std::min<int64_t>(total, i0 + per);
                if (i1 > i0) kernels_->silu_inplace(Y + i0, i1 - i0);
            });
        }
    }

// Winograd F(4,3): 6x6 input transform, 36 pointwise GEMMs, 4x4 inverse transform. The
// transforms are scalar fp32 for now (the existing F(2,3) path keeps its SIMD helpers); the
// same 64-tile-blocked V/M layouts and GEMM kernel as the F(2,3) path are reused.
void CpuBackend::do_conv_winograd4(Model& m, const Node& nd, const TensorDesc& in, const TensorDesc& od) {
        static const bool wtime = getenv("YOLO_CPU_WINO_TIME") != nullptr;
        static const int wvec = [] {
            const char* v = getenv("YOLO_CPU_WINO_VEC");
            return (v && *v) ? std::atoi(v) : 3;  // bit0 = input SIMD, bit1 = output SIMD
        }();
        double pt1 = 0, pt2 = 0, pt3 = 0, tp = 0;
        const ConvAttrs a = nd.conv;
        const float* X = act(nd.in[0]);
        const float* B = m.T(nd.in[2]).host.data();
        const float* U = wu4_.at(nd.in[1]).data();
        const WriteTarget wt = conv_write_target(m, nd, hints_);
        float* Y = act(wt.tid) + wt.elem_off;
        const int IC = in.c, OC = od.c;
        const int th = (od.h + 3) / 4, tw = (od.w + 3) / 4;
        const int ntiles = th * tw;
        const int NB = (ntiles + 63) / 64;
        float* V = wv_.data();
        float* M = wm_.data();
        const float sq2 = 1.4142135623730951f;

        const int nch = std::max(1, std::min(pool_->size(), NB * 4));
        const int capV = (int)(wv_.size() / (36u * 64u)) / std::max(1, IC);
        const int capM = (int)(wm_.size() / (36u * 64u)) / std::max(1, OC);
        int GB = std::min(NB, std::min(capV, capM));
        if (GB < 1) GB = 1;

        for (int g0 = 0; g0 < NB; g0 += GB) {
            if (wtime) tp = now_ms();
            const int gb = std::min(GB, NB - g0);
            const int gtiles = gb * 64;
            const int pstride = gb * IC * 64;
            const int mstride = OC * gtiles;
            const int nci = std::min(nch, IC), nco = std::min(nch, OC);

            const CpuKernels& kin = *kernels_;
            // phase 1: input transform (one lambda item = tile block x channel range)
            par(gb * nci, [&](int q) {
                const int bl = q / nci, ci = q % nci;
                const int b = g0 + bl;
                const int ic0 = ci * IC / nci, ic1 = (ci + 1) * IC / nci;
                const int t0 = b * 64;
                const int mn = std::min(64, ntiles - t0);
                int tya[64], txa[64], iy0a[64], ix0a[64];
                unsigned char ina[64], veca[64];
                for (int jj = 0; jj < mn; jj++) {
                    const int t = t0 + jj;
                    const int ty = t / tw, tx = t - ty * tw;
                    tya[jj] = ty;
                    txa[jj] = tx;
                    const int iy0 = 4 * ty - a.ph, ix0 = 4 * tx - a.pw;
                    iy0a[jj] = iy0;
                    ix0a[jj] = ix0;
                    ina[jj] = (unsigned char)(iy0 >= 0 && iy0 + 5 < in.h && ix0 >= 0 && ix0 + 5 < in.w);
                    veca[jj] = (unsigned char)((wvec & 1) && kin.wino4_in8 && jj + 8 <= mn && tx + 8 <= tw && iy0 >= 0 &&
                                               iy0 + 5 < in.h && ix0 >= 0 && ix0 + 33 < in.w);
                }
                for (int ic = ic0; ic < ic1; ic++) {
                    const float* src = X + (size_t)ic * in.h * in.w;
                    float* vp = V + ((size_t)bl * IC + ic) * 64;
                    for (int jj = 0; jj < mn;) {
                        if (veca[jj]) {
                            kin.wino4_in8(src + (size_t)iy0a[jj] * in.w, in.w, ix0a[jj], vp, pstride, jj);
                            jj += 8;
                            continue;
                        }
                        const int iy0 = iy0a[jj], ix0 = ix0a[jj];
                        float d[6][6];
                        if (ina[jj]) {
                            for (int r = 0; r < 6; r++)
                                std::memcpy(&d[r][0], src + (size_t)(iy0 + r) * in.w + ix0, sizeof(float) * 6);
                        } else {
                            for (int r = 0; r < 6; r++) {
                                const int iy = iy0 + r;
                                const bool rok = (iy >= 0 && iy < in.h);
                                const float* row = src + (size_t)iy * in.w;
                                for (int c = 0; c < 6; c++) {
                                    const int ix = ix0 + c;
                                    d[r][c] = (rok && ix >= 0 && ix < in.w) ? row[ix] : 0.f;
                                }
                            }
                        }
                        float tmp[6][6];
                        for (int c = 0; c < 6; c++) {
                            const float d0 = d[0][c], d1 = d[1][c], d2 = d[2][c];
                            const float d3 = d[3][c], d4 = d[4][c], d5 = d[5][c];
                            tmp[0][c] = d0 - 2.5f * d2 + d4;
                            tmp[1][c] = d4 - 2.0f * d2 + 0.5f * sq2 * d3 - sq2 * d1;
                            tmp[2][c] = d4 - 2.0f * d2 - 0.5f * sq2 * d3 + sq2 * d1;
                            tmp[3][c] = d4 - 0.5f * d2 + sq2 * d3 - 0.5f * sq2 * d1;
                            tmp[4][c] = d4 - 0.5f * d2 - sq2 * d3 + 0.5f * sq2 * d1;
                            tmp[5][c] = d1 - 2.5f * d3 + d5;
                        }
                        for (int r = 0; r < 6; r++) {
                            const float a0 = tmp[r][0], a1 = tmp[r][1], a2 = tmp[r][2];
                            const float a3 = tmp[r][3], a4 = tmp[r][4], a5 = tmp[r][5];
                            float* base = vp + (size_t)(r * 6) * pstride + jj;
                            base[0 * pstride] = a0 - 2.5f * a2 + a4;
                            base[1 * pstride] = a4 - 2.0f * a2 + 0.5f * sq2 * a3 - sq2 * a1;
                            base[2 * pstride] = a4 - 2.0f * a2 - 0.5f * sq2 * a3 + sq2 * a1;
                            base[3 * pstride] = a4 - 0.5f * a2 + sq2 * a3 - 0.5f * sq2 * a1;
                            base[4 * pstride] = a4 - 0.5f * a2 - sq2 * a3 + 0.5f * sq2 * a1;
                            base[5 * pstride] = a1 - 2.5f * a3 + a5;
                        }
                        jj++;
                    }
                }
            });
            if (wtime) { pt1 += now_ms() - tp; tp = now_ms(); }

            // phase 2: 36 pointwise GEMMs through the shared fp32 GEMM kernel
            par(36 * gb, [&](int q) {
                const int p = q / gb, bl = q % gb;
                const int b = g0 + bl;
                const int t0 = b * 64;
                const int mn = std::min(64, ntiles - t0);
                const float* vt = V + ((size_t)(p * gb + bl) * IC) * 64;
                float* mt = M + (size_t)p * mstride;
                kin.gemm(U + (size_t)p * OC * IC, vt, mt, OC, gtiles, IC, wzero_.data(), bl * 64, mn, 0, 64);
            });
            if (wtime) { pt2 += now_ms() - tp; tp = now_ms(); }

            // phase 3: inverse transform + bias; 4x4 outputs per tile
            const CpuKernels& kout = *kernels_;
            (void)kout;
            par(gb * nco, [&](int q) {
                const int bl = q / nco, oi = q % nco;
                const int b = g0 + bl;
                const int oc0 = oi * OC / nco, oc1 = (oi + 1) * OC / nco;
                const int t0 = b * 64;
                const int mn = std::min(64, ntiles - t0);
                int tya[64], txa[64];
                unsigned char veco[64];
                for (int jj = 0; jj < mn; jj++) {
                    const int t = t0 + jj;
                    tya[jj] = t / tw;
                    txa[jj] = t - tya[jj] * tw;
                    veco[jj] = (unsigned char)((wvec & 2) && kout.wino4_out8 && jj + 8 <= mn && txa[jj] + 8 <= tw &&
                                               4 * tya[jj] + 3 < od.h && 4 * txa[jj] + 31 < od.w);
                }
                for (int oc = oc0; oc < oc1; oc++) {
                    const float bc = B[oc];
                    const float* mp = M + (size_t)oc * gtiles;
                    float* obase = Y + (size_t)oc * od.h * od.w;
                    for (int jj = 0; jj < mn;) {
                        const int t = t0 + jj;
                        if (veco[jj]) {
                            kout.wino4_out8(mp, mstride, (long long)bl * 64 + jj,
                                            obase + (size_t)(4 * tya[jj]) * od.w + 4 * txa[jj], od.w, bc);
                            jj += 8;
                            continue;
                        }
                        float mm[6][6];
                        for (int p = 0; p < 36; p++)
                            mm[p / 6][p % 6] = mp[(size_t)p * mstride + bl * 64 + jj];
                        float tmp[4][6];
                        for (int c = 0; c < 6; c++) {
                            const float a0 = mm[0][c], a1 = mm[1][c], a2 = mm[2][c];
                            const float a3 = mm[3][c], a4 = mm[4][c], a5 = mm[5][c];
                            tmp[0][c] = a0 + a1 + a2 + a3 + a4;
                            tmp[1][c] = 0.5f * sq2 * (a1 - a2) + sq2 * (a3 - a4);
                            tmp[2][c] = 0.5f * (a1 + a2) + 2.0f * (a3 + a4);
                            tmp[3][c] = 0.25f * sq2 * (a1 - a2) + 2.0f * sq2 * (a3 - a4) + a5;
                        }
                        const int ty = tya[jj], tx = txa[jj];
                        for (int r = 0; r < 4; r++) {
                            const int oy = 4 * ty + r;
                            if (oy >= od.h) continue;
                            const float a0 = tmp[r][0], a1 = tmp[r][1], a2 = tmp[r][2];
                            const float a3 = tmp[r][3], a4 = tmp[r][4], a5 = tmp[r][5];
                            const float o0 = a0 + a1 + a2 + a3 + a4 + bc;
                            const float o1 = 0.5f * sq2 * (a1 - a2) + sq2 * (a3 - a4) + bc;
                            const float o2 = 0.5f * (a1 + a2) + 2.0f * (a3 + a4) + bc;
                            const float o3 = 0.25f * sq2 * (a1 - a2) + 2.0f * sq2 * (a3 - a4) + a5 + bc;
                            float* row = obase + (size_t)oy * od.w;
                            const int ox = 4 * tx;
                            if (ox < od.w) row[ox] = o0;
                            if (ox + 1 < od.w) row[ox + 1] = o1;
                            if (ox + 2 < od.w) row[ox + 2] = o2;
                            if (ox + 3 < od.w) row[ox + 3] = o3;
                        }
                        (void)t;
                        jj++;
                    }
                }
            });
            if (wtime) { pt3 += now_ms() - tp; }
        }
        if (wtime)
            fprintf(stderr, "wino43 %-22s ic=%3d oc=%3d tiles=%4d  in=%.2f gemm=%.2f out=%.2f ms\n",
                    nd.name.c_str(), IC, OC, ntiles, pt1, pt2, pt3);

        if (a.act == 1) {
            const int64_t total = (int64_t)OC * od.h * od.w;
            const int chunks = std::max(1, std::min(pool_->size() * 4, (int)(total / 4096) + 1));
            const int64_t per = (total + chunks - 1) / chunks;
            par(chunks, [&](int q) {
                const int64_t i0 = (int64_t)q * per;
                const int64_t i1 = std::min<int64_t>(total, i0 + per);
                if (i1 > i0) kernels_->silu_inplace(Y + i0, i1 - i0);
            });
        }
}

void CpuBackend::do_conv(Model& m, const Node& nd) {
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc od = m.D(nd.out[0]);
        const float* W = m.T(nd.in[1]).host.data();
        const float* B = m.T(nd.in[2]).host.data();
        const float* X = act(nd.in[0]);
        const ConvAttrs a = nd.conv;
        const int M = od.h * od.w;
        const int OCg = od.c / a.groups;
        const int ICg = in.c / a.groups;
        const int K = ICg * a.kh * a.kw;
        const WriteTarget wt = conv_write_target(m, nd, hints_);  // Concat sink or own tensor
        float* Y = act(wt.tid) + wt.elem_off;

        // Winograd paths prepared for this weight tensor: F(4,3) first, then legacy F(2,3).
        if (wu4_.count(nd.in[1])) {
            do_conv_winograd4(m, nd, in, od);
            return;
        }
        if (wu_.count(nd.in[1])) {
            do_conv_winograd(m, nd, in, od);
            return;
        }

        // depthwise (groups == channels): direct kernel, the grouped GEMM path is hopeless here
        if (a.groups == in.c && a.groups == od.c) {
            if (getenv("YOLO_INFO")) fprintf(stderr, "dw: %s g=%d c=%d\n", nd.name.c_str(), a.groups, od.c);
            const int C = od.c;
            const int nch = std::max(1, std::min(pool_->size(), C));
            const int per = (C + nch - 1) / nch;
            par(nch, [&](int q) {
                const int c0 = q * per;
                const int c1 = std::min(C, c0 + per);
                const int IH = in.h, IW = in.w;
                for (int c = c0; c < c1; c++) {
                    const float* src = X + (size_t)c * IH * IW;
                    const float* wp = W + (size_t)c * a.kh * a.kw;
                    float* dst = Y + (size_t)c * M;
                    const float bc = B[c];
                    for (int oy = 0; oy < od.h; oy++) {
                        for (int ox = 0; ox < od.w; ox++) {
                            float s = bc;
                            for (int ky = 0; ky < a.kh; ky++) {
                                const int iy = oy * a.sh - a.ph + ky * a.dh;
                                if (iy < 0 || iy >= IH) continue;
                                for (int kx = 0; kx < a.kw; kx++) {
                                    const int ix = ox * a.sw - a.pw + kx * a.dw;
                                    if (ix >= 0 && ix < IW) s += src[(size_t)iy * IW + ix] * wp[ky * a.kw + kx];
                                }
                            }
                            if (a.act == 1) s = s / (1.f + std::exp(-s));
                            dst[(size_t)oy * od.w + ox] = s;
                        }
                    }
                }
            });
            return;
        }

        const char* cref_env = getenv("YOLO_CONV_REF");
        const bool conv_ref = cref_env && *cref_env;
        if (conv_ref) {  // naive reference path, independent of im2col+gemm
            for (int oc = 0; oc < OCg * a.groups; oc++) {
                const int g = oc / OCg, ocl = oc % OCg;
                for (int oy = 0; oy < od.h; oy++)
                    for (int ox = 0; ox < od.w; ox++) {
                        float s = B[oc];
                        for (int ic = 0; ic < ICg; ic++) {
                            const float* src = X + ((size_t)(g * ICg + ic) * in.h) * in.w;
                            const float* wp = W + ((size_t)oc * ICg + ic) * (a.kh * a.kw);
                            for (int ky = 0; ky < a.kh; ky++) {
                                const int iy = oy * a.sh - a.ph + ky * a.dh;
                                if (iy < 0 || iy >= in.h) continue;
                                for (int kx = 0; kx < a.kw; kx++) {
                                    const int ix = ox * a.sw - a.pw + kx * a.dw;
                                    if (ix < 0 || ix >= in.w) continue;
                                    s += src[(size_t)iy * in.w + ix] * wp[ky * a.kw + kx];
                                }
                            }
                        }
                        if (a.act == 1) s = s / (1.f + std::exp(-s));
                        Y[(size_t)oc * M + (size_t)oy * od.w + ox] = s;
                    }
            }
            return;
        }
        // im2col is emitted as 64-wide m-tiles (A[tile][k][j]) so each tile's A block stays contiguous
        const int ntiles = (M + 63) / 64;
        const int ob_blocks = (OCg + 7) / 8;
        for (int g = 0; g < a.groups; g++) {
            float* A = col_.data();
            const float* Wg = W + (size_t)g * OCg * K;
            float* Yg = Y + (size_t)g * OCg * M;
            const float* bg = B + (size_t)g * OCg;
            // Input rows padded once per layer (zeros outside the image), so im2col becomes a
            // handful of memcpys instead of a bounds-checked scalar loop: for stride 1 the
            // source of A[k][j] is contiguous in j whenever the tile stays inside one row.
            static const bool xp_off = [] {
                const char* v = getenv("YOLO_XP");
                return v && *v && *v == '0';
            }();
            const bool use_xp = (!xp_off && xp_valid && a.sh == 1 && a.sw == 1 && a.dh == 1 && a.dw == 1 &&
                                 a.groups == 1 && !(a.kh == 1 && a.kw == 1) && od.w >= 16);
            // stride 2: build even/odd column phases once, then im2col is contiguous again
            // Stride 2 can also be turned into contiguous memcpys by building even/odd column
            // phases, but it measured SLOWER (432 -> 308 GFLOP/s): the stride-2 layers live at
            // 40x40 and 20x20, where a 64-wide tile spans 2-4 output rows, so every k degrades
            // into a few ~40-float memcpys and the call overhead eats the win. Flagged off.
            static const bool s2_on = [] {
                const char* v = getenv("YOLO_S2XP");
                return v && *v && *v != '0';
            }();
            // Measured 29.3 vs 22.5 ms for the implicit-GEMM feed (README 4.13): building the
            // deinterleaved buffer is a full extra pass over the input (~24 MB) and the implicit
            // read pattern is worse, which swamps the 31.6 MB of im2col it removes. The koff
            // derivation below is verified correct, so this stays behind YOLO_S2XP for a future
            // attempt with a cheaper phase build (e.g. fused into the previous layer's epilogue).
            const bool use_s2 = (s2_on && !xp_off && xp_valid && a.sh == 2 && a.sw == 2 && a.dh == 1 &&
                                 a.dw == 1 && a.groups == 1 && od.w >= 16);
            const int xp_rows = in.h + a.kh - 1;
            const int xp_row = ((in.w + 2 * a.pw + 32 + 15) / 16) * 16;
            const int s2_rows = in.h + a.kh;
            const int s2_nh = (in.w + 2 * a.pw + 32) / 2 + 2;
            if (use_xp) {
                const int ncp = std::max(1, std::min(pool_->size(), in.c));
                // Columns actually read: along a row the tile reaches column ox+kx <= od.w+kw-2,
                // so only [0, od.w+kw-1) has to be meaningful. The buffer is reused between
                // layers, so every padding cell must be zeroed on the way in.
                const int need_cols = std::min(xp_row, od.w + a.kw - 1);
                par(ncp, [&](int q) {
                    const int c0 = q * in.c / ncp, c1 = (q + 1) * in.c / ncp;
                    for (int ic = c0; ic < c1; ic++) {
                        const float* src = X + (size_t)ic * in.h * in.w;
                        float* dstp = xp_.data() + (size_t)ic * xp_rows * xp_row;
                        for (int ry = 0; ry < xp_rows; ry++) {
                            const int iy = ry - a.ph;
                            float* row = dstp + (size_t)ry * xp_row;
                            if (iy < 0 || iy >= in.h) {
                                std::memset(row, 0, sizeof(float) * (size_t)need_cols);
                                continue;
                            }
                            if (a.pw) std::memset(row, 0, sizeof(float) * (size_t)a.pw);
                            std::memcpy(row + a.pw, src + (size_t)iy * in.w, sizeof(float) * (size_t)in.w);
                            const int rest = need_cols - a.pw - in.w;
                            if (rest > 0) std::memset(row + a.pw + in.w, 0, sizeof(float) * (size_t)rest);
                        }
                    }
                });
            }
            if (use_s2) {
                // xp2[ic][ry][phase][i] = column 2*(i-1)+phase of input row (ry - ph)
                const int ncp = std::max(1, std::min(pool_->size(), in.c));
                par(ncp, [&](int q) {
                    const int c0 = q * in.c / ncp, c1 = (q + 1) * in.c / ncp;
                    for (int ic = c0; ic < c1; ic++) {
                        const float* src = X + (size_t)ic * in.h * in.w;
                        for (int ry = 0; ry < s2_rows; ry++) {
                            const int iy = ry - a.ph;
                            float* pe = xp_.data() + ((size_t)ic * s2_rows + ry) * 2 * s2_nh;
                            float* po = pe + s2_nh;
                            if (iy < 0 || iy >= in.h) {
                                std::memset(pe, 0, sizeof(float) * (size_t)(2 * s2_nh));
                                continue;
                            }
                            const float* row = src + (size_t)iy * in.w;
                            // one pass over the half-row; the two bounds tests only matter at
                            // the two ends and cost far less than the 9x im2col they replace
                            for (int i = 0; i < s2_nh; i++) {
                                const int ce = 2 * (i - 1), co = ce + 1;
                                pe[i] = (ce >= 0 && ce < in.w) ? row[ce] : 0.f;
                                po[i] = (co >= 0 && co < in.w) ? row[co] : 0.f;
                            }
                        }
                    }
                });
            }
            // Implicit GEMM: read the padded input through koff[] and never materialise A.
            // Only where the tile is one whole output row (od.w % 16 == 0) so there is no
            // scalar tail and no row-segment splitting. Measured: relaxing to od.w % 8 (which adds
            static const bool ig_off = [] {
                const char* v = getenv("YOLO_IG");
                return v && *v && *v == '0';
            }();
            // the 40x40 layers) is far worse (v8n 15.9 -> 21.7 ms) because their 40 px rows leave
            // 8 columns on the scalar tail.
            const auto kin_ig = ig_off ? nullptr : kernels_->conv_gemm;
            // The padded-row path below is opt-in: for od.w = 40 and 20 the 32-wide padding
            // wastes 1.6x the j-lanes, which is roughly what the avoided im2col traffic costs.
            // Keep the measured-good od.w % 16 == 0 default until YOLO_IG_PAD is benchmarked on
            // an idle machine.
            // One tile == one whole output row, so A is never materialised. This needs
            // od.w % 16 == 0: otherwise the kernel's j-tail goes scalar. A padded-row variant
            // (write a 32-aligned row into a scratch, copy the valid columns out) was built and
            // measured at +0.1% (README 4.13) - the 1.6x padding waste on widths 40/20 cancels
            // the im2col traffic it saves - so it was removed rather than kept behind a switch.
            if (use_xp && kin_ig && a.groups == 1 && (od.w % 16) == 0) {
                koff_.resize((size_t)K);
                for (int k = 0; k < K; k++) {
                    const int ci = k / (a.kh * a.kw);
                    const int r = k % (a.kh * a.kw);
                    koff_[(size_t)k] = ci * xp_rows * xp_row + (r / a.kw) * xp_row + (r % a.kw);
                }
                par(od.h, [&](int oy) {
                    const float* s = xp_.data() + (size_t)oy * xp_row;
                    kin_ig(Wg, s, koff_.data(), K, Yg + (size_t)oy * od.w, OCg, M, bg, od.w, a.act);
                });
                {
                    static const bool bytes_on = getenv("YOLO_BYTES") != nullptr;
                    if (bytes_on)
                        fprintf(stderr, "bytes-ig     %-24s K=%4d M=%5d rd=%7.2f\n", nd.name.c_str(), K, M,
                                (double)K * M * 4 / 1048576.0);
                }
                continue;
            }
            // Stride 2 through the same implicit GEMM. use_s2 already built the padded input
            // column-deinterleaved ([ic][row][phase][col]), so for a fixed output row ox maps
            // to consecutive elements of one phase: the tap kx lands in phase (kx & 1) at
            // column (kx >> 1), and output row oy advances by 2 virtual rows = 4*s2_nh.
            if (!use_xp && use_s2 && kin_ig && a.groups == 1 && (od.w % 16) == 0) {
                const long long chstride = (long long)s2_rows * 2 * s2_nh;
                koff_.resize((size_t)K);
                for (int k = 0; k < K; k++) {
                    const int ci = k / (a.kh * a.kw);
                    const int r = k % (a.kh * a.kw);
                    const int ky = r / a.kw, kx = r % a.kw;
                    // The phase buffer stores pe[i] = row[2i-2] and po[i] = row[2i-1], so input
                    // column c sits at phase (c & 1), index (c >> 1) + (c even ? 1 : 0). With
                    // c = 2*ox + d and d = kx - pw, the per-tap column offset is:
                    //   d even -> phase 0, d/2 + 1      d odd -> phase 1, (d+1)/2
                    const int d = kx - a.pw;
                    const int ph = ((d % 2) + 2) % 2;
                    const int coloff = (ph == 0) ? (d / 2 + 1) : ((d + 1) / 2);
                    koff_[(size_t)k] = (int)(ci * chstride + (long long)ky * 2 * s2_nh +
                                             (long long)ph * s2_nh + coloff);
                }
                const long long rowstep = 4LL * s2_nh;
                par(od.h, [&](int oy) {
                    const float* s = xp_.data() + (size_t)oy * (size_t)rowstep;
                    kin_ig(Wg, s, koff_.data(), K, Yg + (size_t)oy * od.w, OCg, M, bg, od.w, a.act);
                });
                continue;
            }
            {
                static const bool bytes_on = getenv("YOLO_BYTES") != nullptr;
                const bool pointwise = (a.kh == 1 && a.kw == 1 && a.sh == 1 && a.sw == 1 && a.ph == 0 && a.pw == 0);
                if (bytes_on && !pointwise)
                    fprintf(stderr, "bytes-im2col %-24s K=%4d M=%5d wr=%7.2f\n", nd.name.c_str(), K, M,
                            (double)K * 64 * ((M + 63) / 64) * 4 / 1048576.0);
            }
            auto build_tile = [&](int t) {
                const int m0 = t * 64;
                const int mn = std::min(64, M - m0);
                float* At = A + (size_t)t * (size_t)K * 64;
                if (a.kh == 1 && a.kw == 1 && a.sh == 1 && a.sw == 1 && a.ph == 0 && a.pw == 0) {
                    // 1x1 stride-1: the input rows already are the k rows of A
                    int oy = m0 / od.w, ox = m0 % od.w;
                    for (int ci = 0; ci < ICg; ci++) {
                        const float* src = X + ((size_t)(g * ICg + ci) * in.h) * in.w;
                        std::memcpy(At + (size_t)ci * 64, src + (size_t)oy * in.w + ox, sizeof(float) * (size_t)mn);
                    }
                    return;
                }
                if (use_s2) {
                    // Same row-segment decomposition, but each k reads one deinterleaved phase:
                    // column 2*ox + (kx-pw) lives at index ox + floor((kx-pw)/2) + 1 of that phase.
                    int so[16], sx[16], sl[16], sj[16], sk[16], ns = 0;
                    for (int mm = m0, rem = mn, joff = 0; rem > 0 && ns < 16;) {
                        const int oy = mm / od.w, ox = mm - oy * od.w;
                        const int len = std::min(rem, od.w - ox);
                        so[ns] = oy;
                        sx[ns] = ox;
                        sl[ns] = len;
                        sj[ns] = joff;
                        sk[ns] = mm;
                        ++ns;
                        mm += len;
                        rem -= len;
                        joff += len;
                    }
                    for (int k = 0; k < K; k++) {
                        const int ci = k / (a.kh * a.kw);
                        const int r = k % (a.kh * a.kw);
                        const int ky = r / a.kw, kx = r % a.kw;
                        const int d = kx - a.pw;
                        const int ph_off = (d & 1) ? s2_nh : 0;
                        const int dx = (d >> 1) + 1;
                        float* dst = At + (size_t)k * 64;
                        for (int s = 0; s < ns; s++) {
                            const float* base =
                                xp_.data() + ((size_t)(g * ICg + ci) * s2_rows + 2 * so[s] + ky) * 2 * s2_nh;
                            std::memcpy(dst + sj[s], base + ph_off + sx[s] + dx, sizeof(float) * (size_t)sl[s]);
                        }
                    }
                    return;
                }
                if (use_xp) {
                    // Split the 64-pixel tile into row segments (a tile covers at most a couple
                    // of output rows) and copy each segment with one memcpy: the padded input
                    // makes the source contiguous in j and unconditional.
                    int so[16], sx[16], sl[16], sj[16], ns = 0;
                    for (int mm = m0, rem = mn, joff = 0; rem > 0 && ns < 16;) {
                        const int oy = mm / od.w, ox = mm - oy * od.w;
                        const int len = std::min(rem, od.w - ox);
                        so[ns] = oy;
                        sx[ns] = ox;
                        sl[ns] = len;
                        sj[ns] = joff;
                        ++ns;
                        mm += len;
                        rem -= len;
                        joff += len;
                    }
                    for (int k = 0; k < K; k++) {
                        const int ci = k / (a.kh * a.kw);
                        const int r = k % (a.kh * a.kw);
                        const int ky = r / a.kw, kx = r % a.kw;
                        const float* base = xp_.data() + (size_t)(g * ICg + ci) * xp_rows * xp_row;
                        float* dst = At + (size_t)k * 64;
                        for (int s = 0; s < ns; s++)
                            std::memcpy(dst + sj[s], base + (size_t)(so[s] + ky) * xp_row + sx[s] + kx,
                                        sizeof(float) * (size_t)sl[s]);
                    }
                    return;
                }
                for (int k = 0; k < K; k++) {
                    const int ci = k / (a.kh * a.kw);
                    const int r = k % (a.kh * a.kw);
                    const int ky = r / a.kw, kx = r % a.kw;
                    const float* src = X + ((size_t)(g * ICg + ci) * in.h) * in.w;
                    float* dst = At + (size_t)k * 64;
                    int oy = m0 / od.w, ox = m0 % od.w;
                    for (int j = 0; j < mn; j++) {
                        const int iy = oy * a.sh - a.ph + ky * a.dh;
                        const int ix = ox * a.sw - a.pw + kx * a.dw;
                        dst[j] = (iy >= 0 && iy < in.h && ix >= 0 && ix < in.w) ? src[(size_t)iy * in.w + ix] : 0.f;
                        if (++ox == od.w) { ox = 0; ++oy; }
                    }
                }
            };
            static const bool split_small = [] {
                const char* v = getenv("YOLO_CONV_SPLIT");
                return v && *v && *v != '0';
            }();
            if (!split_small || ntiles >= pool_->size() * 2 || ob_blocks == 1) {
                // One pass over the tiles: build a 64-wide A tile and consume it immediately, so the
                // tile is still hot in L1/L2 when the GEMM reads it back. The previous version ran
                // im2col and GEMM as two separate `par` phases, which streamed the whole im2col
                // buffer twice and paid a pool barrier in between.
                const int nch = std::max(1, std::min(pool_->size(), ntiles));
                // 1x1 stride-1: the input already has the [ic][H*W] layout the GEMM wants, so
                // hand it the tensor directly (base offset m0, row stride H*W) and skip im2col.
                const bool direct_a = (a.kh == 1 && a.kw == 1 && a.sh == 1 && a.sw == 1 && a.ph == 0 && a.pw == 0);
                const float* xbase = X + (size_t)(g * ICg) * in.h * in.w;
                const int astride = in.h * in.w;
                par(nch, [&](int ci_chunk) {
                    for (int t = ci_chunk; t < ntiles; t += nch) {
                        const int m0 = t * 64;
                        const int mn = std::min(64, M - m0);
                        if (direct_a) {
                            kernels_->gemm(Wg, xbase + m0, Yg, OCg, M, ICg, bg, m0, mn, a.act, astride);
                            continue;
                        }
                        build_tile(t);
                        kernels_->gemm(Wg, A + (size_t)t * (size_t)K * 64, Yg, OCg, M, K, bg, m0, mn, a.act, 64);
                    }
                });
            } else {
                // P4/P5 and the detection heads produce only a handful of 64-wide tiles, far fewer
                // than the pool has workers. Build them all (they are cheap and small), then split
                // the GEMM over (tile, 8-oc block) so every worker still has work.
                par(ntiles, build_tile);
                par(ntiles * ob_blocks, [&](int q) {
                    const int t = q / ob_blocks, b = q % ob_blocks;
                    const int t0 = b * 8, ocb = std::min(8, OCg - t0);
                    const int m0 = t * 64;
                    const int mn = std::min(64, M - m0);
                    kernels_->gemm(Wg + (size_t)t0 * K, A + (size_t)t * (size_t)K * 64, Yg + (size_t)t0 * M, ocb,
                                   M, K, bg + t0, m0, mn, a.act, 64);
                });
            }
        }
    }

}  // namespace yolo
