// cpu_ops.cpp - non-convolution CPU operators.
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

static void transpose_generic_fallback(const float* x, float* y, const int64_t dims[4], const int64_t odim[4],
                                       const int64_t instride[4], const int perm[4], int64_t total) {
    for (int64_t i = 0; i < total; i++) {
        int64_t rem = i, idx[4];
        for (int d = 3; d >= 0; d--) {
            idx[d] = rem % odim[d];
            rem /= odim[d];
        }
        int64_t src = 0;
        for (int d = 0; d < 4; d++) src += idx[d] * instride[perm[d]];
        y[i] = x[src];
    }
}

void CpuBackend::compute(Model& m, const Node& nd) {
        switch (nd.op) {
            case Op::Conv:
                if (int8_ && qconv_.count(nd.in[1])) do_conv_cpu_int8(m, nd);
                else do_conv(m, nd);
                break;
            case Op::Silu: do_act(m, nd, 0); break;
            case Op::Sigmoid: do_act(m, nd, 1); break;
            case Op::Add: do_add(m, nd); break;
            case Op::Concat: do_concat(m, nd); break;
            case Op::Split: do_split(m, nd); break;
            case Op::MaxPool: do_maxpool(m, nd); break;
            case Op::Upsample: do_upsample(m, nd); break;
            case Op::Transpose: do_transpose(m, nd); break;
            case Op::MatMul: do_matmul(m, nd); break;
            case Op::Softmax: do_softmax(m, nd); break;
            case Op::Reshape: do_copy(m, nd); break;
            case Op::Mul: do_mul(m, nd); break;
            case Op::Sub: do_binary(m, nd, 0); break;
            case Op::Div: do_binary(m, nd, 1); break;
            case Op::Identity: break;
        }
    }

void CpuBackend::do_act(Model& m, const Node& nd, int kind) {
        (void)m;
        const float* x = act(nd.in[0]);
        float* y = act(nd.out[0]);
        const int64_t total = n(nd.out[0]);
        const int chunks = (int)std::min<int64_t>(pool_->size(), std::max<int64_t>(1, total / 16384));
        const int64_t per = (total + chunks - 1) / chunks;
        par(chunks, [&](int c) {
            const int64_t b = c * per, e = std::min<int64_t>(total, b + per);
            for (int64_t i = b; i < e; i++)
                y[i] = kind == 0 ? x[i] / (1.f + std::exp(-x[i])) : 1.f / (1.f + std::exp(-x[i]));
        });
    }

void CpuBackend::do_add(Model& m, const Node& nd) {
        (void)m;
        float* y = act(nd.out[0]);
        const float* a = act(nd.in[0]);
        const float* b = act(nd.in[1]);
        const int64_t total = n(nd.out[0]);
        const int chunks = (int)std::min<int64_t>(pool_->size(), std::max<int64_t>(1, total / 16384));
        const int64_t per = (total + chunks - 1) / chunks;
        par(chunks, [&](int c) {
            const int64_t b0 = c * per, e = std::min<int64_t>(total, b0 + per);
            for (int64_t i = b0; i < e; i++) y[i] = a[i] + b[i];
        });
    }

void CpuBackend::do_mul(Model& m, const Node& nd) {
        (void)m;
        float* y = act(nd.out[0]);
        const int64_t total = n(nd.out[0]);
        const int chunks = copy_chunks(total);
        if (nd.in.size() == 2) {
            const float* a = act(nd.in[0]);
            const float* b = act(nd.in[1]);
            par(chunks, [&](int c) {
                const int64_t b0 = total * c / chunks, e = total * (c + 1) / chunks;
                for (int64_t i = b0; i < e; i++) y[i] = a[i] * b[i];
            });
        } else {
            const float* a = act(nd.in[0]);
            const float s = nd.scale;
            par(chunks, [&](int c) {
                const int64_t b0 = total * c / chunks, e = total * (c + 1) / chunks;
                for (int64_t i = b0; i < e; i++) y[i] = a[i] * s;
            });
        }
    }

void CpuBackend::do_binary(Model& m, const Node& nd, int kind) {
        (void)m;
        float* y = act(nd.out[0]);
        const float* a = act(nd.in[0]);
        const float* b = act(nd.in[1]);
        const int64_t total = n(nd.out[0]);
        const int chunks = copy_chunks(total);
        par(chunks, [&](int c) {
            const int64_t b0 = total * c / chunks, e = total * (c + 1) / chunks;
            for (int64_t i = b0; i < e; i++) y[i] = kind == 0 ? a[i] - b[i] : a[i] / b[i];
        });
    }

void CpuBackend::do_copy(Model& m, const Node& nd) {
        (void)m;
        std::memcpy(act(nd.out[0]), act(nd.in[0]), sizeof(float) * (size_t)n(nd.out[0]));
    }

int CpuBackend::copy_chunks(int64_t elems) const {
        const int64_t per = 64 * 1024;  // 256 KB of floats
        const int64_t hard = std::max<int64_t>(1, (elems + per - 1) / per);
        return (int)std::min<int64_t>(pool_->size(), hard);
    }

void CpuBackend::do_copy_runs(Model& m, const std::vector<CopyRun>& runs) {
        if (runs.empty()) return;
        struct View {
            const float* src;
            float* dst;
            int64_t sbase, dbase, sstride, dstride, count, outer;
        };
        std::vector<View> views;
        views.reserve(runs.size());
        int64_t total = 0;
        for (const CopyRun& r : runs) {
            views.push_back({act(r.src), act(r.dst), r.src_base, r.dst_base, r.src_stride, r.dst_stride,
                             r.count, r.outer});
            total += r.count * r.outer;
        }
        (void)m;
        if (total <= 0) return;
        const int chunks = copy_chunks(total);
        if (chunks <= 1) {
            for (const View& v : views)
                for (int64_t q = 0; q < v.outer; q++)
                    std::memcpy(v.dst + v.dbase + q * v.dstride, v.src + v.sbase + q * v.sstride,
                                sizeof(float) * (size_t)v.count);
            return;
        }
        par(chunks, [&](int ci) {
            const int64_t a = total * ci / chunks, b = total * (ci + 1) / chunks;
            int64_t acc = 0;
            for (const View& v : views) {
                const int64_t vt = v.count * v.outer;
                if (b <= acc) break;
                const int64_t lo = std::max(a, acc) - acc;
                const int64_t hi = std::min(b, acc + vt) - acc;
                for (int64_t e = lo; e < hi;) {
                    const int64_t q = e / v.count, i = e % v.count;
                    const int64_t nn = std::min(hi - e, v.count - i);
                    std::memcpy(v.dst + v.dbase + q * v.dstride + i, v.src + v.sbase + q * v.sstride + i,
                                sizeof(float) * (size_t)nn);
                    e += nn;
                }
                acc += vt;
            }
        });
    }

void CpuBackend::do_concat(Model& m, const Node& nd) { do_copy_runs(m, concat_runs(m, nd, hints_)); }

void CpuBackend::do_split(Model& m, const Node& nd) {
    if (!nd.out.empty() && view_.count(nd.out[0])) return;  // zero-copy view established in prepare
    do_copy_runs(m, split_runs(m, nd));
}

void CpuBackend::do_upsample(Model& m, const Node& nd) {
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc od = m.D(nd.out[0]);
        const float* x = act(nd.in[0]);
        float* y = act(nd.out[0]);
        const int scale = (int)nd.scale;
        const int IH = in.h, IW = in.w, OH = od.h, OW = od.w;
        const int chunks = std::max(1, std::min(pool_->size(), in.c * IH));
        par(chunks, [&](int q) {
            const int total = in.c * IH;
            const int per = (total + chunks - 1) / chunks;
            const int r0 = q * per, r1 = std::min(total, r0 + per);
            for (int r = r0; r < r1; r++) {
                const int c = r / IH, iy = r % IH;
                const float* src = x + ((size_t)c * IH + iy) * IW;
                // nearest: the same source row feeds `scale` output rows, so build it once and memcpy
                for (int ky = 0; ky < scale; ky++) {
                    const int oy = iy * scale + ky;
                    float* dst = y + ((size_t)c * OH + oy) * OW;
                    for (int ox = 0; ox < OW; ox++) dst[ox] = src[ox / scale];
                }
            }
        });
    }

void CpuBackend::do_maxpool(Model& m, const Node& nd) {
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc od = m.D(nd.out[0]);
        const float* x = act(nd.in[0]);
        float* y = act(nd.out[0]);
        const int k = nd.k, s = nd.s, p = nd.p;
        const int IH = in.h, IW = in.w, OH = od.h, OW = od.w;
        const int C = in.c;
        // branch-free: clamp taps to the border (equivalent for max pooling) so the inner loop vectorizes
        const int chunks = std::max(1, std::min(pool_->size(), C * OH));
        par(chunks, [&](int q) {
            const int per = (C * OH + chunks - 1) / chunks;
            const int r0 = q * per, r1 = std::min(C * OH, r0 + per);
            for (int r = r0; r < r1; r++) {
                const int c = r / OH, oy = r % OH;
                const float* xs = x + (size_t)c * IH * IW;
                float* ys = y + (size_t)c * OH * OW + (size_t)oy * OW;
                const int iy0 = oy * s - p;
                for (int ox = 0; ox < OW; ox++) {
                    const int ix0 = ox * s - p;
                    float mx = -INFINITY;
                    for (int ky = 0; ky < k; ky++) {
                        int iy = iy0 + ky;
                        iy = iy < 0 ? 0 : (iy >= IH ? IH - 1 : iy);
                        const float* row = xs + (size_t)iy * IW;
                        for (int kx = 0; kx < k; kx++) {
                            int ix = ix0 + kx;
                            ix = ix < 0 ? 0 : (ix >= IW ? IW - 1 : ix);
                            mx = std::max(mx, row[ix]);
                        }
                    }
                    ys[ox] = mx;
                }
            }
        });
    }

void CpuBackend::do_transpose(Model& m, const Node& nd) {
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc od = m.D(nd.out[0]);
        const int perm[4] = {nd.sizes[0], nd.sizes[1], nd.sizes[2], nd.sizes[3]};
        const float* x = act(nd.in[0]);
        float* y = act(nd.out[0]);

        // fast path: swap the last two dims (what attention does) via 16x16 tiled transpose
        if (perm[0] == 0 && perm[1] == 1 && perm[2] == 3 && perm[3] == 2) {
            const int H = in.h, W = in.w;
            const int planes = in.n * in.c;
            const int hb = (H + 15) / 16;
            const int total = planes * hb;
            const int nchunk = std::min(total, pool_->size());
            par(nchunk, [&](int ci) {
                for (int t = ci; t < total; t += nchunk) {
                    const int p = t / hb;
                    const int h0 = (t % hb) * 16;
                    const int hn = std::min(16, H - h0);
                    const float* src = x + (size_t)p * H * W;
                    float* dst = y + (size_t)p * H * W;
                    for (int w0 = 0; w0 < W; w0 += 16) {
                        const int wn = std::min(16, W - w0);
                        float tile[16][16];
                        for (int h = 0; h < hn; h++) {
                            const float* row = src + (size_t)(h0 + h) * W + w0;
                            for (int w = 0; w < wn; w++) tile[h][w] = row[w];
                        }
                        for (int w = 0; w < wn; w++) {
                            float* col = dst + (size_t)(w0 + w) * H + h0;
                            for (int h = 0; h < hn; h++) col[h] = tile[h][w];
                        }
                    }
                }
            });
            return;
        }

        const int64_t dims[4] = {in.n, in.c, in.h, in.w};
        const int64_t odim[4] = {od.n, od.c, od.h, od.w};
        int64_t instride[4] = {1, 1, 1, 1};
        for (int d = 2; d >= 0; d--) instride[d] = instride[d + 1] * dims[d + 1];
        const int64_t total = od.elems();
        transpose_generic_fallback(x, y, dims, odim, instride, perm, total);
    }

void CpuBackend::do_matmul(Model& m, const Node& nd) {
        const TensorDesc da = m.D(nd.in[0]);
        const TensorDesc db = m.D(nd.in[1]);
        const float* A = act(nd.in[0]);
        const float* B = act(nd.in[1]);
        float* C = act(nd.out[0]);
        const int batch = da.n * da.c;
        const int M = da.h, K = da.w, N = db.w;
        const int64_t sa = (int64_t)M * K, sb = (int64_t)K * N, sc = (int64_t)M * N;
        // 4x16 register tiling: the B row-block is shared by 4 rows and C stays in registers
        const int tiles_per_batch = (M + 3) / 4;
        const int total_tiles = batch * tiles_per_batch;
        const int nchunk = std::min(total_tiles, pool_->size());
        par(nchunk, [&](int c) {
            const int per = (total_tiles + nchunk - 1) / nchunk;
            const int t0 = c * per, t1 = std::min(total_tiles, t0 + per);
            for (int t = t0; t < t1; t++) {
                const int b = t / tiles_per_batch;
                const int i0 = (t % tiles_per_batch) * 4;
                const int nr = std::min(4, M - i0);
                const float* Ab = A + (int64_t)b * sa;
                const float* Bb = B + (int64_t)b * sb;
                float* Cb = C + (int64_t)b * sc;
                for (int j0 = 0; j0 < N; j0 += 16) {
                    const int jn = std::min(16, N - j0);
                    float acc[4][16] = {};
                    for (int k = 0; k < K; k++) {
                        const float* __restrict brow = Bb + (int64_t)k * N + j0;
                        for (int x = 0; x < nr; x++) {
                            const float a = Ab[(int64_t)(i0 + x) * K + k];
                            float* __restrict ax = acc[x];
                            for (int j = 0; j < jn; j++) ax[j] += a * brow[j];
                        }
                    }
                    for (int x = 0; x < nr; x++) {
                        float* __restrict crow = Cb + (int64_t)(i0 + x) * N + j0;
                        for (int j = 0; j < jn; j++) crow[j] = acc[x][j];
                    }
                }
            }
        });
    }

void CpuBackend::do_softmax(Model& m, const Node& nd) {
        const TensorDesc d = m.D(nd.out[0]);
        float* y = act(nd.out[0]);
        std::memcpy(y, act(nd.in[0]), sizeof(float) * (size_t)d.elems());
        const int64_t outer = (int64_t)d.n * d.c * d.h;
        const int W = d.w;
        for (int64_t i = 0; i < outer; i++) {
            float* p = y + i * W;
            float mx = -INFINITY;
            for (int j = 0; j < W; j++) mx = std::max(mx, p[j]);
            float sum = 0;
            for (int j = 0; j < W; j++) {
                p[j] = std::exp(p[j] - mx);
                sum += p[j];
            }
            const float inv = 1.f / sum;
            for (int j = 0; j < W; j++) p[j] *= inv;
        }
    }

}  // namespace yolo
