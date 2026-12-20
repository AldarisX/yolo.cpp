// backend_cpu.cpp - CPU backend: im2col + blocked outer-product GEMM, persistent thread pool
#include "graph.h"
#include "cpu_kernels.h"
#include "lowering.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sched.h>
#endif

namespace yolo {

namespace {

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

}  // namespace

// ---------------------------------------------------------------- thread pool
// Every worker joins every job and increments `done_` exactly once; the caller
// waits for done_ == n_ so no worker can still be inside the job when it returns.
// Workers spin briefly before parking: one inference issues ~100 jobs, so the
// park/unpark round trip through the scheduler used to cost more than the job
// dispatch itself (it was worth several ms per frame at 16 threads).
#if defined(_MSC_VER)
#include <intrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() __builtin_ia32_pause()
#endif

class Pool {
public:
    explicit Pool(int n) : n_(std::max(1, n)), nw_(n_ - 1) {
        // Spin before parking only when asked: measured on 16C/32T, spinning is neutral at
        // one-thread-per-core and clearly worse when the pool is oversubscribed (SMT), so the
        // default is the plain condition-variable handshake.
        const char* s = getenv("YOLO_SPIN");
        spin_ = (s && *s) ? std::atoi(s) : 8000;
        for (int i = 0; i < nw_; i++) th_.emplace_back([this] { worker(); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_.store(true);
            gen_.fetch_add(1);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return n_; }

    void run(int count, const std::function<void(int)>& fn) {
        if (count <= 0) return;
        if (nw_ <= 0 || count == 1) {
            for (int i = 0; i < count; i++) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = &fn;
            count_ = count;
            next_.store(0, std::memory_order_relaxed);
            done_.store(0, std::memory_order_relaxed);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        // The calling thread pulls tasks too, so `--threads N` means N threads in total rather
        // than N workers plus an idle waiter on an N-core machine.
        for (;;) {
            const int i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i);
        }
        for (int s = 0; s < spin_; s++) {
            if (done_.load(std::memory_order_acquire) == nw_) return;
            CPU_PAUSE();
        }
        std::unique_lock<std::mutex> lk(m_);
        cv_done_.wait(lk, [this] { return done_.load(std::memory_order_acquire) == nw_; });
    }

private:
    void worker() {
        uint64_t seen = 0;
        for (;;) {
            int spins = 0;
            // spin for the next generation, then park
            while (gen_.load(std::memory_order_acquire) == seen) {
                if (spins++ > spin_) {
                    std::unique_lock<std::mutex> lk(m_);
                    cv_.wait(lk, [&] { return gen_.load(std::memory_order_acquire) != seen || stop_.load(); });
                    break;
                }
                CPU_PAUSE();
            }
            seen = gen_.load(std::memory_order_acquire);
            if (stop_.load(std::memory_order_acquire)) return;
            const std::function<void(int)>* job = job_;
            const int count = count_;
            for (;;) {
                const int i = next_.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                (*job)(i);
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 == nw_) cv_done_.notify_one();
            }
        }
    }
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, cv_done_;
    const std::function<void(int)>* job_ = nullptr;
    int count_ = 0;
    std::atomic<int> next_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    int n_ = 1;
    int nw_ = 0;
    int spin_ = 0;
};

#if defined(_MSC_VER) && defined(NDEBUG)
#pragma optimize("", off)
#endif
// Generic NCHW transpose fallback. MSVC 19.44 can select AVX-512VL for an auto-vectorized
// 64-bit multiply even under /arch:SSE2, so this rarely used path is kept unvectorized.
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
#if defined(_MSC_VER) && defined(NDEBUG)
#pragma optimize("", on)
#endif
// C[oc][m] += W[oc][k] * A[k][m], blocked to keep the C tile in L1.
// A is the im2col matrix in [K][M] layout, W is [OC][K] (natural conv layout).
class CpuBackend : public Backend {
public:
    explicit CpuBackend(int threads, int cpu_target) : kernels_(&cpu_select_kernels(cpu_target)) {
        int nthreads = threads > 0 ? threads : (int)std::thread::hardware_concurrency();
        if (nthreads <= 0) nthreads = 1;
        const char* mask_text = getenv("YOLO_CPU_MASK");
        if (mask_text && *mask_text) {
            bool ok = false;
            const uint64_t mask = parse_cpu_mask(mask_text, ok);
            if (!ok) throw std::runtime_error(strfmt("invalid YOLO_CPU_MASK='%s'", mask_text));
            apply_cpu_mask(mask);
            cpu_mask_ = mask_text;
            // An explicit pool size always wins. With no --threads, size the pool to the
            // number of allowed CPUs instead of oversubscribing a deliberately narrowed mask.
            if (threads <= 0) {
#if defined(_MSC_VER)
                // MSVC has no __builtin_popcountll; use a short parallel bit count.
                unsigned long long v = mask;
                v = v - ((v >> 1) & 0x5555555555555555ULL);
                v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
                v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
                const int bits = (int)((v * 0x0101010101010101ULL) >> 56);
#else
                const int bits = __builtin_popcountll((unsigned long long)mask);
#endif
                nthreads = std::min(nthreads, std::max(1, bits));
            }
        }
        pool_ = std::make_unique<Pool>(nthreads);
    }

    const char* name() const override { return name_.c_str(); }

    void prepare(Model& m) override {
        model_ = &m;
        name_ = std::string("cpu (") + kernels_->name + ", " + cpu_isa_report() + ", fp32)";
        if (!cpu_mask_.empty()) name_ += ", cpu-mask=" + cpu_mask_ + strfmt(", %d threads", pool_->size());
        if (getenv("YOLO_INFO")) fprintf(stderr, "cpu isa: %s -> kernels: %s\n", cpu_isa_report().c_str(), kernels_->name);
        if (m.meta.fp16)
            fprintf(stderr, "note: cpu backend has no fp16 storage; running fp32 (--fp16 is for onednn/hip/vulkan)\n");
        // Activations belong to the backend, not to Model: the IR is shared read-only state,
        // and two CPU backends in one process (e.g. --compare) must not clobber each other.
        act_.assign(m.tensors.size(), {});
        for (size_t i = 0; i < m.tensors.size(); i++) {
            const Tensor& t = m.tensors[i];
            if (t.kind == TensorKind::Weight || t.kind == TensorKind::Bias) continue;
            act_[i].assign((size_t)t.desc.elems(), 0.f);
        }
        col_.assign(max_col_elems(m) + 64, 0.f);
        {
            size_t need = 0;
            double conv_macs = 0.0;
            for (auto& nd : m.g.nodes) {
                if (nd.op != Op::Conv) continue;
                const ConvAttrs& ca = nd.conv;
                const TensorDesc& ci = m.D(nd.in[0]);
                const TensorDesc& co = m.D(nd.out[0]);
                conv_macs += (double)(co.c / ca.groups) * co.h * co.w *
                             (double)(ci.c / ca.groups) * ca.kh * ca.kw;
                if (ca.dh != 1 || ca.dw != 1 || ca.groups != 1) continue;
                if (ca.kh == 1 && ca.kw == 1) continue;
                if (ca.sh == 1 && ca.sw == 1) {
                    const size_t rowlen = (size_t)((ci.w + 2 * ca.pw + 32 + 15) / 16) * 16;
                    need = std::max(need, (size_t)ci.c * (size_t)(ci.h + ca.kh - 1) * rowlen);
                } else if (ca.sh == 2 && ca.sw == 2) {
                    // two phase-deinterleaved padded rows (even/odd columns) so the im2col of a
                    // stride-2 convolution is again a contiguous memcpy
                    const size_t nh = (size_t)((ci.w + 2 * ca.pw + 32) / 2 + 2);
                    need = std::max(need, (size_t)2 * ci.c * (size_t)(ci.h + ca.kh) * nh);
                }
            }
            xp_ = std::vector<float>(std::min<size_t>(need, (size_t)192 << 20), 0.f);
            xp_valid = need > 0 && need <= ((size_t)192 << 20);
            if (getenv("YOLO_INFO"))
                fprintf(stderr, "padded input: %.1f MB%s\n", (double)xp_.size() * sizeof(float) / 1048576.0,
                        xp_valid ? "" : " (too large, im2col stays scalar)");
            const char* wv = getenv("YOLO_WINO");
            const bool wino_kernels = kernels_->wino_in16 != nullptr && kernels_->wino_out16 != nullptr;
            wino_on_ = (wv && *wv) ? (std::atoi(wv) != 0)
                                   : (wino_kernels && 2.0 * conv_macs >= 180.0e9);
            if (getenv("YOLO_INFO"))
                fprintf(stderr, "winograd: %s (conv %.1f GFLOP)\n", wino_on_ ? "on" : "off",
                        2.0 * conv_macs / 1e9);
        }
        prepare_winograd(m);
    }

    // ---- Winograd F(2x3) -------------------------------------------------
    // 3x3 stride-1 convolutions are 62% of the convolution time on yolov8n, and
    // F(2x3) turns each into 16 pointwise products on transformed 4x4 tiles: the
    // multiply count drops from 36 to 16 per 2x2 output patch (2.25x). Weights are
    // transformed once here; activations are transformed per tile and then run
    // through the *same* GEMM kernel the direct path uses (K = IC instead of 9*IC).
    bool wino_ok(const ConvAttrs& a, const TensorDesc& in, const TensorDesc& od, int ntiles) {
        if (a.kh != 3 || a.kw != 3 || a.sh != 1 || a.sw != 1 || a.dh != 1 || a.dw != 1) return false;
        if (a.groups != 1 || in.n != 1) return false;
        if (a.ph > 1 || a.pw > 1) return false;
        if (od.h < 2 || od.w < 2 || in.c < 4 || od.c < 8) return false;
        if (ntiles < 32) return false;  // too small to pay for the transforms
        // F(2x3) turns one K = 9*IC GEMM into sixteen K = IC GEMMs. The reduction is 2.25x
        // in multiplies, but short-K GEMMs run at roughly half the throughput. Measurements
        // put the best crossover around IC >= 256; the default knob stays at 128 so callers
        // can opt in earlier with YOLO_WINO=1, and YOLO_WINO_MIN_IC overrides it.
        static const int min_ic = [] {
            const char* v = getenv("YOLO_WINO_MIN_IC");
            return (v && *v) ? std::atoi(v) : 128;
        }();
        if (in.c < min_ic) return false;
        return wino_on_;
    }

    // U = G g G^T with G = [[1,0,0],[.5,.5,.5],[.5,-.5,.5],[0,0,1]]; stored as
    // u[p*oc*ic + o*ic + i] with p = alpha*4 + beta
    static void wino_weight(const float* g, int oc, int ic, float* u) {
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

    void prepare_winograd(Model& m) {
        size_t max_v = 0, max_m = 0, max_oc = 8, max_ic = 1;
        int ncand = 0;
        for (auto& nd : m.g.nodes) {
            if (nd.op != Op::Conv) continue;
            const TensorDesc& in = m.D(nd.in[0]);
            const TensorDesc& od = m.D(nd.out[0]);
            const int ntiles = ((od.h + 1) / 2) * ((od.w + 1) / 2);
            if (!wino_ok(nd.conv, in, od, ntiles)) continue;
            const int ntpad = ((ntiles + 63) / 64) * 64;
            max_v = std::max<size_t>(max_v, (size_t)16 * in.c * ntpad);
            max_m = std::max<size_t>(max_m, (size_t)16 * od.c * ntpad);
            max_oc = std::max<size_t>(max_oc, (size_t)od.c);
            max_ic = std::max<size_t>(max_ic, (size_t)in.c);
            auto& u = wu_[nd.in[1]];
            u.assign((size_t)16 * od.c * in.c, 0.f);
            wino_weight(m.T(nd.in[1]).host.data(), od.c, in.c, u.data());
            ncand++;
        }
        // Sized for the group-blocked pipelining below, but never smaller than what one
        // 64-tile block needs for the widest layer (otherwise GB clamps to 1 and overflows).
        const size_t min_v = (size_t)16 * max_ic * 64;
        const size_t min_m = (size_t)16 * max_oc * 64;
        wv_.assign(std::max(min_v, std::min<size_t>(max_v, 1u << 18)) + 64, 0.f);
        wm_.assign(std::max(min_m, std::min<size_t>(max_m, 1u << 18)) + 64, 0.f);
        wzero_.assign(max_oc, 0.f);
        if (getenv("YOLO_INFO"))
            fprintf(stderr, "winograd: %d eligible convs, scratch %.1f MB\n", ncand,
                    (double)(max_v + max_m) * sizeof(float) / 1048576.0);
    }

    // one 2x2 output patch: y = A^T (U . V) A, written with bias (activation is fused afterwards)
    void do_conv_winograd(Model& m, const Node& nd, const TensorDesc& in, const TensorDesc& od) {
        const ConvAttrs a = nd.conv;
        const float* X = act(nd.in[0]);
        const float* B = m.T(nd.in[2]).host.data();
        const float* U = wu_.at(nd.in[1]).data();
        const int wM = od.h * od.w;
        const WriteTarget wt = conv_write_target(m, nd);  // Concat sink or own tensor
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


    void set_input(int tid, const float* data) override {
        std::memcpy(act(tid), data, sizeof(float) * (size_t)n(tid));
    }

    void run() override {
        Model& m = *model_;
        timings_.clear();
        static const bool trace = getenv("YOLO_TRACE") != nullptr;
        for (auto& nd : m.g.nodes) {
            const double t0 = now_ms();
            compute(m, nd);
            if (trace) {
                const float* p = act(nd.out[0]);
                const int64_t t = model_->D(nd.out[0]).elems();
                const int64_t stride = std::max<int64_t>(1, t / 4096);
                double sum = 0; float mn = 1e30f, mx = -1e30f; int64_t cnt = 0;
                for (int64_t i = 0; i < t; i += stride) { sum += p[i]; mn = std::min(mn, p[i]); mx = std::max(mx, p[i]); cnt++; }
                fprintf(stderr, "  %-9s %-24s mean=%8.4f min=%8.4f max=%8.4f\n", op_name(nd.op), nd.name.c_str(),
                        sum / (double)cnt, mn, mx);
            }
            timings_.push_back({op_name(nd.op), nd.name, now_ms() - t0});
        }
    }

    void get(int tid, float* dst) override {
        std::memcpy(dst, act(tid), sizeof(float) * (size_t)n(tid));
    }

    std::vector<Timing> timings() const override { return timings_; }

private:
    static double now_ms() {
        using clock = std::chrono::high_resolution_clock;
        return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
    }

    static size_t max_col_elems(const Model& m) {
        size_t best = 0;
        for (auto& nd : m.g.nodes) {
            if (nd.op != Op::Conv) continue;
            const TensorDesc& in = m.D(nd.in[0]);
            const TensorDesc& o = m.D(nd.out[0]);
            const size_t K = (size_t)(in.c / nd.conv.groups) * nd.conv.kh * nd.conv.kw;
            const size_t m = (size_t)(o.h * o.w);
            best = std::max(best, K * ((m + 63) / 64) * 64);   // 64-wide m-tiles
        }
        return best;
    }

    void par(int count, const std::function<void(int)>& fn) { pool_->run(count, fn); }
    float* act(int tid) { return act_[(size_t)tid].data(); }
    int64_t n(int tid) const { return model_->D(tid).elems(); }

    void compute(Model& m, const Node& nd) {
        switch (nd.op) {
            case Op::Conv: do_conv(m, nd); break;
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

    void do_conv(Model& m, const Node& nd) {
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
        const WriteTarget wt = conv_write_target(m, nd);  // Concat sink or own tensor
        float* Y = act(wt.tid) + wt.elem_off;

        // Winograd F(2x3) for the 3x3 stride-1 group (62% of conv time on yolov8n)
        if (wu_.count(nd.in[1])) {
            const int ntiles = ((od.h + 1) / 2) * ((od.w + 1) / 2);
            if (wino_ok(a, in, od, ntiles)) {
                do_conv_winograd(m, nd, in, od);
                return;
            }
        }

        // depthwise (groups == channels): direct kernel, the grouped GEMM path is hopeless here
        if (a.groups == in.c && a.groups == od.c) {
            if (getenv("YOLO_INFO")) fprintf(stderr, "dw: %s g=%d c=%d\n", nd.name.c_str(), a.groups, od.c);
            const int C = od.c;
            const int nch = std::max(1, std::min(pool_->size(), C));
            const int per = (C + nch - 1) / nch;
            if (a.kh == 3 && a.kw == 3 && a.sh == 1 && a.sw == 1 && a.ph == 1 && a.pw == 1 &&
                a.dh == 1 && a.dw == 1 && kernels_->dw3x3_channel) {
                par(nch, [&](int q) {
                    const int c0 = q * per, c1 = std::min(C, c0 + per);
                    for (int c = c0; c < c1; c++)
                        kernels_->dw3x3_channel(X + (size_t)c * in.h * in.w, W + (size_t)c * 9, B[c],
                                                Y + (size_t)c * M, in.h, in.w, a.act);
                });
                return;
            }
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
            // stride 2: build even/odd column phases once, then im2col is contiguous again.
            // On Ryzen 9 9955HX (8 pinned physical cores) this beats the generic bounds-checked
            // gather on every model: 12-process ABBA medians improved by 1.064-1.134x across
            // yolo11n/s, yolo26n/s and yolov8n. The phase buffer also enables the implicit-GEMM
            // stride-2 path; with AVX-512 masked tails it covers widths 40 and 20 as well.
            // Keep YOLO_S2XP=0 as a diagnostic opt-out.
            static const bool s2_on = [] {
                const char* v = getenv("YOLO_S2XP");
                return !(v && *v && *v == '0');
            }();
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
                            if (kernels_->deinterleave_row) {
                                kernels_->deinterleave_row(row, in.w, pe, po, s2_nh);
                            } else {
                                // one pass over the half-row; the two bounds tests only matter at
                                // the two ends and cost far less than the 9x im2col they replace
                                for (int i = 0; i < s2_nh; i++) {
                                    const int ce = 2 * (i - 1), co = ce + 1;
                                    pe[i] = (ce >= 0 && ce < in.w) ? row[ce] : 0.f;
                                    po[i] = (co >= 0 && co < in.w) ? row[co] : 0.f;
                                }
                            }
                        }
                    }
                });
            }
            // Implicit GEMM: read the padded input through koff[] and never materialise A.
            // One tile is one whole output row, so no row-segment splitting is needed. Without
            // masked tails this required od.w % 16 == 0; AVX-512 kernels now cover 40- and
            // 20-wide rows too (8- and 4-lane masked tail), avoiding the scalar tail that an
            // earlier YOLO_IG experiment hit. Non-AVX-512 ISAs keep the old multiple-of-16 rule.
            static const bool ig_off = [] {
                const char* v = getenv("YOLO_IG");
                return v && *v && *v == '0';
            }();
            static const bool ig_wide = [] {
                const char* v = getenv("YOLO_IG_WIDE");
                return !(v && *v && *v == '0');
            }();
            const auto kin_ig = ig_off ? nullptr : kernels_->conv_gemm;
            const bool masked_wide = kernels_->has_masked_tail && ig_wide;
            if (use_xp && kin_ig && a.groups == 1 && ((od.w % 16) == 0 || (masked_wide && od.w >= 16))) {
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
            if (!use_xp && use_s2 && kin_ig && a.groups == 1 && ((od.w % 16) == 0 || (masked_wide && od.w >= 16))) {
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

    void do_act(Model& m, const Node& nd, int kind) {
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

    void do_add(Model& m, const Node& nd) {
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

    void do_mul(Model& m, const Node& nd) {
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

    void do_binary(Model& m, const Node& nd, int kind) {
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

    void do_copy(Model& m, const Node& nd) {
        (void)m;
        std::memcpy(act(nd.out[0]), act(nd.in[0]), sizeof(float) * (size_t)n(nd.out[0]));
    }

    // how many pieces a flat element range should be cut into: one per thread, but never so
    // small that the per-piece memcpy call dominates
    int copy_chunks(int64_t elems) const {
        const int64_t per = 64 * 1024;  // 256 KB of floats
        const int64_t hard = std::max<int64_t>(1, (elems + per - 1) / per);
        return (int)std::min<int64_t>(pool_->size(), hard);
    }

    // Concat and Split are just a few large strided copies; splitting them by *element* range
    // (not by run - there are only one or two runs) is what makes them use the whole machine.
    // They used to run on the calling thread alone, which is why they got *slower* when the
    // pool grew: 1.8 ms of every yolov8n frame sat in a single-threaded memcpy.
    void do_copy_runs(Model& m, const std::vector<CopyRun>& runs) {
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

    void do_concat(Model& m, const Node& nd) { do_copy_runs(m, concat_runs(m, nd)); }

    void do_split(Model& m, const Node& nd) { do_copy_runs(m, split_runs(m, nd)); }

    void do_upsample(Model& m, const Node& nd) {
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
    void do_maxpool(Model& m, const Node& nd) {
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
    void do_transpose(Model& m, const Node& nd) {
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
    void do_matmul(Model& m, const Node& nd) {
        const TensorDesc da = m.D(nd.in[0]);
        const TensorDesc db = m.D(nd.in[1]);
        const float* A = act(nd.in[0]);
        const float* B = act(nd.in[1]);
        float* C = act(nd.out[0]);
        const int batch = da.n * da.c;
        const int M = da.h, K = da.w, N = db.w;
        const int64_t sa = (int64_t)M * K, sb = (int64_t)K * N, sc = (int64_t)M * N;
        if (kernels_->matmul_rows) {
            // 8x32 AVX-512 row tile; each chunk owns a contiguous range of row blocks so the
            // pool's atomic task counter is touched only a few times per MatMul.
            const int row_blocks = (M + 7) / 8;
            const int total = batch * row_blocks;
            const int nchunk = std::min(total, pool_->size());
            par(nchunk, [&](int c) {
                const int t0 = total * c / nchunk, t1 = total * (c + 1) / nchunk;
                for (int t = t0; t < t1; t++) {
                    const int b = t / row_blocks;
                    const int i0 = (t % row_blocks) * 8;
                    const int i1 = std::min(M, i0 + 8);
                    kernels_->matmul_rows(A + (int64_t)b * sa, B + (int64_t)b * sb, C + (int64_t)b * sc, M, K, N,
                                          i0, i1);
                }
            });
            return;
        }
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
    void do_softmax(Model& m, const Node& nd) {
        const TensorDesc d = m.D(nd.out[0]);
        const float* x = act(nd.in[0]);
        float* y = act(nd.out[0]);
        const int64_t outer = (int64_t)d.n * d.c * d.h;
        const int W = d.w;
        // Attention runs hundreds of independent rows; keep the exact scalar exp/sum order
        // (so the reference output stays bitwise unchanged) but distribute whole rows across
        // the pool. Reading x directly also removes the old full-tensor memcpy into y.
        const int chunks = (int)std::min<int64_t>(pool_->size(), std::max<int64_t>(1, outer));
        par(chunks, [&](int c) {
            const int64_t i0 = outer * c / chunks;
            const int64_t i1 = outer * (c + 1) / chunks;
            for (int64_t i = i0; i < i1; i++) {
                const float* src = x + i * W;
                float* dst = y + i * W;
                float mx = -INFINITY;
                for (int j = 0; j < W; j++) mx = std::max(mx, src[j]);
                float sum = 0;
                for (int j = 0; j < W; j++) {
                    const float e = std::exp(src[j] - mx);
                    dst[j] = e;
                    sum += e;
                }
                const float inv = 1.f / sum;
                for (int j = 0; j < W; j++) dst[j] *= inv;
            }
        });
    }

    Model* model_ = nullptr;
    // kernels_ must precede pool_ so an unsupported CPU target throws before workers start.
    const CpuKernels* kernels_ = nullptr;
    std::unique_ptr<Pool> pool_;
    std::string name_ = "cpu";
    std::string cpu_mask_;
    std::vector<std::vector<float>> act_;  // per-tensor activations, owned by this backend
    std::vector<float> col_;
    std::vector<float> xp_;   // padded input rows (im2col without bounds checks)
    std::vector<int> koff_;   // implicit-GEMM offset table (per layer)

    bool xp_valid = false;
    bool wino_on_ = false;
    std::map<int, std::vector<float>> wu_;  // weight tensor id -> transformed U (16 planes)
    std::vector<float> wv_, wm_, wzero_;    // Winograd scratch: V tiles, M planes, zero bias
    std::vector<Timing> timings_;
};

std::unique_ptr<Backend> make_cpu_backend(int threads, int cpu_target) {
    return std::make_unique<CpuBackend>(threads, cpu_target);
}

const char* op_name(Op op) {
    switch (op) {
        case Op::Conv: return "Conv";
        case Op::Silu: return "Silu";
        case Op::Add: return "Add";
        case Op::Concat: return "Concat";
        case Op::Split: return "Split";
        case Op::MaxPool: return "MaxPool";
        case Op::Upsample: return "Upsample";
        case Op::Transpose: return "Transpose";
        case Op::MatMul: return "MatMul";
        case Op::Softmax: return "Softmax";
        case Op::Reshape: return "Reshape";
        case Op::Sigmoid: return "Sigmoid";
        case Op::Mul: return "Mul";
        case Op::Sub: return "Sub";
        case Op::Div: return "Div";
        case Op::Identity: return "Identity";
    }
    return "?";
}

}  // namespace yolo
