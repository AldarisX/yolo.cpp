// backend_cpu.cpp - CPU backend: im2col + blocked outer-product GEMM, persistent thread pool
#include "yolo/backend.h"
#include "backends/cpu/cpu_kernels.h"
#include "graph/layout.h"
#include "graph/optimize.h"
#include "core/base.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64__)
#include <arm_neon.h>
#define YOLO_CPU_NEON 1
#else
#define YOLO_CPU_NEON 0
#endif

namespace yolo {

// ---------------------------------------------------------------- thread pool
// Every worker joins every job and increments `done_` exactly once; the caller
// waits for done_ == n_ so no worker can still be inside the job when it returns.
// Workers spin briefly before parking: one inference issues ~100 jobs, so the
// park/unpark round trip through the scheduler used to cost more than the job
// dispatch itself (it was worth several ms per frame at 16 threads).
#if defined(_MSC_VER)
#include <intrin.h>
#if defined(_M_ARM64)
#define CPU_PAUSE() __yield()
#else
#define CPU_PAUSE() _mm_pause()
#endif
#elif defined(__aarch64__) || defined(__arm64__)
#define CPU_PAUSE() __asm__ volatile("yield" ::: "memory")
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
template <typename T>
static void transpose_generic_fallback(const T* x, T* y, const int64_t dims[4], const int64_t odim[4],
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

// Element storage traits: fp32 stores float directly, fp16 stores IEEE binary16 in uint16_t and
// converts around the fp32 compute. Every node's input/output is therefore rounded to fp16.
template <typename T>
struct CpuElem;
template <>
struct CpuElem<float> {
    static inline float read(float v) { return v; }
    static inline float write(float v) { return v; }
};
template <>
struct CpuElem<uint16_t> {
    static inline float read(uint16_t v) { return fp16_to_fp32(v); }
    static inline uint16_t write(float v) { return fp32_to_fp16(v); }
};

#if YOLO_CPU_NEON
namespace {

static inline float32x4_t neon_exp128(float32x4_t x) {
    const float32x4_t ln2 = vdupq_n_f32(0.6931471805599453f);
    x = vmaxq_f32(vdupq_n_f32(-87.f), vminq_f32(vdupq_n_f32(88.f), x));
    const int32x4_t ni = vcvtnq_s32_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    const float32x4_t n = vcvtq_f32_s32(ni);
    const float32x4_t z = vsubq_f32(x, vmulq_f32(n, ln2));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, z);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, z);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, z);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, z);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, z);
    const float32x4_t zz = vmulq_f32(z, z);
    p = vaddq_f32(vfmaq_f32(z, p, zz), vdupq_n_f32(1.f));
    const int32x4_t ei = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ei));
}

static inline float32x4_t neon_silu128(float32x4_t v) {
    const float32x4_t e = neon_exp128(vnegq_f32(v));
    const float32x4_t d = vaddq_f32(vdupq_n_f32(1.f), e);
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vsubq_f32(vdupq_n_f32(2.f), vmulq_f32(d, r)));
    r = vmulq_f32(r, vsubq_f32(vdupq_n_f32(2.f), vmulq_f32(d, r)));
    return vmulq_f32(v, r);
}

static inline float32x4_t neon_sigmoid128(float32x4_t v) {
    const float32x4_t e = neon_exp128(vnegq_f32(v));
    const float32x4_t d = vaddq_f32(vdupq_n_f32(1.f), e);
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vsubq_f32(vdupq_n_f32(2.f), vmulq_f32(d, r)));
    r = vmulq_f32(r, vsubq_f32(vdupq_n_f32(2.f), vmulq_f32(d, r)));
    return r;
}

static inline float32x4_t neon_ld_h4(const uint16_t* p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}
static inline void neon_st_h4(uint16_t* p, float32x4_t v) {
    vst1_u16(p, vreinterpret_u16_f16(vcvt_f16_f32(v)));
}
static inline float16x8_t neon_ld_h8(const uint16_t* p) { return vreinterpretq_f16_u16(vld1q_u16(p)); }
static inline void neon_st_h8(uint16_t* p, float16x8_t v) { vst1q_u16(p, vreinterpretq_u16_f16(v)); }

}  // namespace
#endif

template <typename T>
static const CpuKernelsT<T>& select_cpu_kernels(int cpu_target) {
    if constexpr (std::is_same_v<T, float>) return cpu_select_kernels(cpu_target);
    else return cpu_select_kernels16(cpu_target);
}

// C[oc][m] += W[oc][k] * A[k][m], blocked to keep the C tile in L1.
// A is the im2col matrix in [K][M] layout, W is [OC][K] (natural conv layout).
template <typename T>
class CpuBackendT : public Backend {
public:
    using E = CpuElem<T>;
    explicit CpuBackendT(int threads, int cpu_target)
        : kernels_(&select_cpu_kernels<T>(cpu_target)),
          pool_(std::make_unique<Pool>(threads > 0 ? threads : (int)std::thread::hardware_concurrency())) {}

    const char* name() const override { return name_.c_str(); }

    void prepare(Model& m) override {
        model_ = &m;
        hints_ = plan_concat_sink(m, m.layer_out);
        constexpr bool half_storage = std::is_same_v<T, uint16_t>;
        name_ = std::string("cpu (") + kernels_->name + ", " + cpu_isa_report() + ", " +
                (half_storage ? (kernels_->f16_acc ? "fp16 storage, f16 acc" : "fp16 storage, f32 acc") : "fp32") + ")";
        if (getenv("YOLO_INFO"))
            fprintf(stderr, "cpu isa: %s -> kernels: %s (precision: %s%s)\n", cpu_isa_report().c_str(), kernels_->name,
                    half_storage ? "fp16 storage, " : "fp32",
                    half_storage ? (kernels_->f16_acc ? "f16 acc" : "f32 acc") : "");
        // Activations belong to the backend, not to Model: the IR is shared read-only state,
        // and two CPU backends in one process (e.g. --compare) must not clobber each other.
        act_.assign(m.tensors.size(), {});
        w_.assign(m.tensors.size(), {});
        for (size_t i = 0; i < m.tensors.size(); i++) {
            const Tensor& t = m.tensors[i];
            if (t.kind == TensorKind::Weight || t.kind == TensorKind::Bias) {
                if constexpr (half_storage) {
                    w_[i].resize(t.host.size());
                    for (size_t k = 0; k < t.host.size(); k++) w_[i][k] = fp32_to_fp16(t.host[k]);
                }
                continue;
            }
            act_[i].assign((size_t)t.desc.elems(), T{});
        }
        if (kernels_->w_packed) {
            wp_.assign(m.tensors.size(), {});
            for (const auto& nd : m.g.nodes) {
                if (nd.op != Op::Conv) continue;
                const int wtid = nd.in[1];
                if (!wp_[(size_t)wtid].empty()) continue;
                const TensorDesc& wd = m.T(wtid).desc;
                if constexpr (half_storage) {
                    auto packed = pack_conv_weights_f16(w_[(size_t)wtid].data(), wd.c, wd.h * wd.w, nd.conv.groups);
                    wp_[(size_t)wtid].assign(packed.begin(), packed.end());
                } else {
                    auto packed = pack_conv_weights_f32(m.T(wtid).host.data(), wd.c, wd.h * wd.w, nd.conv.groups);
                    wp_[(size_t)wtid].assign(packed.begin(), packed.end());
                }
            }
        }
        col_.assign(max_col_elems(m) + 64, T{});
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
            xp_ = std::vector<T>(std::min<size_t>(need, (size_t)192 << 20), T{});
            xp_valid = need > 0 && need <= ((size_t)192 << 20);
            if (getenv("YOLO_INFO"))
                fprintf(stderr, "padded input: %.1f MB%s\n", (double)xp_.size() * sizeof(T) / 1048576.0,
                        xp_valid ? "" : " (too large, im2col stays scalar)");
            const char* wv = getenv("YOLO_WINO");
            const bool wino_kernels = kernels_->wino_in16 != nullptr && kernels_->wino_out16 != nullptr;
            wino_on_ = std::is_same_v<T, float> &&
                       ((wv && *wv) ? (std::atoi(wv) != 0) : (wino_kernels && 2.0 * conv_macs >= 180.0e9));
            if (getenv("YOLO_INFO"))
                fprintf(stderr, "winograd: %s (conv %.1f GFLOP)\n", wino_on_ ? "on" : "off",
                        2.0 * conv_macs / 1e9);
        }
        prepare_winograd6(m);
        if constexpr (std::is_same_v<T, float>) prepare_winograd(m);
    }

    // ---- Winograd F(6x6,3x3) ---------------------------------------------
    // ncnn's ARM Winograd choice for 3x3 stride-1 layers with small channel counts.  F(6,3)
    // needs 64 pointwise products for 36 outputs (vs 9*36 = 324 for direct convolution), a
    // 5.06x multiply reduction.  The transform constants and the input/output identities are
    // taken from ncnn's convolution_3x3_winograd_fp16s.h (Bifrost/Cortex-A55 friendly scaling):
    //   V = B^T d B,  U = G g G^T,  Y = A^T (U . V) A
    // and are shared by the fp32 and fp16-storage paths; the pointwise GEMM uses the same
    // packed kernel as the direct path.
    static inline void wino6_input1d(const float r[8], float o[8]) {
        const float r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
        const float r4 = r[4], r5 = r[5], r6 = r[6], r7 = r[7];
        o[0] = r0 - 5.25f * r2 + 5.25f * r4 - r6;
        o[1] = r1 + r2 - 4.25f * r3 - 4.25f * r4 + r5 + r6;
        o[2] = -r1 + r2 + 4.25f * r3 - 4.25f * r4 - r5 + r6;
        o[3] = 0.5f * r1 + 0.25f * r2 - 2.5f * r3 - 1.25f * r4 + 2.f * r5 + r6;
        o[4] = -0.5f * r1 + 0.25f * r2 + 2.5f * r3 - 1.25f * r4 - 2.f * r5 + r6;
        o[5] = 2.f * r1 + 4.f * r2 - 2.5f * r3 - 5.f * r4 + 0.5f * r5 + r6;
        o[6] = -2.f * r1 + 4.f * r2 + 2.5f * r3 - 5.f * r4 - 0.5f * r5 + r6;
        o[7] = -r1 + 5.25f * r3 - 5.25f * r5 + r7;
    }

    static inline void wino6_output1d(const float m[8], float o[6]) {
        const float m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
        const float m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7];
        const float s1 = m1 + m2, d1 = m1 - m2;
        const float s2 = m3 + m4, d2 = m3 - m4;
        const float s3 = m5 + m6, d3 = m5 - m6;
        o[0] = m0 + s1 + s2 + 32.f * s3;
        o[1] = d1 + 2.f * d2 + 16.f * d3;
        o[2] = s1 + 4.f * s2 + 8.f * s3;
        o[3] = d1 + 8.f * d2 + 4.f * d3;
        o[4] = s1 + 16.f * s2 + 2.f * s3;
        o[5] = m7 + d1 + 32.f * d2 + d3;
    }

#if YOLO_CPU_NEON
    // Four tiles per vector.  The transform is arithmetic-only and lane-independent, so it maps
    // directly to NEON once the 8x8 windows have been gathered into [row][col][tile] order.
    static inline void wino6_input1d4(const float32x4_t r[8], float32x4_t o[8]) {
        const float32x4_t r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
        const float32x4_t r4 = r[4], r5 = r[5], r6 = r[6], r7 = r[7];
        const float32x4_t t12a = vaddq_f32(vsubq_f32(r2, vmulq_n_f32(r4, 4.25f)), r6);
        const float32x4_t t12b = vaddq_f32(vsubq_f32(r1, vmulq_n_f32(r3, 4.25f)), r5);
        const float32x4_t t34a = vaddq_f32(vsubq_f32(r6, vmulq_n_f32(r4, 1.25f)), vmulq_n_f32(r2, 0.25f));
        const float32x4_t t34b = vaddq_f32(vsubq_f32(vmulq_n_f32(r1, 0.5f), vmulq_n_f32(r3, 2.5f)),
                                           vmulq_n_f32(r5, 2.f));
        const float32x4_t t56a = vaddq_f32(vsubq_f32(vmulq_n_f32(r2, 4.f), vmulq_n_f32(r4, 5.f)), r6);
        const float32x4_t t56b = vaddq_f32(vsubq_f32(vmulq_n_f32(r1, 2.f), vmulq_n_f32(r3, 2.5f)),
                                           vmulq_n_f32(r5, 0.5f));
        o[0] = vaddq_f32(vsubq_f32(r0, r6), vmulq_n_f32(vsubq_f32(r4, r2), 5.25f));
        o[1] = vaddq_f32(t12a, t12b);
        o[2] = vsubq_f32(t12a, t12b);
        o[3] = vaddq_f32(t34a, t34b);
        o[4] = vsubq_f32(t34a, t34b);
        o[5] = vaddq_f32(t56a, t56b);
        o[6] = vsubq_f32(t56a, t56b);
        o[7] = vaddq_f32(vsubq_f32(r7, r1), vmulq_n_f32(vsubq_f32(r3, r5), 5.25f));
    }

    static inline void wino6_output1d4(const float32x4_t m[8], float32x4_t o[6]) {
        const float32x4_t m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
        const float32x4_t m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7];
        const float32x4_t s1 = vaddq_f32(m1, m2), d1 = vsubq_f32(m1, m2);
        const float32x4_t s2 = vaddq_f32(m3, m4), d2 = vsubq_f32(m3, m4);
        const float32x4_t s3 = vaddq_f32(m5, m6), d3 = vsubq_f32(m5, m6);
        o[0] = vaddq_f32(vaddq_f32(vaddq_f32(m0, s1), s2), vmulq_n_f32(s3, 32.f));
        o[1] = vaddq_f32(vaddq_f32(d1, vmulq_n_f32(d2, 2.f)), vmulq_n_f32(d3, 16.f));
        o[2] = vaddq_f32(vaddq_f32(s1, vmulq_n_f32(s2, 4.f)), vmulq_n_f32(s3, 8.f));
        o[3] = vaddq_f32(vaddq_f32(d1, vmulq_n_f32(d2, 8.f)), vmulq_n_f32(d3, 4.f));
        o[4] = vaddq_f32(vaddq_f32(s1, vmulq_n_f32(s2, 16.f)), vmulq_n_f32(s3, 2.f));
        o[5] = vaddq_f32(vaddq_f32(vaddq_f32(m7, d1), vmulq_n_f32(d2, 32.f)), d3);
    }

    // fp16 path: eight tiles per half8 vector, keeping the transform in fp16 arithmetic like
    // ncnn's conv3x3s1_winograd63_*_fp16sa kernels.  Only the final bias/SiLU epilogue runs in
    // fp32 so it matches the direct fp16 paths.
    static inline float16x8_t wino6_mulh(float16x8_t v, float c) {
        return vmulq_f16(v, vdupq_n_f16((__fp16)c));
    }

    static inline void wino6_input1d8h(const float16x8_t r[8], float16x8_t o[8]) {
        const float16x8_t r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
        const float16x8_t r4 = r[4], r5 = r[5], r6 = r[6], r7 = r[7];
        const float16x8_t t12a = vaddq_f16(vsubq_f16(r2, wino6_mulh(r4, 4.25f)), r6);
        const float16x8_t t12b = vaddq_f16(vsubq_f16(r1, wino6_mulh(r3, 4.25f)), r5);
        const float16x8_t t34a = vaddq_f16(vsubq_f16(r6, wino6_mulh(r4, 1.25f)), wino6_mulh(r2, 0.25f));
        const float16x8_t t34b = vaddq_f16(vsubq_f16(wino6_mulh(r1, 0.5f), wino6_mulh(r3, 2.5f)),
                                           wino6_mulh(r5, 2.f));
        const float16x8_t t56a = vaddq_f16(vsubq_f16(wino6_mulh(r2, 4.f), wino6_mulh(r4, 5.f)), r6);
        const float16x8_t t56b = vaddq_f16(vsubq_f16(wino6_mulh(r1, 2.f), wino6_mulh(r3, 2.5f)),
                                           wino6_mulh(r5, 0.5f));
        o[0] = vaddq_f16(vsubq_f16(r0, r6), wino6_mulh(vsubq_f16(r4, r2), 5.25f));
        o[1] = vaddq_f16(t12a, t12b);
        o[2] = vsubq_f16(t12a, t12b);
        o[3] = vaddq_f16(t34a, t34b);
        o[4] = vsubq_f16(t34a, t34b);
        o[5] = vaddq_f16(t56a, t56b);
        o[6] = vsubq_f16(t56a, t56b);
        o[7] = vaddq_f16(vsubq_f16(r7, r1), wino6_mulh(vsubq_f16(r3, r5), 5.25f));
    }

    static inline void wino6_output1d8h(const float16x8_t m[8], float16x8_t o[6]) {
        const float16x8_t m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
        const float16x8_t m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7];
        const float16x8_t s1 = vaddq_f16(m1, m2), d1 = vsubq_f16(m1, m2);
        const float16x8_t s2 = vaddq_f16(m3, m4), d2 = vsubq_f16(m3, m4);
        const float16x8_t s3 = vaddq_f16(m5, m6), d3 = vsubq_f16(m5, m6);
        o[0] = vaddq_f16(vaddq_f16(vaddq_f16(m0, s1), s2), wino6_mulh(s3, 32.f));
        o[1] = vaddq_f16(vaddq_f16(d1, wino6_mulh(d2, 2.f)), wino6_mulh(d3, 16.f));
        o[2] = vaddq_f16(vaddq_f16(s1, wino6_mulh(s2, 4.f)), wino6_mulh(s3, 8.f));
        o[3] = vaddq_f16(vaddq_f16(d1, wino6_mulh(d2, 8.f)), wino6_mulh(d3, 4.f));
        o[4] = vaddq_f16(vaddq_f16(s1, wino6_mulh(s2, 16.f)), wino6_mulh(s3, 2.f));
        o[5] = vaddq_f16(vaddq_f16(vaddq_f16(m7, d1), wino6_mulh(d2, 32.f)), d3);
    }
#endif

    static inline void wino6_weight1d(const float r[3], float o[8]) {
        const float r0 = r[0], r1 = r[1], r2 = r[2];
        const float k0 = 2.f / 9.f, k1 = 1.f / 45.f, k2 = 2.f / 45.f;
        const float k3 = 1.f / 90.f, k4 = 1.f / 180.f;
        o[0] = r0;
        o[1] = -(r0 + r1 + r2) * k0;
        o[2] = (-r0 + r1 - r2) * k0;
        o[3] = r0 * k3 + r1 * k1 + r2 * k2;
        o[4] = r0 * k3 - r1 * k1 + r2 * k2;
        o[5] = r0 * k1 + r1 * k3 + r2 * k4;
        o[6] = r0 * k1 - r1 * k3 + r2 * k4;
        o[7] = r2;
    }

    bool wino6_ok(const ConvAttrs& a, const TensorDesc& in, const TensorDesc& od) {
        if (!wino6_on_) return false;
        if (a.kh != 3 || a.kw != 3 || a.sh != 1 || a.sw != 1 || a.dh != 1 || a.dw != 1) return false;
        if (a.groups != 1 || in.n != 1) return false;
        if (od.h < 6 || od.w < 6) return false;
        if (in.c < wino6_min_ch_ || od.c < wino6_min_ch_) return false;
        const int th = (od.h + 5) / 6, tw = (od.w + 5) / 6;
        if (th * tw < wino6_min_tiles_) return false;
        // ncnn picks F(6,3) for <=128 channels and F(4,3) above that; keeping this limit also
        // bounds the fp16 transform error growth and the transformed-weight footprint.
        if (wino6_maxc_ > 0 && (in.c > wino6_maxc_ || od.c > wino6_maxc_)) return false;
        return true;
    }

    void prepare_winograd6(Model& m) {
        w6u_.clear();
        w6v_.clear();
        w6m_.clear();
        w6zero_.clear();
        wino6_on_ = false;
        const char* ev = getenv("YOLO_WINO6");
        bool enabled = false;
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64__)
        enabled = true;
#endif
        if (ev && *ev) enabled = std::atoi(ev) != 0;
        if (!enabled) return;
        const char* mc = getenv("YOLO_WINO6_MAXC");
        wino6_maxc_ = (mc && *mc) ? std::atoi(mc) : (std::is_same_v<T, uint16_t> ? 128 : 256);
        const char* mch = getenv("YOLO_WINO6_MIN_CH");
        wino6_min_ch_ = (mch && *mch) ? std::atoi(mch) : (std::is_same_v<T, uint16_t> ? 32 : 16);
        const char* mt = getenv("YOLO_WINO6_MIN_TILES");
        // On AArch64 the direct fp16 GEMM is already efficient; F(6,3) only pays off for the
        // high-resolution 80x80 3x3 layers.  The fp32 GEMM has more headroom, so it can use
        // Winograd from the 40x40/20x20 layers as well.
        wino6_min_tiles_ = (mt && *mt) ? std::atoi(mt) : (std::is_same_v<T, uint16_t> ? 100 : 4);
        wino6_on_ = true;
        size_t max_v = 0, max_m = 0, max_oc = 0;
        int ncand = 0;
        for (auto& nd : m.g.nodes) {
            if (nd.op != Op::Conv) continue;
            const TensorDesc& in = m.D(nd.in[0]);
            const TensorDesc& od = m.D(nd.out[0]);
            if (!wino6_ok(nd.conv, in, od)) continue;
            const int th = (od.h + 5) / 6, tw = (od.w + 5) / 6;
            const int ntiles = th * tw;
            if (ntiles < 4) continue;
            const int oc = od.c, ic = in.c;
            const size_t planes = 64;
            const bool packed = kernels_->w_packed;
            const int kblock = std::is_same_v<T, uint16_t> ? 8 : 4;
            const size_t oc_pad = packed ? (size_t)((oc + kblock - 1) / kblock) * kblock : (size_t)oc;
            auto& u = w6u_[nd.in[1]];
            if (u.empty()) {
                const float* w = m.T(nd.in[1]).host.data();
                u.assign(planes * oc_pad * (size_t)ic, T{});
                // Transform directly into the final (possibly oc-blocked) layout; a separate
                // temporary and a second packing pass used to make this both slower and more
                // memory-hungry on large models.
                par(oc, [&](int o) {
                    for (int i = 0; i < ic; i++) {
                        const float* g = w + ((size_t)o * ic + i) * 9;
                        float t[8][3], z[8];
                        for (int c = 0; c < 3; c++) {
                            const float r[3] = {g[c], g[3 + c], g[6 + c]};
                            wino6_weight1d(r, z);
                            for (int p = 0; p < 8; p++) t[p][c] = z[p];
                        }
                        for (int p = 0; p < 8; p++) {
                            wino6_weight1d(t[p], z);
                            for (int q = 0; q < 8; q++) {
                                const size_t pp = (size_t)(p * 8 + q);
                                T* dst = u.data() + pp * oc_pad * (size_t)ic;
                                const size_t idx = packed
                                                       ? ((size_t)(o / kblock) * (size_t)ic * kblock +
                                                          (size_t)i * kblock + (size_t)(o % kblock))
                                                       : ((size_t)o * ic + (size_t)i);
                                dst[idx] = E::write(z[q]);
                            }
                        }
                    }
                });
            }
            max_v = std::max(max_v, planes * (size_t)ic * 64);
            max_m = std::max(max_m, planes * (size_t)oc * 64);
            max_oc = std::max(max_oc, (size_t)oc);
            ncand++;
        }
        if (ncand == 0) {
            wino6_on_ = false;
            return;
        }
        w6v_.assign(max_v, T{});
        w6m_.assign(max_m, T{});
        w6zero_.assign(max_oc, T{});
        if (getenv("YOLO_INFO"))
            fprintf(stderr, "winograd6: %d eligible convs, scratch %.1f MB\n", ncand,
                    (double)(max_v + max_m) * sizeof(T) / 1048576.0);
    }

    void do_conv_winograd6(Model& m, const Node& nd, const TensorDesc& in, const TensorDesc& od) {
        const ConvAttrs a = nd.conv;
        const T* X = act(nd.in[0]);
        const T* B = weight(nd.in[2]);
        const T* U = w6u_.at(nd.in[1]).data();
        const WriteTarget wt = conv_write_target(m, nd, hints_);
        T* Y = act(wt.tid) + wt.elem_off;
        const int IC = in.c, OC = od.c;
        const int th = (od.h + 5) / 6, tw = (od.w + 5) / 6;
        const int ntiles = th * tw;
        const int NB = (ntiles + 63) / 64;
        const int kblock = std::is_same_v<T, uint16_t> ? 8 : 4;
        const size_t oc_pad = kernels_->w_packed ? (size_t)((OC + kblock - 1) / kblock) * kblock : (size_t)OC;
        const size_t wplane = oc_pad * (size_t)IC;
        const size_t vplane = (size_t)IC * 64;
        const size_t mplane = (size_t)OC * 64;
        T* V = w6v_.data();
        T* M = w6m_.data();
        for (int b = 0; b < NB; b++) {
            const int t0 = b * 64;
            const int mtiles = std::min(64, ntiles - t0);
            int tya[64], txa[64];
            for (int j = 0; j < mtiles; j++) {
                const int t = t0 + j;
                const int ty = t / tw;
                tya[j] = ty;
                txa[j] = t - ty * tw;
            }
            // phase 1: input transform, parallel over input channels
#if YOLO_CPU_NEON
            auto load4 = [](const T* p) -> float32x4_t {
                if constexpr (std::is_same_v<T, float>) {
                    return vld1q_f32(p);
                } else {
                    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
                }
            };
            auto store4 = [](T* p, float32x4_t v) {
                if constexpr (std::is_same_v<T, float>) {
                    vst1q_f32(p, v);
                } else {
                    vst1_u16(p, vreinterpret_u16_f16(vcvt_f16_f32(v)));
                }
            };
            if constexpr (std::is_same_v<T, uint16_t>) {
                par(IC, [&](int ic) {
                    const T* src = X + (size_t)ic * in.h * in.w;
                    for (int j0 = 0; j0 < mtiles; j0 += 8) {
                        const int n = std::min(8, mtiles - j0);
                        uint16_t g[8][8][8];
                        for (int l = 0; l < 8; l++) {
                            if (l >= n) {
                                for (int r = 0; r < 8; r++)
                                    for (int c = 0; c < 8; c++) g[r][c][l] = 0;
                                continue;
                            }
                            const int j = j0 + l;
                            const int iy0 = tya[j] * 6 - a.ph, ix0 = txa[j] * 6 - a.pw;
                            if (iy0 >= 0 && iy0 + 7 < in.h && ix0 >= 0 && ix0 + 7 < in.w) {
                                for (int r = 0; r < 8; r++) {
                                    const T* row = src + (size_t)(iy0 + r) * in.w + ix0;
                                    for (int c = 0; c < 8; c++) g[r][c][l] = row[c];
                                }
                            } else {
                                for (int r = 0; r < 8; r++) {
                                    const int iy = iy0 + r;
                                    const bool rok = (iy >= 0 && iy < in.h);
                                    const T* row = rok ? src + (size_t)iy * in.w : nullptr;
                                    for (int c = 0; c < 8; c++) {
                                        const int ix = ix0 + c;
                                        g[r][c][l] = (rok && ix >= 0 && ix < in.w) ? row[ix] : (uint16_t)0;
                                    }
                                }
                            }
                        }
                        float16x8_t d[8][8], tmp[8][8], z[8];
                        for (int r = 0; r < 8; r++)
                            for (int c = 0; c < 8; c++) d[r][c] = vreinterpretq_f16_u16(vld1q_u16(g[r][c]));
                        for (int c = 0; c < 8; c++) {
                            float16x8_t col[8], out[8];
                            for (int r = 0; r < 8; r++) col[r] = d[r][c];
                            wino6_input1d8h(col, out);
                            for (int r = 0; r < 8; r++) tmp[r][c] = out[r];
                        }
                        for (int p = 0; p < 8; p++) {
                            wino6_input1d8h(tmp[p], z);
                            for (int q = 0; q < 8; q++) {
                                T* dst = V + (size_t)(p * 8 + q) * vplane + (size_t)ic * 64 + j0;
                                vst1q_u16(dst, vreinterpretq_u16_f16(z[q]));
                            }
                        }
                    }
                });
            } else {
            par(IC, [&](int ic) {
                const T* src = X + (size_t)ic * in.h * in.w;
                for (int j0 = 0; j0 < mtiles; j0 += 4) {
                    const int n = std::min(4, mtiles - j0);
                    float g[8][8][4];
                    for (int l = 0; l < 4; l++) {
                        if (l >= n) {
                            for (int r = 0; r < 8; r++)
                                for (int c = 0; c < 8; c++) g[r][c][l] = 0.f;
                            continue;
                        }
                        const int j = j0 + l;
                        const int iy0 = tya[j] * 6 - a.ph, ix0 = txa[j] * 6 - a.pw;
                        if (iy0 >= 0 && iy0 + 7 < in.h && ix0 >= 0 && ix0 + 7 < in.w) {
                            for (int r = 0; r < 8; r++) {
                                const T* row = src + (size_t)(iy0 + r) * in.w + ix0;
                                for (int c = 0; c < 8; c++) g[r][c][l] = E::read(row[c]);
                            }
                        } else {
                            for (int r = 0; r < 8; r++) {
                                const int iy = iy0 + r;
                                const bool rok = (iy >= 0 && iy < in.h);
                                const T* row = rok ? src + (size_t)iy * in.w : nullptr;
                                for (int c = 0; c < 8; c++) {
                                    const int ix = ix0 + c;
                                    g[r][c][l] = (rok && ix >= 0 && ix < in.w) ? E::read(row[ix]) : 0.f;
                                }
                            }
                        }
                    }
                    float32x4_t d[8][8], tmp[8][8], z[8];
                    for (int r = 0; r < 8; r++)
                        for (int c = 0; c < 8; c++) d[r][c] = vld1q_f32(g[r][c]);
                    for (int c = 0; c < 8; c++) {
                        float32x4_t col[8], out[8];
                        for (int r = 0; r < 8; r++) col[r] = d[r][c];
                        wino6_input1d4(col, out);
                        for (int r = 0; r < 8; r++) tmp[r][c] = out[r];
                    }
                    for (int p = 0; p < 8; p++) {
                        wino6_input1d4(tmp[p], z);
                        for (int q = 0; q < 8; q++) {
                            T* dst = V + (size_t)(p * 8 + q) * vplane + (size_t)ic * 64 + j0;
                            store4(dst, z[q]);
                        }
                    }
                }
            });
            }
#else
            par(IC, [&](int ic) {
                const T* src = X + (size_t)ic * in.h * in.w;
                for (int j = 0; j < mtiles; j++) {
                    const int t = t0 + j;
                    const int ty = t / tw, tx = t - ty * tw;
                    const int iy0 = ty * 6 - a.ph, ix0 = tx * 6 - a.pw;
                    float d[8][8], tmp[8][8], v[8][8];
                    for (int r = 0; r < 8; r++) {
                        const int iy = iy0 + r;
                        const bool rok = (iy >= 0 && iy < in.h);
                        const T* row = src + (size_t)iy * in.w;
                        for (int c = 0; c < 8; c++) {
                            const int ix = ix0 + c;
                            d[r][c] = (rok && ix >= 0 && ix < in.w) ? E::read(row[ix]) : 0.f;
                        }
                    }
                    for (int c = 0; c < 8; c++) {
                        float col[8], z[8];
                        for (int r = 0; r < 8; r++) col[r] = d[r][c];
                        wino6_input1d(col, z);
                        for (int r = 0; r < 8; r++) tmp[r][c] = z[r];
                    }
                    for (int r = 0; r < 8; r++) {
                        wino6_input1d(tmp[r], v[r]);
                    }
                    for (int p = 0; p < 64; p++)
                        V[p * vplane + (size_t)ic * 64 + j] = E::write(v[p / 8][p % 8]);
                }
            });
#endif
            // phase 2: 64 pointwise GEMMs
            par(64, [&](int p) {
                kernels_->gemm(U + (size_t)p * wplane, V + (size_t)p * vplane, M + (size_t)p * mplane, OC, 64,
                               IC, w6zero_.data(), 0, mtiles, 0, 64);
            });
            // phase 3: inverse transform, bias and activation
#if YOLO_CPU_NEON
            if constexpr (std::is_same_v<T, uint16_t>) {
                par(OC, [&](int oc) {
                    const float bc = E::read(B[oc]);
                    T* dst = Y + (size_t)oc * od.h * od.w;
                    const float32x4_t vb = vdupq_n_f32(bc);
                    for (int j0 = 0; j0 < mtiles; j0 += 8) {
                        const int n = std::min(8, mtiles - j0);
                        float16x8_t mm[8][8], tmp[6][8], yy[6][6];
                        for (int p = 0; p < 64; p++) {
                            const T* mp = M + (size_t)p * mplane + (size_t)oc * 64 + j0;
                            mm[p / 8][p % 8] = vreinterpretq_f16_u16(vld1q_u16(mp));
                        }
                        for (int c = 0; c < 8; c++) {
                            float16x8_t col[8], z[6];
                            for (int r = 0; r < 8; r++) col[r] = mm[r][c];
                            wino6_output1d8h(col, z);
                            for (int r = 0; r < 6; r++) tmp[r][c] = z[r];
                        }
                        for (int r = 0; r < 6; r++) wino6_output1d8h(tmp[r], yy[r]);
                        uint16_t out[6][6][8];
                        for (int ry = 0; ry < 6; ry++) {
                            for (int rx = 0; rx < 6; rx++) {
                                float32x4_t lo = vaddq_f32(vcvt_f32_f16(vget_low_f16(yy[ry][rx])), vb);
                                float32x4_t hi = vaddq_f32(vcvt_f32_f16(vget_high_f16(yy[ry][rx])), vb);
                                if (a.act == 1) {
                                    lo = neon_silu128(lo);
                                    hi = neon_silu128(hi);
                                }
                                vst1q_u16(out[ry][rx],
                                          vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi))));
                            }
                        }
                        for (int l = 0; l < n; l++) {
                            const int j = j0 + l;
                            const int oy0 = tya[j] * 6, ox0 = txa[j] * 6;
                            for (int ry = 0; ry < 6; ry++) {
                                const int oy = oy0 + ry;
                                if (oy >= od.h) break;
                                for (int rx = 0; rx < 6; rx++) {
                                    const int ox = ox0 + rx;
                                    if (ox >= od.w) break;
                                    dst[(size_t)oy * od.w + ox] = out[ry][rx][l];
                                }
                            }
                        }
                    }
                });
            } else {
            par(OC, [&](int oc) {
                const float bc = E::read(B[oc]);
                T* dst = Y + (size_t)oc * od.h * od.w;
                const float32x4_t vb = vdupq_n_f32(bc);
                for (int j0 = 0; j0 < mtiles; j0 += 4) {
                    const int n = std::min(4, mtiles - j0);
                    float32x4_t mm[8][8], tmp[6][8], yy[6][6];
                    for (int p = 0; p < 64; p++) {
                        const T* mp = M + (size_t)p * mplane + (size_t)oc * 64 + j0;
                        mm[p / 8][p % 8] = load4(mp);
                    }
                    for (int c = 0; c < 8; c++) {
                        float32x4_t col[8], z[6];
                        for (int r = 0; r < 8; r++) col[r] = mm[r][c];
                        wino6_output1d4(col, z);
                        for (int r = 0; r < 6; r++) tmp[r][c] = z[r];
                    }
                    for (int r = 0; r < 6; r++) wino6_output1d4(tmp[r], yy[r]);
                    float out[6][6][4];
                    for (int ry = 0; ry < 6; ry++) {
                        for (int rx = 0; rx < 6; rx++) {
                            float32x4_t v = vaddq_f32(yy[ry][rx], vb);
                            if (a.act == 1) v = neon_silu128(v);
                            vst1q_f32(out[ry][rx], v);
                        }
                    }
                    for (int l = 0; l < n; l++) {
                        const int j = j0 + l;
                        const int oy0 = tya[j] * 6, ox0 = txa[j] * 6;
                        for (int ry = 0; ry < 6; ry++) {
                            const int oy = oy0 + ry;
                            if (oy >= od.h) break;
                            for (int rx = 0; rx < 6; rx++) {
                                const int ox = ox0 + rx;
                                if (ox >= od.w) break;
                                dst[(size_t)oy * od.w + ox] = E::write(out[ry][rx][l]);
                            }
                        }
                    }
                }
            });
            }
#else
            par(OC, [&](int oc) {
                const float bc = E::read(B[oc]);
                const T* mp = M + (size_t)oc * 64;
                T* dst = Y + (size_t)oc * od.h * od.w;
                for (int j = 0; j < mtiles; j++) {
                    const int t = t0 + j;
                    const int ty = t / tw, tx = t - ty * tw;
                    float mm[8][8], tmp[6][8], y[6][6];
                    for (int p = 0; p < 64; p++)
                        mm[p / 8][p % 8] = E::read(mp[(size_t)p * mplane + oc * 0 + j]);
                    // (M layout is [p][oc][tile]; the oc row offset was already applied above)
                    for (int c = 0; c < 8; c++) {
                        float col[8], z[6];
                        for (int r = 0; r < 8; r++) col[r] = mm[r][c];
                        wino6_output1d(col, z);
                        for (int r = 0; r < 6; r++) tmp[r][c] = z[r];
                    }
                    for (int r = 0; r < 6; r++) wino6_output1d(tmp[r], y[r]);
                    const int oy0 = ty * 6, ox0 = tx * 6;
                    for (int ry = 0; ry < 6; ry++) {
                        const int oy = oy0 + ry;
                        if (oy >= od.h) break;
                        for (int rx = 0; rx < 6; rx++) {
                            const int ox = ox0 + rx;
                            if (ox >= od.w) break;
                            float val = y[ry][rx] + bc;
                            if (a.act == 1) val = val / (1.f + std::exp(-val));
                            dst[(size_t)oy * od.w + ox] = E::write(val);
                        }
                    }
                }
            });
#endif
        }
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
        if constexpr (std::is_same_v<T, float>) {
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
            if (kernels_->w_packed) {
                const int oc_pad = ((od.c + 3) / 4) * 4;
                std::vector<float> flat((size_t)16 * od.c * in.c);
                wino_weight(m.T(nd.in[1]).host.data(), od.c, in.c, flat.data());
                u.assign((size_t)16 * oc_pad * in.c, 0.f);
                for (int p = 0; p < 16; p++) {
                    auto packed = pack_conv_weights_f32(flat.data() + (size_t)p * od.c * (size_t)in.c, od.c, in.c, 1);
                    std::copy(packed.begin(), packed.end(), u.begin() + (size_t)p * oc_pad * (size_t)in.c);
                }
            } else {
                u.assign((size_t)16 * od.c * in.c, 0.f);
                wino_weight(m.T(nd.in[1]).host.data(), od.c, in.c, u.data());
            }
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
    }

    // one 2x2 output patch: y = A^T (U . V) A, written with bias (activation is fused afterwards)
    void do_conv_winograd(Model& m, const Node& nd, const TensorDesc& in, const TensorDesc& od) {
        if constexpr (std::is_same_v<T, float>) {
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
            const size_t wplane = (kernels_->w_packed ? (size_t)((OC + 3) / 4) * 4 : (size_t)OC) * (size_t)IC;
            par(16 * gb, [&](int q) {
                const int p = q / gb, bl = q % gb;
                const int b = g0 + bl;
                const int t0 = b * 64;
                const int mn = std::min(64, ntiles - t0);
                const float* vt = V + ((size_t)(p * gb + bl) * IC) * 64;
                float* mt = M + (size_t)p * mstride;
                kin.gemm(U + (size_t)p * wplane, vt, mt, OC, gtiles, IC, wzero_.data(), bl * 64, mn, 0, 64);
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
    }


    void set_input(int tid, const float* data) override {
        T* dst = act(tid);
        const int64_t total = n(tid);
        if constexpr (std::is_same_v<T, float>) {
            std::memcpy(dst, data, sizeof(float) * (size_t)total);
        } else {
            for (int64_t i = 0; i < total; i++) dst[i] = fp32_to_fp16(data[i]);
        }
    }

    void run() override {
        Model& m = *model_;
        timings_.clear();
        static const bool trace = getenv("YOLO_TRACE") != nullptr;
        for (auto& nd : m.g.nodes) {
            const double t0 = now_ms();
            compute(m, nd);
            if (trace) {
                const T* p = act(nd.out[0]);
                const int64_t t = model_->D(nd.out[0]).elems();
                const int64_t stride = std::max<int64_t>(1, t / 4096);
                double sum = 0; float mn = 1e30f, mx = -1e30f; int64_t cnt = 0;
                for (int64_t i = 0; i < t; i += stride) {
                    const float v = E::read(p[i]);
                    sum += v;
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                    cnt++;
                }
                fprintf(stderr, "  %-9s %-24s mean=%8.4f min=%8.4f max=%8.4f\n", op_name(nd.op), nd.name.c_str(),
                        sum / (double)cnt, mn, mx);
            }
            timings_.push_back({op_name(nd.op), nd.name, now_ms() - t0});
        }
    }

    void get(int tid, float* dst) override {
        const T* src = act(tid);
        const int64_t total = n(tid);
        if constexpr (std::is_same_v<T, float>) {
            std::memcpy(dst, src, sizeof(float) * (size_t)total);
        } else {
            for (int64_t i = 0; i < total; i++) dst[i] = fp16_to_fp32(src[i]);
        }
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
    T* act(int tid) { return act_[(size_t)tid].data(); }
    const T* weight(int tid) const {
        if constexpr (std::is_same_v<T, uint16_t>) return w_[(size_t)tid].data();
        else return model_->T(tid).host.data();
    }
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
        const T* W = weight(nd.in[1]);
        const T* B = weight(nd.in[2]);
        const T* X = act(nd.in[0]);
        const ConvAttrs a = nd.conv;
        const int M = od.h * od.w;
        const int OCg = od.c / a.groups;
        const int ICg = in.c / a.groups;
        const int K = ICg * a.kh * a.kw;
        const WriteTarget wt = conv_write_target(m, nd, hints_);  // Concat sink or own tensor
        T* Y = act(wt.tid) + wt.elem_off;

        // Winograd F(6x6,3x3) for high-resolution 3x3 stride-1 layers.
        if (!w6u_.empty() && w6u_.count(nd.in[1])) {
            const int ntiles6 = ((od.h + 5) / 6) * ((od.w + 5) / 6);
            if (wino6_ok(a, in, od) && ntiles6 >= 4) {
                do_conv_winograd6(m, nd, in, od);
                return;
            }
        }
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
#if YOLO_CPU_NEON
            // ncnn has dedicated convdw3x3s1 kernels; here the same idea is applied along the
            // output row: one 8-pixel (fp16) or 4-pixel (fp32) NEON vector per channel, with
            // the 3x3 taps read as left/center/right shifted vectors.  This turns the
            // depthwise convolutions in YOLO26's Detect heads from ~30 ms into sub-ms work.
            const bool dw3 = a.kh == 3 && a.kw == 3 && a.sh == 1 && a.sw == 1 && a.dh == 1 && a.dw == 1 &&
                             a.ph == 1 && a.pw == 1 && od.h == in.h && od.w == in.w;
            if (dw3) {
                par(nch, [&](int q) {
                    const int c0 = q * per;
                    const int c1 = std::min(C, c0 + per);
                    const int IH = in.h, IW = in.w, OH = od.h, OW = od.w;
                    for (int c = c0; c < c1; c++) {
                        const T* src = X + (size_t)c * IH * IW;
                        const T* wp = W + (size_t)c * 9;
                        T* dst = Y + (size_t)c * M;
                        const float bc = E::read(B[c]);
                        auto one = [&](int oy, int ox, T* rowout) {
                            float s = bc;
                            for (int ky = 0; ky < 3; ky++) {
                                const int iy = oy - 1 + ky;
                                if (iy < 0 || iy >= IH) continue;
                                const T* row = src + (size_t)iy * IW;
                                for (int kx = 0; kx < 3; kx++) {
                                    const int ix = ox - 1 + kx;
                                    if (ix >= 0 && ix < IW)
                                        s += E::read(row[ix]) * E::read(wp[ky * 3 + kx]);
                                }
                            }
                            if (a.act == 1) s = s / (1.f + std::exp(-s));
                            rowout[ox] = E::write(s);
                        };
                        float wf[9];
                        for (int i = 0; i < 9; i++) wf[i] = E::read(wp[i]);
                        if constexpr (std::is_same_v<T, uint16_t>) {
                            for (int oy = 0; oy < OH; oy++) {
                                T* rowout = dst + (size_t)oy * OW;
                                const T* rows[3] = {oy > 0 ? src + (size_t)(oy - 1) * IW : nullptr,
                                                    src + (size_t)oy * IW,
                                                    oy + 1 < IH ? src + (size_t)(oy + 1) * IW : nullptr};
                                one(oy, 0, rowout);
                                int x = 1;
                                for (; x + 14 < IW; x += 8) {
                                    float32x4_t acc0 = vdupq_n_f32(bc), acc1 = vdupq_n_f32(bc);
                                    for (int ky = 0; ky < 3; ky++) {
                                        if (!rows[ky]) continue;
                                        const uint16_t* rp = reinterpret_cast<const uint16_t*>(rows[ky]);
                                        const float16x8_t a = vreinterpretq_f16_u16(vld1q_u16(rp + x - 1));
                                        const float16x8_t b = vreinterpretq_f16_u16(vld1q_u16(rp + x + 7));
                                        const float16x8_t taps[3] = {a, vextq_f16(a, b, 1), vextq_f16(a, b, 2)};
                                        for (int kx = 0; kx < 3; kx++) {
                                            const float32x4_t kw = vdupq_n_f32(wf[ky * 3 + kx]);
                                            acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(taps[kx])), kw);
                                            acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(taps[kx])), kw);
                                        }
                                    }
                                    if (a.act == 1) {
                                        acc0 = neon_silu128(acc0);
                                        acc1 = neon_silu128(acc1);
                                    }
                                    vst1q_u16(reinterpret_cast<uint16_t*>(rowout + x),
                                              vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(acc0), vcvt_f16_f32(acc1))));
                                }
                                for (; x < OW; x++) one(oy, x, rowout);
                            }
                        } else {
                            for (int oy = 0; oy < OH; oy++) {
                                T* rowout = dst + (size_t)oy * OW;
                                const T* rows[3] = {oy > 0 ? src + (size_t)(oy - 1) * IW : nullptr,
                                                    src + (size_t)oy * IW,
                                                    oy + 1 < IH ? src + (size_t)(oy + 1) * IW : nullptr};
                                one(oy, 0, rowout);
                                int x = 1;
                                for (; x + 6 < IW; x += 4) {
                                    float32x4_t acc = vdupq_n_f32(bc);
                                    for (int ky = 0; ky < 3; ky++) {
                                        if (!rows[ky]) continue;
                                        const float* rp = rows[ky];
                                        const float32x4_t a = vld1q_f32(rp + x - 1);
                                        const float32x4_t b = vld1q_f32(rp + x + 3);
                                        acc = vfmaq_f32(acc, a, vdupq_n_f32(wf[ky * 3 + 0]));
                                        acc = vfmaq_f32(acc, vextq_f32(a, b, 1), vdupq_n_f32(wf[ky * 3 + 1]));
                                        acc = vfmaq_f32(acc, vextq_f32(a, b, 2), vdupq_n_f32(wf[ky * 3 + 2]));
                                    }
                                    if (a.act == 1) acc = neon_silu128(acc);
                                    vst1q_f32(rowout + x, acc);
                                }
                                for (; x < OW; x++) one(oy, x, rowout);
                            }
                        }
                    }
                });
                return;
            }
#endif
            par(nch, [&](int q) {
                const int c0 = q * per;
                const int c1 = std::min(C, c0 + per);
                const int IH = in.h, IW = in.w;
                for (int c = c0; c < c1; c++) {
                    const T* src = X + (size_t)c * IH * IW;
                    const T* wp = W + (size_t)c * a.kh * a.kw;
                    T* dst = Y + (size_t)c * M;
                    const float bc = E::read(B[c]);
                    for (int oy = 0; oy < od.h; oy++) {
                        for (int ox = 0; ox < od.w; ox++) {
                            float s = bc;
                            for (int ky = 0; ky < a.kh; ky++) {
                                const int iy = oy * a.sh - a.ph + ky * a.dh;
                                if (iy < 0 || iy >= IH) continue;
                                for (int kx = 0; kx < a.kw; kx++) {
                                    const int ix = ox * a.sw - a.pw + kx * a.dw;
                                    if (ix >= 0 && ix < IW)
                                        s += E::read(src[(size_t)iy * IW + ix]) * E::read(wp[ky * a.kw + kx]);
                                }
                            }
                            if (a.act == 1) s = s / (1.f + std::exp(-s));
                            dst[(size_t)oy * od.w + ox] = E::write(s);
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
                        float s = E::read(B[oc]);
                        for (int ic = 0; ic < ICg; ic++) {
                            const T* src = X + ((size_t)(g * ICg + ic) * in.h) * in.w;
                            const T* wp = W + ((size_t)oc * ICg + ic) * (a.kh * a.kw);
                            for (int ky = 0; ky < a.kh; ky++) {
                                const int iy = oy * a.sh - a.ph + ky * a.dh;
                                if (iy < 0 || iy >= in.h) continue;
                                for (int kx = 0; kx < a.kw; kx++) {
                                    const int ix = ox * a.sw - a.pw + kx * a.dw;
                                    if (ix < 0 || ix >= in.w) continue;
                                    s += E::read(src[(size_t)iy * in.w + ix]) * E::read(wp[ky * a.kw + kx]);
                                }
                            }
                        }
                        if (a.act == 1) s = s / (1.f + std::exp(-s));
                        Y[(size_t)oc * M + (size_t)oy * od.w + ox] = E::write(s);
                    }
            }
            return;
        }
        // im2col is emitted as 64-wide m-tiles (A[tile][k][j]) so each tile's A block stays contiguous
        const int ntiles = (M + 63) / 64;
        const int ob_blocks = (OCg + 7) / 8;
        for (int g = 0; g < a.groups; g++) {
            T* A = col_.data();
            const T* Wg;
            if (kernels_->w_packed) {
                constexpr int kBlock = std::is_same_v<T, uint16_t> ? 8 : 4;
                const int oc_pad = ((OCg + kBlock - 1) / kBlock) * kBlock;
                Wg = wp_[(size_t)nd.in[1]].data() + (size_t)g * (size_t)oc_pad * (size_t)K;
            } else {
                Wg = W + (size_t)g * OCg * K;
            }
            T* Yg = Y + (size_t)g * OCg * M;
            const T* bg = B + (size_t)g * OCg;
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
                if (v && *v) return *v != '0';
                // The fp16 implicit GEMM is compute-bound enough that the extra phase-build
                // pass pays for itself (measured ~5% on yolov8n); fp32 is not.
                return std::is_same_v<T, uint16_t>;
            }();
            // Measured 29.3 vs 22.5 ms for the implicit-GEMM feed (local benchmark): building the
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
                        const T* src = X + (size_t)ic * in.h * in.w;
                        T* dstp = xp_.data() + (size_t)ic * xp_rows * xp_row;
                        for (int ry = 0; ry < xp_rows; ry++) {
                            const int iy = ry - a.ph;
                            T* row = dstp + (size_t)ry * xp_row;
                            if (iy < 0 || iy >= in.h) {
                                std::memset(row, 0, sizeof(T) * (size_t)need_cols);
                                continue;
                            }
                            if (a.pw) std::memset(row, 0, sizeof(T) * (size_t)a.pw);
                            std::memcpy(row + a.pw, src + (size_t)iy * in.w, sizeof(T) * (size_t)in.w);
                            const int rest = need_cols - a.pw - in.w;
                            if (rest > 0) std::memset(row + a.pw + in.w, 0, sizeof(T) * (size_t)rest);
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
                        const T* src = X + (size_t)ic * in.h * in.w;
                        for (int ry = 0; ry < s2_rows; ry++) {
                            const int iy = ry - a.ph;
                            T* pe = xp_.data() + ((size_t)ic * s2_rows + ry) * 2 * s2_nh;
                            T* po = pe + s2_nh;
                            if (iy < 0 || iy >= in.h) {
                                std::memset(pe, 0, sizeof(T) * (size_t)(2 * s2_nh));
                                continue;
                            }
                            const T* row = src + (size_t)iy * in.w;
                            // one pass over the half-row; the two bounds tests only matter at
                            // the two ends and cost far less than the 9x im2col they replace
                            for (int i = 0; i < s2_nh; i++) {
                                const int ce = 2 * (i - 1), co = ce + 1;
                                pe[i] = (ce >= 0 && ce < in.w) ? row[ce] : T{};
                                po[i] = (co >= 0 && co < in.w) ? row[co] : T{};
                            }
                        }
                    }
                });
            }
            // Implicit GEMM: read the padded input through koff[] and never materialise A.
            // Only where the tile is one whole output row (od.w % 8 == 0 so the NEON j tiles
            // have no scalar tail) so there is no
            // scalar tail and no row-segment splitting. Measured: relaxing to od.w % 8 (which adds
            static const bool ig_off = [] {
                const char* v = getenv("YOLO_IG");
                return v && *v && *v == '0';
            }();
            // the 40x40 layers) is far worse (v8n 15.9 -> 21.7 ms) because their 40 px rows leave
            // 8 columns on the scalar tail.
            const auto kin_ig = ig_off ? nullptr : kernels_->conv_gemm;
            // fp16-accumulate kernels have an 8-lane vector body and a 4-column tail; keep the
            // implicit path to widths that hit only the vector body. The fp32-accumulate kernels
            // have 16/8/4-wide tiles and can take any multiple of 4.
            const bool row_ok = (od.w % 8) == 0 || (!kernels_->f16_acc && (od.w % 4) == 0);
            // The padded-row path below is opt-in: for od.w = 40 and 20 the 32-wide padding
            // wastes 1.6x the j-lanes, which is roughly what the avoided im2col traffic costs.
            // One tile == one whole output row, so A is never materialised. This needs
            // od.w % 8 == 0: otherwise the kernel's j-tail goes scalar. A padded-row variant
            // (write a 32-aligned row into a scratch, copy the valid columns out) was built and
            // measured at +0.1% - the 1.6x padding waste on widths 40/20 cancels
            // the im2col traffic it saves - so it was removed rather than kept behind a switch.
            if (use_xp && kin_ig && a.groups == 1 && row_ok) {
                koff_.resize((size_t)K);
                for (int k = 0; k < K; k++) {
                    const int ci = k / (a.kh * a.kw);
                    const int r = k % (a.kh * a.kw);
                    koff_[(size_t)k] = ci * xp_rows * xp_row + (r / a.kw) * xp_row + (r % a.kw);
                }
                par(od.h, [&](int oy) {
                    const T* s = xp_.data() + (size_t)oy * xp_row;
                    kin_ig(Wg, s, koff_.data(), K, Yg + (size_t)oy * od.w, OCg, M, bg, od.w, a.act);
                });
                {
                    static const bool bytes_on = getenv("YOLO_BYTES") != nullptr;
                    if (bytes_on)
                        fprintf(stderr, "bytes-ig     %-24s K=%4d M=%5d rd=%7.2f\n", nd.name.c_str(), K, M,
                                (double)K * M * (double)sizeof(T) / 1048576.0);
                }
                continue;
            }
            // Stride 2 through the same implicit GEMM. use_s2 already built the padded input
            // column-deinterleaved ([ic][row][phase][col]), so for a fixed output row ox maps
            // to consecutive elements of one phase: the tap kx lands in phase (kx & 1) at
            // column (kx >> 1), and output row oy advances by 2 virtual rows = 4*s2_nh.
            if (!use_xp && use_s2 && kin_ig && a.groups == 1 && row_ok) {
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
                    const T* s = xp_.data() + (size_t)oy * (size_t)rowstep;
                    kin_ig(Wg, s, koff_.data(), K, Yg + (size_t)oy * od.w, OCg, M, bg, od.w, a.act);
                });
                continue;
            }
            {
                static const bool bytes_on = getenv("YOLO_BYTES") != nullptr;
                const bool pointwise = (a.kh == 1 && a.kw == 1 && a.sh == 1 && a.sw == 1 && a.ph == 0 && a.pw == 0);
                if (bytes_on && !pointwise)
                    fprintf(stderr, "bytes-im2col %-24s K=%4d M=%5d wr=%7.2f\n", nd.name.c_str(), K, M,
                            (double)K * 64 * ((M + 63) / 64) * (double)sizeof(T) / 1048576.0);
            }
            auto build_tile = [&](int t) {
                const int m0 = t * 64;
                const int mn = std::min(64, M - m0);
                T* At = A + (size_t)t * (size_t)K * 64;
                if (a.kh == 1 && a.kw == 1 && a.sh == 1 && a.sw == 1 && a.ph == 0 && a.pw == 0) {
                    // 1x1 stride-1: the input rows already are the k rows of A
                    int oy = m0 / od.w, ox = m0 % od.w;
                    for (int ci = 0; ci < ICg; ci++) {
                        const T* src = X + ((size_t)(g * ICg + ci) * in.h) * in.w;
                        std::memcpy(At + (size_t)ci * 64, src + (size_t)oy * in.w + ox, sizeof(T) * (size_t)mn);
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
                        T* dst = At + (size_t)k * 64;
                        for (int s = 0; s < ns; s++) {
                            const T* base =
                                xp_.data() + ((size_t)(g * ICg + ci) * s2_rows + 2 * so[s] + ky) * 2 * s2_nh;
                            std::memcpy(dst + sj[s], base + ph_off + sx[s] + dx, sizeof(T) * (size_t)sl[s]);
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
                        const T* base = xp_.data() + (size_t)(g * ICg + ci) * xp_rows * xp_row;
                        T* dst = At + (size_t)k * 64;
                        for (int s = 0; s < ns; s++)
                            std::memcpy(dst + sj[s], base + (size_t)(so[s] + ky) * xp_row + sx[s] + kx,
                                        sizeof(T) * (size_t)sl[s]);
                    }
                    return;
                }
                for (int k = 0; k < K; k++) {
                    const int ci = k / (a.kh * a.kw);
                    const int r = k % (a.kh * a.kw);
                    const int ky = r / a.kw, kx = r % a.kw;
                    const T* src = X + ((size_t)(g * ICg + ci) * in.h) * in.w;
                    T* dst = At + (size_t)k * 64;
                    int oy = m0 / od.w, ox = m0 % od.w;
                    for (int j = 0; j < mn; j++) {
                        const int iy = oy * a.sh - a.ph + ky * a.dh;
                        const int ix = ox * a.sw - a.pw + kx * a.dw;
                        dst[j] = (iy >= 0 && iy < in.h && ix >= 0 && ix < in.w) ? src[(size_t)iy * in.w + ix] : T{};
                        if (++ox == od.w) { ox = 0; ++oy; }
                    }
                }
            };
            static const bool split_small = [] {
                const char* v = getenv("YOLO_CONV_SPLIT");
                if (v && *v) return *v != '0';
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64__)
                // Small tile counts (P5 / detection heads) leave cores idle on big.LITTLE clusters.
                return true;
#else
                return false;
#endif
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
                const T* xbase = X + (size_t)(g * ICg) * in.h * in.w;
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
        const T* x = act(nd.in[0]);
        T* y = act(nd.out[0]);
        const int64_t total = n(nd.out[0]);
        const int chunks = (int)std::min<int64_t>(pool_->size(), std::max<int64_t>(1, total / 16384));
        const int64_t per = (total + chunks - 1) / chunks;
#if YOLO_CPU_NEON
        if constexpr (std::is_same_v<T, uint16_t>) {
            par(chunks, [&](int c) {
                const int64_t b = c * per, e = std::min<int64_t>(total, b + per);
                int64_t i = b;
                for (; i + 4 <= e; i += 4) {
                    const float32x4_t v = neon_ld_h4(x + i);
                    neon_st_h4(y + i, kind == 0 ? neon_silu128(v) : neon_sigmoid128(v));
                }
                for (; i < e; i++) {
                    const float v = E::read(x[i]);
                    y[i] = E::write(kind == 0 ? v / (1.f + std::exp(-v)) : 1.f / (1.f + std::exp(-v)));
                }
            });
            return;
        }
#endif
        par(chunks, [&](int c) {
            const int64_t b = c * per, e = std::min<int64_t>(total, b + per);
            for (int64_t i = b; i < e; i++) {
                const float v = E::read(x[i]);
                y[i] = E::write(kind == 0 ? v / (1.f + std::exp(-v)) : 1.f / (1.f + std::exp(-v)));
            }
        });
    }

    void do_add(Model& m, const Node& nd) {
        (void)m;
        T* y = act(nd.out[0]);
        const T* a = act(nd.in[0]);
        const T* b = act(nd.in[1]);
        const int64_t total = n(nd.out[0]);
        const int chunks = (int)std::min<int64_t>(pool_->size(), std::max<int64_t>(1, total / 16384));
        const int64_t per = (total + chunks - 1) / chunks;
#if YOLO_CPU_NEON
        if constexpr (std::is_same_v<T, uint16_t>) {
            par(chunks, [&](int c) {
                const int64_t b0 = c * per, e = std::min<int64_t>(total, b0 + per);
                int64_t i = b0;
                for (; i + 8 <= e; i += 8)
                    neon_st_h8(y + i, vaddq_f16(neon_ld_h8(a + i), neon_ld_h8(b + i)));
                for (; i < e; i++) y[i] = E::write(E::read(a[i]) + E::read(b[i]));
            });
            return;
        }
#endif
        par(chunks, [&](int c) {
            const int64_t b0 = c * per, e = std::min<int64_t>(total, b0 + per);
            for (int64_t i = b0; i < e; i++) y[i] = E::write(E::read(a[i]) + E::read(b[i]));
        });
    }

    void do_mul(Model& m, const Node& nd) {
        (void)m;
        T* y = act(nd.out[0]);
        const int64_t total = n(nd.out[0]);
        const int chunks = copy_chunks(total);
        if (nd.in.size() == 2) {
            const T* a = act(nd.in[0]);
            const T* b = act(nd.in[1]);
#if YOLO_CPU_NEON
            if constexpr (std::is_same_v<T, uint16_t>) {
                par(chunks, [&](int c) {
                    const int64_t b0 = total * c / chunks, e = total * (c + 1) / chunks;
                    int64_t i = b0;
                    for (; i + 8 <= e; i += 8)
                        neon_st_h8(y + i, vmulq_f16(neon_ld_h8(a + i), neon_ld_h8(b + i)));
                    for (; i < e; i++) y[i] = E::write(E::read(a[i]) * E::read(b[i]));
                });
                return;
            }
#endif
            par(chunks, [&](int c) {
                const int64_t b0 = total * c / chunks, e = total * (c + 1) / chunks;
                for (int64_t i = b0; i < e; i++) y[i] = E::write(E::read(a[i]) * E::read(b[i]));
            });
        } else {
            const T* a = act(nd.in[0]);
            const float s = nd.scale;
#if YOLO_CPU_NEON
            if constexpr (std::is_same_v<T, uint16_t>) {
                const float32x4_t vs = vdupq_n_f32(s);
                par(chunks, [&](int c) {
                    const int64_t b0 = total * c / chunks, e = total * (c + 1) / chunks;
                    int64_t i = b0;
                    for (; i + 4 <= e; i += 4) neon_st_h4(y + i, vmulq_f32(neon_ld_h4(a + i), vs));
                    for (; i < e; i++) y[i] = E::write(E::read(a[i]) * s);
                });
                return;
            }
#endif
            par(chunks, [&](int c) {
                const int64_t b0 = total * c / chunks, e = total * (c + 1) / chunks;
                for (int64_t i = b0; i < e; i++) y[i] = E::write(E::read(a[i]) * s);
            });
        }
    }

    void do_binary(Model& m, const Node& nd, int kind) {
        (void)m;
        T* y = act(nd.out[0]);
        const T* a = act(nd.in[0]);
        const T* b = act(nd.in[1]);
        const int64_t total = n(nd.out[0]);
        const int chunks = copy_chunks(total);
#if YOLO_CPU_NEON
        if constexpr (std::is_same_v<T, uint16_t>) {
            par(chunks, [&](int c) {
                const int64_t b0 = total * c / chunks, e = total * (c + 1) / chunks;
                int64_t i = b0;
                if (kind == 0) {
                    for (; i + 8 <= e; i += 8)
                        neon_st_h8(y + i, vsubq_f16(neon_ld_h8(a + i), neon_ld_h8(b + i)));
                    for (; i < e; i++) y[i] = E::write(E::read(a[i]) - E::read(b[i]));
                } else {
                    for (; i + 4 <= e; i += 4)
                        neon_st_h4(y + i, vdivq_f32(neon_ld_h4(a + i), neon_ld_h4(b + i)));
                    for (; i < e; i++) y[i] = E::write(E::read(a[i]) / E::read(b[i]));
                }
            });
            return;
        }
#endif
        par(chunks, [&](int c) {
            const int64_t b0 = total * c / chunks, e = total * (c + 1) / chunks;
            for (int64_t i = b0; i < e; i++) {
                const float av = E::read(a[i]), bv = E::read(b[i]);
                y[i] = E::write(kind == 0 ? av - bv : av / bv);
            }
        });
    }

    void do_copy(Model& m, const Node& nd) {
        (void)m;
        std::memcpy(act(nd.out[0]), act(nd.in[0]), sizeof(T) * (size_t)n(nd.out[0]));
    }

    // how many pieces a flat element range should be cut into: one per thread, but never so
    // small that the per-piece memcpy call dominates
    int copy_chunks(int64_t elems) const {
        const int64_t per = 64 * 1024;  // 64K elements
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
            const T* src;
            T* dst;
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
                                sizeof(T) * (size_t)v.count);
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
                                sizeof(T) * (size_t)nn);
                    e += nn;
                }
                acc += vt;
            }
        });
    }

    void do_concat(Model& m, const Node& nd) { do_copy_runs(m, concat_runs(m, nd, hints_)); }

    void do_split(Model& m, const Node& nd) { do_copy_runs(m, split_runs(m, nd)); }

    void do_upsample(Model& m, const Node& nd) {
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc od = m.D(nd.out[0]);
        const T* x = act(nd.in[0]);
        T* y = act(nd.out[0]);
        const int scale = (int)nd.scale;
        const int IH = in.h, IW = in.w, OH = od.h, OW = od.w;
        const int chunks = std::max(1, std::min(pool_->size(), in.c * IH));
        par(chunks, [&](int q) {
            const int total = in.c * IH;
            const int per = (total + chunks - 1) / chunks;
            const int r0 = q * per, r1 = std::min(total, r0 + per);
            for (int r = r0; r < r1; r++) {
                const int c = r / IH, iy = r % IH;
                const T* src = x + ((size_t)c * IH + iy) * IW;
                // nearest: the same source row feeds `scale` output rows, so build it once and memcpy
                for (int ky = 0; ky < scale; ky++) {
                    const int oy = iy * scale + ky;
                    T* dst = y + ((size_t)c * OH + oy) * OW;
                    for (int ox = 0; ox < OW; ox++) dst[ox] = src[ox / scale];
                }
            }
        });
    }
    void do_maxpool(Model& m, const Node& nd) {
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc od = m.D(nd.out[0]);
        const T* x = act(nd.in[0]);
        T* y = act(nd.out[0]);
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
                const T* xs = x + (size_t)c * IH * IW;
                T* ys = y + (size_t)c * OH * OW + (size_t)oy * OW;
                const int iy0 = oy * s - p;
                auto scalar_one = [&](int ox) {
                    const int ix0 = ox * s - p;
                    float mx = -INFINITY;
                    for (int ky = 0; ky < k; ky++) {
                        int iy = iy0 + ky;
                        iy = iy < 0 ? 0 : (iy >= IH ? IH - 1 : iy);
                        const T* row = xs + (size_t)iy * IW;
                        for (int kx = 0; kx < k; kx++) {
                            int ix = ix0 + kx;
                            ix = ix < 0 ? 0 : (ix >= IW ? IW - 1 : ix);
                            mx = std::max(mx, E::read(row[ix]));
                        }
                    }
                    ys[ox] = E::write(mx);
                };
#if YOLO_CPU_NEON
                if constexpr (std::is_same_v<T, uint16_t>) {
                    if (s == 1) {
                        int ox = 0;
                        const int left_end = std::min(OW, p);
                        for (; ox < left_end; ox++) scalar_one(ox);
                        // 8 outputs share the same k x k window shape; only interior columns whose
                        // full window and 8-wide load stay inside the row are vectorised.
                        const int last_start = std::min(OW - 8, IW - 7 - k + p);
                        for (; ox <= last_start; ox += 8) {
                            float16x8_t vmx;
                            bool first = true;
                            const int ix_base = ox - p;
                            for (int ky = 0; ky < k; ky++) {
                                int iy = iy0 + ky;
                                iy = iy < 0 ? 0 : (iy >= IH ? IH - 1 : iy);
                                const uint16_t* row = xs + (size_t)iy * IW;
                                for (int kx = 0; kx < k; kx++) {
                                    const float16x8_t v = neon_ld_h8(row + ix_base + kx);
                                    if (first) {
                                        vmx = v;
                                        first = false;
                                    } else {
                                        vmx = vmaxq_f16(vmx, v);
                                    }
                                }
                            }
                            neon_st_h8(ys + ox, vmx);
                        }
                        for (; ox < OW; ox++) scalar_one(ox);
                        continue;
                    }
                }
#endif
                for (int ox = 0; ox < OW; ox++) scalar_one(ox);
            }
        });
    }
    void do_transpose(Model& m, const Node& nd) {
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc od = m.D(nd.out[0]);
        const int perm[4] = {nd.sizes[0], nd.sizes[1], nd.sizes[2], nd.sizes[3]};
        const T* x = act(nd.in[0]);
        T* y = act(nd.out[0]);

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
                    const T* src = x + (size_t)p * H * W;
                    T* dst = y + (size_t)p * H * W;
                    for (int w0 = 0; w0 < W; w0 += 16) {
                        const int wn = std::min(16, W - w0);
                        T tile[16][16];
                        for (int h = 0; h < hn; h++) {
                            const T* row = src + (size_t)(h0 + h) * W + w0;
                            for (int w = 0; w < wn; w++) tile[h][w] = row[w];
                        }
                        for (int w = 0; w < wn; w++) {
                            T* col = dst + (size_t)(w0 + w) * H + h0;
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
        transpose_generic_fallback<T>(x, y, dims, odim, instride, perm, total);
    }
    void do_matmul(Model& m, const Node& nd) {
        const TensorDesc da = m.D(nd.in[0]);
        const TensorDesc db = m.D(nd.in[1]);
        const T* A = act(nd.in[0]);
        const T* B = act(nd.in[1]);
        T* C = act(nd.out[0]);
        const int batch = da.n * da.c;
        const int M = da.h, K = da.w, N = db.w;
        const int64_t sa = (int64_t)M * K, sb = (int64_t)K * N, sc = (int64_t)M * N;
        // 4x16 register tiling: the B row-block is shared by 4 rows and C stays in registers
        const int tiles_per_batch = (M + 3) / 4;
        const int total_tiles = batch * tiles_per_batch;
        const int nchunk = std::min(total_tiles, pool_->size());
        if (kernels_->matmul_block) {
            // Each worker owns one scratch slice (nr*K floats) reused for its row blocks.
            const size_t need = (size_t)nchunk * 4u * (size_t)K;
            if (mm_scratch_.size() < need) mm_scratch_.resize(need);
            par(nchunk, [&](int c) {
                const int per = (total_tiles + nchunk - 1) / nchunk;
                const int t0 = c * per, t1 = std::min(total_tiles, t0 + per);
                float* scratch = mm_scratch_.data() + (size_t)c * 4u * (size_t)K;
                for (int t = t0; t < t1; t++) {
                    const int b = t / tiles_per_batch;
                    const int i0 = (t % tiles_per_batch) * 4;
                    const int nr = std::min(4, M - i0);
                    kernels_->matmul_block(A + (int64_t)b * sa, B + (int64_t)b * sb, C + (int64_t)b * sc, K, N, i0,
                                           nr, scratch);
                }
            });
            return;
        }
        par(nchunk, [&](int c) {
            const int per = (total_tiles + nchunk - 1) / nchunk;
            const int t0 = c * per, t1 = std::min(total_tiles, t0 + per);
            for (int t = t0; t < t1; t++) {
                const int b = t / tiles_per_batch;
                const int i0 = (t % tiles_per_batch) * 4;
                const int nr = std::min(4, M - i0);
                const T* Ab = A + (int64_t)b * sa;
                const T* Bb = B + (int64_t)b * sb;
                T* Cb = C + (int64_t)b * sc;
                for (int j0 = 0; j0 < N; j0 += 16) {
                    const int jn = std::min(16, N - j0);
                    float acc[4][16] = {};
                    for (int k = 0; k < K; k++) {
                        const T* __restrict brow = Bb + (int64_t)k * N + j0;
                        for (int x = 0; x < nr; x++) {
                            const float a = E::read(Ab[(int64_t)(i0 + x) * K + k]);
                            float* __restrict ax = acc[x];
                            for (int j = 0; j < jn; j++) ax[j] += a * E::read(brow[j]);
                        }
                    }
                    for (int x = 0; x < nr; x++) {
                        T* __restrict crow = Cb + (int64_t)(i0 + x) * N + j0;
                        for (int j = 0; j < jn; j++) crow[j] = E::write(acc[x][j]);
                    }
                }
            }
        });
    }
    void do_softmax(Model& m, const Node& nd) {
        const TensorDesc d = m.D(nd.out[0]);
        T* y = act(nd.out[0]);
        std::memcpy(y, act(nd.in[0]), sizeof(T) * (size_t)d.elems());
        const int64_t outer = (int64_t)d.n * d.c * d.h;
        const int W = d.w;
#if YOLO_CPU_NEON
        if constexpr (std::is_same_v<T, uint16_t>) {
            const int chunks = std::max(1, std::min(pool_->size(), (int)outer));
            const size_t need = (size_t)chunks * (size_t)W;
            if (mm_scratch_.size() < need) mm_scratch_.resize(need);
            par(chunks, [&](int c) {
                const int64_t r0 = outer * c / chunks, r1 = outer * (c + 1) / chunks;
                float* buf = mm_scratch_.data() + (size_t)c * (size_t)W;
                for (int64_t r = r0; r < r1; r++) {
                    T* p = y + r * W;
                    int j = 0;
                    for (; j + 4 <= W; j += 4) vst1q_f32(buf + j, neon_ld_h4(p + j));
                    for (; j < W; j++) buf[j] = fp16_to_fp32(p[j]);
                    float32x4_t vmx = vdupq_n_f32(-INFINITY);
                    j = 0;
                    for (; j + 4 <= W; j += 4) vmx = vmaxq_f32(vmx, vld1q_f32(buf + j));
                    float mx = vmaxvq_f32(vmx);
                    for (; j < W; j++) mx = std::max(mx, buf[j]);
                    float32x4_t vsum = vdupq_n_f32(0.f);
                    const float32x4_t vmxv = vdupq_n_f32(mx);
                    j = 0;
                    for (; j + 4 <= W; j += 4) {
                        const float32x4_t e = neon_exp128(vsubq_f32(vld1q_f32(buf + j), vmxv));
                        vst1q_f32(buf + j, e);
                        vsum = vaddq_f32(vsum, e);
                    }
                    float sum = vaddvq_f32(vsum);
                    for (; j < W; j++) {
                        buf[j] = std::exp(buf[j] - mx);
                        sum += buf[j];
                    }
                    const float inv = 1.f / sum;
                    const float32x4_t vinv = vdupq_n_f32(inv);
                    j = 0;
                    for (; j + 4 <= W; j += 4) neon_st_h4(p + j, vmulq_f32(vld1q_f32(buf + j), vinv));
                    for (; j < W; j++) p[j] = fp32_to_fp16(buf[j] * inv);
                }
            });
            return;
        }
#endif
        std::vector<float> rowbuf((size_t)W);
        for (int64_t i = 0; i < outer; i++) {
            T* p = y + i * W;
            float mx = -INFINITY;
            for (int j = 0; j < W; j++) {
                rowbuf[(size_t)j] = E::read(p[j]);
                mx = std::max(mx, rowbuf[(size_t)j]);
            }
            float sum = 0;
            for (int j = 0; j < W; j++) {
                rowbuf[(size_t)j] = std::exp(rowbuf[(size_t)j] - mx);
                sum += rowbuf[(size_t)j];
            }
            const float inv = 1.f / sum;
            for (int j = 0; j < W; j++) p[j] = E::write(rowbuf[(size_t)j] * inv);
        }
    }

    Model* model_ = nullptr;
    PlanHints hints_;
    // kernels_ must precede pool_ so an unsupported CPU target throws before workers start.
    const CpuKernelsT<T>* kernels_ = nullptr;
    std::unique_ptr<Pool> pool_;
    std::string name_ = "cpu";
    std::vector<std::vector<T>> act_;  // per-tensor activations, owned by this backend
    std::vector<std::vector<T>> w_;    // fp16 weight/bias copies (empty for the fp32 backend)
    std::vector<std::vector<T>> wp_;   // packed fp16 conv weights for w_packed kernels
    std::vector<T> col_;
    std::vector<T> xp_;       // padded input rows (im2col without bounds checks)
    std::vector<int> koff_;   // implicit-GEMM offset table (per layer)
    std::vector<float> mm_scratch_;  // MatMul block scratch (nr*K floats per worker)

    bool xp_valid = false;
    bool wino_on_ = false;
    bool wino6_on_ = false;
    int wino6_maxc_ = 128;
    int wino6_min_tiles_ = 4;
    int wino6_min_ch_ = 16;
    std::map<int, std::vector<T>> wu_;  // weight tensor id -> transformed U (16 planes)
    std::map<int, std::vector<T>> w6u_; // weight tensor id -> transformed U (64 planes)
    std::vector<T> wv_, wm_, wzero_;    // Winograd scratch: V tiles, M planes, zero bias
    std::vector<T> w6v_, w6m_, w6zero_; // Winograd F(6,3) scratch
    std::vector<Timing> timings_;
};

static int default_cpu_threads() {
#if defined(__linux__)
    const int logical_linux = (int)std::thread::hardware_concurrency();
    std::set<std::string> cores;
    for (int i = 0; i < logical_linux; i++) {
        char pkg[256], core[256];
        std::snprintf(pkg, sizeof(pkg), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", i);
        std::snprintf(core, sizeof(core), "/sys/devices/system/cpu/cpu%d/topology/core_id", i);
        FILE* fp = std::fopen(pkg, "r");
        FILE* fc = std::fopen(core, "r");
        int p = 0, c = 0;
        const bool ok = fp && fc && std::fscanf(fp, "%d", &p) == 1 && std::fscanf(fc, "%d", &c) == 1;
        if (fp) std::fclose(fp);
        if (fc) std::fclose(fc);
        if (ok) cores.insert(std::to_string(p) + ":" + std::to_string(c));
    }
    if (!cores.empty()) return (int)cores.size();
#endif
    const int logical = (int)std::thread::hardware_concurrency();
    return logical > 0 ? logical : 1;
}

static std::unique_ptr<Backend> create_cpu_backend(const BackendOptions& o) {
    const int threads = o.threads > 0 ? o.threads : default_cpu_threads();
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64__)
    if (o.fp16) return std::make_unique<CpuBackendT<uint16_t>>(threads, o.cpu_target);
#else
    if (o.fp16)
        fprintf(stderr, "note: cpu backend has no fp16 storage on this architecture; running fp32\\n");
#endif
    return std::make_unique<CpuBackendT<float>>(threads, o.cpu_target);
}

static std::vector<DeviceInfo> list_cpu_devices() {
    std::vector<DeviceInfo> out;
    for (int i = 0; i < cpu_target_count(); i++) {
        DeviceInfo d;
        d.backend = "cpu";
        d.index = i;
        d.name = std::string("CPU (") + cpu_target_name(i) + ")";
        d.type = "cpu";
        d.isa = cpu_target_isa(i);
        out.push_back(std::move(d));
    }
    return out;
}

void register_cpu_backend(BackendRegistry& reg) {
    reg.add(BackendDescriptor{"cpu", {}, list_cpu_devices, create_cpu_backend});
}

}  // namespace yolo
