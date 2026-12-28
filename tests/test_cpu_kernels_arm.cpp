// tests/test_cpu_kernels_arm.cpp - AArch64 NEON kernel and CPU target tests
#include "backends/cpu/cpu_kernels.h"
#include "core/base.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace yolo;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        failures++;
    }
}

template <typename Fn>
void expect_throw(Fn&& fn, const std::string& what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, what);
}

struct Rng {
    uint32_t state = 0x12345678u;
    float next() {
        state = state * 1664525u + 1013904223u;
        return (float)((int32_t)(state >> 8) - 8388608) / 8388608.0f;
    }
    uint16_t next_h() { return fp32_to_fp16(next()); }
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float d = 0.f;
    for (size_t i = 0; i < a.size(); i++) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
}

bool half_close(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want, float tol,
                float& worst) {
    bool ok = true;
    worst = 0.f;
    for (size_t i = 0; i < got.size(); i++) {
        const float a = fp16_to_fp32(got[i]);
        const float b = fp16_to_fp32(want[i]);
        const float d = std::fabs(a - b);
        worst = std::max(worst, d);
        if (d > tol * (1.f + std::fabs(b))) ok = false;
    }
    return ok;
}

void test_targets_and_selection() {
    check(cpu_target_count() == 1, "AArch64 exposes one CPU target");
    check(cpu_target_name(0) && std::string(cpu_target_name(0)) == "NEON", "target 0 is NEON");
    check(cpu_target_isa(0) && std::string(cpu_target_isa(0)) == "neon", "target 0 isa is neon");
    check(cpu_target_name(1) == nullptr, "out-of-range target name is null");
    check(cpu_target_isa(-1) == nullptr, "negative target isa is null");
    check(cpu_target_from_name("neon") == 0, "isa lookup finds neon");
    check(cpu_target_from_name("NEON") == 0, "name lookup is case-insensitive");
    check(cpu_target_from_name("avx512") == -1, "x86 target is not exposed on AArch64");

    CpuFeatures none;
    expect_throw([&] { (void)cpu_select_kernels(kCpuTargetAuto, none); },
                 "auto rejects AArch64 without NEON");
    expect_throw([&] { (void)cpu_select_kernels(kCpuTargetNeon, none); },
                 "NEON target rejects AArch64 without NEON");
    CpuFeatures neon;
    neon.neon = true;
    check(std::string(cpu_select_kernels(kCpuTargetAuto, neon).name) == "neon", "auto selects NEON");
    check(std::string(cpu_select_kernels(kCpuTargetNeon, neon).name) == "neon", "explicit NEON stays NEON");
    expect_throw([&] { (void)cpu_select_kernels(99, neon); }, "invalid CPU target is rejected");

    check(std::string(cpu_select_kernels16(kCpuTargetAuto, neon, false).name) == "neon-f16",
          "fp16 storage with fp32 accumulation selected on request");
    expect_throw([&] { (void)cpu_select_kernels16(kCpuTargetAuto, none, false); },
                 "fp16 storage rejects AArch64 without NEON");
    const CpuKernels16& acc = cpu_select_kernels16(kCpuTargetAuto, neon, true);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    check(std::string(acc.name) == "neon+fp16acc", "fp16-accumulate kernels selected when requested");
    check(acc.f16_acc, "fp16-accumulate kernels carry the f16_acc marker");
#else
    check(std::string(acc.name) == "neon-f16", "toolchain without FEAT_FP16 aliases fp32 accumulation");
#endif
    expect_throw([&] { (void)cpu_select_kernels16(99, neon, false); },
                 "invalid fp16 CPU target is rejected");

    // Runtime default: native fp16 accumulate is on; only YOLO_CPU_F16_ACC=0 turns it off.
    const char* acc_env = getenv("YOLO_CPU_F16_ACC");
    const bool want_acc = !(acc_env && std::strcmp(acc_env, "0") == 0);
    const std::string runtime = cpu_select_kernels16(kCpuTargetAuto).name;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const std::string expected = want_acc ? "neon+fp16acc" : "neon-f16";
#else
    const std::string expected = "neon-f16";
#endif
    check(runtime == expected, "runtime fp16 selection is " + expected + " (got " + runtime + ")");
}

void test_conversions() {
    check(fp16_to_fp32(0x3c00u) == 1.f, "fp16 0x3c00 is 1.0");
    check(fp32_to_fp16(0.f) == 0x0000u, "fp32 0 -> fp16 0");
    check(fp32_to_fp16(-0.f) == 0x8000u, "fp32 -0 -> fp16 -0");
    check(fp32_to_fp16(1.f) == 0x3c00u, "fp32 1 -> fp16 1");
    check(fp32_to_fp16(0.5f) == 0x3800u, "fp32 0.5 -> fp16 0.5");
    check(fp32_to_fp16(65504.f) == 0x7bffu, "max finite fp16");
    check(fp32_to_fp16(65520.f) == 0x7c00u, "overflow rounds to +inf");
    check(fp32_to_fp16(-65520.f) == 0xfc00u, "negative overflow rounds to -inf");
    check(fp32_to_fp16(5.960464477539063e-8f) == 0x0001u, "smallest positive fp16 subnormal");
    check(fp32_to_fp16(1.f + 0.00048828125f) == 0x3c00u, "tie rounds to even mantissa");
    check(fp32_to_fp16(INFINITY) == 0x7c00u, "fp32 inf -> fp16 inf");
    check((fp32_to_fp16(NAN) & 0x7c00u) == 0x7c00u && (fp32_to_fp16(NAN) & 0x03ffu) != 0,
          "fp32 NaN stays NaN");
    for (uint16_t h : {0x0000u, 0x8000u, 0x3c00u, 0xbc00u, 0x3555u, 0x03ffu, 0x7bffu}) {
        check(fp32_to_fp16(fp16_to_fp32(h)) == h, "known fp16 value round-trips");
    }
}

void test_fp32_kernels() {
    const CpuKernels& k = kernels_neon();
    check(k.w_packed, "fp32 NEON kernels expect packed weights");
    Rng rng;
    const int m = 80, m0 = 5;

    for (int act = 0; act <= 1; act++) {
        for (int oc : {1, 3, 6, 7, 13}) {
            for (int mn : {1, 2, 3, 4, 7, 8, 9, 15, 31, 64}) {
                const int kk = 11, stride = 64;
                std::vector<float> w((size_t)oc * kk), a((size_t)kk * stride), bias((size_t)oc);
                for (float& x : w) x = rng.next();
                for (float& x : a) x = rng.next();
                for (float& x : bias) x = rng.next();
                std::vector<float> got((size_t)oc * m, 0.f), want(got.size(), 0.f);
                const std::vector<float> wp = pack_conv_weights_f32(w.data(), oc, kk, 1);
                k.gemm(wp.data(), a.data(), got.data(), oc, m, kk, bias.data(), m0, mn, act, stride);
                for (int i = 0; i < oc; i++)
                    for (int j = 0; j < mn; j++) {
                        float s = 0.f;
                        for (int t = 0; t < kk; t++) s += w[(size_t)i * kk + t] * a[(size_t)t * stride + j];
                        s += bias[(size_t)i];
                        if (act == 1) s = s / (1.f + std::exp(-s));
                        want[(size_t)i * m + m0 + j] = s;
                    }
                const float d = max_abs_diff(got, want);
                check(d < 2e-4f, "NEON fp32 gemm act=" + std::to_string(act) + " oc=" + std::to_string(oc) +
                                     " mn=" + std::to_string(mn) + " diff=" + std::to_string(d));
            }
        }
    }

    // a_stride != 64 (the 1x1 direct path uses a_stride = H*W)
    for (int mn : {1, 3, 4, 7, 8, 15, 23}) {
        const int oc = 6, kk = 7, stride = 23, m = 64, m0 = 0;
        std::vector<float> w((size_t)oc * kk), a((size_t)kk * stride), bias((size_t)oc);
        for (float& x : w) x = rng.next();
        for (float& x : a) x = rng.next();
        for (float& x : bias) x = rng.next();
        std::vector<float> got((size_t)oc * m, 0.f), want(got.size(), 0.f);
        const std::vector<float> wp = pack_conv_weights_f32(w.data(), oc, kk, 1);
        k.gemm(wp.data(), a.data(), got.data(), oc, m, kk, bias.data(), m0, mn, 0, stride);
        for (int i = 0; i < oc; i++)
            for (int j = 0; j < mn; j++) {
                float s = 0.f;
                for (int t = 0; t < kk; t++) s += w[(size_t)i * kk + t] * a[(size_t)t * stride + j];
                want[(size_t)i * m + j] = s + bias[(size_t)i];
            }
        check(max_abs_diff(got, want) < 2e-4f, "NEON fp32 gemm a_stride=23 mn=" + std::to_string(mn));
    }

    // conv_gemm
    for (int act = 0; act <= 1; act++) {
        for (int oc : {1, 3, 6, 7, 13}) {
            for (int nk : {1, 9, 25}) {
                for (int mn : {1, 3, 4, 7, 8, 15, 31, 64}) {
                    const int stride = 23;
                    std::vector<int> koff((size_t)nk);
                    for (int t = 0; t < nk; t++) koff[(size_t)t] = t * stride;
                    std::vector<float> w((size_t)oc * nk), src((size_t)(nk - 1) * stride + 64),
                        bias((size_t)oc);
                    for (float& x : w) x = rng.next();
                    for (float& x : src) x = rng.next();
                    for (float& x : bias) x = rng.next();
                    std::vector<float> got((size_t)oc * m, 0.f), want(got.size(), 0.f);
                    const std::vector<float> wp = pack_conv_weights_f32(w.data(), oc, nk, 1);
                    k.conv_gemm(wp.data(), src.data(), koff.data(), nk, got.data(), oc, m, bias.data(), mn, act);
                    for (int i = 0; i < oc; i++)
                        for (int j = 0; j < mn; j++) {
                            float s = 0.f;
                            for (int t = 0; t < nk; t++)
                                s += w[(size_t)i * nk + t] * src[(size_t)koff[(size_t)t] + j];
                            s += bias[(size_t)i];
                            if (act == 1) s = s / (1.f + std::exp(-s));
                            want[(size_t)i * m + j] = s;
                        }
                    const float d = max_abs_diff(got, want);
                    check(d < 2e-4f, "NEON fp32 conv_gemm act=" + std::to_string(act) + " oc=" +
                                         std::to_string(oc) + " nk=" + std::to_string(nk) + " mn=" +
                                         std::to_string(mn) + " diff=" + std::to_string(d));
                }
            }
        }
    }

    for (int len : {1, 3, 4, 5, 7, 8, 33, 129}) {
        std::vector<float> ys((size_t)len), ya((size_t)len);
        for (int i = 0; i < len; i++) ys[(size_t)i] = ya[(size_t)i] = rng.next() * 4.f;
        k.silu_inplace(ya.data(), len);
        for (int i = 0; i < len; i++) {
            const float v = ys[(size_t)i];
            ys[(size_t)i] = v / (1.f + std::exp(-v));
        }
        check(max_abs_diff(ys, ya) < 2e-4f, "NEON fp32 silu_inplace len=" + std::to_string(len));
    }
}

void ref_gemm_f16(const uint16_t* w, const uint16_t* a_tile, uint16_t* c, int oc, int m, int k,
                  const uint16_t* bias, int m0, int mn, int act, int a_stride) {
    for (int i = 0; i < oc; i++)
        for (int j = 0; j < mn; j++) {
            float s = 0.f;
            for (int t = 0; t < k; t++)
                s += fp16_to_fp32(w[(size_t)i * k + t]) * fp16_to_fp32(a_tile[(size_t)t * a_stride + j]);
            s += fp16_to_fp32(bias[(size_t)i]);
            if (act == 1) s = s / (1.f + std::exp(-s));
            c[(size_t)i * m + m0 + j] = fp32_to_fp16(s);
        }
}

void ref_gemm_f16acc(const uint16_t* w, const uint16_t* a_tile, uint16_t* c, int oc, int m, int k,
                     const uint16_t* bias, int m0, int mn, int act, int a_stride) {
    for (int i = 0; i < oc; i++)
        for (int j = 0; j < mn; j++) {
            uint16_t acc = 0;
            for (int t = 0; t < k; t++) {
                const float prod = fp16_to_fp32(w[(size_t)i * k + t]) *
                                   fp16_to_fp32(a_tile[(size_t)t * a_stride + j]);
                acc = fp32_to_fp16(fp16_to_fp32(acc) + prod);
            }
            float s = fp16_to_fp32(acc) + fp16_to_fp32(bias[(size_t)i]);
            if (act == 1) s = s / (1.f + std::exp(-s));
            c[(size_t)i * m + m0 + j] = fp32_to_fp16(s);
        }
}

void test_fp16_storage_kernels() {
    const CpuKernels16& k = kernels_neon_f16();
    Rng rng;
    const int m = 80, m0 = 5;
    float worst = 0.f;

    for (int act = 0; act <= 1; act++) {
        for (int oc : {1, 3, 6, 7, 13}) {
            for (int mn : {1, 2, 3, 4, 7, 8, 9, 15, 31, 64}) {
                const int kk = 11, stride = 64;
                std::vector<uint16_t> w((size_t)oc * kk), a((size_t)kk * stride), bias((size_t)oc);
                for (uint16_t& x : w) x = rng.next_h();
                for (uint16_t& x : a) x = rng.next_h();
                for (uint16_t& x : bias) x = rng.next_h();
                std::vector<uint16_t> got((size_t)oc * m, 0), want(got.size(), 0);
                k.gemm(w.data(), a.data(), got.data(), oc, m, kk, bias.data(), m0, mn, act, stride);
                ref_gemm_f16(w.data(), a.data(), want.data(), oc, m, kk, bias.data(), m0, mn, act, stride);
                check(half_close(got, want, 1e-3f, worst),
                      "NEON fp16-storage gemm act=" + std::to_string(act) + " oc=" + std::to_string(oc) +
                          " mn=" + std::to_string(mn) + " worst=" + std::to_string(worst));
            }
        }
    }

    for (int act = 0; act <= 1; act++) {
        for (int oc : {1, 3, 6, 7, 13}) {
            for (int nk : {1, 9, 25}) {
                for (int mn : {1, 3, 4, 7, 8, 15, 31, 64}) {
                    const int stride = 23;
                    std::vector<int> koff((size_t)nk);
                    for (int t = 0; t < nk; t++) koff[(size_t)t] = t * stride;
                    std::vector<uint16_t> w((size_t)oc * nk), src((size_t)(nk - 1) * stride + 64),
                        bias((size_t)oc);
                    for (uint16_t& x : w) x = rng.next_h();
                    for (uint16_t& x : src) x = rng.next_h();
                    for (uint16_t& x : bias) x = rng.next_h();
                    std::vector<uint16_t> got((size_t)oc * m, 0), want(got.size(), 0);
                    k.conv_gemm(w.data(), src.data(), koff.data(), nk, got.data(), oc, m, bias.data(), mn, act);
                    for (int i = 0; i < oc; i++)
                        for (int j = 0; j < mn; j++) {
                            float s = 0.f;
                            for (int t = 0; t < nk; t++)
                                s += fp16_to_fp32(w[(size_t)i * nk + t]) *
                                     fp16_to_fp32(src[(size_t)koff[(size_t)t] + j]);
                            s += fp16_to_fp32(bias[(size_t)i]);
                            if (act == 1) s = s / (1.f + std::exp(-s));
                            want[(size_t)i * m + j] = fp32_to_fp16(s);
                        }
                    check(half_close(got, want, 1e-3f, worst),
                          "NEON fp16-storage conv_gemm act=" + std::to_string(act) + " oc=" +
                              std::to_string(oc) + " nk=" + std::to_string(nk) + " mn=" + std::to_string(mn) +
                              " worst=" + std::to_string(worst));
                }
            }
        }
    }

    for (int len : {1, 3, 4, 5, 7, 8, 33, 129}) {
        std::vector<uint16_t> ys((size_t)len), ya((size_t)len);
        for (int i = 0; i < len; i++) {
            const uint16_t h = rng.next_h();
            ys[(size_t)i] = ya[(size_t)i] = h;
        }
        k.silu_inplace(ya.data(), len);
        for (int i = 0; i < len; i++) {
            const float v = fp16_to_fp32(ys[(size_t)i]);
            ys[(size_t)i] = fp32_to_fp16(v / (1.f + std::exp(-v)));
        }
        check(half_close(ya, ys, 1e-3f, worst),
              "NEON fp16-storage silu_inplace len=" + std::to_string(len) + " worst=" + std::to_string(worst));
    }
}

void test_matmul_kernels() {
    Rng rng;
    const CpuKernels& kf = kernels_neon();
    const CpuKernels16& k16 = kernels_neon_f16();
    check(kf.matmul_block != nullptr, "NEON fp32 matmul_block is present");
    check(k16.matmul_block != nullptr, "NEON fp16 matmul_block is present");
    check(kernels_neon_f16acc().matmul_block != nullptr, "fp16-accumulate kernels expose matmul_block");
    const std::vector<int> ms = {1, 3, 4, 5, 9};
    const std::vector<int> ns = {1, 3, 4, 7, 8, 15, 16, 17, 33, 64};
    const std::vector<int> ks = {1, 5, 16};
    for (int M : ms) {
        for (int N : ns) {
            for (int K : ks) {
                const std::string tag = " M=" + std::to_string(M) + " N=" + std::to_string(N) +
                                        " K=" + std::to_string(K);
                // fp32
                {
                    std::vector<float> a((size_t)M * K), b((size_t)K * N), c((size_t)M * N, 0.f),
                        ref(c.size(), 0.f), scratch((size_t)4 * K);
                    for (float& x : a) x = rng.next();
                    for (float& x : b) x = rng.next();
                    for (int i0 = 0; i0 < M; i0 += 4)
                        kf.matmul_block(a.data(), b.data(), c.data(), K, N, i0, std::min(4, M - i0), scratch.data());
                    for (int i = 0; i < M; i++)
                        for (int j = 0; j < N; j++) {
                            float s = 0.f;
                            for (int kk = 0; kk < K; kk++) s += a[(size_t)i * K + kk] * b[(size_t)kk * N + j];
                            ref[(size_t)i * N + j] = s;
                        }
                    const float d = max_abs_diff(c, ref);
                    check(d < 2e-4f, "NEON fp32 matmul_block" + tag + " diff=" + std::to_string(d));
                }
                // fp16 storage / fp32 accumulate
                {
                    std::vector<uint16_t> a((size_t)M * K), b((size_t)K * N), c((size_t)M * N, 0),
                        ref(c.size(), 0);
                    std::vector<float> scratch((size_t)4 * K);
                    for (uint16_t& x : a) x = rng.next_h();
                    for (uint16_t& x : b) x = rng.next_h();
                    for (int i0 = 0; i0 < M; i0 += 4)
                        k16.matmul_block(a.data(), b.data(), c.data(), K, N, i0, std::min(4, M - i0), scratch.data());
                    for (int i = 0; i < M; i++)
                        for (int j = 0; j < N; j++) {
                            float s = 0.f;
                            for (int kk = 0; kk < K; kk++)
                                s += fp16_to_fp32(a[(size_t)i * K + kk]) * fp16_to_fp32(b[(size_t)kk * N + j]);
                            ref[(size_t)i * N + j] = fp32_to_fp16(s);
                        }
                    float worst = 0.f;
                    check(half_close(c, ref, 1e-3f, worst),
                          "NEON fp16 matmul_block" + tag + " worst=" + std::to_string(worst));
                }
            }
        }
    }
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
void test_fp16acc_kernels() {
    const CpuKernels16& k = kernels_neon_f16acc();
    check(k.w_packed, "fp16-accumulate kernels expect packed weights");
    Rng rng;
    const int m = 80, m0 = 5;
    float worst = 0.f;
    for (int act = 0; act <= 1; act++) {
        for (int oc : {1, 4, 8, 9, 13}) {
            for (int mn : {1, 3, 4, 7, 8, 9, 12, 16, 20, 31, 40, 64}) {
                const int kk = 11, stride = 64;
                std::vector<uint16_t> w((size_t)oc * kk), a((size_t)kk * stride), bias((size_t)oc);
                for (uint16_t& x : w) x = rng.next_h();
                for (uint16_t& x : a) x = rng.next_h();
                for (uint16_t& x : bias) x = rng.next_h();
                std::vector<uint16_t> got((size_t)oc * m, 0), want(got.size(), 0);
                const std::vector<uint16_t> wp = pack_conv_weights_f16(w.data(), oc, kk, 1);
                k.gemm(wp.data(), a.data(), got.data(), oc, m, kk, bias.data(), m0, mn, act, stride);
                ref_gemm_f16acc(w.data(), a.data(), want.data(), oc, m, kk, bias.data(), m0, mn, act, stride);
                check(half_close(got, want, 2e-2f, worst),
                      "NEON fp16-acc gemm act=" + std::to_string(act) + " oc=" + std::to_string(oc) +
                          " mn=" + std::to_string(mn) + " worst=" + std::to_string(worst));
            }
        }
    }
    for (int act = 0; act <= 1; act++) {
        for (int oc : {1, 8, 9, 13}) {
            for (int nk : {1, 9, 25}) {
                for (int mn : {1, 4, 7, 8, 16, 20, 31, 40, 64}) {
                    const int stride = 23;
                    std::vector<int> koff((size_t)nk);
                    for (int t = 0; t < nk; t++) koff[(size_t)t] = t * stride;
                    std::vector<uint16_t> w((size_t)oc * nk), src((size_t)(nk - 1) * stride + 64),
                        bias((size_t)oc);
                    for (uint16_t& x : w) x = rng.next_h();
                    for (uint16_t& x : src) x = rng.next_h();
                    for (uint16_t& x : bias) x = rng.next_h();
                    std::vector<uint16_t> got((size_t)oc * m, 0), want(got.size(), 0);
                    const std::vector<uint16_t> wp = pack_conv_weights_f16(w.data(), oc, nk, 1);
                    k.conv_gemm(wp.data(), src.data(), koff.data(), nk, got.data(), oc, m, bias.data(), mn, act);
                    for (int i = 0; i < oc; i++)
                        for (int j = 0; j < mn; j++) {
                            uint16_t acc = 0;
                            for (int t = 0; t < nk; t++) {
                                const float prod = fp16_to_fp32(w[(size_t)i * nk + t]) *
                                                   fp16_to_fp32(src[(size_t)koff[(size_t)t] + j]);
                                acc = fp32_to_fp16(fp16_to_fp32(acc) + prod);
                            }
                            float s = fp16_to_fp32(acc) + fp16_to_fp32(bias[(size_t)i]);
                            if (act == 1) s = s / (1.f + std::exp(-s));
                            want[(size_t)i * m + j] = fp32_to_fp16(s);
                        }
                    check(half_close(got, want, 2e-2f, worst),
                          "NEON fp16-acc conv_gemm act=" + std::to_string(act) + " oc=" +
                              std::to_string(oc) + " nk=" + std::to_string(nk) + " mn=" + std::to_string(mn) +
                              " worst=" + std::to_string(worst));
                }
            }
        }
    }
}
#endif

}  // namespace

int main() {
    try {
        test_targets_and_selection();
        test_conversions();
        test_fp32_kernels();
        test_fp16_storage_kernels();
        test_matmul_kernels();
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        test_fp16acc_kernels();
#endif
    } catch (const std::exception& e) {
        std::cerr << "FAIL: unexpected exception: " << e.what() << '\n';
        return 1;
    }
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
