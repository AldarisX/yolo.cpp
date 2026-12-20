#include "cpu_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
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

void test_selection() {
    CpuFeatures none;
    expect_throw([&] { (void)cpu_select_kernels(kCpuTargetAuto, none); }, "auto rejects CPU without SIMD");
    expect_throw([&] { (void)cpu_select_kernels(kCpuTargetAvx512, none); }, "AVX-512 rejects CPU without SIMD");
    expect_throw([&] { (void)cpu_select_kernels(kCpuTargetAvx2, none); }, "AVX2 rejects CPU without SIMD");
    expect_throw([&] { (void)cpu_select_kernels(kCpuTargetSse42, none); }, "SSE4.2 rejects CPU without SIMD");

    CpuFeatures sse;
    sse.sse42 = true;
    check(std::string(cpu_select_kernels(kCpuTargetAuto, sse).name) == "sse4.2", "auto selects SSE4.2");
    check(std::string(cpu_select_kernels(kCpuTargetAvx512, sse).name) == "sse4.2", "AVX-512 falls to SSE4.2");
    check(std::string(cpu_select_kernels(kCpuTargetAvx2, sse).name) == "sse4.2", "AVX2 falls to SSE4.2");

    CpuFeatures avx2 = sse;
    avx2.avx2 = true;
    check(std::string(cpu_select_kernels(kCpuTargetAuto, avx2).name) == "avx2", "auto selects AVX2");
    check(std::string(cpu_select_kernels(kCpuTargetAvx512, avx2).name) == "avx2", "AVX-512 falls to AVX2");
    check(std::string(cpu_select_kernels(kCpuTargetSse42, avx2).name) == "sse4.2", "explicit SSE4.2 stays SSE4.2");

    CpuFeatures avx512 = avx2;
    avx512.avx512 = true;
    check(std::string(cpu_select_kernels(kCpuTargetAuto, avx512).name) == "avx512", "auto selects AVX-512");
    check(std::string(cpu_select_kernels(kCpuTargetAvx2, avx512).name) == "avx2", "explicit AVX2 stays AVX2");
    expect_throw([&] { (void)cpu_select_kernels(99, avx512); }, "invalid CPU target is rejected");
}

struct Rng {
    uint32_t state = 0x12345678u;
    float next() {
        state = state * 1664525u + 1013904223u;
        return (float)((int32_t)(state >> 8) - 8388608) / 8388608.0f;
    }
};

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float d = 0.f;
    for (size_t i = 0; i < a.size(); i++) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
}

void test_gemm_and_conv(const CpuKernels& sse, const CpuKernels& avx2) {
    Rng rng;
    const int m = 80, m0 = 5;
    for (int act = 0; act <= 1; act++) {
        for (int oc : {1, 3, 6, 7, 13}) {
            for (int mn : {1, 2, 3, 4, 7, 8, 9, 15, 20, 31, 40, 64}) {
                const int k = 11, stride = 64;
                std::vector<float> w((size_t)oc * k), a((size_t)k * stride), bias((size_t)oc);
                for (float& x : w) x = rng.next();
                for (float& x : a) x = rng.next();
                for (float& x : bias) x = rng.next();
                std::vector<float> cs((size_t)oc * m, 0.f), ca(cs.size(), 0.f);
                sse.gemm(w.data(), a.data(), cs.data(), oc, m, k, bias.data(), m0, mn, act, stride);
                avx2.gemm(w.data(), a.data(), ca.data(), oc, m, k, bias.data(), m0, mn, act, stride);
                check(max_diff(cs, ca) < 2e-4f,
                      "GEMM SSE4.2 matches AVX2 act=" + std::to_string(act) + " oc=" + std::to_string(oc) +
                          " mn=" + std::to_string(mn));
            }
        }
    }

    const int nk = 9, stride = 23;
    std::vector<int> koff((size_t)nk);
    for (int k = 0; k < nk; k++) koff[(size_t)k] = k * stride;
    for (int act = 0; act <= 1; act++) {
        for (int oc : {1, 4, 7, 11}) {
            for (int mn : {1, 3, 4, 7, 8, 15, 20, 31, 32, 40, 47}) {
                std::vector<float> w((size_t)oc * nk), src((size_t)(nk - 1) * stride + 64), bias((size_t)oc);
                for (float& x : w) x = rng.next();
                for (float& x : src) x = rng.next();
                for (float& x : bias) x = rng.next();
                std::vector<float> cs((size_t)oc * m, 0.f), ca(cs.size(), 0.f);
                sse.conv_gemm(w.data(), src.data(), koff.data(), nk, cs.data(), oc, m, bias.data(), mn, act);
                avx2.conv_gemm(w.data(), src.data(), koff.data(), nk, ca.data(), oc, m, bias.data(), mn, act);
                check(max_diff(cs, ca) < 2e-4f,
                      "conv_gemm SSE4.2 matches AVX2 act=" + std::to_string(act) + " oc=" + std::to_string(oc) +
                          " mn=" + std::to_string(mn));
            }
        }
    }

    for (int n : {1, 3, 4, 5, 7, 8, 33, 129}) {
        std::vector<float> ys((size_t)n), ya((size_t)n);
        for (int i = 0; i < n; i++) ys[(size_t)i] = ya[(size_t)i] = rng.next() * 4.f;
        sse.silu_inplace(ys.data(), n);
        avx2.silu_inplace(ya.data(), n);
        check(max_diff(ys, ya) < 1e-5f, "SiLU SSE4.2 matches AVX2 n=" + std::to_string(n));
    }
}

void wino_in_ref(const float* src, int iw, int ix0, float* v, long long pstride, int jj) {
    for (int tile = 0; tile < 16; tile++) {
        float d[4][4];
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) d[r][c] = src[(size_t)r * iw + ix0 + 2 * tile + c];
        float u[4][4];
        for (int c = 0; c < 4; c++) {
            u[0][c] = d[0][c] - d[2][c];
            u[1][c] = d[1][c] + d[2][c];
            u[2][c] = d[2][c] - d[1][c];
            u[3][c] = d[1][c] - d[3][c];
        }
        for (int r = 0; r < 4; r++) {
            const float a0 = u[r][0], a1 = u[r][1], a2 = u[r][2], a3 = u[r][3];
            v[(size_t)(r * 4 + 0) * pstride + jj + tile] = a0 - a2;
            v[(size_t)(r * 4 + 1) * pstride + jj + tile] = a1 + a2;
            v[(size_t)(r * 4 + 2) * pstride + jj + tile] = a2 - a1;
            v[(size_t)(r * 4 + 3) * pstride + jj + tile] = a1 - a3;
        }
    }
}

void wino_out_ref(const float* m, long long pstride, long long t, float* y, long long ow, float bias) {
    for (int tile = 0; tile < 16; tile++) {
        float mm[4][4];
        for (int p = 0; p < 16; p++) mm[p >> 2][p & 3] = m[(size_t)p * pstride + t + tile];
        float tmp[4][2];
        for (int r = 0; r < 4; r++) {
            tmp[r][0] = mm[r][0] + mm[r][1] + mm[r][2];
            tmp[r][1] = mm[r][1] - mm[r][2] - mm[r][3];
        }
        y[2 * tile] = tmp[0][0] + tmp[1][0] + tmp[2][0] + bias;
        y[2 * tile + 1] = tmp[0][1] + tmp[1][1] + tmp[2][1] + bias;
        y[ow + 2 * tile] = tmp[1][0] - tmp[2][0] - tmp[3][0] + bias;
        y[ow + 2 * tile + 1] = tmp[1][1] - tmp[2][1] - tmp[3][1] + bias;
    }
}

void test_matmul_avx512(const CpuKernels& k) {
    Rng rng;
    for (int M : {1, 3, 7, 8, 9, 17}) {
        for (int K : {1, 5, 32}) {
            for (int N : {1, 7, 15, 16, 17, 31, 32, 33, 40, 65}) {
                std::vector<float> a((size_t)M * K), b((size_t)K * N), c((size_t)M * N, 0.f),
                    ref((size_t)M * N, 0.f);
                for (float& x : a) x = rng.next();
                for (float& x : b) x = rng.next();
                k.matmul_rows(a.data(), b.data(), c.data(), M, K, N, 0, M);
                for (int i = 0; i < M; i++)
                    for (int j = 0; j < N; j++) {
                        float s = 0.f;
                        for (int kk = 0; kk < K; kk++) s += a[(size_t)i * K + kk] * b[(size_t)kk * N + j];
                        ref[(size_t)i * N + j] = s;
                    }
                check(max_diff(c, ref) < 1e-5f,
                      "AVX-512 matmul rows matches reference M=" + std::to_string(M) + " K=" + std::to_string(K) +
                          " N=" + std::to_string(N));
            }
        }
    }
}

void test_deinterleave_avx512(const CpuKernels& k) {
    Rng rng;
    for (int iw : {1, 2, 3, 5, 20, 31, 32, 33, 40, 80, 160, 320}) {
        for (int nh : {1, 2, 3, 12, 42, 100, 180}) {
            std::vector<float> src((size_t)iw), pe((size_t)nh, 7.f), po((size_t)nh, 7.f);
            std::vector<float> re((size_t)nh, 7.f), ro((size_t)nh, 7.f);
            for (float& x : src) x = rng.next();
            k.deinterleave_row(src.data(), iw, pe.data(), po.data(), nh);
            for (int i = 0; i < nh; i++) {
                const int ce = 2 * (i - 1), co = ce + 1;
                re[(size_t)i] = (ce >= 0 && ce < iw) ? src[(size_t)ce] : 0.f;
                ro[(size_t)i] = (co >= 0 && co < iw) ? src[(size_t)co] : 0.f;
            }
            check(std::memcmp(pe.data(), re.data(), sizeof(float) * (size_t)nh) == 0 &&
                      std::memcmp(po.data(), ro.data(), sizeof(float) * (size_t)nh) == 0,
                  "AVX-512 deinterleave matches reference iw=" + std::to_string(iw) + " nh=" + std::to_string(nh));
        }
    }
}

void test_dw3x3_avx512(const CpuKernels& k) {
    Rng rng;
    for (int H : {1, 2, 3, 5, 20, 40, 80}) {
        for (int W : {1, 2, 3, 15, 16, 17, 20, 31, 40, 80}) {
            for (int act = 0; act <= 1; act++) {
                std::vector<float> x((size_t)H * W), w(9), y((size_t)H * W), ref((size_t)H * W);
                for (float& v : x) v = rng.next();
                for (float& v : w) v = rng.next() * 0.5f;
                const float bias = rng.next();
                k.dw3x3_channel(x.data(), w.data(), bias, y.data(), H, W, act);
                for (int oy = 0; oy < H; oy++)
                    for (int ox = 0; ox < W; ox++) {
                        float s = bias;
                        for (int ky = 0; ky < 3; ky++) {
                            const int iy = oy + ky - 1;
                            if (iy < 0 || iy >= H) continue;
                            for (int kx = 0; kx < 3; kx++) {
                                const int ix = ox + kx - 1;
                                if (ix < 0 || ix >= W) continue;
                                s += x[(size_t)iy * W + ix] * w[ky * 3 + kx];
                            }
                        }
                        if (act == 1) s = s / (1.f + std::exp(-s));
                        ref[(size_t)oy * W + ox] = s;
                    }
                const float d = max_diff(y, ref);
                if (act == 0)
                    check(d == 0.f, "AVX-512 depthwise act=0 bitwise H=" + std::to_string(H) + " W=" + std::to_string(W));
                else
                    check(d < 2e-5f, "AVX-512 depthwise act=1 close H=" + std::to_string(H) + " W=" + std::to_string(W));
            }
        }
    }
}

void test_winograd(const CpuKernels& sse) {
    Rng rng;
    const int iw = 80;
    std::vector<float> src((size_t)4 * iw);
    for (float& x : src) x = rng.next();
    const long long pstride = 24;
    const int jj = 2;
    std::vector<float> vs((size_t)16 * pstride, 0.f), vr((size_t)16 * pstride, 0.f);
    sse.wino_in16(src.data(), iw, 3, vs.data(), pstride, jj);
    wino_in_ref(src.data(), iw, 3, vr.data(), pstride, jj);
    check(max_diff(vs, vr) < 1e-6f, "Winograd input transform SSE4.2 matches reference");

    const long long mstride = 40, t = 5;
    const long long ow = 40;
    std::vector<float> mm((size_t)16 * mstride);
    for (float& x : mm) x = rng.next();
    std::vector<float> ys((size_t)2 * ow, 0.f), yr((size_t)2 * ow, 0.f);
    sse.wino_out16(mm.data(), mstride, t, ys.data(), ow, 0.25f);
    wino_out_ref(mm.data(), mstride, t, yr.data(), ow, 0.25f);
    check(max_diff(ys, yr) < 2e-6f, "Winograd output transform SSE4.2 matches reference");
}

}  // namespace

int main() {
    test_selection();
    const CpuFeatures detected = cpu_detect_features();
    if (detected.sse42) {
        const CpuKernels& sse = kernels_sse42();
        test_winograd(sse);
        if (detected.avx2) test_gemm_and_conv(sse, kernels_avx2());
        if (detected.avx512) test_gemm_and_conv(sse, kernels_avx512());
        if (detected.avx512 && kernels_avx512().matmul_rows) test_matmul_avx512(kernels_avx512());
        if (detected.avx512 && kernels_avx512().deinterleave_row) test_deinterleave_avx512(kernels_avx512());
        if (detected.avx512 && kernels_avx512().dw3x3_channel) test_dw3x3_avx512(kernels_avx512());
    } else {
        std::cerr << "SKIP: current CPU has no SSE4.2; simulated selection tests still ran\n";
    }
    if (failures) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "CPU kernel tests passed\n";
    return 0;
}