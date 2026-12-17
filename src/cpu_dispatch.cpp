// cpu_dispatch.cpp - CPUID based ISA detection and kernel selection
#include "cpu_kernels.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#define YOLO_X86_CPU 1
#else
#define YOLO_X86_CPU 0
#endif

namespace yolo {

namespace {

#if YOLO_X86_CPU
#if defined(_MSC_VER)
void cpuid_query(int out[4], unsigned leaf, unsigned subleaf) { __cpuidex(out, leaf, subleaf); }
unsigned long long read_xcr0() { return _xgetbv(0); }
#else
void cpuid_query(int out[4], unsigned leaf, unsigned subleaf) {
    __cpuid_count(leaf, subleaf, out[0], out[1], out[2], out[3]);
}
unsigned long long read_xcr0() {
    unsigned eax = 0, edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((unsigned long long)edx << 32) | eax;
}
#endif
#endif

CpuFeatures normalize_features(CpuFeatures f) {
    if (f.avx512) f.avx2 = true;
    if (f.avx2) f.sse42 = true;
    return f;
}

const char* target_name(int cpu_target) {
    switch (cpu_target) {
        case kCpuTargetAuto: return "auto";
        case kCpuTargetAvx512: return "AVX-512";
        case kCpuTargetAvx2: return "AVX2";
        case kCpuTargetSse42: return "SSE4.2";
        default: return "invalid CPU target";
    }
}

[[noreturn]] void unsupported_target(int cpu_target, const CpuFeatures& info) {
    const std::string available = cpu_isa_report(info);
    throw std::runtime_error(std::string("CPU target ") + target_name(cpu_target) + " is not supported (available: " +
                             available + ")");
}

}  // namespace

CpuFeatures cpu_detect_features() {
    CpuFeatures info;
#if YOLO_X86_CPU
    int regs[4] = {0, 0, 0, 0};
    cpuid_query(regs, 0, 0);
    const int max_leaf = regs[0];
    if (max_leaf < 1) return info;

    cpuid_query(regs, 1, 0);
    const bool sse = (regs[3] & (1 << 25)) != 0;
    const bool sse2 = (regs[3] & (1 << 26)) != 0;
    const bool sse42 = (regs[2] & (1 << 20)) != 0;
    const bool fma = (regs[2] & (1 << 12)) != 0;
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    info.sse42 = sse && sse2 && sse42;

    unsigned long long xcr0 = 0;
    if (osxsave) xcr0 = read_xcr0();
    const bool ymm_ok = osxsave && ((xcr0 & 0x6) == 0x6);   // XMM + YMM state
    const bool zmm_ok = osxsave && ((xcr0 & 0xE6) == 0xE6); // + opmask + ZMM state

    bool avx2 = false, avx512f = false, avx512bw = false;
    if (max_leaf >= 7 && avx && ymm_ok) {
        cpuid_query(regs, 7, 0);
        avx2 = (regs[1] & (1 << 5)) != 0;
        avx512f = (regs[1] & (1 << 16)) != 0 && zmm_ok;
        avx512bw = (regs[1] & (1 << 30)) != 0 && avx512f;
    }
    info.avx2 = info.sse42 && avx && fma && ymm_ok && avx2;
    info.avx512 = info.avx2 && avx512f && avx512bw;
#endif
    return info;
}

std::string cpu_isa_report(const CpuFeatures& raw) {
    const CpuFeatures i = normalize_features(raw);
    std::string s;
    if (i.avx512) s += "avx512 ";
    if (i.avx2) s += "avx2 ";
    if (i.sse42) s += "sse4.2 ";
    if (!s.empty() && s.back() == ' ') s.pop_back();
    return s.empty() ? "none" : s;
}

std::string cpu_isa_report() { return cpu_isa_report(cpu_detect_features()); }

const CpuKernels& cpu_select_kernels(int cpu_target, const CpuFeatures& raw) {
    const CpuFeatures info = normalize_features(raw);
    switch (cpu_target) {
        case kCpuTargetSse42:
            if (info.sse42) return kernels_sse42();
            unsupported_target(cpu_target, info);
        case kCpuTargetAvx2:
            if (info.avx2) return kernels_avx2();
            if (info.sse42) return kernels_sse42();
            unsupported_target(cpu_target, info);
        case kCpuTargetAvx512:
            if (info.avx512) return kernels_avx512();
            if (info.avx2) return kernels_avx2();
            if (info.sse42) return kernels_sse42();
            unsupported_target(cpu_target, info);
        case kCpuTargetAuto:
            if (info.avx512) return kernels_avx512();
            if (info.avx2) return kernels_avx2();
            if (info.sse42) return kernels_sse42();
            unsupported_target(cpu_target, info);
        default:
            throw std::invalid_argument(std::string("invalid CPU device index ") + std::to_string(cpu_target) +
                                        "; use -1=auto, 0=AVX-512, 1=AVX2, 2=SSE4.2");
    }
}

const CpuKernels& cpu_select_kernels(int cpu_target) {
    static const CpuFeatures detected = cpu_detect_features();
    if (cpu_target != kCpuTargetAuto) return cpu_select_kernels(cpu_target, detected);

    const char* forced = getenv("YOLO_CPU");
    if (forced && *forced) {
        int forced_target = -99;
        if (std::strcmp(forced, "avx512") == 0) forced_target = kCpuTargetAvx512;
        else if (std::strcmp(forced, "avx2") == 0) forced_target = kCpuTargetAvx2;
        else if (std::strcmp(forced, "sse4.2") == 0 || std::strcmp(forced, "sse42") == 0)
            forced_target = kCpuTargetSse42;
        try {
            if (forced_target != -99) return cpu_select_kernels(forced_target, detected);
        } catch (const std::exception&) {
            // Debug override is best-effort; fall through to automatic highest-supported selection.
        }
        fprintf(stderr, "warning: YOLO_CPU=%s is not supported on this CPU (%s), using auto\n", forced,
                cpu_isa_report(detected).c_str());
    }
    return cpu_select_kernels(kCpuTargetAuto, detected);
}

}  // namespace yolo