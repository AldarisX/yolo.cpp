// cpu_backend.cpp - CpuBackend orchestration, registration and lifetime.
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

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <set>
#include <string>
#endif

namespace yolo {

namespace {

// Default worker count: physical cores. SMT siblings share the FP/vector units, so an
// AVX2 GEMM pool sized to the logical count oversubscribes the cores and measured slower
// (Ryzen 7 5800X3D, 8C/16T: best.pt 37.05 -> 31.61 ms, yolov8n 36.58 -> 32.57 ms).
// Mirrors ncnn's get_physical_big_cpu_count() default for Option::num_threads.
int default_cpu_threads() {
    const int logical = (int)std::thread::hardware_concurrency();
#if defined(_WIN32)
    DWORD len = 0;
    if (!GetLogicalProcessorInformation(nullptr, &len) && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
        std::vector<BYTE> buf(len);
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION>(buf.data());
        if (GetLogicalProcessorInformation(info, &len)) {
            const DWORD n = len / (DWORD)sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
            int cores = 0;
            for (DWORD i = 0; i < n; i++)
                if (info[i].Relationship == RelationProcessorCore) cores++;
            if (cores > 0) return cores;
        }
    }
#elif defined(__linux__)
    std::set<std::string> cores;
    for (int i = 0; i < logical; i++) {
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
    return logical > 0 ? logical : 1;
}

}  // namespace

CpuBackend::CpuBackend(int threads, int cpu_target, bool int8, bool protect_sensitive)
    : kernels_(&cpu_select_kernels(cpu_target)),
      pool_(std::make_unique<Pool>([&] {
          int n = threads > 0 ? threads : default_cpu_threads();
          // The int8 path fans out into several small phases per convolution; on many-core
          // CPUs more than eight workers costs more in pool synchronisation than it saves.
          if (int8 && threads <= 0 && n > 8) n = 8;
          return n;
      }())),
      int8_(int8), protect_sensitive_(protect_sensitive), requested_threads_(threads) {
    int8_avx2_ = int8_ && (std::strcmp(kernels_->name, "avx2") == 0 ||
                           std::strcmp(kernels_->name, "avx512") == 0);
    int8_vnni_ = int8_ && std::strcmp(kernels_->name, "avx512") == 0 &&
                 cpu_detect_features().avx512vnni;
}

const char* CpuBackend::name() const { return name_.c_str(); }

void CpuBackend::prepare(Model& m) {
        model_ = &m;
        if (int8_ && requested_threads_ <= 0) {
            size_t weights = 0;
            for (const Tensor& t : m.tensors)
                if (t.kind == TensorKind::Weight) weights += t.host.size();
            // Small detectors are synchronisation-bound and prefer eight workers; medium
            // and large detectors are compute-bound and scale to all physical cores.
            const int want = (weights <= 12000000 && default_cpu_threads() > 8) ? 8 : default_cpu_threads();
            if ((int)pool_->size() != want) pool_ = std::make_unique<Pool>(want);
        }
        hints_ = plan_concat_sink(m, m.layer_out);
        name_ = int8_ ? std::string("cpu8 (") + kernels_->name + ", " + cpu_isa_report() +
                            ", int8 conv + dynamic act, fp32 boundaries)"
                      : std::string("cpu (") + kernels_->name + ", " + cpu_isa_report() + ", fp32)";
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
        // Channel-axis Split outputs on a single-sample tensor are contiguous slices of the
        // input, so consumers can read the source buffer at an offset instead of copying.
        view_.clear();
        const bool split_alias = !getenv("YOLO_CPU_SPLIT_ALIAS") || std::string(getenv("YOLO_CPU_SPLIT_ALIAS")) != "0";
        for (const Node& nd : m.g.nodes) {
            if (!split_alias) break;
            if (nd.op != Op::Split || nd.axis != 1) continue;
            const TensorDesc in = m.D(nd.in[0]);
            if (in.n != 1) continue;
            for (const CopyRun& r : split_runs(m, nd)) {
                CpuView v;
                v.base = nd.in[0];
                v.off = r.src_base;
                auto parent = view_.find(v.base);
                if (parent != view_.end()) {
                    v.off += parent->second.off;
                    v.base = parent->second.base;
                }
                view_[r.dst] = v;
            }
        }
        if (!view_.empty() && getenv("YOLO_INFO"))
            fprintf(stderr, "cpu: %zu split tensors aliased instead of copied\n", view_.size());
        {
            size_t need = 0;
            for (auto& nd : m.g.nodes) {
                if (nd.op != Op::Conv) continue;
                const ConvAttrs& ca = nd.conv;
                const TensorDesc& ci = m.D(nd.in[0]);
                const TensorDesc& co = m.D(nd.out[0]);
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
        }
        if (int8_) prepare_cpu_int8(m);
        else prepare_winograd(m);
    }

void CpuBackend::set_input(int tid, const float* data) {
        std::memcpy(act(tid), data, sizeof(float) * (size_t)n(tid));
    }

void CpuBackend::run() {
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

void CpuBackend::get(int tid, float* dst) {
        std::memcpy(dst, act(tid), sizeof(float) * (size_t)n(tid));
    }

std::vector<Timing> CpuBackend::timings() const { return timings_; }

double CpuBackend::now_ms() {
        using clock = std::chrono::high_resolution_clock;
        return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
    }

size_t CpuBackend::max_col_elems(const Model& m) {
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

void CpuBackend::par(int count, const std::function<void(int)>& fn) { pool_->run(count, fn); }

float* CpuBackend::act(int tid) {
    int64_t off = 0;
    int t = tid;
    auto it = view_.find(t);
    while (it != view_.end()) {
        off += it->second.off;
        t = it->second.base;
        it = view_.find(t);
    }
    return act_[(size_t)t].data() + off;
}

int64_t CpuBackend::n(int tid) const { return model_->D(tid).elems(); }

static std::unique_ptr<Backend> create_cpu_backend(const BackendOptions& o) {
    return std::make_unique<CpuBackend>(o.threads, o.cpu_target);
}

static std::vector<DeviceInfo> list_cpu_devices() {
    const char* names[3] = {"CPU (AVX-512)", "CPU (AVX2)", "CPU (SSE4.2)"};
    const char* isa[3] = {"avx512", "avx2", "sse4.2"};
    std::vector<DeviceInfo> out;
    for (int i = 0; i < 3; i++) {
        DeviceInfo d;
        d.backend = "cpu";
        d.index = i;
        d.name = names[i];
        d.type = "cpu";
        d.isa = isa[i];
        out.push_back(std::move(d));
    }
    return out;
}

void register_cpu_backend(BackendRegistry& reg) {
    reg.add(BackendDescriptor{"cpu", {}, list_cpu_devices, create_cpu_backend});
}

}  // namespace yolo
