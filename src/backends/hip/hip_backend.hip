// backend_hip.hip - ROCm/HIP backend.
//
// Convolution: MIOpen (Solution API, per-shape timing) with an im2col + hipBLAS fallback.
// MatMul: hipBLAS strided-batched GEMM (attention).
// Everything else: small purpose-built kernels.
#include "yolo/backend.h"
#include "core/base.h"
#include "graph/layout.h"
#include "graph/optimize.h"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hip/hip_fp16.h>
#include <miopen/miopen.h>
#include <hipdnn_frontend.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#define HIP_CHECK(x)                                                                    \
    do {                                                                                \
        hipError_t e_ = (x);                                                            \
        if (e_ != hipSuccess) fail(strfmt("%s failed: %s", #x, hipGetErrorString(e_))); \
    } while (0)
#define BLAS_CHECK(x)                                                                     \
    do {                                                                                  \
        hipblasStatus_t e_ = (x);                                                         \
        if (e_ != HIPBLAS_STATUS_SUCCESS) fail(strfmt("%s failed: %d", #x, (int)e_));     \
    } while (0)
#define MIO_CHECK(x)                                                                      \
    do {                                                                                  \
        miopenStatus_t e_ = (x);                                                          \
        if (e_ != miopenStatusSuccess) fail(strfmt("%s failed: %d", #x, (int)e_));        \
    } while (0)

namespace yolo {

// hipblasHalf is a plain 16-bit word in this ROCm build (not __half), so scalar 1.0/0.0
// arguments have to be bit-copied rather than cast.
static inline hipblasHalf hblas_half(float v) {
    const __half h = __float2half(v);
    hipblasHalf r = 0;
    std::memcpy(&r, &h, sizeof(r));
    return r;
}

#include "kernels.hip.inc"

class HipBackend : public Backend {
public:
    struct ConvKey {
        int n, c, h, w, k, kh, kw, sh, sw, ph, pw, dh, dw, g;
        bool operator<(const ConvKey& o) const {
            return std::tie(n, c, h, w, k, kh, kw, sh, sw, ph, pw, dh, dw, g) <
                   std::tie(o.n, o.c, o.h, o.w, o.k, o.kh, o.kw, o.sh, o.sw, o.ph, o.pw, o.dh, o.dw, o.g);
        }
    };
    struct MioEntry {
        miopenTensorDescriptor_t xd = nullptr, wd = nullptr, yd = nullptr;
        miopenConvolutionDescriptor_t cd = nullptr;
        uint64_t sol = 0;
        size_t ws = 0;
        float ms = 0.f;
        int kind = 0;  // 0 = miopen fp32, 1 = direct kernel, 2 = miopen fp16
    };
    // hipDNN plan for one conv shape. Building it costs ~0.1 ms, so no on-disk cache is needed.
    struct DnnEntry {
        std::shared_ptr<hipdnn_frontend::graph::Graph> graph;
        int64_t ws = 0;
    };

    ~HipBackend() override {

        dnn_plan_.clear();
        if (dnn_) hipdnnDestroy(dnn_);
        if (dnn_ws_) hipFree(dnn_ws_);
        for (auto& kv : miopen_plan_) {
            if (kv.second.xd) miopenDestroyTensorDescriptor(kv.second.xd);
            if (kv.second.wd) miopenDestroyTensorDescriptor(kv.second.wd);
            if (kv.second.yd) miopenDestroyTensorDescriptor(kv.second.yd);
            if (kv.second.cd) miopenDestroyConvolutionDescriptor(kv.second.cd);
        }
        if (miopen_) miopenDestroy(miopen_);
        if (ws_) hipFree(ws_);
        if (blas_) hipblasDestroy(blas_);
        if (col_) hipFree(col_);
        if (d_odim_) hipFree(d_odim_);
        if (d_perm_) hipFree(d_perm_);
        if (d_instride_) hipFree(d_instride_);
        for (void* p : dev_)
            if (p) hipFree(p);
    }

    const char* name() const override { return name_.c_str(); }
    void request_timings(bool on) override { prof_ = on; }

    void prepare(Model& m) override {
        model_ = &m;
        hints_ = plan_concat_sink(m, m.layer_out);
        fp16_ = m.meta.fp16;
        scalar_elem_ = getenv("YOLO_HIP_SCALAR_ELEM") != nullptr &&
                       std::string(getenv("YOLO_HIP_SCALAR_ELEM")) != "0";
        HIP_CHECK(hipGetDevice(&dev_id_));
        if (getenv("YOLO_INFO")) fprintf(stderr, "hip: getDevice ok (%d)\n", dev_id_);

        BLAS_CHECK(hipblasCreate(&blas_));
        BLAS_CHECK(hipblasSetStream(blas_, stream_));  // GEMM must be ordered with the frame's stream
        if (getenv("YOLO_INFO")) fprintf(stderr, "hip: hipblasCreate ok\n");
        dev_.assign(m.tensors.size(), nullptr);
        std::vector<__half> tmp;
        for (size_t i = 0; i < m.tensors.size(); i++) {
            auto& t = m.tensors[i];
            const size_t n = (size_t)t.desc.elems();
            HIP_CHECK(hipMalloc(&dev_[i], elemsize() * n));
            // weights and biases are uploaded once; in fp16 mode they are packed as half here,
            // so the convolution path never converts them again
            if (t.kind == TensorKind::Weight || t.kind == TensorKind::Bias) {
                if (fp16_) {
                    tmp.resize(n);
                    for (size_t k = 0; k < n; k++) tmp[k] = __float2half(t.host[k]);
                    HIP_CHECK(hipMemcpy(dev_[i], tmp.data(), elemsize() * n, hipMemcpyHostToDevice));
                } else {
                    HIP_CHECK(hipMemcpy(dev_[i], t.host.data(), elemsize() * n, hipMemcpyHostToDevice));
                }
            }
        }
        if (getenv("YOLO_INFO")) fprintf(stderr, "hip: %zu tensor allocations done\n", dev_.size());
        col_ = nullptr;
        col_elems_ = max_col_elems(m) + 64;
        HIP_CHECK(hipMalloc(&col_, elemsize() * col_elems_));
        HIP_CHECK(hipMalloc(&d_odim_, sizeof(int) * 4));
        HIP_CHECK(hipMalloc(&d_perm_, sizeof(int) * 4));
        HIP_CHECK(hipMalloc(&d_instride_, sizeof(long long) * 4));

        const char* mode = getenv("YOLO_HIP_CONV");
        use_miopen_ = !(mode && std::string(mode) == "im2col");
        // Measured on RX 6800 XT (yolov8n, 40 conv shapes): hipDNN 3.82 / 3.49 ms (fp32/fp16) vs
        // MIOpen+autotune 3.61 / 3.19 ms, so hipDNN stays opt-in (YOLO_HIP_CONV=hipdnn).
        use_hipdnn_ = mode && std::string(mode) == "hipdnn";
        if (use_hipdnn_ && !getenv("MIOPEN_DEBUG_CONV_WINOGRAD")) {
            // hipDNN's MIOpen engine picks a Winograd assembly solution and fails hard when it
            // cannot be JIT-compiled (this ROCm's lld rejects -Wa,-defsym / wavefrontsize64),
            // whereas our own MIOpen path simply skips the candidates that fail to build.
            _putenv_s("MIOPEN_DEBUG_CONV_WINOGRAD", "0");
        }
        if (use_miopen_) {
            // MIOpen needs a writable kernel/find-db cache; default to %TEMP%/yolo_miopen
            if (!getenv("MIOPEN_CUSTOM_CACHE_DIR")) {
                const char* tmp = getenv("TEMP");
                if (!tmp) tmp = getenv("TMP");
                if (!tmp) tmp = ".";
                const std::string dir = std::string(tmp) + "/yolo_miopen";
                std::error_code ec;
                std::filesystem::create_directories(dir, ec);
                _putenv_s("MIOPEN_CUSTOM_CACHE_DIR", dir.c_str());
                _putenv_s("MIOPEN_USER_DB_PATH", dir.c_str());
            }
            // The handle is created lazily: hipDNN runs its own MIOpen engine plugin, and having a
            // second MIOpen context already live in the process made every hipDNN execute fail with
            // "MIOpen error occurred: miopenStatusUnknownError".
        }
        name_ = std::string("hip (") + (use_hipdnn_ ? "hipdnn" : (use_miopen_ ? "miopen" : "im2col+hipblas")) +
                (fp16_ ? ", fp16 activations" : ", fp32") + ")";
        if (use_hipdnn_) init_dnn();

        if (getenv("YOLO_INFO"))
            fprintf(stderr, "hip conv: %s, storage: %s\n", use_miopen_ ? "miopen" : "im2col+hipblas",
                    fp16_ ? "half (weights + activations)" : "float");
    }

    void set_input(int tid, const float* data) override {
        auto& t = model_->T(tid);
        const size_t n = (size_t)t.desc.elems();
        if (!fp16_) {
            HIP_CHECK(hipMemcpyAsync(dev_[(size_t)tid], data, sizeof(float) * n, hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
            return;
        }
        std::vector<__half> tmp(n);
        for (size_t k = 0; k < n; k++) tmp[k] = __float2half(data[k]);
        HIP_CHECK(hipMemcpyAsync(dev_[(size_t)tid], tmp.data(), sizeof(__half) * n, hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
    }

    // One frame's kernel sequence. Kept separate so the same code can be recorded into a graph.
    void run_nodes(bool sync = true) {
        Model& m = *model_;
        static const bool trace = getenv("YOLO_TRACE") != nullptr;
        const bool prof = prof_ || getenv("YOLO_HIP_TIME") != nullptr;
        std::vector<float> host;
        if (prof) {
            ev_start_.assign(m.g.nodes.size(), nullptr);
            ev_end_.assign(m.g.nodes.size(), nullptr);
            for (size_t i = 0; i < m.g.nodes.size(); i++) {
                HIP_CHECK(hipEventCreate(&ev_start_[i]));
                HIP_CHECK(hipEventCreate(&ev_end_[i]));
            }
            timings_.clear();
        }
        for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
            auto& nd = m.g.nodes[ni];
            if (prof) HIP_CHECK(hipEventRecord(ev_start_[ni], stream_));
            compute(m, nd);
            if (prof) HIP_CHECK(hipEventRecord(ev_end_[ni], stream_));
            if (trace) {
                HIP_CHECK(hipStreamSynchronize(stream_));
                const TensorDesc& td = m.D(nd.out[0]);
                host.assign((size_t)td.elems(), 0.f);
                download(nd.out[0], host.data());
                double sum = 0;
                float mn = 1e30f, mx = -1e30f;
                for (float v : host) {
                    sum += v;
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
                fprintf(stderr, "  %-9s %-26s mean=%8.4f min=%8.4f max=%8.4f\n", op_name(nd.op), nd.name.c_str(),
                        sum / (double)host.size(), mn, mx);
            }
        }
        if (sync) HIP_CHECK(hipStreamSynchronize(stream_));
        if (prof) {
            for (size_t i = 0; i < m.g.nodes.size(); i++) {
                float ms = 0.f;
                HIP_CHECK(hipEventElapsedTime(&ms, ev_start_[i], ev_end_[i]));
                HIP_CHECK(hipEventDestroy(ev_start_[i]));
                HIP_CHECK(hipEventDestroy(ev_end_[i]));
                timings_.push_back({op_name(m.g.nodes[i].op), m.g.nodes[i].name, ms});
            }
        }
    }

    void run() override { run_nodes(); }

    void get(int tid, float* dst) override { download(tid, dst); }

    std::vector<Timing> timings() const override { return timings_; }

private:
    static size_t max_col_elems(const Model& m) {
        size_t best = 0;
        for (auto& nd : m.g.nodes) {
            if (nd.op != Op::Conv) continue;
            const TensorDesc& in = m.D(nd.in[0]);
            const TensorDesc& o = m.D(nd.out[0]);
            const size_t K = (size_t)(in.c / nd.conv.groups) * nd.conv.kh * nd.conv.kw;
            best = std::max(best, K * (size_t)(o.h * o.w));
        }
        return best;
    }


    template <typename T>
    T* p(int tid) {
        return (T*)dev_[(size_t)tid];
    }
    const TensorDesc& D(int tid) const { return model_->D(tid); }
    size_t elemsize() const { return fp16_ ? sizeof(__half) : sizeof(float); }
    miopenDataType_t mio_dtype() const { return fp16_ ? miopenHalf : miopenFloat; }

    // device -> host with fp16 widening; every readout path (heads, --dump-*, --compare) goes through here
    void download(int tid, float* dst) {
        const size_t n = (size_t)model_->D(tid).elems();
        if (!fp16_) {
            HIP_CHECK(hipStreamSynchronize(stream_));
        HIP_CHECK(hipMemcpyAsync(dst, dev_[(size_t)tid], sizeof(float) * n, hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
            return;
        }
        std::vector<__half> tmp(n);
        HIP_CHECK(hipStreamSynchronize(stream_));
        HIP_CHECK(hipMemcpyAsync(tmp.data(), dev_[(size_t)tid], sizeof(__half) * n, hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        for (size_t k = 0; k < n; k++) dst[k] = __half2float(tmp[k]);
    }

    // fused conv epilogue in whichever storage width is active
    void launch_bias_act(void* yp, int btid, long long oc, long long m, int act) {
        const long long total = oc * m;
        if (fp16_)
            run1d(total, 256, [&](int g, int b) {
                k_bias_act<__half><<<g, b, 0, stream_>>>((__half*)yp, p<__half>(btid), oc, m, act);
            });
        else
            run1d(total, 256, [&](int g, int b) {
                k_bias_act<float><<<g, b, 0, stream_>>>((float*)yp, p<float>(btid), oc, m, act);
            });
    }

    // Conv output pointer, honouring a Concat sink: the producer writes into the Concat
    // buffer at its channel offset and do_concat then skips that input.
    void* outc_ptr(const Node& nd) {
        const WriteTarget wt = conv_write_target(*model_, nd, hints_);
        return (char*)dev_[(size_t)wt.tid] + elemsize() * (size_t)wt.elem_off;
    }

    void launch_direct(const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        const long long total = (long long)od.c * od.h * od.w;
        void* Y = outc_ptr(nd);
        if (fp16_)
            run1d(total, 256, [&](int g, int b) {
                k_conv_direct<__half><<<g, b, 0, stream_>>>(p<__half>(nd.in[0]), p<__half>(nd.in[1]), p<__half>(nd.in[2]),
                                                (__half*)Y, in.c, in.h, in.w, od.c, od.h, od.w, a.kh, a.kw,
                                                a.sh, a.sw, a.ph, a.pw, a.dh, a.dw, a.act, total);
            });
        else
            run1d(total, 256, [&](int g, int b) {
                k_conv_direct<float><<<g, b, 0, stream_>>>(p<float>(nd.in[0]), p<float>(nd.in[1]), p<float>(nd.in[2]),
                                               (float*)Y, in.c, in.h, in.w, od.c, od.h, od.w, a.kh, a.kw,
                                               a.sh, a.sw, a.ph, a.pw, a.dh, a.dw, a.act, total);
            });
    }

    template <typename F>
    void run1d(long long total, int block, F kernel) {
        if (total <= 0) return;
        long long grid = (total + block - 1) / block;
        if (grid > 65535) grid = 65535;
        kernel((int)grid, block);
    }

    // ---- plan cache -------------------------------------------------------
    std::string plan_dir() const {
        const char* tmp = getenv("TEMP");
        if (!tmp) tmp = getenv("TMP");
        if (!tmp) tmp = ".";
        return std::string(tmp) + "/yolo_miopen";
    }

    void load_plan_cache() {
        std::ifstream f(plan_dir() + (model_->meta.fp16 ? "/plans_v2_fp16.txt" : "/plans_v2_fp32.txt"));
        if (!f) return;
        ConvKey k{};
        uint64_t sid = 0;
        size_t ws = 0;
        while (f >> k.n >> k.c >> k.h >> k.w >> k.k >> k.kh >> k.kw >> k.sh >> k.sw >> k.ph >> k.pw >> k.dh >> k.dw >>
               k.g >> sid >> ws)
            plan_cache_[k] = {sid, ws};
    }

    void save_plans() {
        std::error_code ec;
        std::filesystem::create_directories(plan_dir(), ec);
        std::ofstream f(plan_dir() + (model_->meta.fp16 ? "/plans_v2_fp16.txt" : "/plans_v2_fp32.txt"), std::ios::trunc);
        if (!f) return;
        for (auto& kv : plan_cache_) {
            const ConvKey& k = kv.first;
            f << k.n << ' ' << k.c << ' ' << k.h << ' ' << k.w << ' ' << k.k << ' ' << k.kh << ' ' << k.kw << ' ' << k.sh
              << ' ' << k.sw << ' ' << k.ph << ' ' << k.pw << ' ' << k.dh << ' ' << k.dw << ' ' << k.g << ' '
              << kv.second.first << ' ' << kv.second.second << '\n';
        }
    }

    void save_plan(const ConvKey& k, const MioEntry& e) {
        plan_cache_[k] = {e.sol, e.ws};
        save_plans();
    }

    // ---- dispatch ---------------------------------------------------------
    void compute(Model& m, const Node& nd) {
        if (fp16_)
            compute_t<__half>(m, nd);
        else
            compute_t<float>(m, nd);
    }

    template <typename T>
    void compute_t(Model& m, const Node& nd) {
        switch (nd.op) {
            case Op::Conv: do_conv<T>(m, nd); break;
            case Op::Silu: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_silu_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                             reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else
                    run1d(n, 256, [&](int g, int b) { k_silu<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), n); });
                break;
            }
            case Op::Sigmoid: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_sigmoid_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                                reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else
                    run1d(n, 256, [&](int g, int b) { k_sigmoid<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), n); });
                break;
            }
            case Op::Add: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_add_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                            reinterpret_cast<const __half2*>(p<__half>(nd.in[1])),
                                            reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else
                    run1d(n, 256,
                          [&](int g, int b) { k_add<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.in[1]), p<T>(nd.out[0]), n); });
                break;
            }
            case Op::Sub: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_sub_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                            reinterpret_cast<const __half2*>(p<__half>(nd.in[1])),
                                            reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else
                    run1d(n, 256,
                          [&](int g, int b) { k_sub<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.in[1]), p<T>(nd.out[0]), n); });
                break;
            }
            case Op::Mul: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_ && nd.in.size() == 2)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_mul_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                            reinterpret_cast<const __half2*>(p<__half>(nd.in[1])),
                                            reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_scale_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                              reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n, nd.scale);
                    });
                else if (nd.in.size() == 2)
                    run1d(n, 256,
                          [&](int g, int b) { k_mul<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.in[1]), p<T>(nd.out[0]), n); });
                else
                    run1d(n, 256,
                          [&](int g, int b) { k_scale<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), n, nd.scale); });
                break;
            }
            case Op::Div: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_div_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                            reinterpret_cast<const __half2*>(p<__half>(nd.in[1])),
                                            reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else
                    run1d(n, 256, [&](int g, int b) {
                        k_div<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.in[1]), p<T>(nd.out[0]), n);
                    });
                break;
            }
            case Op::MaxPool: do_maxpool<T>(m, nd); break;
            case Op::Upsample: do_upsample<T>(m, nd); break;
            case Op::Concat: do_concat(m, nd); break;
            case Op::Split: do_split(m, nd); break;
            case Op::Reshape: {
                const long long n = (long long)D(nd.out[0]).elems();
                HIP_CHECK(hipMemcpyAsync(dev_[(size_t)nd.out[0]], dev_[(size_t)nd.in[0]], elemsize() * (size_t)n,
                                         hipMemcpyDeviceToDevice, stream_));
                break;
            }
            case Op::Transpose: do_transpose<T>(m, nd); break;
            case Op::MatMul: do_matmul<T>(m, nd); break;
            case Op::Softmax: do_softmax<T>(m, nd); break;
            case Op::Identity: break;
        }
    }

    // ---- convolution ------------------------------------------------------
    template <typename T>
    void bias_act_ptr(T* y, const T* b, long long oc, long long m, int act) {
        const long long total = oc * m;
        if (fp16_ && !scalar_elem_)
            run1d((total + 1) / 2, 256, [&](int g, int blk) {
                k_bias_act_h2<<<g, blk, 0, stream_>>>(reinterpret_cast<__half2*>(y), reinterpret_cast<const __half*>(b), oc, m,
                                          act);
            });
        else
            run1d(total, 256, [&](int g, int blk) { k_bias_act<T><<<g, blk, 0, stream_>>>(y, b, oc, m, act); });
    }

    template <typename T>
    void do_conv(Model& m, const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const T* W = p<T>(nd.in[1]);
        const T* B = p<T>(nd.in[2]);
        const ConvAttrs a = nd.conv;
        const int M = od.h * od.w;
        const int OCg = od.c / a.groups;
        const int ICg = in.c / a.groups;
        const int K = ICg * a.kh * a.kw;
        T* Y = (T*)outc_ptr(nd);
        // one line per distinct conv shape: enough to replay the same shapes through another
        // library (hipDNN / MIOpen) or to feed an offline comparison
        if (getenv("YOLO_HIP_LIST_CONV")) {
            static std::set<std::string> seen;
            char line[256];
            std::snprintf(line, sizeof(line), "conv %d %d %d %d %d %d %d %d %d %d %d %d %d %d", od.n, in.c, in.h,
                          in.w, od.c, a.kh, a.kw, a.sh, a.sw, a.ph, a.pw, a.dh, a.dw, a.groups);
            if (seen.insert(line).second) fprintf(stderr, "%s\n", line);
        }

        if (use_hipdnn_ && do_conv_hipdnn(nd)) return;
        if (use_miopen_ && do_conv_miopen(m, nd)) return;

        // depthwise fallback
        if (a.groups == in.c && a.groups == od.c) {
            const long long total = (long long)od.c * M;
            run1d(total, 256, [&](int g, int b) {
                k_dwconv<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), W, B, Y, in.h, in.w, od.h, od.w, a.kh, a.kw, a.sh, a.sw, a.ph,
                                      a.pw, a.dh, a.dw, total, a.act);
            });
            return;
        }
        for (int grp = 0; grp < a.groups; grp++) {
            const bool pointwise =
                (a.kh == 1 && a.kw == 1 && a.sh == 1 && a.sw == 1 && a.ph == 0 && a.pw == 0 && a.dh == 1 && a.dw == 1);
            const T* A = nullptr;
            if (pointwise) {
                A = p<T>(nd.in[0]) + (size_t)grp * ICg * M;  // NCHW already is [K][M]
            } else {
                const long long total = (long long)K * M;
                T* col = (T*)col_;
                run1d(total, 256, [&](int g, int b) {
                    k_im2col<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), col, ICg, in.h, in.w, od.h, od.w, a.kh, a.kw, a.sh, a.sw,
                                          a.ph, a.pw, a.dh, a.dw, total, M, grp);
                });
                A = col;
            }
            T* Yg = Y + (size_t)grp * OCg * M;
            const T* Wg = W + (size_t)grp * OCg * K;
            // row-major C[OC][M] = W[OC][K] * A[K][M]  ->  column-major (M x OC)
            if (fp16_) {
                const hipblasHalf alpha = hblas_half(1.f), beta = hblas_half(0.f);
                BLAS_CHECK(hipblasHgemm(blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, M, OCg, K, &alpha, (const hipblasHalf*)A, M,
                                        (const hipblasHalf*)Wg, K, &beta, (hipblasHalf*)Yg, M));
            } else {
                const float alpha = 1.f, beta = 0.f;
                BLAS_CHECK(hipblasSgemm(blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, M, OCg, K, &alpha, (const float*)A, M,
                                        (const float*)Wg, K, &beta, (float*)Yg, M));
            }
            bias_act_ptr<T>(Yg, B + (size_t)grp * OCg, OCg, M, a.act);
        }
    }

    void init_dnn() {
        if (dnn_) return;
        if (hipdnnCreate(&dnn_) != HIPDNN_STATUS_SUCCESS) {
            dnn_ = nullptr;
            return;
        }
        hipdnnSetStream(dnn_, stream_);  // same stream as the rest of the frame
        dnn_stream_set_ = true;
    }

    // hipDNN frontend path: one graph + plan per conv shape, executed with our device pointers.
    // Returns false (leaving the output untouched) whenever the shape or the backend is not
    // supported, so the MIOpen/direct path can still take over.
    bool do_conv_hipdnn(const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        if (a.groups != 1) return false;  // hipDNN conv_fprop here is dense-only
        if (a.dh != 1 || a.dw != 1 || a.sh <= 0 || a.sw <= 0) return false;

        const ConvKey key{in.n, in.c, in.h, in.w, od.c, a.kh, a.kw, a.sh, a.sw, a.ph, a.pw, a.dh, a.dw, a.groups};
        if (bad_dnn_.count(key)) return false;

        auto it = dnn_plan_.find(key);
        if (it == dnn_plan_.end()) {
            if (!dnn_) {
                bad_dnn_.insert(key);
                return false;
            }            const auto dt = fp16_ ? hipdnn_frontend::DataType::HALF : hipdnn_frontend::DataType::FLOAT;
            auto g = std::make_shared<hipdnn_frontend::graph::Graph>();
            g->set_io_data_type(dt)
                .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
                .set_name("yolo_conv");
            auto x = hipdnn_frontend::graph::Graph::tensor(hipdnn_frontend::graph::TensorAttributes()
                                                               .set_dim({in.n, in.c, in.h, in.w})
                                                               .set_stride({in.c * in.h * in.w, in.h * in.w, in.w, 1})
                                                               .set_data_type(dt)
                                                               .set_uid(0));
            auto w = hipdnn_frontend::graph::Graph::tensor(hipdnn_frontend::graph::TensorAttributes()
                                                               .set_dim({od.c, in.c, a.kh, a.kw})
                                                               .set_stride({in.c * a.kh * a.kw, a.kh * a.kw, a.kw, 1})
                                                               .set_data_type(dt)
                                                               .set_uid(1));
            auto y = g->conv_fprop(x, w, hipdnn_frontend::graph::ConvFpropAttributes()
                                             .set_padding({a.ph, a.pw})
                                             .set_stride({a.sh, a.sw})
                                             .set_dilation({a.dh, a.dw}));
            y->set_output(true).set_uid(2);

            const auto err = g->build(dnn_);
            if (err.is_bad()) {
                if (getenv("YOLO_HIP_INFO"))
                    fprintf(stderr, "hipdnn: %dx%dx%dx%d k%dx%d build failed: %s\n", in.n, in.c, in.h, in.w, a.kh,
                            a.kw, err.get_message().c_str());
                bad_dnn_.insert(key);
                return false;
            }
            DnnEntry e;
            e.graph = g;
            g->get_workspace_size(e.ws);
            it = dnn_plan_.emplace(key, e).first;
        }

        DnnEntry& e = it->second;
        if ((size_t)e.ws > dnn_ws_size_) {
            if (dnn_ws_) HIP_CHECK(hipFree(dnn_ws_));
            dnn_ws_ = nullptr;
            HIP_CHECK(hipMalloc(&dnn_ws_, (size_t)e.ws));
            dnn_ws_size_ = (size_t)e.ws;
        }
        std::unordered_map<int64_t, void*> pack{{0, dev_[(size_t)nd.in[0]]},
                                                {1, dev_[(size_t)nd.in[1]]},
                                                {2, outc_ptr(nd)}};
        const auto err = e.graph->execute(dnn_, pack, dnn_ws_);
        if (err.is_bad()) {
            if (getenv("YOLO_HIP_INFO"))
                fprintf(stderr, "hipdnn: %dx%dx%dx%d k%dx%d execute failed: %s\n", in.n, in.c, in.h, in.w, a.kh, a.kw,
                        err.get_message().c_str());
            bad_dnn_.insert(key);
            return false;
        }
        const int M = od.h * od.w;
        launch_bias_act(outc_ptr(nd), nd.in[2], od.c, M, a.act);
        return true;
    }

    void ensure_miopen() {
        if (miopen_) return;
        MIO_CHECK(miopenCreate(&miopen_));
        if (stream_) miopenSetStream(miopen_, stream_);
        load_plan_cache();
    }

    bool do_conv_miopen(Model& m, const Node& nd) {
        ensure_miopen();
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        const int icg = in.c / a.groups;
        const ConvKey key{in.n, in.c, in.h, in.w, od.c, a.kh, a.kw, a.sh, a.sw, a.ph, a.pw, a.dh, a.dw, a.groups};
        if (bad_key_.count(key)) return false;

        MioEntry* e = nullptr;
        auto it = miopen_plan_.find(key);
        if (it == miopen_plan_.end()) {
            MioEntry entry;
            if (!miopen_build_entry(nd, key, in, od, a, icg, dev_[(size_t)nd.in[0]], dev_[(size_t)nd.in[1]],
                                    outc_ptr(nd), entry)) {
                bad_key_[key] = true;
                return false;
            }
            e = &(miopen_plan_[key] = entry);
        } else {
            e = &it->second;
        }
        if (e->kind == 2) e->kind = 0;  // legacy cache entries from the mixed-precision path
        if (e->kind == 1) {
            launch_direct(nd);
            return true;
        }
        if (e->ws > ws_size_) {
            if (ws_) HIP_CHECK(hipFree(ws_));
            ws_ = nullptr;
            HIP_CHECK(hipMalloc(&ws_, e->ws));
            ws_size_ = e->ws;
        }
        const miopenStatus_t st = miopenConvolutionForwardImmediate(miopen_, e->wd, dev_[(size_t)nd.in[1]], e->xd,
                                                                    dev_[(size_t)nd.in[0]], e->cd, e->yd, outc_ptr(nd),
                                                                    ws_, ws_size_, e->sol);
        if (st != miopenStatusSuccess) {
            bad_key_[key] = true;
            return false;
        }
        const int M = od.h * od.w;
        launch_bias_act(outc_ptr(nd), nd.in[2], od.c, M, a.act);
        return true;
    }

    float time_direct(const Node& nd, int reps) {
        const TensorDesc od = D(nd.out[0]);
        const long long total = (long long)od.c * od.h * od.w;
        hipEvent_t e0 = nullptr, e1 = nullptr;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        launch_direct(nd);  // warm
        HIP_CHECK(hipEventRecord(e0, nullptr));
        for (int r = 0; r < reps; r++) launch_direct(nd);
        HIP_CHECK(hipEventRecord(e1, nullptr));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.f;
        HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        return ms / reps;
    }

    bool miopen_build_entry(const Node& nd, const ConvKey& key, const TensorDesc& in, const TensorDesc& od, const ConvAttrs& a, int icg,
                            const void* xp, const void* wp, void* yp, MioEntry& e) {
        miopenTensorDescriptor_t xd = nullptr, wd = nullptr, yd = nullptr;
        miopenConvolutionDescriptor_t cd = nullptr;
        bool ok = false;
        do {
            if (miopenCreateTensorDescriptor(&xd) != miopenStatusSuccess) break;
            if (miopenCreateTensorDescriptor(&wd) != miopenStatusSuccess) break;
            if (miopenCreateTensorDescriptor(&yd) != miopenStatusSuccess) break;
            if (miopenCreateConvolutionDescriptor(&cd) != miopenStatusSuccess) break;
            if (miopenSet4dTensorDescriptor(xd, mio_dtype(), in.n, in.c, in.h, in.w) != miopenStatusSuccess) break;
            if (miopenSet4dTensorDescriptor(wd, mio_dtype(), od.c, icg, a.kh, a.kw) != miopenStatusSuccess) break;
            if (miopenSet4dTensorDescriptor(yd, mio_dtype(), od.n, od.c, od.h, od.w) != miopenStatusSuccess) break;
            if (miopenInitConvolutionDescriptor(cd, miopenConvolution, a.ph, a.pw, a.sh, a.sw, a.dh, a.dw) !=
                miopenStatusSuccess)
                break;
            if (a.groups > 1 && miopenSetConvolutionGroupCount(cd, a.groups) != miopenStatusSuccess) break;

            // cached solution first (from a previous run / autotune)
            auto cached = plan_cache_.find(key);
            if (cached != plan_cache_.end() && cached->second.first == 0) {
                e.kind = 1;  // cached decision: direct kernel beat MIOpen for this shape
                return true;
            }
            if (cached != plan_cache_.end()) {
                const uint64_t sid = cached->second.first;
                const size_t cws = cached->second.second;
                if (cws > ws_size_) {
                    if (ws_) HIP_CHECK(hipFree(ws_));
                    ws_ = nullptr;
                    HIP_CHECK(hipMalloc(&ws_, cws ? cws : 4));
                    ws_size_ = cws;
                }
                if (miopenConvolutionForwardCompileSolution(miopen_, wd, xd, cd, yd, sid) == miopenStatusSuccess &&
                    miopenConvolutionForwardImmediate(miopen_, wd, wp, xd, xp, cd, yd, yp, ws_, ws_size_, sid) ==
                        miopenStatusSuccess) {
                    e.xd = xd;
                    e.wd = wd;
                    e.yd = yd;
                    e.cd = cd;
                    e.sol = sid;
                    e.ws = cws;
                    return true;
                }
            }

            size_t count = 0;
            if (miopenConvolutionForwardGetSolutionCount(miopen_, wd, xd, cd, yd, &count) != miopenStatusSuccess) break;
            if (count == 0) break;
            std::vector<miopenConvSolution_t> sols(count);
            size_t got = 0;
            if (miopenConvolutionForwardGetSolution(miopen_, wd, xd, cd, yd, count, &got, sols.data()) !=
                miopenStatusSuccess)
                break;

            // Some solutions need a runtime code-object build that can be unavailable (bundled lld on Windows);
            // the heuristic estimate can also be off, so time the first few that actually run.
            float best_ms = 1e30f;
            uint64_t best_sol = 0;
            size_t best_ws = 0;
            int timed = 0;
            for (size_t i = 0; i < got && timed < 6; i++) {
                const miopenConvSolution_t& s = sols[i];
                if (s.workspace_size > (size_t)1 << 32) continue;
                if (s.workspace_size > ws_size_) {
                    if (ws_) HIP_CHECK(hipFree(ws_));
                    ws_ = nullptr;
                    HIP_CHECK(hipMalloc(&ws_, s.workspace_size ? s.workspace_size : 4));
                    ws_size_ = s.workspace_size;
                }
                if (miopenConvolutionForwardCompileSolution(miopen_, wd, xd, cd, yd, s.solution_id) !=
                    miopenStatusSuccess)
                    continue;
                if (miopenConvolutionForwardImmediate(miopen_, wd, wp, xd, xp, cd, yd, yp, ws_, ws_size_,
                                                      s.solution_id) != miopenStatusSuccess)
                    continue;
                hipEvent_t e0 = nullptr, e1 = nullptr;
                HIP_CHECK(hipEventCreate(&e0));
                HIP_CHECK(hipEventCreate(&e1));
                const int reps = 3;
                HIP_CHECK(hipEventRecord(e0, nullptr));
                for (int r = 0; r < reps; r++)
                    miopenConvolutionForwardImmediate(miopen_, wd, wp, xd, xp, cd, yd, yp, ws_, ws_size_, s.solution_id);
                HIP_CHECK(hipEventRecord(e1, nullptr));
                HIP_CHECK(hipEventSynchronize(e1));
                float ms = 1e30f;
                HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                HIP_CHECK(hipEventDestroy(e0));
                HIP_CHECK(hipEventDestroy(e1));
                ms /= reps;
                timed++;
                if (getenv("YOLO_INFO"))
                    fprintf(stderr, "miopen: %dx%dx%dx%d k%dx%d g%d  sol %llu: est %.2f ms, measured %.3f ms\n", in.n, in.c,
                            in.h, in.w, a.kh, a.kw, a.groups, (unsigned long long)s.solution_id, s.time, ms);
                if (ms < best_ms) {
                    best_ms = ms;
                    best_sol = s.solution_id;
                    best_ws = s.workspace_size;
                }
            }
            // compare the best MIOpen solution against our direct kernel and keep the faster one
            const float dm = time_direct(nd, 2);
            const bool use_direct = (timed == 0) || (dm < best_ms);
            if (getenv("YOLO_INFO"))
                fprintf(stderr, "tune %dx%dx%dx%d k%dx%d g%d: miopen %s%.3f ms, direct %.3f ms -> %s\n", in.n, in.c, in.h,
                        in.w, a.kh, a.kw, a.groups, timed ? "" : "n/a ", best_ms, dm, use_direct ? "direct" : "miopen");
            if (use_direct) {
                e.kind = 1;
                e.sol = 0;
                e.ws = 0;
                ok = true;
                save_plan(key, e);
            } else {
                e.xd = xd;
                e.wd = wd;
                e.yd = yd;
                e.cd = cd;
                e.sol = best_sol;
                e.ws = best_ws;
                e.ms = best_ms;
                ok = true;
                save_plan(key, e);
            }
        } while (false);

        if (!ok) {
            if (xd) miopenDestroyTensorDescriptor(xd);
            if (wd) miopenDestroyTensorDescriptor(wd);
            if (yd) miopenDestroyTensorDescriptor(yd);
            if (cd) miopenDestroyConvolutionDescriptor(cd);
        }
        return ok;
    }

    // ---- other ops --------------------------------------------------------
    template <typename T>
    void do_maxpool(Model& m, const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const long long total = (long long)od.c * od.h * od.w;
        run1d(total, 256, [&](int g, int b) {
            k_maxpool<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), in.h, in.w, od.h, od.w, nd.k, nd.s, nd.p, total);
        });
    }

    template <typename T>
    void do_upsample(Model& m, const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const long long total = (long long)od.c * od.h * od.w;
        run1d(total, 256, [&](int g, int b) {
            k_upsample<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), in.h, in.w, od.h, od.w, (int)nd.scale, total);
        });
    }

    // concat/split on the channel axis are pure byte moves, so both precisions use the same
    // 16-byte-vector kernel (one uint4 is 4 floats or 8 halves).
    void do_concat(Model& m, const Node& nd) {
        const int vw = (int)(16 / elemsize());
        for (const CopyRun& r : concat_runs(m, nd, hints_)) {
            const int hw = (int)r.inner;
            const int cdst = (int)(r.dst_stride / r.inner);
            const int c0 = (int)(r.dst_base / r.inner);
            if (hw % vw == 0) {
                const int hwv = hw / vw;
                const dim3 grid((unsigned)std::min(1024, (hwv + 255) / 256), (unsigned)(r.outer * r.axis));
                k_concat_u4<<<grid, 256, 0, stream_>>>((const uint4*)dev_[(size_t)r.src], (uint4*)dev_[(size_t)r.dst], (int)r.axis,
                                           cdst, c0, hwv);
            } else {
                const long long total = r.outer * r.count;
                if (fp16_)
                    run1d(total, 256, [&](int g, int b) {
                        k_copy_channels<__half><<<g, b, 0, stream_>>>((const __half*)dev_[(size_t)r.src],
                                                          (__half*)dev_[(size_t)r.dst], (int)r.axis, 0, cdst, c0,
                                                          (int)r.axis, hw, total);
                    });
                else
                    run1d(total, 256, [&](int g, int b) {
                        k_copy_channels<float><<<g, b, 0, stream_>>>((const float*)dev_[(size_t)r.src],
                                                         (float*)dev_[(size_t)r.dst], (int)r.axis, 0, cdst, c0,
                                                         (int)r.axis, hw, total);
                    });
            }
        }
    }

    void do_split(Model& m, const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const int dims[4] = {in.n, in.c, in.h, in.w};
        const int ax = std::max(0, std::min(3, nd.axis));
        const int vw = (int)(16 / elemsize());
        for (const CopyRun& r : split_runs(m, nd)) {
            const int hw = (int)r.inner;
            const long long total = r.outer * r.count;
            if (ax == 1 && hw % vw == 0) {
                const int innerv = hw / vw;
                const dim3 grid((unsigned)std::min(1024, (innerv + 255) / 256), (unsigned)(r.outer * r.axis));
                k_split_u4<<<grid, 256, 0, stream_>>>((const uint4*)dev_[(size_t)r.src], (uint4*)dev_[(size_t)r.dst], dims[1],
                                          (int)(r.src_base / r.inner), (int)r.axis, innerv);
            } else if (fp16_) {
                run1d(total, 256, [&](int g, int b) {
                    k_split_axis<__half><<<g, b, 0, stream_>>>((const __half*)dev_[(size_t)r.src], (__half*)dev_[(size_t)r.dst],
                                                   total, r.count, dims[ax], (int)(r.src_base / r.inner), hw);
                });
            } else {
                run1d(total, 256, [&](int g, int b) {
                    k_split_axis<float><<<g, b, 0, stream_>>>((const float*)dev_[(size_t)r.src], (float*)dev_[(size_t)r.dst],
                                                  total, r.count, dims[ax], (int)(r.src_base / r.inner), hw);
                });
            }
        }
    }

    template <typename T>
    void do_transpose(Model& m, const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const int dims[4] = {in.n, in.c, in.h, in.w};
        long long instride[4] = {1, 1, 1, 1};
        for (int i = 2; i >= 0; i--) instride[i] = instride[i + 1] * dims[i + 1];
        int odim[4] = {od.n, od.c, od.h, od.w};
        int perm[4] = {nd.sizes[0], nd.sizes[1], nd.sizes[2], nd.sizes[3]};
        int* d_odim = d_odim_;
        int* d_perm = d_perm_;
        long long* d_instride = d_instride_;
        HIP_CHECK(hipMemcpyAsync(d_odim, odim, sizeof(int) * 4, hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_perm, perm, sizeof(int) * 4, hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_instride, instride, sizeof(long long) * 4, hipMemcpyHostToDevice, stream_));
        const long long total = (long long)od.elems();
        run1d(total, 256, [&](int g, int b) {
            k_transpose<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), d_odim, d_perm, d_instride, total);
        });
    }

    // batched A[B,M,K] @ B[B,K,N] -> C[B,M,N]  (attention)
    template <typename T>
    void do_matmul(Model& m, const Node& nd) {
        const TensorDesc da = D(nd.in[0]);
        const TensorDesc db = D(nd.in[1]);
        const int batch = da.n * da.c;
        const int M = da.h, K = da.w, N = db.w;
        const long long sa = (long long)M * K, sb = (long long)K * N, sc = (long long)M * N;
        // row-major C = A*B  <=>  column-major C^T(NxM) = B^T(NxK) * A^T(KxM)
        if (fp16_) {
            const hipblasHalf alpha = hblas_half(1.f), beta = hblas_half(0.f);
            BLAS_CHECK(hipblasHgemmStridedBatched(blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                                                  (const hipblasHalf*)dev_[(size_t)nd.in[1]], N, sb,
                                                  (const hipblasHalf*)dev_[(size_t)nd.in[0]], K, sa, &beta,
                                                  (hipblasHalf*)dev_[(size_t)nd.out[0]], N, sc, batch));
        } else {
            const float alpha = 1.f, beta = 0.f;
            BLAS_CHECK(hipblasSgemmStridedBatched(blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                                                  (const float*)dev_[(size_t)nd.in[1]], N, sb,
                                                  (const float*)dev_[(size_t)nd.in[0]], K, sa, &beta,
                                                  (float*)dev_[(size_t)nd.out[0]], N, sc, batch));
        }
    }

    template <typename T>
    void do_softmax(Model& m, const Node& nd) {
        const TensorDesc dsc = D(nd.out[0]);
        HIP_CHECK(hipMemcpyAsync(dev_[(size_t)nd.out[0]], dev_[(size_t)nd.in[0]], elemsize() * (size_t)dsc.elems(),
                                 hipMemcpyDeviceToDevice, stream_));
        const int W = dsc.w;
        const long long outer = (long long)dsc.n * dsc.c * dsc.h;
        const int block = 256;
        k_softmax_last<T><<<(unsigned)std::min<long long>(outer, 1024), block, block * sizeof(float), stream_>>>(
            p<T>(nd.out[0]), W, outer);
    }

    Model* model_ = nullptr;
    PlanHints hints_;
    int dev_id_ = 0;
    std::string name_ = "hip";
    std::vector<void*> dev_;
    float* col_ = nullptr;
    size_t col_elems_ = 0;
    hipblasHandle_t blas_ = nullptr;
    miopenHandle_t miopen_ = nullptr;
    bool use_miopen_ = true;
    bool use_hipdnn_ = false;
    // nullptr = default stream. Kept as a member so every launch/copy states its stream explicitly
    // (a custom stream is what a future graph-capture path would need, and it is cheap to pass).
    hipStream_t stream_ = nullptr;
    // persistent Transpose parameters: the old code did 3 hipMalloc/hipFree pairs per frame
    int* d_odim_ = nullptr;
    int* d_perm_ = nullptr;
    long long* d_instride_ = nullptr;
    hipdnnHandle_t dnn_ = nullptr;
    bool dnn_stream_set_ = false;
    std::map<ConvKey, DnnEntry> dnn_plan_;
    std::set<ConvKey> bad_dnn_;
    void* dnn_ws_ = nullptr;
    size_t dnn_ws_size_ = 0;
    bool fp16_ = false;  // weights *and* activations stored as half
    bool scalar_elem_ = false;
    bool prof_ = false;  // per-node timings requested (--top or YOLO_HIP_TIME)
    void* ws_ = nullptr;
    size_t ws_size_ = 0;
    std::map<ConvKey, MioEntry> miopen_plan_;
    std::map<ConvKey, std::pair<uint64_t, size_t>> plan_cache_;
    std::map<ConvKey, bool> bad_key_;
    std::vector<hipEvent_t> ev_start_, ev_end_;
    std::vector<Timing> timings_;
};

static std::unique_ptr<Backend> create_hip_backend(const BackendOptions&) {
    return std::make_unique<HipBackend>();
}

void register_hip_backend(BackendRegistry& reg) {
    reg.add(BackendDescriptor{"hip", {}, nullptr, create_hip_backend});
}

}  // namespace yolo
