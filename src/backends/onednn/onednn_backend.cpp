#include "backends/onednn/onednn_backend.h"
#include "backends/onednn/onednn_common.h"
#include "core/base.h"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sched.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace yolo {

OneDnnBackend::OneDnnBackend(int threads) : threads_(threads), engine_(), stream_() {
        const char* mask_text = getenv("YOLO_CPU_MASK");
        if (mask_text && *mask_text) {
            bool ok = false;
            const uint64_t mask = parse_cpu_mask(mask_text, ok);
            if (!ok) throw std::runtime_error(strfmt("invalid YOLO_CPU_MASK='%s'", mask_text));
            apply_cpu_mask(mask);
            cpu_mask_ = mask_text;
            int count = 0;
            for (uint64_t bits = mask; bits; bits &= bits - 1) ++count;
            threads_ = std::max(1, count);  // mask determines the OpenMP team size
        }
#if defined(_OPENMP)
        if (threads_ > 0) {
            const std::string omp_threads = std::to_string(threads_);
#if defined(_WIN32)
            _putenv_s("OMP_NUM_THREADS", omp_threads.c_str());
#else
            setenv("OMP_NUM_THREADS", omp_threads.c_str(), 1);
#endif
            omp_set_num_threads(threads_);
            if (getenv("YOLO_INFO")) fprintf(stderr, "oneDNN: omp_get_max_threads=%d\n", omp_get_max_threads());
        }
#else
        (void)threads_;
#endif
        engine_ = engine(engine::kind::cpu, 0);
        stream_ = stream(engine_);
    }

const char* OneDnnBackend::name() const { return name_.c_str(); }

void OneDnnBackend::prepare(Model& m) {
        model_ = &m;
        fp16_ = m.meta.fp16;
        steps_.assign(m.g.nodes.size(), {});
        direct_half_out_.assign(m.g.nodes.size(), 0);
        act_.assign(m.tensors.size(), {});
        half_.assign(m.tensors.size(), {});
        for (size_t i = 0; i < m.tensors.size(); ++i) {
            const Tensor& t = m.tensors[i];
            if (t.kind == TensorKind::Weight || t.kind == TensorKind::Bias) {
                if (fp16_ && t.kind == TensorKind::Weight) {
                    quant_weights_[(int)i].resize(t.host.size());
                    weights_h_[(int)i].resize(t.host.size());
                    for (size_t k = 0; k < t.host.size(); ++k) {
                        const uint16_t quantization_half = f32_to_f16(t.host[k]);
                        weights_h_[(int)i][k] = quantization_half;
                        quant_weights_[(int)i][k] = fp16_to_fp32(quantization_half);
                    }
                }
                continue;
            }
            act_[i].assign((size_t)t.desc.elems(), 0.0f);
            if (fp16_) half_[i].assign((size_t)t.desc.elems(), 0);
        }

        for (size_t i = 0; i < m.g.nodes.size(); ++i) {
            switch (m.g.nodes[i].op) {
                case Op::Conv: build_conv(m, m.g.nodes[i], i); break;
                case Op::MatMul: build_matmul(m, m.g.nodes[i], i); break;
                case Op::Softmax: build_softmax(m, m.g.nodes[i], i); break;
                case Op::Silu: build_local(m, m.g.nodes[i], i, 0); break;
                case Op::Sigmoid: build_local(m, m.g.nodes[i], i, 1); break;
                case Op::Add: build_binary(m, m.g.nodes[i], i, 0); break;
                case Op::Sub: build_binary(m, m.g.nodes[i], i, 1); break;
                case Op::Mul: build_binary(m, m.g.nodes[i], i, 2); break;
                case Op::Div: build_binary(m, m.g.nodes[i], i, 3); break;
                case Op::Concat: build_concat(m, m.g.nodes[i], i); break;
                case Op::Split: build_split(m, m.g.nodes[i], i); break;
                case Op::MaxPool: build_maxpool(m, m.g.nodes[i], i); break;
                case Op::Upsample: build_upsample(m, m.g.nodes[i], i); break;
                case Op::Transpose: build_transpose(m, m.g.nodes[i], i); break;
                case Op::Reshape: build_reshape(m, m.g.nodes[i], i); break;
                case Op::Identity: build_identity(i); break;
            }
        }
        stream_.wait();
        name_ = fp16_ ? "onednn (fp16 storage, f32 compute" : "onednn (f32";
        if (!cpu_mask_.empty()) name_ += ", cpu-mask=" + cpu_mask_ + strfmt(", %d threads", threads_);
        else if (threads_ > 0) name_ += strfmt(", %d threads", threads_);
        name_ += ")";
    }

void OneDnnBackend::set_input(int tid, const float* data) {
        const int64_t n = model_->D(tid).elems();
        std::memcpy(act_[(size_t)tid].data(), data, sizeof(float) * (size_t)n);
        if (fp16_) {
            for (int64_t i = 0; i < n; ++i) {
                const uint16_t h = f32_to_f16(data[i]);
                half_[(size_t)tid][(size_t)i] = h;
                act_[(size_t)tid][(size_t)i] = fp16_to_fp32(h);
            }
        }
    }

void OneDnnBackend::run() {
        timings_.clear();
        static const bool trace = getenv("YOLO_TRACE") != nullptr;
        for (size_t i = 0; i < steps_.size(); ++i) {
            const Node& nd = model_->g.nodes[i];
            if (trace) fprintf(stderr, "onednn %3zu %-9s %s\n", i, op_name(nd.op), nd.name.c_str());
            const double t0 = now_ms();
            try {
                if (steps_[i].run) steps_[i].run();
                stream_.wait();
                if (!direct_half_out_[i]) store_outputs(nd);
            } catch (const std::exception& e) {
                throw std::runtime_error(strfmt("oneDNN node %zu '%s' (%s): %s", i, nd.name.c_str(),
                        op_name(nd.op), e.what()));
            }
            timings_.push_back({op_name(nd.op), nd.name, now_ms() - t0});
        }
    }

void OneDnnBackend::get(int tid, float* dst) {
        const int64_t n = model_->D(tid).elems();
        if (fp16_) halves_to_floats(half_[(size_t)tid].data(), dst, n);
        else std::memcpy(dst, act_[(size_t)tid].data(), sizeof(float) * (size_t)n);
    }

void OneDnnBackend::request_timings(bool on) { want_timings_ = on; }

std::vector<Timing> OneDnnBackend::timings() const { return timings_; }

double OneDnnBackend::now_ms() {
        using clock = std::chrono::high_resolution_clock;
        return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
    }

float* OneDnnBackend::act(int tid) { return act_[(size_t)tid].data(); }

const float* OneDnnBackend::act(int tid) const { return act_[(size_t)tid].data(); }

const float* OneDnnBackend::weight_data(const Model& m, int tid) const {
        if (fp16_) {
            auto it = quant_weights_.find(tid);
            if (it != quant_weights_.end()) return it->second.data();
        }
        return m.T(tid).host.data();
    }

void OneDnnBackend::sync_inputs(const Node& nd) {
        if (!fp16_) return;
        for (int tid : nd.in) {
            if (half_[(size_t)tid].empty()) continue;
            const int64_t n = model_->D(tid).elems();
            halves_to_floats(half_[(size_t)tid].data(), act_[ (size_t)tid ].data(), n);
        }
    }

void OneDnnBackend::store_outputs(const Node& nd) {
        if (!fp16_) return;
        for (int tid : nd.out) {
            const int64_t n = model_->D(tid).elems();
            float* f = act_[(size_t)tid].data();
            uint16_t* h = half_[(size_t)tid].data();
            for (int64_t i = 0; i < n; ++i) {
                h[i] = f32_to_f16(f[i]);
                f[i] = fp16_to_fp32(h[i]);
            }
        }
    }

static std::unique_ptr<Backend> create_onednn_backend(const BackendOptions& o) {
    return std::make_unique<OneDnnBackend>(o.threads);
}

void register_onednn_backend(BackendRegistry& reg) {
    reg.add(BackendDescriptor{"onednn", {"dnnl"}, nullptr, create_onednn_backend});
}

}  // namespace yolo
