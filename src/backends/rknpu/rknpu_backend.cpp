// backend_rknpu.cpp - RKNPU backend built on the standalone AXRKNPU FP16 operator library.
//
// The NPU has no FP32 compute path: every activation, weight and parameter is stored and
// computed in FP16 (the library's host packing helpers do the fp32 -> fp16 conversion at
// the boundary). This backend therefore ignores the fp16 flag and always runs FP16.
//
// The yolo.cpp IR is lowered in prepare() into an ordered list of rknpu::Program jobs:
//   * ordinary NCHW [1,C,H,W] activations map to one FP16 Feature [C,H,W];
//   * the first C=3 conv uses the library's compact C=3 input/weight path;
//   * C2PSA/attention subgraphs (Reshape -> Split(axis=2) -> Transpose -> MatMul -> scale ->
//     Softmax -> Transpose -> MatMul -> Reshape) are lowered to the per-head sequence the
//     library validates in test_attention_block.
// Jobs are submitted sequentially because RK3566's driver times out a single submit after
// 6 s: ordinary nodes are grouped in small chunks and each attention head gets its own job.
//
// Weights and biases are packed once in prepare(); activation storage lives in the backend,
// as the Backend contract requires. get() converts from the NPU layout back to NCHW FP32.

#include "yolo/backend.h"
#include "core/base.h"

#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yolo {

namespace {

using rknpu::BinaryOp;
using rknpu::Buffer;
using rknpu::Conv2dAttrs;
using rknpu::DType;
using rknpu::MaxPool2dAttrs;
using rknpu::Shape;
using rknpu::Tensor;
using rknpu::TensorInfo;

struct FeaturePiece {
    Tensor tensor;
    bool contiguous = false;  // normal row-major FP16 (used by the transposed Q normal)
};

struct Slot {
    enum class Kind { None, Feature, Pieces, InputCompact };
    Kind kind = Kind::None;
    Tensor feature;
    std::vector<FeaturePiece> pieces;
    // Host-side multiplier for readback (used for the attention scale-node
    // mirror when the scale is folded into softmax instead of materialised).
    float read_scale = 1.f;
};

struct ResidualFusion {
    int add_node = -1;
    int add_out_tid = -1;
    int residual_tid = -1;
};

struct LaneBatchPlan {
    std::vector<std::pair<int, int>> lanes;
    std::vector<int> deferred;
    int end = 0;
};

struct AttentionInfo {
    int view_node = -1;
    int split_node = -1;
    int qT_node = -1;
    int qk_node = -1;
    int scale_node = -1;
    int softmax_node = -1;
    int attnT_node = -1;
    int vattn_node = -1;
    int flat_node = -1;
    int vflat_node = -1;
    int pe_node = -1;
    int add_node = -1;
    int nh = 0, kd = 0, hd = 0, T = 0;
    float scale = 1.f;
    bool q_scaled = false;  // Q channels were pre-scaled by scale/2
};

bool is_swap_last_two(const Node& nd) {
    return nd.op == Op::Transpose && nd.sizes.size() == 4 && nd.sizes[0] == 0 && nd.sizes[1] == 1 &&
           nd.sizes[2] == 3 && nd.sizes[3] == 2;
}

bool scaled_silu_requested() {
    static const bool enabled = [] {
        const char* v = getenv("YOLO_RKNPU_SCALED_SILU");
        return v && *v && atoi(v) != 0;
    }();
    return enabled;
}

struct ExecutionStep {
    enum class Kind { Program, HostQuantize, HostDequantize };
    Kind kind = Kind::Program;
    std::unique_ptr<rknpu::Program> program;
    std::string label;
    int node_idx = -1;
};

// One convolution selected for the experimental dynamic W8A8 path. The
// INT8 convolution itself runs on the NPU; per-inference activation range and
// quantization plus the FP32 dequantization/bias/SiLU happen on the host
// between NPU submissions.
struct QuantConv {
    int node_idx = -1;
    int in_tid = -1;
    int out_tid = -1;
    Buffer weight_i8;
    Buffer input_i8;
    Buffer output_i32;
    rknpu::Int8Conv2dAttrs attrs;
    std::vector<float> wscale;
    std::vector<std::int32_t> wsum;
    std::vector<std::int32_t> wtap;
    std::vector<float> bias;
    Tensor input_feature;
    Tensor output_feature;
    bool silu = false;
    float ascale = 1.f;
    int azp = 0;
};

class RknpuBackend final : public Backend {
public:
    explicit RknpuBackend(QuantMode quant = QuantMode::None) : quant_(quant) {
        const char* node = getenv("YOLO_RKNPU_NODE");
        if (node && *node) device_ = std::make_unique<rknpu::Device>(rknpu::Device::open(node));
        else device_ = std::make_unique<rknpu::Device>(rknpu::Device::open());
    }

    const char* name() const override { return name_.c_str(); }

    void prepare(Model& m) override {
        model_ = &m;
        slots_.assign(m.tensors.size(), Slot{});
        weight_keep_.clear();
        bias_keep_.clear();
        conv_output_scale_.clear();
        prebuilt_slot_.clear();
        alias_claimed_.clear();
        concat_buffers_.clear();
        fused_conv_node_.clear();
        fused_add_nodes_.clear();
        fused_conv_out_to_add_out_.clear();
        scaled_silu_keep_.clear();
        direct_silu_conv_.clear();
        direct_wide_conv_.clear();
        direct_q6_conv_.clear();
        offset_input_conv_.clear();
        offset_tensors_.assign(m.tensors.size(), 0);
        conv_input_restore_.clear();
        input_host_.clear();
        input_compact_ = Buffer();
        input_is_compact_ = false;
        scaled_silu_enabled_ = scaled_silu_requested() && device_->supports_scaled_silu();
        quant_nodes_.clear();
        quant_conv_.clear();
        lane_batches_.clear();
        maxpool_chains_.clear();
        maxpool_keep_.clear();

        const int nn = (int)m.g.nodes.size();
        producer_.assign(m.tensors.size(), -1);
        consumers_.assign(m.tensors.size(), {});
        for (int i = 0; i < nn; i++) {
            const Node& nd = m.g.nodes[(size_t)i];
            for (int tid : nd.out)
                if (tid >= 0) producer_[(size_t)tid] = i;
            for (int tid : nd.in)
                if (tid >= 0) consumers_[(size_t)tid].push_back(i);
        }

        std::vector<char> handled((size_t)nn, 0);
        std::vector<AttentionInfo> attns;
        find_attention(m, handled, attns);
        if (getenv("YOLO_RKNPU_NODES")) {
            for (int i = 0; i < nn; i++) {
                const Node& nd = m.g.nodes[(size_t)i];
                fprintf(stderr, "node %3d %-14s %-28s in:", i, op_name(nd.op), nd.name.c_str());
                for (int t : nd.in) fprintf(stderr, " %d%s", t, t >= 0 ? m.D(t).str().c_str() : "");
                fprintf(stderr, " out:");
                for (int t : nd.out) fprintf(stderr, " %d%s", t, t >= 0 ? m.D(t).str().c_str() : "");
                if (nd.op == Op::Conv)
                    fprintf(stderr, " act=%d k=%d s=%d g=%d", nd.conv.act, nd.conv.kh, nd.conv.sh, nd.conv.groups);
                fprintf(stderr, "\n");
            }
        }
        select_quant_nodes(m, handled);
        plan_concat_aliasing(m, handled);
        // On RK3588 the direct-offset planner runs once before residual fusion
        // so it can veto fusing a convolution it would otherwise lower directly.
        // Scaled SiLU is disabled on that SoC, so this ordering is safe; the
        // final pass recomputes the labels with the fused residual nodes known.
        if (device_->supports_silu_direct_offset())
            plan_direct_silu(m, handled);
        plan_residual_fusion(m, handled);
        plan_silu_scale_propagation(m, handled);
        plan_direct_silu(m, handled);
        if (getenv("YOLO_RKNPU_NODES")) {
            for (const auto& kv : fused_conv_node_)
                fprintf(stderr, "fused add: conv %d -> add %d (residual %d)\n",
                        kv.first, kv.second.add_node, kv.second.residual_tid);
            fprintf(stderr, "scaled silu keep: %zu producers, %zu restored consumers\n",
                    scaled_silu_keep_.size(), conv_input_restore_.size());
            fprintf(stderr, "direct silu offset: %zu producers, %zu offset consumers\n",
                    direct_silu_conv_.size(), offset_input_conv_.size());
        }

        // Graph input. The compact C=3 layout is used by the first conv; any other input
        // needs an ordinary Feature (C must be a multiple of the RK356x channel atom).
        const int in_tid = m.input_tid;
        const TensorDesc in_desc = m.D(in_tid);
        if (in_desc.n != 1) fail("rknpu: batch size other than 1 is not supported");
        if (in_desc.c == 3) {
            input_is_compact_ = true;
            input_compact_ = device_->allocate(device_->compact_c3_storage_bytes(
                (uint32_t)in_desc.h, (uint32_t)in_desc.w));
            slots_[(size_t)in_tid].kind = Slot::Kind::InputCompact;
            input_host_.assign((size_t)in_desc.elems(), 0.f);
        } else {
            rknpu::Tensor t = make_feature(in_desc.c, in_desc.h, in_desc.w, "graph input");
            slots_[(size_t)in_tid].kind = Slot::Kind::Feature;
            slots_[(size_t)in_tid].feature = t;
        }

        name_ = std::string("rknpu (") + rknpu::to_string(device_->info().soc) + ", " +
                (quant_ == QuantMode::W8A8 ? "w8a8)" : "fp16)");
        prepare_quant_weights(m);

        programs_.clear();
        program_ = nullptr;
        // Keep each submitted job below the driver's 6 s timeout while avoiding
        // unnecessary command-buffer allocations and cache-sync calls. 256 nodes
        // puts current YOLO8/11/26 graphs in a single submit (still far below
        // the timeout); larger graphs are split. YOLO_RKNPU_CHUNK overrides the
        // node count per chunk (1 = one submit per node, for debugging).
        const char* chunk_env = getenv("YOLO_RKNPU_CHUNK");
        const int chunk_nodes = (chunk_env && *chunk_env) ? std::max(1, atoi(chunk_env)) : 256;
        const int chunk_size = std::max(1, std::min(nn, chunk_nodes));
        // Do not let a chunk end on a MaxPool (PPU) node: a job whose final
        // task is the RK3566 PPU needs a driver reset after submit, which
        // costs about 100 ms. Extend the chunk past consecutive MaxPool nodes
        // at the boundary instead.
        std::vector<char> is_chunk_start((size_t)nn, 0);
        is_chunk_start[0] = 1;
        for (int e = chunk_size; e < nn; ) {
            while (e < nn && m.g.nodes[(size_t)e - 1].op == Op::MaxPool) ++e;
            if (e >= nn) break;
            is_chunk_start[(size_t)e] = 1;
            e += chunk_size;
        }
        plan_maxpool_chain(m, handled, is_chunk_start, nn);
        plan_lane_batches(m, handled, is_chunk_start, nn);
        for (int i = 0; i < nn; i++) {
            const bool quant = quant_nodes_.count(i) && !handled[(size_t)i] &&
                               !fused_add_nodes_.count(i);
            if (quant) {
                try {
                    lower_conv_int8(m, i);
                } catch (const rknpu::Error& e) {
                    fail(strfmt("rknpu: node %s (w8a8): %s", m.g.nodes[(size_t)i].name.c_str(),
                                e.what()));
                }
                continue;
            }
            if (is_chunk_start[(size_t)i] || program_ == nullptr)
                start_program(strfmt("%d:%s", i, m.g.nodes[(size_t)i].name.c_str()));
            auto bit = lane_batches_.find(i);
            if (bit != lane_batches_.end()) {
                const LaneBatchPlan& plan = bit->second;
                program_->begin_parallel_batch();
                for (const auto& lane : plan.lanes) {
                    program_->begin_batch_lane();
                    for (int k = lane.first; k < lane.second; ++k) {
                        try {
                            lower_node(m, k);
                        } catch (const rknpu::Error& e) {
                            fail(strfmt("rknpu: node %s (%s): %s",
                                        m.g.nodes[(size_t)k].name.c_str(),
                                        op_name(m.g.nodes[(size_t)k].op),
                                        e.what()));
                        }
                    }
                    program_->end_batch_lane();
                }
                program_->end_parallel_batch();
                for (int k : plan.deferred) {
                    try {
                        lower_node(m, k);
                    } catch (const rknpu::Error& e) {
                        fail(strfmt("rknpu: node %s (%s): %s",
                                    m.g.nodes[(size_t)k].name.c_str(),
                                    op_name(m.g.nodes[(size_t)k].op), e.what()));
                    }
                }
                i = plan.end - 1;
                continue;
            }
            if (handled[(size_t)i]) {
                for (const AttentionInfo& a : attns) {
                    if (a.view_node != i) continue;
                    try {
                        lower_attention(m, a);
                    } catch (const rknpu::Error& e) {
                        fail(strfmt("rknpu: node %s (attention): %s", m.g.nodes[(size_t)i].name.c_str(),
                                    e.what()));
                    }
                    break;
                }
                continue;
            }
            if (fused_add_nodes_.count(i)) continue;
            const Node& nd = m.g.nodes[(size_t)i];
            try {
                lower_node(m, i);
            } catch (const rknpu::Error& e) {
                fail(strfmt("rknpu: node %s (%s): %s", nd.name.c_str(), op_name(nd.op), e.what()));
            }
        }

        programs_.erase(std::remove_if(programs_.begin(), programs_.end(),
                                       [](const ExecutionStep& c) {
                                           return c.kind == ExecutionStep::Kind::Program &&
                                                  (!c.program || c.program->empty());
                                       }),
                        programs_.end());
        program_ = nullptr;
        if (programs_.empty()) fail("rknpu: graph lowered to an empty program");

        // Every graph output and layer output must be observable through get().
        for (int tid : m.g.outputs) {
            if (tid < 0 || slots_[(size_t)tid].kind == Slot::Kind::None)
                fail("rknpu: graph output was not produced");
        }
        for (int tid : m.layer_out) {
            if (tid >= 0 && slots_[(size_t)tid].kind == Slot::Kind::None)
                fail("rknpu: layer output was not produced");
        }
    }

    void set_input(int tid, const float* data) override {
        if (tid != model_->input_tid) fail("rknpu: set_input on a non-input tensor");
        const TensorDesc d = model_->D(tid);
        const size_t n = (size_t)d.elems();
        input_host_.assign(data, data + n);
        Slot& s = slots_[(size_t)tid];
        if (s.kind == Slot::Kind::InputCompact) {
            const std::vector<uint16_t> packed = device_->pack_compact_c3_nchw_fp16(input_host_, d.h, d.w);
            input_compact_.write(packed.data(), packed.size() * sizeof(uint16_t));
        } else if (s.kind == Slot::Kind::Feature) {
            device_->write_feature(s.feature, input_host_);
        } else {
            fail("rknpu: graph input has no storage");
        }
    }

    void run() override {
        if (programs_.empty()) fail("rknpu: program is empty");
        const bool trace = getenv("YOLO_RKNPU_TRACE") != nullptr;
        double total = 0;
        for (auto& c : programs_) {
            const auto t0 = std::chrono::steady_clock::now();
            if (c.kind == ExecutionStep::Kind::HostQuantize) {
                host_quantize_node(c.node_idx);
                if (trace) {
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0)
                                          .count();
                    fprintf(stderr, "rknpu host quant %8.2f ms  %s\n", ms, c.label.c_str());
                }
                continue;
            }
            if (c.kind == ExecutionStep::Kind::HostDequantize) {
                host_dequantize_node(c.node_idx);
                if (trace) {
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0)
                                          .count();
                    fprintf(stderr, "rknpu host dequant %8.2f ms  %s\n", ms, c.label.c_str());
                }
                continue;
            }
            if (!c.program) fail("rknpu: program step has no program");
            c.program->submit();
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            total += ms;
            if (trace) fprintf(stderr, "rknpu submit %8.2f ms  %s\n", ms, c.label.c_str());
        }
        if (trace) fprintf(stderr, "rknpu submit total %.2f ms (%zu jobs)\n", total, programs_.size());
    }

    void get(int tid, float* dst) override {
        if (tid < 0 || (size_t)tid >= slots_.size()) fail("rknpu: bad tensor id");
        if (!dst) fail("rknpu: null destination buffer");
        const int64_t expected = model_->D(tid).elems();
        const Slot& s = slots_[(size_t)tid];
        const bool offset =
            tid >= 0 && (size_t)tid < offset_tensors_.size() &&
            offset_tensors_[(size_t)tid];
        // Direct-offset tensors are stored as value + kSiluDirectOutputOffset;
        // undo the constant for every external read (graph outputs, layer
        // outputs, --dump-node and --dump-layers).
        auto undo_offset = [&]() {
            if (offset)
                for (int64_t i = 0; i < expected; i++)
                    dst[i] -= rknpu::kSiluDirectOutputOffset;
        };
        switch (s.kind) {
            case Slot::Kind::Feature: {
                const std::vector<float> v = device_->read_feature(s.feature);
                if ((int64_t)v.size() != expected) fail("rknpu: feature readback size mismatch");
                std::memcpy(dst, v.data(), v.size() * sizeof(float));
                if (s.read_scale != 1.f)
                    for (int64_t i = 0; i < expected; i++) dst[i] *= s.read_scale;
                undo_offset();
                return;
            }
            case Slot::Kind::Pieces: {
                int64_t off = 0;
                for (const FeaturePiece& p : s.pieces) {
                    if (p.contiguous) {
                        const size_t n = p.tensor.element_count();
                        if (off + (int64_t)n > expected) fail("rknpu: tensor readback overflow");
                        std::vector<uint16_t> raw(n);
                        device_->read(p.tensor, raw.data());
                        for (size_t k = 0; k < n; k++) dst[off + (int64_t)k] = fp16_to_fp32(raw[k]);
                        off += (int64_t)n;
                    } else {
                        const std::vector<float> v = device_->read_feature(p.tensor);
                        if (off + (int64_t)v.size() > expected) fail("rknpu: tensor readback overflow");
                        std::memcpy(dst + off, v.data(), v.size() * sizeof(float));
                        off += (int64_t)v.size();
                    }
                }
                if (off != expected) fail("rknpu: pieces readback size mismatch");
                if (s.read_scale != 1.f)
                    for (int64_t i = 0; i < expected; i++) dst[i] *= s.read_scale;
                undo_offset();
                return;
            }
            case Slot::Kind::InputCompact: {
                if ((int64_t)input_host_.size() != expected) fail("rknpu: input readback unavailable");
                std::memcpy(dst, input_host_.data(), input_host_.size() * sizeof(float));
                undo_offset();
                return;
            }
            case Slot::Kind::None:
                fail("rknpu: tensor has no storage");
        }
    }

private:
    // ---- storage helpers

    Tensor make_feature(int c, int h, int w, const char* what) {
        if (c % 4 != 0) fail(strfmt("rknpu: %s channels %d are not a multiple of 4", what, c));
        return device_->create_feature_tensor(Shape({c, h, w}));
    }

    Tensor alloc_feature_slot(int tid) {
        const auto pre = prebuilt_slot_.find(tid);
        if (pre != prebuilt_slot_.end()) {
            Slot& s = slots_[(size_t)tid];
            s.kind = Slot::Kind::Feature;
            s.feature = pre->second;
            s.pieces.clear();
            s.read_scale = 1.f;
            return pre->second;
        }
        const auto fused = fused_conv_out_to_add_out_.find(tid);
        if (fused != fused_conv_out_to_add_out_.end()) {
            const int add_tid = fused->second;
            Tensor target;
            const auto pre_add = prebuilt_slot_.find(add_tid);
            if (pre_add != prebuilt_slot_.end()) {
                target = pre_add->second;
            } else {
                const TensorDesc& ad = model_->D(add_tid);
                if (ad.n != 1)
                    fail("rknpu: batch size other than 1 is not supported");
                target = make_feature(ad.c, ad.h, ad.w, "activation");
            }
            Slot& as = slots_[(size_t)add_tid];
            as.kind = Slot::Kind::Feature;
            as.feature = target;
            as.pieces.clear();
            as.read_scale = 1.f;
            return target;
        }
        const TensorDesc& d = model_->D(tid);
        if (d.n != 1) fail("rknpu: batch size other than 1 is not supported");
        Tensor t = make_feature(d.c, d.h, d.w, "activation");
        Slot& s = slots_[(size_t)tid];
        s.kind = Slot::Kind::Feature;
        s.feature = t;
        s.pieces.clear();
        s.read_scale = 1.f;
        return t;
    }

    // Allocate a hardware-aligned activation parent and expose only the
    // logical channel prefix as the graph tensor.  Used for dense Conv outputs
    // whose channel count is not a multiple of four (for example a Detect
    // class branch with nc=14 in a self-trained model).
    Tensor alloc_padded_feature_slot(int tid, int padded_c) {
        if (prebuilt_slot_.count(tid) || fused_conv_out_to_add_out_.count(tid))
            fail("rknpu: padded-channel output conflicts with a planned alias/fusion");
        const TensorDesc& d = model_->D(tid);
        if (d.n != 1) fail("rknpu: batch size other than 1 is not supported");
        if (padded_c < d.c || padded_c % 4 != 0)
            fail("rknpu: invalid padded output channel count");
        Tensor parent = make_feature(padded_c, d.h, d.w, "activation padded");
        Tensor view = device_->create_feature_channel_view(
            parent.buffer(), Shape({d.c, d.h, d.w}), 0);
        Slot& s = slots_[(size_t)tid];
        s.kind = Slot::Kind::Feature;
        s.feature = view;
        s.pieces.clear();
        s.read_scale = 1.f;
        return parent;
    }

    const Tensor& feature_of(int tid) const {
        const Slot& s = slots_[(size_t)tid];
        if (s.kind != Slot::Kind::Feature)
            fail(strfmt("rknpu: tensor %d is not an ordinary Feature activation", tid));
        return s.feature;
    }

    void set_pieces(int tid, std::vector<FeaturePiece> pieces) {
        Slot& s = slots_[(size_t)tid];
        s.kind = Slot::Kind::Pieces;
        s.pieces = std::move(pieces);
        s.feature = Tensor();
        s.read_scale = 1.f;
    }

    // ---- graph analysis

    int find_consumer(int tid, const std::function<bool(const Node&)>& pred, const char* what,
                      const std::string& tag) const {
        for (int j : consumers_[(size_t)tid]) {
            if (pred(model_->g.nodes[(size_t)j])) return j;
        }
        fail(strfmt("%s: unsupported attention graph (missing %s)", tag.c_str(), what));
        return -1;
    }

    static bool same_desc(const TensorDesc& a, const TensorDesc& b) {
        return a.n == b.n && a.c == b.c && a.h == b.h && a.w == b.w;
    }

    void find_attention(Model& m, std::vector<char>& handled, std::vector<AttentionInfo>& attns) {
        const int nn = (int)m.g.nodes.size();
        for (int si = 0; si < nn; si++) {
            const Node& sp = m.g.nodes[(size_t)si];
            if (sp.op != Op::Split || sp.axis != 2 || handled[(size_t)si]) continue;
            const std::string tag = sp.name;
            if (sp.in.size() != 1 || sp.out.size() != 3)
                fail(tag + ": rknpu expects the attention Split to have one input and three outputs");
            const int view_idx = producer_[(size_t)sp.in[0]];
            if (view_idx < 0 || m.g.nodes[(size_t)view_idx].op != Op::Reshape)
                fail(tag + ": rknpu attention Split is not preceded by the qkv Reshape");
            const Node& view = m.g.nodes[(size_t)view_idx];
            const TensorDesc vin = m.D(view.in[0]);
            const TensorDesc vout = m.D(view.out[0]);

            AttentionInfo a;
            a.view_node = view_idx;
            a.split_node = si;
            if (vin.n != 1 || vout.n != 1 || vin.c != vout.c * vout.h || (int64_t)vin.h * vin.w != vout.w)
                fail(tag + ": rknpu attention view shape is not [1,nh,D,N] over [1,nh*D,H,W]");
            a.nh = vout.c;
            const int D = vout.h;
            a.T = vout.w;
            if (sp.sizes.size() != 3 || sp.sizes[0] != sp.sizes[1])
                fail(tag + ": rknpu attention expects Split sizes [kd,kd,hd]");
            a.kd = sp.sizes[0];
            a.hd = sp.sizes[2];
            if (a.kd + a.kd + a.hd != D)
                fail(tag + ": rknpu attention split sizes do not match the qkv head width");
            if (a.kd % 16 != 0 || a.hd % 16 != 0)
                fail(tag + ": rknpu attention requires kd and hd to be multiples of 16");

            const TensorDesc qdesc = m.D(sp.out[0]);
            const TensorDesc kdesc = m.D(sp.out[1]);
            const TensorDesc vdesc = m.D(sp.out[2]);
            auto expect = [&](const TensorDesc& d, int c, int h, int w, const char* what) {
                if (d.n != 1 || d.c != c || d.h != h || d.w != w)
                    fail(strfmt("%s: rknpu attention %s shape %s is not [1,%d,%d,%d]", tag.c_str(), what,
                                d.str().c_str(), c, h, w));
            };
            expect(qdesc, a.nh, a.kd, a.T, "q");
            expect(kdesc, a.nh, a.kd, a.T, "k");
            expect(vdesc, a.nh, a.hd, a.T, "v");

            a.qT_node = find_consumer(
                sp.out[0], [&](const Node& nd) { return is_swap_last_two(nd); }, "q Transpose", tag);
            expect(m.D(m.g.nodes[(size_t)a.qT_node].out[0]), a.nh, a.T, a.kd, "qT");

            const int qT_out = m.g.nodes[(size_t)a.qT_node].out[0];
            for (int j : consumers_[(size_t)qT_out]) {
                const Node& nd = m.g.nodes[(size_t)j];
                if (nd.op == Op::MatMul && nd.in.size() == 2 && nd.in[0] == qT_out &&
                    nd.in[1] == sp.out[1]) {
                    a.qk_node = j;
                    break;
                }
            }
            if (a.qk_node < 0) fail(tag + ": rknpu attention graph has no qk MatMul");
            expect(m.D(m.g.nodes[(size_t)a.qk_node].out[0]), a.nh, a.T, a.T, "qk");

            a.scale_node = find_consumer(
                m.g.nodes[(size_t)a.qk_node].out[0],
                [&](const Node& nd) {
                    return nd.op == Op::Mul && nd.in.size() == 1 &&
                           nd.in[0] == m.g.nodes[(size_t)a.qk_node].out[0];
                },
                "attention scale Mul", tag);
            a.scale = m.g.nodes[(size_t)a.scale_node].scale;

            a.softmax_node = find_consumer(
                m.g.nodes[(size_t)a.scale_node].out[0],
                [&](const Node& nd) {
                    return nd.op == Op::Softmax && nd.axis == 3 && nd.in.size() == 1 &&
                           nd.in[0] == m.g.nodes[(size_t)a.scale_node].out[0];
                },
                "attention Softmax", tag);
            expect(m.D(m.g.nodes[(size_t)a.softmax_node].out[0]), a.nh, a.T, a.T, "softmax");

            a.attnT_node = find_consumer(
                m.g.nodes[(size_t)a.softmax_node].out[0], [&](const Node& nd) { return is_swap_last_two(nd); },
                "attention Transpose", tag);
            expect(m.D(m.g.nodes[(size_t)a.attnT_node].out[0]), a.nh, a.T, a.T, "attnT");

            for (int j : consumers_[(size_t)sp.out[2]]) {
                const Node& nd = m.g.nodes[(size_t)j];
                if (nd.op == Op::MatMul && nd.in.size() == 2 && nd.in[0] == sp.out[2] &&
                    nd.in[1] == m.g.nodes[(size_t)a.attnT_node].out[0]) {
                    a.vattn_node = j;
                    break;
                }
            }
            if (a.vattn_node < 0) fail(tag + ": rknpu attention graph has no PV MatMul");
            expect(m.D(m.g.nodes[(size_t)a.vattn_node].out[0]), a.nh, a.hd, a.T, "vattn");

            const TensorDesc xd = m.D(m.g.nodes[(size_t)a.vattn_node].out[0]);
            (void)xd;
            // flat / vflat collapse the per-head [1,nh,hd,T] result back to [1,C,H,W].
            auto is_flat = [&](const Node& nd) {
                if (nd.op != Op::Reshape || nd.in.size() != 1) return false;
                const TensorDesc out = m.D(nd.out[0]);
                return out.n == 1 && out.c == a.nh * a.hd && (int64_t)out.h * out.w == a.T;
            };
            for (int j : consumers_[m.g.nodes[(size_t)a.vattn_node].out[0]]) {
                if (is_flat(m.g.nodes[(size_t)j])) {
                    a.flat_node = j;
                    break;
                }
            }
            if (a.flat_node < 0) fail(tag + ": rknpu attention graph has no flat Reshape");
            for (int j : consumers_[(size_t)sp.out[2]]) {
                if (is_flat(m.g.nodes[(size_t)j])) {
                    a.vflat_node = j;
                    break;
                }
            }
            if (a.vflat_node < 0) fail(tag + ": rknpu attention graph has no vflat Reshape");
            for (int j : consumers_[(size_t)m.g.nodes[(size_t)a.vflat_node].out[0]]) {
                if (m.g.nodes[(size_t)j].op != Op::Conv) continue;
                const Node& pe = m.g.nodes[(size_t)j];
                // Only the depthwise position-encoding conv is folded into
                // the PV batch: depthwise convs are never residual-fused, so
                // it cannot depend on the flat result produced by that batch.
                if (pe.in.size() >= 2 && pe.conv.groups == m.D(pe.in[0]).c) {
                    a.pe_node = j;
                    break;
                }
            }
            if (a.pe_node >= 0) {
                const int flat_tid = m.g.nodes[(size_t)a.flat_node].out[0];
                const int pe_tid = m.g.nodes[(size_t)a.pe_node].out[0];
                for (int j : consumers_[flat_tid]) {
                    const Node& nd = m.g.nodes[(size_t)j];
                    if (nd.op != Op::Add || nd.in.size() != 2) continue;
                    const int other = nd.in[0] == flat_tid ? nd.in[1] :
                                      (nd.in[1] == flat_tid ? nd.in[0] : -1);
                    if (other == pe_tid) {
                        a.add_node = j;
                        break;
                    }
                }
            }
            const TensorDesc flat_desc = m.D(m.g.nodes[(size_t)a.flat_node].out[0]);
            if (vin.h != flat_desc.h || vin.w != flat_desc.w || vin.h * vin.w != a.T)
                fail(tag + ": rknpu attention spatial shape is inconsistent");
            if (vin.c != a.nh * (2 * a.kd + a.hd) || flat_desc.c != a.nh * a.hd)
                fail(tag + ": rknpu attention channel shape is inconsistent");
            if (!same_desc(flat_desc, m.D(m.g.nodes[(size_t)a.vflat_node].out[0])))
                fail(tag + ": rknpu flat and vflat shapes differ");

            // Fold the softmax score scale into the qkv convolution's Q output
            // channels (scale/2, compensated by softmax(scale=2)). This removes
            // one full-tensor multiply per attention head. It is only valid
            // when the qkv convolution is a dense 1x1 with no activation and
            // does not take the CNA channel-tiling path; otherwise fall back
            // to scaling inside softmax.
            const int qkv_idx = producer_[(size_t)view.in[0]];
            if (qkv_idx >= 0) {
                const Node& qc = m.g.nodes[(size_t)qkv_idx];
                if (qc.op == Op::Conv) {
                    const TensorDesc qin = m.D(qc.in[0]);
                    const TensorDesc qout = m.D(qc.out[0]);
                    const int D = 2 * a.kd + a.hd;
                    const bool tiled = qin.c >= 32 && qin.c % 16 == 0 &&
                                       (int64_t)qin.w * ((qin.c / 16) - 1) > 2047;
                    const bool compact = qin.c == 3 && qc.in[0] == m.input_tid;
                    if (qc.conv.act == 0 && qc.conv.groups == 1 && qc.conv.kh == 1 &&
                        qc.conv.kw == 1 && qout.c == a.nh * D && !tiled && !compact &&
                        conv_output_scale_.find(qkv_idx) == conv_output_scale_.end()) {
                        std::vector<float> sc((size_t)qout.c, 1.f);
                        const float factor = a.scale * 0.5f;
                        for (int h = 0; h < a.nh; h++)
                            for (int i = 0; i < a.kd; i++)
                                sc[(size_t)(h * D + i)] = factor;
                        conv_output_scale_[qkv_idx] = std::move(sc);
                        a.q_scaled = true;
                    }
                }
            }

            const int ids[] = {a.view_node, a.split_node, a.qT_node, a.qk_node, a.scale_node,
                               a.softmax_node, a.attnT_node, a.vattn_node, a.flat_node, a.vflat_node,
                               a.pe_node, a.add_node};
            for (int idx : ids) {
                if (idx < 0) continue;
                if (handled[(size_t)idx])
                    fail(tag + ": rknpu attention nodes overlap with another attention block");
                handled[(size_t)idx] = 1;
            }
            attns.push_back(a);
        }
    }

    // ---- lowering

    void start_program(const std::string& label) {
        ExecutionStep step;
        step.kind = ExecutionStep::Kind::Program;
        step.program = std::make_unique<rknpu::Program>(*device_);
        step.label = label;
        programs_.push_back(std::move(step));
        program_ = programs_.back().program.get();
    }

    // Re-point a concat output's storage so that each aliasable producer writes
    // directly into its final channel slice. This removes the concat copy and,
    // for C2f/C3k2, the preceding Split copy: the conv that fed the Split writes
    // the first channels and all split pieces are aliased views of that region.
    static bool concat_alias_producer(Op op) {
        switch (op) {
            case Op::Conv:
            case Op::Silu:
            case Op::Sigmoid:
            case Op::Add:
            case Op::Sub:
            case Op::Mul:
            case Op::Div:
            case Op::MaxPool:
            case Op::Upsample:
                return true;
            default:
                return false;
        }
    }

    void plan_concat_aliasing(Model& m, const std::vector<char>& handled) {
        const char* env = getenv("YOLO_RKNPU_CONCAT_ALIAS");
        if (env && *env && atoi(env) == 0) return;
        const int nn = (int)m.g.nodes.size();
        struct Entry {
            int tid;
            int channel;
        };
        for (int ci = 0; ci < nn; ci++) {
            const Node& nd = m.g.nodes[(size_t)ci];
            if (nd.op != Op::Concat || handled[(size_t)ci] || nd.axis != 1) continue;
            if (nd.out.size() != 1 || nd.in.size() < 2) continue;
            const TensorDesc od = m.D(nd.out[0]);
            if (od.n != 1 || od.c <= 0 || od.c % 16 != 0) continue;
            bool eligible = true;
            for (int tid : nd.in) {
                if (tid < 0 || (size_t)tid >= m.g.descs.size()) {
                    eligible = false;
                    break;
                }
                const TensorDesc d = m.D(tid);
                if (d.n != 1 || d.h != od.h || d.w != od.w || d.c <= 0 || d.c % 16 != 0) {
                    eligible = false;
                    break;
                }
            }
            if (!eligible) continue;

            std::vector<char> consumed(nd.in.size(), 0);
            std::vector<Entry> entries;
            std::set<int> claimed;
            int channels = 0;
            bool ok = true;
            auto claim = [&](int tid, int offset) -> bool {
                if (tid < 0 || (size_t)tid >= m.g.descs.size()) return false;
                const TensorDesc d = m.D(tid);
                if (d.n != 1 || d.h != od.h || d.w != od.w || d.c <= 0 ||
                    d.c % 16 != 0 || offset < 0 || offset % 16 != 0)
                    return false;
                if (claimed.count(tid) || alias_claimed_.count(tid) ||
                    prebuilt_slot_.count(tid))
                    return false;
                claimed.insert(tid);
                entries.push_back({tid, offset});
                return true;
            };

            for (size_t i = 0; i < nd.in.size() && ok; i++) {
                if (consumed[i]) continue;
                const int tid = nd.in[i];
                const int p = producer_[(size_t)tid];
                if (p >= 0 && m.g.nodes[(size_t)p].op == Op::Split) {
                    const Node& sp = m.g.nodes[(size_t)p];
                    if (handled[(size_t)p] || sp.axis != 1 || sp.in.size() != 1 ||
                        sp.out.empty() || sp.out[0] != tid) {
                        ok = false;
                        break;
                    }
                    const size_t nouts = sp.out.size();
                    if (i + nouts > nd.in.size()) {
                        ok = false;
                        break;
                    }
                    for (size_t j = 0; j < nouts; j++) {
                        if (nd.in[i + j] != sp.out[j] || consumed[i + j]) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;
                    const int base_tid = sp.in[0];
                    const int pb = base_tid >= 0 ? producer_[(size_t)base_tid] : -1;
                    if (pb < 0 || handled[(size_t)pb] || quant_nodes_.count(pb) ||
                        !concat_alias_producer(m.g.nodes[(size_t)pb].op) ||
                        (m.g.nodes[(size_t)pb].op == Op::Conv &&
                         m.g.nodes[(size_t)pb].conv.groups != 1)) {
                        ok = false;
                        break;
                    }
                    const TensorDesc bd = m.D(base_tid);
                    if (bd.n != 1 || bd.h != od.h || bd.w != od.w || bd.c <= 0 ||
                        bd.c % 16 != 0) {
                        ok = false;
                        break;
                    }
                    int sum = 0;
                    for (int out_tid : sp.out) {
                        const TensorDesc d = m.D(out_tid);
                        if (d.n != 1 || d.h != od.h || d.w != od.w || d.c <= 0 ||
                            d.c % 16 != 0) {
                            ok = false;
                            break;
                        }
                        sum += d.c;
                    }
                    if (!ok || sum != bd.c) {
                        ok = false;
                        break;
                    }
                    if (!claim(base_tid, channels)) {
                        ok = false;
                        break;
                    }
                    int off = channels;
                    for (int out_tid : sp.out) {
                        if (!claim(out_tid, off)) {
                            ok = false;
                            break;
                        }
                        off += m.D(out_tid).c;
                    }
                    if (!ok) break;
                    for (size_t j = 0; j < nouts; j++) consumed[i + j] = 1;
                    channels = off;
                } else {
                    if (p < 0 || handled[(size_t)p] || quant_nodes_.count(p) ||
                        !concat_alias_producer(m.g.nodes[(size_t)p].op) ||
                        (m.g.nodes[(size_t)p].op == Op::Conv &&
                         m.g.nodes[(size_t)p].conv.groups != 1) ||
                        !claim(tid, channels)) {
                        ok = false;
                        break;
                    }
                    channels += m.D(tid).c;
                }
            }
            if (!ok || channels != od.c) continue;

            Tensor cat = make_feature(od.c, od.h, od.w, "concat alias");
            for (const Entry& e : entries) {
                const TensorDesc d = m.D(e.tid);
                prebuilt_slot_.emplace(
                    e.tid, device_->create_feature_channel_view(
                               cat.buffer(), Shape({d.c, d.h, d.w}),
                               (uint32_t)e.channel));
                alias_claimed_.insert(e.tid);
            }
            prebuilt_slot_.emplace(nd.out[0], cat);
            alias_claimed_.insert(nd.out[0]);
            concat_buffers_.push_back(cat);
        }
    }

    // Generalized direct-offset propagation. Label 1 means every element of a
    // tensor carries the same +kSiluDirectOutputOffset constant. Besides a
    // direct SiLU convolution output, the constant survives Split, uniform
    // Concat, MaxPool/Upsample over positive values, and an Add with exactly
    // one offset input (two offset inputs would double the constant and are
    // rejected). A convolution can always consume an offset input by
    // subtracting offset*sum(input weights) from its bias and padding with the
    // offset, so labels terminate at convolution inputs. Operators that cannot
    // preserve a constant offset keep label 0. Label-1 tensors are compensated
    // when read back through get(), so graph and layer outputs may carry the
    // offset too. Fused residual Add nodes are treated as normal Adds, and a
    // fused Conv producer is forced legacy while still compensating its input
    // offset. The small constraint components are solved exactly, choosing
    // direct producers that remove the most conversion elements.
    void plan_direct_silu(Model& m, const std::vector<char>& handled) {
        if (!device_->supports_silu_direct_offset()) return;
        if (scaled_silu_enabled_) return;
        const char* env = getenv("YOLO_RKNPU_DIRECT_SILU");
        if (env && *env && atoi(env) == 0) return;
        const char* q6_env = getenv("YOLO_RKNPU_DIRECT_Q6");
        const bool q6_enabled = !(q6_env && *q6_env && atoi(q6_env) == 0);
        direct_silu_conv_.clear();
        direct_wide_conv_.clear();
        direct_q6_conv_.clear();
        offset_input_conv_.clear();
        offset_tensors_.assign(m.tensors.size(), 0);
        const int nn = (int)m.g.nodes.size();
        const int tt = (int)m.g.descs.size();

        // Direct producers: SiLU convolutions that the host-weight API can
        // lower without input-channel tiling.
        std::vector<char> direct_ok((size_t)nn, 0);
        std::vector<int> direct_tid((size_t)nn, -1);
        for (int i = 0; i < nn; i++) {
            if (handled[(size_t)i] || quant_nodes_.count(i) ||
                fused_conv_node_.count(i) || fused_add_nodes_.count(i))
                continue;
            const Node& nd = m.g.nodes[(size_t)i];
            if (nd.op != Op::Conv || nd.conv.act != 1 || nd.out.size() != 1)
                continue;
            const int tid = nd.out[0];
            if (tid < 0 || tid >= tt) continue;
            if (nd.in.size() < 3 || !nd.conv.bias) continue;
            const TensorDesc in_d = m.D(nd.in[0]);
            const TensorDesc out_d = m.D(tid);
            if (out_d.c % 4 != 0) continue;
            if (nd.conv.groups != 1 && nd.conv.groups != in_d.c) continue;
            const bool compact_stem = in_d.c == 3 && nd.in[0] == m.input_tid;
            // The model input is normalised to [0,1], so the worst-case
            // pre-activation of a compact stem is bias + sum of its positive
            // weights.  Pick the default Q10 table up to 126, Q9 up to 252,
            // Q8 up to 252, and Q6 (range ~1000) when that bound fits.
            bool stem_wide = false;
            bool stem_q6 = false;
            if (compact_stem) {
                const yolo::Tensor& stem_w = m.T(nd.in[1]);
                const yolo::Tensor& stem_b = m.T(nd.in[2]);
                if (stem_w.host.size() % (size_t)out_d.c != 0 ||
                    stem_b.host.size() != (size_t)out_d.c)
                    continue;
                const size_t per = stem_w.host.size() / (size_t)out_d.c;
                double max_act = -1e30;
                for (int o = 0; o < out_d.c; ++o) {
                    double s = stem_b.host[(size_t)o];
                    for (size_t z = 0; z < per; ++z) {
                        const double w = stem_w.host[(size_t)o * per + z];
                        if (w > 0.0) s += w;
                    }
                    if (s > max_act) max_act = s;
                }
                if (!(max_act <= 1000.0)) continue;
                stem_q6 = max_act > 252.0;
                if (stem_q6 && !q6_enabled) continue;
                stem_wide = max_act > 126.0 && !stem_q6;
            }
            const bool depthwise = nd.conv.groups == in_d.c &&
                                   nd.conv.groups == out_d.c;
            if (device_->conv2d_requires_channel_tiling(
                    (uint32_t)in_d.h, (uint32_t)in_d.w, (uint32_t)in_d.c,
                    (uint32_t)out_d.c, (uint32_t)nd.conv.kh,
                    (uint32_t)nd.conv.sh, (uint32_t)nd.conv.ph,
                    (uint32_t)nd.conv.pw, depthwise))
                continue;
            direct_ok[(size_t)i] = 1;
            direct_tid[(size_t)i] = tid;
            if (stem_q6) direct_q6_conv_.insert(i);
            else if (stem_wide) direct_wide_conv_.insert(i);
        }

        // The stem layer 1 and graph outputs stay in the normal two-pass form:
        // their pre-activations can exceed the direct LUT ceiling (up to ~198).
        // Layer 0 may carry the offset only when it is a narrow compact C=3
        // stem that the direct planner selected above.
        std::vector<char> forced0((size_t)tt, 0);
        for (int tid : m.g.outputs)
            if (tid >= 0 && tid < tt) forced0[(size_t)tid] = 1;
        for (int li = 0; li < (int)m.layer_out.size() && li < 2; li++) {
            const int tid = m.layer_out[(size_t)li];
            if (tid < 0 || tid >= tt) continue;
            bool stem_direct = false;
            if (li == 0) {
                const int p = producer_[(size_t)tid];
                if (p >= 0 && p < nn && direct_ok[(size_t)p]) {
                    const Node& pn = m.g.nodes[(size_t)p];
                    stem_direct = pn.op == Op::Conv && pn.in.size() >= 2 &&
                                  pn.in[0] == m.input_tid &&
                                  m.D(pn.in[0]).c == 3;
                }
            }
            if (!stem_direct) forced0[(size_t)tid] = 1;
        }

        // If a label-1 tensor is guaranteed positive, zero-padded MaxPool and
        // Upsample preserve its constant offset. Direct SiLU outputs are >=
        // offset - 0.2785 > 0; Split/Concat/Upsample/MaxPool of positive
        // tensors stay positive. Add can mix in negative residuals, so its
        // output is not assumed positive.
        std::vector<char> positive((size_t)tt, 0);
        for (int i = 0; i < nn; i++) {
            if (handled[(size_t)i] || quant_nodes_.count(i) ||
                fused_conv_node_.count(i) || fused_add_nodes_.count(i))
                continue;
            const Node& nd = m.g.nodes[(size_t)i];
            switch (nd.op) {
            case Op::Conv:
                if (direct_ok[(size_t)i] && nd.out.size() == 1 &&
                    nd.out[0] >= 0 && nd.out[0] < tt)
                    positive[(size_t)nd.out[0]] = 1;
                break;
            case Op::Split:
                if (!nd.in.empty() && nd.in[0] >= 0 && nd.in[0] < tt &&
                    positive[(size_t)nd.in[0]])
                    for (int t : nd.out)
                        if (t >= 0 && t < tt) positive[(size_t)t] = 1;
                break;
            case Op::MaxPool:
            case Op::Upsample:
                if (!nd.in.empty() && nd.in[0] >= 0 && nd.in[0] < tt &&
                    nd.out.size() == 1 && nd.out[0] >= 0 && nd.out[0] < tt &&
                    positive[(size_t)nd.in[0]])
                    positive[(size_t)nd.out[0]] = 1;
                break;
            case Op::Concat:
                if (!nd.in.empty() && nd.out.size() == 1) {
                    bool all = true;
                    for (int t : nd.in)
                        if (t < 0 || t >= tt || !positive[(size_t)t]) all = false;
                    if (all && nd.out[0] >= 0 && nd.out[0] < tt)
                        positive[(size_t)nd.out[0]] = 1;
                }
                break;
            default:
                break;
            }
        }

        struct OffsetDsu {
            std::vector<int> p;
            std::vector<char> fixed;
            explicit OffsetDsu(int n) : p((size_t)n), fixed((size_t)n, 0) {
                for (int i = 0; i < n; i++) p[(size_t)i] = i;
            }
            int find(int x) {
                int r = x;
                while (p[(size_t)r] != r) r = p[(size_t)r];
                while (p[(size_t)x] != x) {
                    const int q = p[(size_t)x];
                    p[(size_t)x] = r;
                    x = q;
                }
                return r;
            }
            void force(int x) {
                if (x >= 0 && x < (int)p.size()) fixed[(size_t)find(x)] = 1;
            }
            bool is_fixed(int x) { return fixed[(size_t)find(x)] != 0; }
            void unite(int a, int b) {
                a = find(a);
                b = find(b);
                if (a == b) return;
                p[(size_t)b] = a;
                fixed[(size_t)a] |= fixed[(size_t)b];
            }
        };
        OffsetDsu dsu(tt);

        auto force_all = [&](const Node& nd) {
            for (int t : nd.in)
                if (t >= 0 && t < tt) dsu.force(t);
            for (int t : nd.out)
                if (t >= 0 && t < tt) dsu.force(t);
        };

        // Graph inputs and constants have no offset. We also require every
        // non-feature Conv input to stay 0.
        for (int t = 0; t < tt; t++)
            if (producer_[(size_t)t] < 0 || forced0[(size_t)t]) dsu.force(t);
        if (m.input_tid >= 0 && m.input_tid < tt) dsu.force(m.input_tid);

        struct AddTriple {
            int y, a, b;
        };
        std::vector<AddTriple> add_nodes;
        for (int i = 0; i < nn; i++) {
            const Node& nd = m.g.nodes[(size_t)i];
            if (handled[(size_t)i] || quant_nodes_.count(i)) {
                force_all(nd);
                continue;
            }
            switch (nd.op) {
            case Op::Conv: {
                if (!direct_ok[(size_t)i])
                    for (int t : nd.out) dsu.force(t);
                if (nd.in.empty()) break;
                const TensorDesc in_d = m.D(nd.in[0]);
                if (nd.in.size() < 3 || !nd.conv.bias ||
                    (in_d.c == 3 && nd.in[0] == m.input_tid))
                    dsu.force(nd.in[0]);
                for (std::size_t k = 1; k < nd.in.size(); k++)
                    dsu.force(nd.in[k]);
                break;
            }
            case Op::Split:
                if (nd.in.size() == 1 && nd.in[0] >= 0 && nd.in[0] < tt) {
                    for (int t : nd.out)
                        if (t >= 0 && t < tt) dsu.unite(nd.in[0], t);
                } else {
                    force_all(nd);
                }
                break;
            case Op::Concat: {
                bool ok = !nd.in.empty();
                for (int t : nd.in)
                    if (t < 0 || t >= tt) ok = false;
                for (int t : nd.out)
                    if (t < 0 || t >= tt) ok = false;
                if (ok) {
                    const int base = nd.in[0];
                    for (int t : nd.in) dsu.unite(base, t);
                    for (int t : nd.out) dsu.unite(base, t);
                } else {
                    force_all(nd);
                }
                break;
            }
            case Op::Add:
                if (nd.in.size() != 2 || nd.out.size() != 1 ||
                    nd.in[0] < 0 || nd.in[1] < 0 || nd.out[0] < 0 ||
                    nd.in[0] >= tt || nd.in[1] >= tt || nd.out[0] >= tt) {
                    force_all(nd);
                } else {
                    add_nodes.push_back({nd.out[0], nd.in[0], nd.in[1]});
                }
                break;
            case Op::MaxPool:
            case Op::Upsample:
                if (nd.in.size() == 1 && nd.out.size() == 1 &&
                    nd.in[0] >= 0 && nd.in[0] < tt &&
                    nd.out[0] >= 0 && nd.out[0] < tt &&
                    positive[(size_t)nd.in[0]]) {
                    dsu.unite(nd.in[0], nd.out[0]);
                } else {
                    force_all(nd);
                }
                break;
            default:
                force_all(nd);
                break;
            }
        }

        // Add constraints: y = a XOR b and not(a && b), where a/b are the
        // input labels. Simplify fixed/equal cases, then solve the remaining
        // components by enumeration.
        bool changed = true;
        while (changed) {
            changed = false;
            std::vector<AddTriple> next;
            next.reserve(add_nodes.size());
            for (AddTriple c : add_nodes) {
                const int y = dsu.find(c.y);
                const int a = dsu.find(c.a);
                const int b = dsu.find(c.b);
                if (dsu.is_fixed(y)) {
                    if (!dsu.is_fixed(a)) { dsu.force(a); changed = true; }
                    if (!dsu.is_fixed(b)) { dsu.force(b); changed = true; }
                    continue;
                }
                const bool fa = dsu.is_fixed(a);
                const bool fb = dsu.is_fixed(b);
                if (fa && fb) {
                    if (!dsu.is_fixed(y)) { dsu.force(y); changed = true; }
                    continue;
                }
                if (fa) {
                    dsu.unite(y, b);
                    changed = true;
                    continue;
                }
                if (fb) {
                    dsu.unite(y, a);
                    changed = true;
                    continue;
                }
                if (a == b) {
                    if (!dsu.is_fixed(a)) { dsu.force(a); changed = true; }
                    if (!dsu.is_fixed(y)) { dsu.force(y); changed = true; }
                    continue;
                }
                if (y == a) {
                    if (!dsu.is_fixed(b)) { dsu.force(b); changed = true; }
                    continue;
                }
                if (y == b) {
                    if (!dsu.is_fixed(a)) { dsu.force(a); changed = true; }
                    continue;
                }
                next.push_back({y, a, b});
            }
            add_nodes.swap(next);
        }

        // Objective weight: conversion elements removed by choosing a class
        // as offset. All producers in the same equality class are enabled or
        // disabled together.
        std::vector<double> weight((size_t)tt, 0.0);
        std::vector<int> source_count((size_t)tt, 0);
        for (int i = 0; i < nn; i++) {
            if (!direct_ok[(size_t)i]) continue;
            const int tid = direct_tid[(size_t)i];
            const int r = dsu.find(tid);
            if (dsu.is_fixed(r)) continue;
            const TensorDesc od = m.D(tid);
            weight[(size_t)r] += (double)od.c * (double)od.h * (double)od.w;
            source_count[(size_t)r]++;
        }

        std::map<int, int> comp_index;
        std::vector<int> var_root;
        auto add_var = [&](int root) {
            auto it = comp_index.find(root);
            if (it != comp_index.end()) return it->second;
            const int id = (int)comp_index.size();
            comp_index[root] = id;
            var_root.push_back(root);
            return id;
        };
        struct AddCon {
            int y, a, b;
        };
        std::vector<AddCon> cons;
        for (const AddTriple& c : add_nodes) {
            AddCon d;
            d.y = add_var(dsu.find(c.y));
            d.a = add_var(dsu.find(c.a));
            d.b = add_var(dsu.find(c.b));
            cons.push_back(d);
        }

        const int nv = (int)var_root.size();
        OffsetDsu cdsu(nv);
        for (const AddCon& c : cons) {
            cdsu.unite(c.y, c.a);
            cdsu.unite(c.y, c.b);
        }
        std::map<int, std::vector<int>> groups;
        for (int i = 0; i < nv; i++) groups[cdsu.find(i)].push_back(i);
        std::map<int, std::vector<AddCon>> group_cons;
        for (const AddCon& c : cons)
            group_cons[cdsu.find(c.y)].push_back(c);

        std::map<int, int> root_label;
        for (const auto& kv : groups) {
            const std::vector<int>& g = kv.second;
            const int n = (int)g.size();
            const auto cit = group_cons.find(kv.first);
            if (n == 0) continue;
            if (cit == group_cons.end()) {
                for (int idx : g) root_label[var_root[(size_t)idx]] = 0;
                continue;
            }
            std::vector<int> local((size_t)nv, -1);
            for (int bit = 0; bit < n; bit++) local[(size_t)g[(size_t)bit]] = bit;
            std::vector<AddCon> lc;
            for (const AddCon& c : cit->second)
                lc.push_back({local[(size_t)c.y], local[(size_t)c.a],
                              local[(size_t)c.b]});
            if (n > 22) {
                // Defensive fallback for an unexpectedly large component:
                // keep the zero assignment rather than risk exponential time.
                for (int idx : g) root_label[var_root[(size_t)idx]] = 0;
                continue;
            }
            const std::uint64_t limit = std::uint64_t{1} << n;
            double best_w = -1.0;
            int best_sources = 1 << 30;
            std::uint64_t best_mask = 0;
            for (std::uint64_t mask = 0; mask < limit; mask++) {
                bool ok = true;
                for (const AddCon& c : lc) {
                    const int y = (int)((mask >> c.y) & 1u);
                    const int a = (int)((mask >> c.a) & 1u);
                    const int b = (int)((mask >> c.b) & 1u);
                    if ((a && b) || y != (a ^ b)) { ok = false; break; }
                }
                if (!ok) continue;
                double w = 0.0;
                int sc = 0;
                for (int bit = 0; bit < n; bit++) {
                    if (!((mask >> bit) & 1u)) continue;
                    const int root = var_root[(size_t)g[(size_t)bit]];
                    w += weight[(size_t)root];
                    sc += source_count[(size_t)root];
                }
                if (w > best_w + 1e-9 ||
                    (std::fabs(w - best_w) <= 1e-9 && sc < best_sources)) {
                    best_w = w;
                    best_sources = sc;
                    best_mask = mask;
                }
            }
            for (int bit = 0; bit < n; bit++)
                root_label[var_root[(size_t)g[(size_t)bit]]] =
                    (int)((best_mask >> bit) & 1u);
        }

        std::vector<char> label((size_t)tt, 0);
        for (int t = 0; t < tt; t++) {
            const int r = dsu.find(t);
            if (dsu.is_fixed(r)) continue;
            const auto it = root_label.find(r);
            if (it != root_label.end())
                label[(size_t)t] = (char)it->second;
            else if (weight[(size_t)r] > 0.0)
                label[(size_t)t] = 1;
        }

        for (int t = 0; t < tt; t++)
            if (label[(size_t)t]) offset_tensors_[(size_t)t] = 1;

        for (int i = 0; i < nn; i++) {
            const Node& nd = m.g.nodes[(size_t)i];
            if (nd.op != Op::Conv) continue;
            if (direct_ok[(size_t)i] && nd.out.size() == 1 &&
                nd.out[0] >= 0 && nd.out[0] < tt &&
                label[(size_t)nd.out[0]])
                direct_silu_conv_.insert(i);
            if (!nd.in.empty() && nd.in[0] >= 0 && nd.in[0] < tt &&
                label[(size_t)nd.in[0]])
                offset_input_conv_.insert(i);
        }
    }

    // Fuse a residual Add into the submission of its Conv producer when the
    // Add is the conv output's only consumer and the residual is already
    // available at the conv's position. The fused job writes the Add output
    // directly (and can write a concat alias view): on RK3566 the converter
    // writes it, while on RK3588 the conv/conversion writes a private FP16
    // buffer and a fused EW Add task writes the output. YOLO_RKNPU_FUSE_ADD=0
    // disables this for A/B.
    void plan_residual_fusion(Model& m, const std::vector<char>& handled) {
        if (!device_->supports_conv2d_add()) return;
        const char* env = getenv("YOLO_RKNPU_FUSE_ADD");
        if (env && *env && atoi(env) == 0) return;
        const int nn = (int)m.g.nodes.size();
        std::vector<char> observable(m.g.descs.size(), 0);
        for (int tid : m.g.outputs)
            if (tid >= 0 && (size_t)tid < observable.size()) observable[(size_t)tid] = 1;
        for (int tid : m.layer_out)
            if (tid >= 0 && (size_t)tid < observable.size()) observable[(size_t)tid] = 1;
        for (int ai = 0; ai < nn; ai++) {
            const Node& nd = m.g.nodes[(size_t)ai];
            if (nd.op != Op::Add || handled[(size_t)ai] || nd.in.size() != 2 ||
                nd.out.size() != 1)
                continue;
            int chosen_conv = -1;
            int chosen_residual = -1;
            for (int side = 0; side < 2; side++) {
                const int conv_tid = nd.in[(size_t)side];
                const int res_tid = nd.in[(size_t)(1 - side)];
                if (conv_tid < 0 || res_tid < 0) continue;
                const int ci = producer_[(size_t)conv_tid];
                if (ci < 0 || handled[(size_t)ci] || quant_nodes_.count(ci)) continue;
                // Do not turn a convolution that the direct-offset planner
                // selected into a legacy residual-fused convolution.
                if (direct_silu_conv_.count(ci)) continue;
                const Node& cn = m.g.nodes[(size_t)ci];
                if (cn.op != Op::Conv || cn.out.size() != 1 ||
                    cn.out[0] != conv_tid)
                    continue;
                if (observable[(size_t)conv_tid]) continue;
                if (consumers_[(size_t)conv_tid].size() != 1 ||
                    consumers_[(size_t)conv_tid][0] != ai)
                    continue;
                if (cn.conv.groups != 1) continue;
                const TensorDesc cin = m.D(cn.in[0]);
                const TensorDesc cout = m.D(conv_tid);
                if (cout.c % 4 != 0) continue;
                // Keep the compact C=3, low-channel (C=8/N=4 wrappers) and CNA
                // channel-tiling paths out of the fusion; their final output is
                // not a single conv/converter task.
                if (cin.c == 3 && cn.in[0] == m.input_tid) continue;
                if ((cin.c != 8 && cin.c % 16 != 0) || cout.c % 8 != 0)
                    continue;
                if (cin.c >= 32 &&
                    (int64_t)cin.w * ((cin.c / 16) - 1) > 2047)
                    continue;
                // The SiLU converter fusion shares the RDMA surface notch
                // between the FP32 intermediate and FP16 residual; that only
                // matches when the output plane has no alignment padding.
                if (cn.conv.act == 1 &&
                    ((int64_t)cout.h * cout.w) % 4 != 0)
                    continue;
                const int rp = producer_[(size_t)res_tid];
                if (rp >= ci) continue;
                if (rp >= 0 && handled[(size_t)rp] &&
                    m.g.nodes[(size_t)rp].op != Op::Reshape)
                    continue;
                chosen_conv = ci;
                chosen_residual = res_tid;
                break;
            }
            if (chosen_conv < 0) continue;
            ResidualFusion f;
            f.add_node = ai;
            f.add_out_tid = nd.out[0];
            f.residual_tid = chosen_residual;
            fused_conv_node_[chosen_conv] = f;
            fused_add_nodes_.insert(ai);
            fused_conv_out_to_add_out_[m.g.nodes[(size_t)chosen_conv].out[0]] =
                nd.out[0];
        }
    }

    // A scaled SiLU convolution normally writes its scaled FP16 intermediate
    // and appends a broadcast Mul to restore normal scale. When that output
    // feeds exactly one ordinary convolution, the restore factor can instead
    // be folded into the consumer's input weights. This removes the Mul and
    // one FP16 rounding step. Only direct Conv->Conv pairs are propagated;
    // concat/split/residual consumers keep the restore Mul.
    void plan_silu_scale_propagation(Model& m, const std::vector<char>& handled) {
        if (!scaled_silu_enabled_) return;
        std::vector<char> observable(m.g.descs.size(), 0);
        for (int tid : m.g.outputs)
            if (tid >= 0 && (size_t)tid < observable.size()) observable[(size_t)tid] = 1;
        for (int tid : m.layer_out)
            if (tid >= 0 && (size_t)tid < observable.size()) observable[(size_t)tid] = 1;
        auto is_channel_tiled = [&](const Node& nd) {
            const TensorDesc in = m.D(nd.in[0]);
            if (in.c == 3 && nd.in[0] == m.input_tid) return false;
            const bool depthwise =
                nd.conv.groups == in.c && nd.conv.groups == m.D(nd.out[0]).c;
            if (depthwise) return false;
            return in.c >= 32 && in.c % 16 == 0 && in.w > 0 &&
                   (int64_t)in.w * ((in.c / 16) - 1) > 2047;
        };
        const int nn = (int)m.g.nodes.size();
        for (int i = 0; i < nn; i++) {
            if (handled[(size_t)i]) continue;
            const Node& nd = m.g.nodes[(size_t)i];
            if (nd.op != Op::Conv || nd.conv.act != 1) continue;
            if (quant_nodes_.count(i)) continue;
            if (fused_conv_node_.count(i) || nd.out.empty()) continue;
            if (is_channel_tiled(nd)) continue;
            const int tid = nd.out[0];
            const TensorDesc out = m.D(tid);
            if (out.n != 1 || out.c % 16 != 0 || out.c > 8192 ||
                out.h > 8192 || out.w > 8192)
                continue;
            if (observable[(size_t)tid]) continue;
            if (consumers_[(size_t)tid].size() != 1) continue;
            const int ci = consumers_[(size_t)tid][0];
            if (ci < 0 || handled[(size_t)ci] || quant_nodes_.count(ci)) continue;
            const Node& cn = m.g.nodes[(size_t)ci];
            if (cn.op != Op::Conv || cn.in.empty() || cn.out.empty() ||
                cn.in[0] != tid)
                continue;
            if (is_channel_tiled(cn)) continue;
            scaled_silu_keep_.insert(i);
            conv_input_restore_.insert(ci);
        }
    }

    // ---- experimental dynamic W8A8 (RK3588)

    void select_quant_nodes(Model& m, const std::vector<char>& handled) {
        if (quant_ != QuantMode::W8A8) return;
        if (!device_->supports_int8_conv2d())
            fail("rknpu: W8A8 requires an NPU with INT8 convolution support");
        const char* off = getenv("YOLO_RKNPU_I8");
        if (off && *off && atoi(off) == 0) return;

        const int nn = (int)m.g.nodes.size();
        for (int i = 0; i < nn; i++) {
            if (handled[(size_t)i]) continue;
            const Node& nd = m.g.nodes[(size_t)i];
            if (nd.op != Op::Conv || nd.in.size() < 2 || nd.out.size() != 1) continue;
            const ConvAttrs a = nd.conv;
            if (a.groups != 1 || a.kh != 3 || a.kw != 3 || a.sh != a.sw ||
                a.sh < 1 || a.sh > 2 || a.ph != 1 || a.pw != 1 || a.dh != 1 || a.dw != 1)
                continue;
            if (nd.name.find("Detect") != std::string::npos) continue;
            const TensorDesc in = m.D(nd.in[0]);
            const TensorDesc od = m.D(nd.out[0]);
            if (in.n != 1 || od.n != 1 || in.c <= 0 || od.c <= 0 || in.h < 4 || in.w <= 0 ||
                in.c > 4096 || od.c > 4096 || in.w > 2047 || in.h > 8191 ||
                in.c % 4 != 0 || od.c % 4 != 0)
                continue;
            // The compact C=3 first layer keeps its dedicated FP16 path. A
            // normal graph input or an intermediate Feature is fine.
            if (nd.in[0] == m.input_tid && in.c == 3) continue;
            QuantConv q;
            q.node_idx = i;
            q.in_tid = nd.in[0];
            q.out_tid = nd.out[0];
            q.attrs.h = (uint32_t)in.h;
            q.attrs.w = (uint32_t)in.w;
            q.attrs.cin = (uint32_t)in.c;
            q.attrs.cout = (uint32_t)od.c;
            q.attrs.kernel = (uint32_t)a.kh;
            q.attrs.stride = (uint32_t)a.sh;
            q.attrs.pad_top = q.attrs.pad_bottom = (uint32_t)a.ph;
            q.attrs.pad_left = q.attrs.pad_right = (uint32_t)a.pw;
            q.silu = a.act == 1;
            quant_nodes_.insert(i);
            quant_conv_.emplace(i, std::move(q));
        }
    }

    void prepare_quant_weights(Model& m) {
        std::vector<int> dropped;
        for (auto& entry : quant_conv_) {
            const int node_idx = entry.first;
            QuantConv& q = entry.second;
            const Node& nd = m.g.nodes[(size_t)node_idx];
            const ConvAttrs a = nd.conv;
            const TensorDesc in = m.D(nd.in[0]);
            const TensorDesc od = m.D(nd.out[0]);
            const std::vector<float>& w = m.T(nd.in[1]).host;
            const std::size_t w_elems =
                (std::size_t)od.c * (std::size_t)in.c * (std::size_t)a.kh * (std::size_t)a.kw;
            if (w.size() != w_elems)
                fail(strfmt("rknpu: W8A8 weight size for node %s does not match N*C*K*K",
                            nd.name.c_str()));
            if (nd.in.size() > 2) {
                const std::vector<float>& b = m.T(nd.in[2]).host;
                if (b.size() < (std::size_t)od.c)
                    fail(strfmt("rknpu: W8A8 bias size for node %s is too small",
                                nd.name.c_str()));
                q.bias.assign(b.begin(), b.begin() + od.c);
            } else {
                q.bias.assign((std::size_t)od.c, 0.f);
            }
            std::vector<std::int8_t> qw(w.size());
            q.wscale.assign((std::size_t)od.c, 1.f);
            q.wsum.assign((std::size_t)od.c, 0);
            q.wtap.assign((std::size_t)od.c * (std::size_t)a.kh * (std::size_t)a.kw, 0);
            const std::size_t per = (std::size_t)in.c * a.kh * a.kw;
            for (int o = 0; o < od.c; o++) {
                float amax = 0.f;
                for (std::size_t k = 0; k < per; k++)
                    amax = std::max(amax, std::fabs(w[(std::size_t)o * per + k]));
                const float scale = amax > 0.f ? amax / 127.f : 1.f;
                q.wscale[(std::size_t)o] = scale;
                std::int64_t sum = 0;
                for (std::size_t k = 0; k < per; k++) {
                    long v = std::lround(w[(std::size_t)o * per + k] / scale);
                    v = std::max<long>(-127, std::min<long>(127, v));
                    qw[(std::size_t)o * per + k] = (std::int8_t)v;
                    sum += v;
                }
                q.wsum[(std::size_t)o] = (std::int32_t)sum;
                const std::size_t taps = (std::size_t)a.kh * (std::size_t)a.kw;
                for (std::size_t ic = 0; ic < (std::size_t)in.c; ic++) {
                    for (std::size_t t = 0; t < taps; t++) {
                        q.wtap[(std::size_t)o * taps + t] +=
                            (std::int32_t)qw[(std::size_t)o * per + ic * taps + t];
                    }
                }
            }
            const std::vector<std::int8_t> packed =
                device_->pack_conv_weight_int8(qw, (uint32_t)od.c, (uint32_t)in.c,
                                               (uint32_t)a.kh);
            q.weight_i8 = device_->allocate(device_->int8_conv_weight_storage_bytes(
                (uint32_t)od.c, (uint32_t)in.c, (uint32_t)a.kh));
            q.weight_i8.write(packed.data(), packed.size());
            q.input_i8 = device_->allocate(
                device_->int8_feature_storage_bytes((uint32_t)in.c, (uint32_t)in.h,
                                                    (uint32_t)in.w));
            q.output_i32 = device_->allocate(device_->int32_feature_storage_bytes(
                (uint32_t)od.c, (uint32_t)od.h, (uint32_t)od.w));
            // Preflight the tiler with no work submitted. Shapes the INT8
            // encoder cannot tile safely stay on the FP16 path.
            try {
                rknpu::Program probe(*device_);
                probe.conv2d_int8(q.input_i8, q.weight_i8, q.output_i32, q.attrs);
            } catch (const rknpu::Error& e) {
                if (e.code() == rknpu::ErrorCode::Unsupported ||
                    e.code() == rknpu::ErrorCode::InvalidArgument) {
                    dropped.push_back(node_idx);
                    continue;
                }
                throw;
            }
        }
        for (int node_idx : dropped) {
            quant_nodes_.erase(node_idx);
            quant_conv_.erase(node_idx);
        }
        if (quant_ == QuantMode::W8A8) {
            fprintf(stderr, "rknpu i8: %zu conv node(s) use dynamic UINT8 x INT8 with host boundaries",
                    quant_conv_.size());
            if (!dropped.empty())
                fprintf(stderr, " (%zu kept in FP16: unsupported INT8 shape)", dropped.size());
            fprintf(stderr, "\n");
        }
    }

    void push_host_step(ExecutionStep::Kind kind, int node_idx, const std::string& label) {
        ExecutionStep step;
        step.kind = kind;
        step.label = label;
        step.node_idx = node_idx;
        programs_.push_back(std::move(step));
    }

    void lower_conv_int8(Model& m, int node_idx) {
        const auto it = quant_conv_.find(node_idx);
        if (it == quant_conv_.end()) fail("rknpu: W8A8 node has no prepared state");
        QuantConv& q = it->second;
        const Node& nd = m.g.nodes[(size_t)node_idx];
        q.input_feature = feature_of(q.in_tid);
        q.output_feature = alloc_feature_slot(q.out_tid);

        // Finish the FP16 prefix, quantize this node's input on the host, run
        // the INT8 convolution as its own NPU job, then dequantize its raw
        // INT32 result into the ordinary FP16 Feature slot.
        program_ = nullptr;
        push_host_step(ExecutionStep::Kind::HostQuantize, node_idx,
                       strfmt("%d:%s i8-quant", node_idx, nd.name.c_str()));
        start_program(strfmt("%d:%s i8-conv", node_idx, nd.name.c_str()));
        program_->conv2d_int8(q.input_i8, q.weight_i8, q.output_i32, q.attrs);
        program_ = nullptr;
        push_host_step(ExecutionStep::Kind::HostDequantize, node_idx,
                       strfmt("%d:%s i8-dequant", node_idx, nd.name.c_str()));
    }

    void host_quantize_node(int node_idx) {
        QuantConv& q = quant_conv_.at(node_idx);
        const TensorDesc in = model_->D(q.in_tid);
        const std::vector<float> values = device_->read_feature(q.input_feature);
        const std::size_t elems = (std::size_t)in.elems();
        if (values.size() != elems || elems == 0)
            fail("rknpu: W8A8 input feature size does not match the logical tensor");
        float mn = values[0], mx = values[0];
        for (std::size_t i = 1; i < elems; i++) {
            mn = std::min(mn, values[i]);
            mx = std::max(mx, values[i]);
        }
        const float lo = std::min(0.f, mn);
        const float hi = std::max(0.f, mx);
        float ascale = (hi - lo) / 255.f;
        if (!(ascale > 1e-20f)) ascale = 1.f;
        int azp = (int)std::llround(-lo / ascale);
        azp = std::max(0, std::min(255, azp));
        q.ascale = ascale;
        q.azp = azp;
        const float inv = 1.f / ascale;
        const float zp_f = (float)azp;
        std::vector<std::int8_t> qx(elems);
        for (std::size_t i = 0; i < elems; i++) {
            int qv = (int)std::nearbyintf(values[i] * inv + zp_f);
            qv = std::max(0, std::min(255, qv));
            qx[i] = (std::int8_t)(qv - 128);
        }
        const std::vector<std::int8_t> packed =
            device_->pack_int8_feature_nchw(qx, (uint32_t)in.c, (uint32_t)in.h,
                                            (uint32_t)in.w);
        q.input_i8.write(packed.data(), packed.size());
    }

    void host_dequantize_node(int node_idx) {
        QuantConv& q = quant_conv_.at(node_idx);
        const TensorDesc od = model_->D(q.out_tid);
        const std::vector<std::int32_t> acc = device_->unpack_int32_feature_nchw(
            q.output_i32, (uint32_t)od.c, (uint32_t)od.h, (uint32_t)od.w);
        const std::size_t plane = (std::size_t)od.h * (std::size_t)od.w;
        const int k = (int)q.attrs.kernel;
        const int stride = (int)q.attrs.stride;
        const int taps = k * k;
        const std::uint32_t full_mask = (1u << taps) - 1u;
        std::vector<std::uint32_t> masks(plane, full_mask);
        for (int oy = 0; oy < od.h; oy++) {
            for (int ox = 0; ox < od.w; ox++) {
                std::uint32_t mask = 0;
                for (int ky = 0; ky < k; ky++) {
                    const int iy = oy * stride - (int)q.attrs.pad_top + ky;
                    if (iy < 0 || iy >= (int)q.attrs.h) continue;
                    for (int kx = 0; kx < k; kx++) {
                        const int ix = ox * stride - (int)q.attrs.pad_left + kx;
                        if (ix >= 0 && ix < (int)q.attrs.w) {
                            mask |= 1u << (ky * k + kx);
                        }
                    }
                }
                masks[(std::size_t)oy * (std::size_t)od.w + (std::size_t)ox] = mask;
            }
        }
        std::vector<float> out(acc.size());
        for (int o = 0; o < od.c; o++) {
            const float scale = q.ascale * q.wscale[(std::size_t)o];
            const float bias = q.bias.empty() ? 0.f : q.bias[(std::size_t)o];
            for (std::size_t i = 0; i < plane; i++) {
                std::int32_t live_sum = q.wsum[(std::size_t)o];
                const std::uint32_t mask = masks[i];
                if (mask != full_mask) {
                    live_sum = 0;
                    for (int t = 0; t < taps; t++) {
                        if (mask & (1u << t))
                            live_sum += q.wtap[(std::size_t)o * (std::size_t)taps + (std::size_t)t];
                    }
                }
                const std::int64_t shift =
                    (std::int64_t)(q.azp - 128) * (std::int64_t)live_sum;
                float v = (float)((std::int64_t)acc[(std::size_t)o * plane + i] - shift) *
                              scale +
                          bias;
                if (q.silu) v = v / (1.f + std::exp(-v));
                out[(std::size_t)o * plane + i] = v;
            }
        }
        device_->write_feature(q.output_feature, out);
    }

    void lower_attention(Model& m, const AttentionInfo& a) {
        const Node& view = m.g.nodes[(size_t)a.view_node];
        const Node& split = m.g.nodes[(size_t)a.split_node];
        const TensorDesc qkv_desc = m.D(view.in[0]);
        const TensorDesc out_desc = m.D(m.g.nodes[(size_t)a.flat_node].out[0]);
        const int H = qkv_desc.h, W = qkv_desc.w, T = a.T;
        const int nh = a.nh, kd = a.kd, hd = a.hd;

        const Tensor& qkv = feature_of(view.in[0]);

        // Per-head q/k/v views into the head-major qkv Feature. The channel
        // offsets are multiples of 16, so no Split copy is needed and the
        // view works for any SoC channel atom.
        std::vector<Tensor> qh, kh, vh;
        qh.reserve((size_t)nh);
        kh.reserve((size_t)nh);
        vh.reserve((size_t)nh);
        for (int h = 0; h < nh; h++) {
            const uint32_t q_ch = (uint32_t)(h * (2 * kd + hd));
            const uint32_t k_ch = q_ch + (uint32_t)kd;
            const uint32_t v_ch = q_ch + (uint32_t)(2 * kd);
            qh.push_back(device_->create_feature_channel_view(
                qkv.buffer(), Shape({kd, H, W}), q_ch));
            kh.push_back(device_->create_feature_channel_view(
                qkv.buffer(), Shape({kd, H, W}), k_ch));
            vh.push_back(device_->create_feature_channel_view(
                qkv.buffer(), Shape({hd, H, W}), v_ch));
        }

        // The qkv Reshape is just a view of the conv output.
        {
            Slot& s = slots_[(size_t)view.out[0]];
            s.kind = Slot::Kind::Feature;
            s.feature = qkv;
        }
        {
            std::vector<FeaturePiece> pq, pk, pv;
            for (int h = 0; h < nh; h++) {
                pq.push_back({qh[(size_t)h], false});
                pk.push_back({kh[(size_t)h], false});
                pv.push_back({vh[(size_t)h], false});
            }
            set_pieces(split.out[0], std::move(pq));
            set_pieces(split.out[1], std::move(pk));
            set_pieces(split.out[2], std::move(pv));
        }

        // v reshaped to [C=nh*hd, H, W] feeds the position-encoding branch.
        // When the position-encoding conv consumes only this vflat and is a
        // plain depthwise conv, split it per head so each head reads its V
        // channel view directly. This removes the full-vflat concat copy; the
        // vflat node remains observable as pieces instead of a Feature.
        const int vflat_tid = m.g.nodes[(size_t)a.vflat_node].out[0];
        bool per_head_pe = false;
        Tensor pe_out;
        std::vector<std::vector<float>> pe_weights, pe_bias;
        Conv2dAttrs pe_attrs;
        if (a.pe_node >= 0 &&
            consumers_[(size_t)vflat_tid].size() == 1 &&
            consumers_[(size_t)vflat_tid][0] == a.pe_node) {
            const Node& pe = m.g.nodes[(size_t)a.pe_node];
            const ConvAttrs pc = pe.conv;
            const int pe_tid = pe.out[0];
            const TensorDesc pin = m.D(pe.in[0]);
            const TensorDesc pout = m.D(pe.out[0]);
            const int kk = pc.kh * pc.kw;
            const bool plain =
                pe.op == Op::Conv && pe.in.size() >= 3 &&
                pc.kh > 0 && pc.kw > 0 && pc.kh == pc.kw &&
                pc.sh == pc.sw && pc.sh > 0 && pc.dh == 1 && pc.dw == 1 &&
                pc.groups == out_desc.c && (pc.act == 0 || pc.act == 1) &&
                hd % 32 == 0 &&
                pin.c == out_desc.c && pout.c == out_desc.c &&
                pin.h == out_desc.h && pin.w == out_desc.w &&
                pout.h == out_desc.h && pout.w == out_desc.w &&
                direct_silu_conv_.count(a.pe_node) == 0 &&
                offset_input_conv_.count(a.pe_node) == 0 &&
                conv_input_restore_.count(a.pe_node) == 0 &&
                conv_output_scale_.find(a.pe_node) == conv_output_scale_.end() &&
                fused_conv_node_.find(a.pe_node) == fused_conv_node_.end() &&
                fused_conv_out_to_add_out_.count(pe_tid) == 0 &&
                scaled_silu_keep_.count(a.pe_node) == 0;
            if (plain) {
                const yolo::Tensor& wt = m.T(pe.in[1]);
                const yolo::Tensor& bt = m.T(pe.in[2]);
                const bool shapes_ok =
                    wt.desc.n == 1 && wt.desc.c == out_desc.c &&
                    wt.desc.h == 1 && wt.desc.w == kk &&
                    bt.desc.n == 1 && bt.desc.c == out_desc.c &&
                    bt.desc.h == 1 && bt.desc.w == 1 &&
                    wt.host.size() == (size_t)out_desc.c * (size_t)kk &&
                    bt.host.size() == (size_t)out_desc.c;
                if (shapes_ok) {
                    pe_attrs = Conv2dAttrs{};
                    pe_attrs.kernel = (uint32_t)pc.kh;
                    pe_attrs.stride = (uint32_t)pc.sh;
                    pe_attrs.pad_top = pe_attrs.pad_bottom = (uint32_t)pc.ph;
                    pe_attrs.pad_left = pe_attrs.pad_right = (uint32_t)pc.pw;
                    pe_attrs.silu = pc.act == 1;
                    pe_attrs.depthwise = true;
                    pe_weights.resize((size_t)nh);
                    pe_bias.resize((size_t)nh);
                    for (int h = 0; h < nh; h++) {
                        const size_t w0 = (size_t)h * (size_t)hd * (size_t)kk;
                        pe_weights[(size_t)h].assign(
                            wt.host.data() + w0,
                            wt.host.data() + w0 + (size_t)hd * (size_t)kk);
                        const size_t b0 = (size_t)h * (size_t)hd;
                        pe_bias[(size_t)h].assign(
                            bt.host.data() + b0,
                            bt.host.data() + b0 + (size_t)hd);
                    }
                    pe_out = alloc_feature_slot(pe_tid);
                    per_head_pe = true;
                }
            }
        }
        Tensor v_flat;
        std::vector<const Tensor*> vh_ptrs;
        vh_ptrs.reserve((size_t)nh);
        for (int h = 0; h < nh; h++) vh_ptrs.push_back(&vh[(size_t)h]);
        if (per_head_pe) {
            std::vector<FeaturePiece> pv_flat;
            pv_flat.reserve((size_t)nh);
            for (int h = 0; h < nh; h++)
                pv_flat.push_back({vh[(size_t)h], false});
            set_pieces(vflat_tid, std::move(pv_flat));
        } else {
            v_flat = make_feature(out_desc.c, out_desc.h, out_desc.w,
                                  "attention vflat");
            Slot& s = slots_[(size_t)vflat_tid];
            s.kind = Slot::Kind::Feature;
            s.feature = v_flat;
        }

        std::vector<FeaturePiece> qT_pieces, qk_pieces, probs_pieces, attnT_pieces, vattn_pieces;
        // The final flat output is allocated up front; each head's PV result
        // writes directly into its channel slice, removing the final Concat.
        Tensor flat = make_feature(out_desc.c, out_desc.h, out_desc.w, "attention flat");
        // 1x1 convolutions can compute the two attention matmuls directly: the
        // MatMul B weight layout for K x N is identical to the 1x1 conv weight
        // layout [N/8][C/16][1][8][16]. The conv path uses the CNA banding and
        // weight streaming and is considerably faster than the small MatMul
        // tasks for these [T, kd] x [kd, T] shapes. Set to 0 to compare.
        static const bool attn_conv = [] {
            const char* v = getenv("YOLO_RKNPU_ATTN_CONV");
            return !(v && *v && atoi(v) == 0);
        }();
        Conv2dAttrs mm_conv;
        mm_conv.kernel = 1;
        mm_conv.stride = 1;
        // Reusing MatMul B weights as 1x1 conv weights requires a weight layout
        // match; on some SoCs only the fully aligned shapes qualify.
        const bool qk_conv = attn_conv &&
            device_->matmul_b_as_conv_weight_supported((uint32_t)kd, (uint32_t)T);
        const int k_pad = (T + 31) & ~31;
        const bool pad_v_k =
            k_pad != T && T % 16 == 0 && hd % 8 == 0 && k_pad <= 8192;
        const int pv_k = pad_v_k ? k_pad : T;
        // PV reads probs_t as the conv input feature.  Its aligned Feature
        // storage reserves 32-channel zero padding, so with a padded channel
        // view the conv K matches the packed V and the fast 1x1 conv path can
        // replace the small MatMul for T values that are not 32-aligned.
        const bool pv_conv = attn_conv &&
            device_->matmul_b_as_conv_weight_supported((uint32_t)pv_k, (uint32_t)hd);
        const int flat_tid = m.g.nodes[(size_t)a.flat_node].out[0];
        const bool fuse_add = a.add_node >= 0 && pv_conv &&
            hd % 8 == 0 && (pv_k == 8 || pv_k % 16 == 0) &&
            consumers_[flat_tid].size() == 1;
        // When the backend has a combined multi-head transpose, emit one
        // concatenated transpose after all head softmax tasks. Each head gets
        // a stride of align32(T) channels so its PV 1x1 conv can read a
        // 32-aligned K view (the 16 padding channels stay zero). Otherwise
        // keep the per-head transpose inside the q lanes.
        const int probs_t_stride = (T + 31) & ~31;
        const bool concat_transpose =
            nh >= 2 && device_->supports_feature_transpose_concat() &&
            T > 0 && T <= 1024 && T % 16 == 0 && T % 8 == 0 &&
            (int64_t)nh * probs_t_stride <= 8192;
        Tensor probs_t_all;
        if (concat_transpose) {
            probs_t_all = make_feature(nh * probs_t_stride, T, 1,
                                       "attention probs transpose");
        }

        // All heads and the final concat stay in the current program chunk.
        // Each head's q branch (qT, QK, softmax, probsT) and v branch (vT,
        // vF2N, vPack) are independent until the final PV convolution, so
        // they are emitted as separate lanes of one parallel batch: the q
        // lane and v lane of every head merge slice by slice, paying the
        // driver barrier once per stage instead of once per head. Per-head
        // position-encoding convs, when split, form additional lanes in the
        // same batch. A second batch then merges the PV convolutions of all
        // heads. Within a slice each core still runs its own task chains in
        // the original order.
        struct AttnHead {
            Tensor q_resh, k_resh, v_resh;
            Tensor qT, scores, probs, probs_t;
            Buffer qB;
            Tensor v_t, v_t_pad, v_norm;
            Buffer vB;
        };
        std::vector<AttnHead> heads((std::size_t)nh);
        for (int h = 0; h < nh; h++) {
            AttnHead& ah = heads[(std::size_t)h];
            ah.q_resh = device_->reshape_feature(qh[(size_t)h], Shape({kd, T, 1}));
            ah.k_resh = device_->reshape_feature(kh[(size_t)h], Shape({kd, T, 1}));
            ah.v_resh = device_->reshape_feature(vh[(size_t)h], Shape({hd, T, 1}));
        }
        program_->begin_parallel_batch();
        // Fallback when the position-encoding conv cannot be split per head:
        // the flat v copy is independent of the attention arithmetic and is
        // only consumed later by the position-encoding branch, so it rides
        // the first batch as one more lane instead of a separate slice.
        if (!per_head_pe) {
            program_->begin_batch_lane();
            program_->concat(vh_ptrs, v_flat);
            // The depthwise position-encoding conv reads only vflat.  Run it
            // immediately after the concat in this lane so the pe output is
            // available to the PV batch, where it becomes each head's residual.
            if (a.pe_node >= 0) {
                try {
                    lower_conv(m, a.pe_node);
                } catch (const rknpu::Error& e) {
                    fail(strfmt("rknpu: node %s (position encoding): %s",
                                m.g.nodes[(size_t)a.pe_node].name.c_str(), e.what()));
                }
            }
            program_->end_batch_lane();
        }
        if (per_head_pe) {
            // Each head's PE conv reads its V channel view directly. Separate
            // lanes let the small depthwise convs run concurrently with the
            // q/v branches instead of waiting behind a v lane's pack tasks.
            for (int h = 0; h < nh; h++) {
                program_->begin_batch_lane();
                Tensor pe_slice = device_->create_feature_channel_view(
                    pe_out.buffer(), Shape({hd, H, W}), (uint32_t)(h * hd));
                try {
                    program_->conv2d(vh[(size_t)h], pe_weights[(size_t)h],
                                     pe_bias[(size_t)h], pe_slice, pe_attrs);
                } catch (const rknpu::Error& e) {
                    fail(strfmt("rknpu: node %s (position encoding): %s",
                                m.g.nodes[(size_t)a.pe_node].name.c_str(), e.what()));
                }
                program_->end_batch_lane();
            }
        }
        for (int h = 0; h < nh; h++) {
            AttnHead& ah = heads[(std::size_t)h];
            // q branch lane
            program_->begin_batch_lane();
            // Q^T (normal [T,kd]) is both the QK B operand and the observable
            // qT tensor.  When kd == 32 the native MatMul B layout is exactly
            // the [align32(T)][32] row-major layout: feature_to_normal already
            // writes the valid rows in that layout.  Allocate the zeroed B
            // buffer and expose a [T][32] view over it so feature_to_normal
            // fills qT in place, avoiding a separate pack pass and barrier.
            if (kd == 32 && T % 8 == 0) {
                ah.qB = device_->allocate(device_->matmul_b_storage_bytes(
                    (uint32_t)T, (uint32_t)kd));
                ah.qT = device_->create_tensor(
                    ah.qB, TensorInfo{Shape({T, kd}), DType::Float16});
                program_->feature_to_normal(ah.q_resh, ah.qT);
            } else {
                ah.qT = device_->create_tensor(
                    TensorInfo{Shape({T, kd}), DType::Float16});
                program_->feature_to_normal(ah.q_resh, ah.qT);
                ah.qB = device_->allocate(device_->matmul_b_storage_bytes(
                    (uint32_t)T, (uint32_t)kd));
                // qB is freshly allocated (device memory is zeroed) and the
                // pack only reads the valid region, so padding stays zero.
                program_->pack_matmul_b_transposed(ah.qT, ah.qB, true);
            }

            if (qk_conv) {
                Tensor scores_grid = make_feature(T, H, W, "attention scores");
                program_->conv2d(kh[(size_t)h], ah.qB, scores_grid, mm_conv);
                ah.scores = device_->reshape_feature(scores_grid, Shape({T, T, 1}));
            } else {
                ah.scores = make_feature(T, T, 1, "attention scores");
                program_->matmul_native_a(ah.k_resh, ah.qB, ah.scores);
            }
            // The attention score scale is folded into softmax's Exp
            // pre-scale. When the qkv conv's Q channels were pre-scaled by
            // scale/2, softmax(scale=2) is equivalent and the library skips
            // the full-tensor multiply.
            ah.probs = make_feature(T, T, 1, "attention probs");
            // Attention scores are bounded by the model's q/k ranges, so use
            // the RKNPU fused shift+Exp softmax path.
            program_->softmax(ah.scores, ah.probs,
                              a.q_scaled ? 2.0f : a.scale, true);
            if (!concat_transpose) {
                ah.probs_t = make_feature(T, T, 1, "attention probs transpose");
                program_->transpose_feature(ah.probs, ah.probs_t);
            }
            program_->end_batch_lane();

            // v branch lane
            program_->begin_batch_lane();
            ah.v_t = make_feature(T, hd, 1, "attention v transpose");
            program_->transpose_feature(ah.v_resh, ah.v_t);
            // Pad the K dimension to the 32-element K group size used by the
            // native B layout.  The feature tensor's physical storage already
            // reserves 32-channel padding (zero from allocation, and the
            // transpose matmul writes zero into the padded N channels), so a
            // view with k_pad channels lets feature_to_normal produce the
            // padded [hd][k_pad] normal directly.  The B pack then has only
            // full 16x32 blocks and no per-row 16-element K-tail copies.
            ah.v_t_pad = pad_v_k
                ? device_->create_feature_view(
                      ah.v_t.buffer(), Shape({k_pad, hd, 1}))
                : ah.v_t;
            ah.v_norm = device_->create_tensor(TensorInfo{
                Shape({hd, pv_k}), DType::Float16});
            program_->feature_to_normal(ah.v_t_pad, ah.v_norm);
            ah.vB = device_->allocate(device_->matmul_b_storage_bytes(
                (uint32_t)hd, (uint32_t)pv_k));
            // vB is freshly allocated (device memory is zeroed) and the pack
            // only reads the valid region, so the padding stays zero.
            program_->pack_matmul_b_transposed(ah.v_norm, ah.vB, true);
            program_->end_batch_lane();
        }
        program_->end_parallel_batch();
        if (concat_transpose) {
            std::vector<Tensor> probs_inputs;
            probs_inputs.reserve((std::size_t)nh);
            for (int h = 0; h < nh; h++)
                probs_inputs.push_back(heads[(std::size_t)h].probs);
            program_->transpose_feature_concat(probs_inputs, probs_t_all);
            for (int h = 0; h < nh; h++) {
                heads[(std::size_t)h].probs_t = device_->create_feature_channel_view(
                    probs_t_all.buffer(), Shape({T, T, 1}),
                    (uint32_t)(h * probs_t_stride));
            }
        }
        for (int h = 0; h < nh; h++) {
            const AttnHead& ah = heads[(std::size_t)h];
            qT_pieces.push_back({ah.qT, true});
            qk_pieces.push_back({ah.scores, false});
            probs_pieces.push_back({ah.probs, false});
            attnT_pieces.push_back({ah.probs_t, false});
        }
        Buffer zero_bias;
        if (fuse_add) {
            zero_bias = device_->allocate((size_t)hd * sizeof(float));
            bias_keep_.push_back(zero_bias);
        }
        program_->begin_parallel_batch();
        for (int h = 0; h < nh; h++) {
            AttnHead& ah = heads[(std::size_t)h];
            program_->begin_batch_lane();
            const Tensor out_grid = device_->create_feature_channel_view(
                flat.buffer(), Shape({hd, H, W}), (uint32_t)(h * hd));
            Tensor out;
            if (pv_conv) {
                Tensor probs_t_grid = concat_transpose
                    ? device_->create_feature_channel_view(
                          probs_t_all.buffer(),
                          Shape({pad_v_k ? k_pad : T, H, W}),
                          (uint32_t)(h * probs_t_stride))
                    : (pad_v_k
                           ? device_->create_feature_view(
                                 ah.probs_t.buffer(), Shape({k_pad, H, W}))
                           : device_->reshape_feature(ah.probs_t,
                                                      Shape({T, H, W})));
                if (fuse_add) {
                    Tensor pe_out = feature_of(
                        m.g.nodes[(size_t)a.pe_node].out[0]);
                    Tensor pe_slice = device_->create_feature_channel_view(
                        pe_out.buffer(), Shape({hd, H, W}),
                        (uint32_t)(h * hd));
                    program_->conv2d_add(probs_t_grid, ah.vB, zero_bias,
                                         pe_slice, out_grid, mm_conv);
                } else {
                    program_->conv2d(probs_t_grid, ah.vB, out_grid, mm_conv);
                }
                out = device_->reshape_feature(out_grid, Shape({hd, T, 1}));
            } else {
                out = device_->reshape_feature(out_grid, Shape({hd, T, 1}));
                if (concat_transpose) {
                    Tensor probs_t_a = device_->create_feature_channel_view(
                        probs_t_all.buffer(),
                        Shape({probs_t_stride, T, 1}),
                        (uint32_t)(h * probs_t_stride));
                    program_->matmul_native_a(probs_t_a, ah.vB, out);
                } else {
                    program_->matmul_native_a(ah.probs_t, ah.vB, out);
                }
            }
            vattn_pieces.push_back({out, false});
            program_->end_batch_lane();
        }
        program_->end_parallel_batch();

        {
            Slot& s = slots_[(size_t)m.g.nodes[(size_t)a.flat_node].out[0]];
            s.kind = Slot::Kind::Feature;
            s.feature = flat;
        }
        if (a.add_node >= 0) {
            if (fuse_add) {
                Slot& s = slots_[(size_t)m.g.nodes[(size_t)a.add_node].out[0]];
                s.kind = Slot::Kind::Feature;
                s.feature = flat;
                s.read_scale = 1.f;
                s.pieces.clear();
            } else {
                lower_binary(m, m.g.nodes[(size_t)a.add_node], BinaryOp::Add);
            }
        }

        set_pieces(m.g.nodes[(size_t)a.qT_node].out[0], std::move(qT_pieces));
        const int qk_out = m.g.nodes[(size_t)a.qk_node].out[0];
        set_pieces(qk_out, std::move(qk_pieces));
        slots_[(size_t)m.g.nodes[(size_t)a.scale_node].out[0]] = slots_[(size_t)qk_out];
        slots_[(size_t)m.g.nodes[(size_t)a.scale_node].out[0]].read_scale =
            a.q_scaled ? 2.0f : a.scale;
        set_pieces(m.g.nodes[(size_t)a.softmax_node].out[0], std::move(probs_pieces));
        set_pieces(m.g.nodes[(size_t)a.attnT_node].out[0], std::move(attnT_pieces));
        set_pieces(m.g.nodes[(size_t)a.vattn_node].out[0], std::move(vattn_pieces));

    }

    void plan_lane_batches(Model& m, const std::vector<char>& handled,
                           const std::vector<char>& is_chunk_start, int nn) {
        auto lane_conv = [&](int idx) {
            if (idx < 0 || idx >= nn) return false;
            const Node& nd = m.g.nodes[(size_t)idx];
            if (nd.op != Op::Conv) return false;
            if (handled[(size_t)idx]) return false;
            if (quant_nodes_.count(idx)) return false;
            if (fused_add_nodes_.count(idx)) return false;
            if (fused_conv_node_.count(idx)) return false;
            return true;
        };
        auto deferrable = [&](int idx) {
            if (idx < 0 || idx >= nn) return false;
            if (handled[(size_t)idx]) return false;
            if (quant_nodes_.count(idx)) return false;
            if (fused_add_nodes_.count(idx)) return false;
            if (fused_conv_node_.count(idx)) return false;
            return true;
        };
        int i = 0;
        while (i < nn) {
            if (!lane_conv(i)) {
                ++i;
                continue;
            }
            const int first_start = i;
            int first_end = i;
            while (first_end < nn && lane_conv(first_end)) ++first_end;
            std::vector<std::pair<int, int>> runs;
            runs.push_back({first_start, first_end});
            std::vector<int> gaps;
            int scan = first_end;
            while (scan < nn && runs.size() < 4u) {
                int k = scan;
                int gap_len = 0;
                while (k < nn && !lane_conv(k) && deferrable(k) && gap_len < 2) {
                    ++k;
                    ++gap_len;
                }
                if (gap_len == 0 || k >= nn || !lane_conv(k)) break;
                bool chunk_break = false;
                for (int q = scan; q <= k; ++q) {
                    if (is_chunk_start[(size_t)q]) chunk_break = true;
                }
                if (chunk_break) break;
                const int next_start = k;
                int next_end = k;
                while (next_end < nn && lane_conv(next_end)) ++next_end;
                for (int q = scan; q < next_start; ++q) gaps.push_back(q);
                runs.push_back({next_start, next_end});
                scan = next_end;
            }
            // A conv run can contain independent branches emitted back to
            // back (for example the cv2 and cv3 branches of one detect
            // scale). Split such a run into contiguous sub-chains, each of
            // which is an independent lane, so the branches run in parallel
            // instead of one after another. Keep the whole run when the split
            // would create a dependency between sub-chains.
            std::vector<std::pair<int, int>> lanes;
            for (const auto& run : runs) {
                std::vector<std::pair<int, int>> segs;
                int seg_start = run.first;
                while (seg_start < run.second) {
                    int seg_end = seg_start + 1;
                    while (seg_end < run.second) {
                        const Node& nd = m.g.nodes[(size_t)seg_end];
                        bool depends = false;
                        for (int tid : nd.in) {
                            if (tid < 0) continue;
                            const int p = producer_[(size_t)tid];
                            if (p >= seg_start && p < seg_end) {
                                depends = true;
                                break;
                            }
                        }
                        if (!depends) break;
                        ++seg_end;
                    }
                    segs.push_back({seg_start, seg_end});
                    seg_start = seg_end;
                }
                bool indep = segs.size() > 1u;
                for (const auto& seg : segs) {
                    for (int idx = seg.first; idx < seg.second && indep; ++idx) {
                        for (int tid : m.g.nodes[(size_t)idx].in) {
                            if (tid < 0) continue;
                            const int p = producer_[(size_t)tid];
                            if (p < run.first) continue;
                            if (p >= seg.first && p < seg.second) continue;
                            indep = false;
                            break;
                        }
                    }
                    if (!indep) break;
                }
                if (indep) {
                    for (const auto& seg : segs) lanes.push_back(seg);
                } else {
                    lanes.push_back(run);
                }
            }
            if (runs.size() >= 2u) {
                const int cluster_start = lanes.front().first;
                const int cluster_end = lanes.back().second;
                bool ok = true;
                for (std::size_t r = 0; r < lanes.size() && ok; ++r) {
                    for (int idx = lanes[r].first; idx < lanes[r].second; ++idx) {
                        const Node& nd = m.g.nodes[(size_t)idx];
                        for (int tid : nd.in) {
                            if (tid < 0) continue;
                            const int producer = producer_[(size_t)tid];
                            if (producer < 0) continue;
                            if (producer < cluster_start) continue;
                            if (producer >= lanes[r].first &&
                                producer < lanes[r].second) continue;
                            ok = false;
                            break;
                        }
                        if (!ok) break;
                    }
                }
                if (ok) {
                    for (int q = cluster_start + 1; q < cluster_end; ++q) {
                        if (is_chunk_start[(size_t)q]) ok = false;
                    }
                }
                if (ok) {
                    LaneBatchPlan plan;
                    plan.lanes = lanes;
                    plan.deferred = gaps;
                    plan.end = cluster_end;
                    lane_batches_[cluster_start] = std::move(plan);
                    i = cluster_end;
                    continue;
                }
            }
            // A rejected cluster may still have a valid sub-cluster starting
            // at a later convolution in the same run (for example a detect
            // scale whose inputs all come from earlier nodes).
            i = first_start + 1;
        }
    }

    void plan_maxpool_chain(Model& m, std::vector<char>& handled,
                            const std::vector<char>& is_chunk_start, int nn) {
        const char* env = getenv("YOLO_RKNPU_FUSE_MAXPOOL");
        if (env && *env && atoi(env) == 0) return;
        std::vector<std::vector<int>> mp_consumers(m.tensors.size());
        for (int i = 0; i < nn; i++) {
            const Node& nd = m.g.nodes[(size_t)i];
            if (nd.op != Op::MaxPool || nd.in.size() != 1) continue;
            const int tid = nd.in[0];
            if (tid >= 0 && (size_t)tid < mp_consumers.size())
                mp_consumers[(size_t)tid].push_back(i);
        }
        for (int i = 0; i < nn; i++) {
            const Node& first = m.g.nodes[(size_t)i];
            if (handled[(size_t)i] || first.op != Op::MaxPool ||
                first.in.size() != 1 || first.out.size() != 1)
                continue;
            const TensorDesc in = m.D(first.in[0]);
            const TensorDesc out = m.D(first.out[0]);
            if (in.n != 1 || out.n != 1 || in.c != out.c ||
                in.h != out.h || in.w != out.w || in.c % 8 != 0 ||
                in.c < 256 || first.k != 5 || first.s != 1 || first.p != 2)
                continue;
            std::vector<int> chain_indices;
            std::vector<int> outputs{first.out[0]};
            int cur = i;
            while (outputs.size() < 3u) {
                const int prev_out = m.g.nodes[(size_t)cur].out[0];
                int next = -1;
                int candidates = 0;
                for (int j : mp_consumers[(size_t)prev_out]) {
                    if (j == cur || handled[(size_t)j]) continue;
                    next = j;
                    candidates++;
                }
                if (candidates != 1 || next < 0) break;
                if (is_chunk_start[(size_t)next]) break;
                const Node& nd = m.g.nodes[(size_t)next];
                if (nd.out.size() != 1 || nd.k != first.k ||
                    nd.s != first.s || nd.p != first.p)
                    break;
                const TensorDesc nd_in = m.D(nd.in[0]);
                const TensorDesc nd_out = m.D(nd.out[0]);
                if (nd_in.n != in.n || nd_in.c != in.c || nd_in.h != in.h ||
                    nd_in.w != in.w || nd_out.n != out.n || nd_out.c != out.c ||
                    nd_out.h != out.h || nd_out.w != out.w)
                    break;
                chain_indices.push_back(next);
                outputs.push_back(nd.out[0]);
                cur = next;
            }
            if (outputs.size() >= 2u) {
                for (int j : chain_indices) handled[(size_t)j] = 1;
                maxpool_chains_[i] = std::move(outputs);
            }
        }
    }

    void lower_maxpool_chain(Model& m, const Node& first,
                             const std::vector<int>& outputs) {
        const TensorDesc desc = m.D(first.in[0]);
        const Tensor input = feature_of(first.in[0]);
        std::vector<Tensor> out_tensors;
        out_tensors.reserve(outputs.size());
        for (int tid : outputs) out_tensors.push_back(alloc_feature_slot(tid));
        Tensor z1 = make_feature(desc.c, desc.h, desc.w,
                                 "SPPF maxpool intermediate");
        Tensor dummy_a = make_feature(8, 1, 4, "SPPF maxpool tail A");
        Tensor dummy_b = make_feature(8, 1, 4, "SPPF maxpool tail B");
        const std::vector<float> zeros(32u, 0.f);
        device_->write_feature(dummy_a, zeros);
        device_->write_feature(dummy_b, zeros);
        std::vector<Tensor> tails;
        for (std::size_t i = 0; i < 2u; ++i)
            tails.push_back(make_feature(8, 1, 4, "SPPF maxpool tail"));
        maxpool_keep_.push_back(z1);
        maxpool_keep_.push_back(dummy_a);
        maxpool_keep_.push_back(dummy_b);
        for (const Tensor& t : tails) maxpool_keep_.push_back(t);

        MaxPool2dAttrs pool5;
        pool5.kernel_h = pool5.kernel_w = 5;
        pool5.stride_h = pool5.stride_w = 1;
        pool5.pad_top = pool5.pad_bottom = 2;
        pool5.pad_left = pool5.pad_right = 2;
        MaxPool2dAttrs pool8;
        pool8.kernel_h = pool8.kernel_w = 8;
        pool8.stride_h = pool8.stride_w = 1;
        pool8.pad_top = pool8.pad_left = 3;
        pool8.pad_bottom = pool8.pad_right = 4;
        MaxPool2dAttrs pool2;
        pool2.kernel_h = pool2.kernel_w = 2;
        pool2.stride_h = pool2.stride_w = 1;
        pool2.pad_top = pool2.pad_left = 1;
        MaxPool2dAttrs pool6;
        pool6.kernel_h = pool6.kernel_w = 6;
        pool6.stride_h = pool6.stride_w = 1;
        pool6.pad_top = pool6.pad_left = 3;
        pool6.pad_bottom = pool6.pad_right = 2;

        // Three 5x5 stride-1 padded MaxPools have receptive fields 5x5,
        // 9x9 and 13x13.  Compute the chain as three independent lanes from
        // the same input: pool5 directly, pool9 as pool8->pool2, and pool13
        // as pool8->pool6.  A tiny EW Add tail after each lane keeps the
        // merged slice from ending on a PPU task (which would force the
        // driver's cleanup reset).
        program_->begin_parallel_batch();
        if (outputs.size() >= 3u) {
            // Lane A: y1 = pool5(x), y2 = pool5(y1).
            program_->begin_batch_lane();
            program_->max_pool2d(input, out_tensors[0], pool5);
            program_->max_pool2d(out_tensors[0], out_tensors[1], pool5);
            program_->binary(BinaryOp::Add, dummy_a, dummy_b, tails[0]);
            program_->end_batch_lane();
            // Lane B: y3 = pool13(x) = pool6(pool8(x)).
            program_->begin_batch_lane();
            program_->max_pool2d(input, z1, pool8);
            program_->max_pool2d(z1, out_tensors[2], pool6);
            program_->binary(BinaryOp::Add, dummy_a, dummy_b, tails[1]);
            program_->end_batch_lane();
        } else {
            program_->begin_batch_lane();
            program_->max_pool2d(input, out_tensors[0], pool5);
            program_->binary(BinaryOp::Add, dummy_a, dummy_b, tails[0]);
            program_->end_batch_lane();
            program_->begin_batch_lane();
            program_->max_pool2d(input, z1, pool8);
            program_->max_pool2d(z1, out_tensors[1], pool2);
            program_->binary(BinaryOp::Add, dummy_a, dummy_b, tails[1]);
            program_->end_batch_lane();
        }
        program_->end_parallel_batch();
    }

    void lower_node(Model& m, int idx) {
        const Node& nd = m.g.nodes[(size_t)idx];
        switch (nd.op) {
            case Op::Conv: lower_conv(m, idx); break;
            case Op::Silu: {
                const Tensor in = feature_of(nd.in[0]);
                const Tensor out = alloc_feature_slot(nd.out[0]);
                program_->silu(in, out);
                break;
            }
            case Op::Sigmoid: {
                const Tensor in = feature_of(nd.in[0]);
                const Tensor out = alloc_feature_slot(nd.out[0]);
                program_->sigmoid(in, out);
                break;
            }
            case Op::Add: lower_binary(m, nd, BinaryOp::Add); break;
            case Op::Sub: lower_binary(m, nd, BinaryOp::Sub); break;
            case Op::Div: lower_binary(m, nd, BinaryOp::Div); break;
            case Op::Mul:
                if (nd.in.size() == 1) {
                    const Tensor in = feature_of(nd.in[0]);
                    const Tensor out = alloc_feature_slot(nd.out[0]);
                    program_->scale(in, nd.scale, out);
                } else {
                    lower_binary(m, nd, BinaryOp::Mul);
                }
                break;
            case Op::Concat: {
                const auto pre = prebuilt_slot_.find(nd.out[0]);
                if (pre != prebuilt_slot_.end()) {
                    Slot& s = slots_[(size_t)nd.out[0]];
                    s.kind = Slot::Kind::Feature;
                    s.feature = pre->second;
                    s.pieces.clear();
                    s.read_scale = 1.f;
                } else {
                    lower_concat(m, nd);
                }
                break;
            }
            case Op::Split: {
                bool any = false;
                bool all = true;
                for (int tid : nd.out) {
                    const bool pre = prebuilt_slot_.find(tid) != prebuilt_slot_.end();
                    any = any || pre;
                    all = all && pre;
                }
                if (any) {
                    if (!all) fail("rknpu: Split is only partially prebuilt");
                    for (int tid : nd.out) {
                        Slot& s = slots_[(size_t)tid];
                        s.kind = Slot::Kind::Feature;
                        s.feature = prebuilt_slot_.at(tid);
                        s.pieces.clear();
                        s.read_scale = 1.f;
                    }
                } else {
                    lower_split(m, nd);
                }
                break;
            }
            case Op::MaxPool: lower_maxpool(m, idx, nd); break;
            case Op::Upsample: lower_upsample(m, nd); break;
            case Op::Reshape: {
                const TensorDesc in = m.D(nd.in[0]);
                const TensorDesc od = m.D(nd.out[0]);
                if (in.n == 1 && od.n == 1 && in.c == od.c && (int64_t)in.h * in.w == (int64_t)od.h * od.w) {
                    const Tensor view = device_->reshape_feature(feature_of(nd.in[0]), Shape({od.c, od.h, od.w}));
                    Slot& s = slots_[(size_t)nd.out[0]];
                    s.kind = Slot::Kind::Feature;
                    s.feature = view;
                } else {
                    fail("rknpu: only zero-copy Reshape (same C and H*W) or attention Reshape is supported");
                }
                break;
            }
            case Op::Identity: {
                if (nd.in.size() != 1 || nd.out.size() != 1) fail("rknpu: Identity arity");
                slots_[(size_t)nd.out[0]] = slots_[(size_t)nd.in[0]];
                break;
            }
            default:
                fail(strfmt("rknpu: op %s is not supported outside an attention block", op_name(nd.op)));
        }
    }

    void lower_conv(Model& m, int node_idx) {
        const Node& nd = m.g.nodes[(size_t)node_idx];
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc od = m.D(nd.out[0]);
        const yolo::Tensor& wt = m.T(nd.in[1]);
        const yolo::Tensor& bt = m.T(nd.in[2]);
        const ConvAttrs a = nd.conv;
        if (in.n != 1 || od.n != 1) fail("batch size other than 1 is not supported");
        if (a.kh != a.kw) fail("non-square convolution kernel is not supported");
        if (a.sh != a.sw) fail("non-square convolution stride is not supported");
        if (a.dh != 1 || a.dw != 1) fail("dilated convolution is not supported");
        if (a.groups != 1 && a.groups != in.c) fail("only dense (groups=1) and depthwise (groups=C) conv are supported");
        const int oc = od.c, ic = in.c;
        p32_check(wt.desc, bt.desc, ic, oc, a, in.c == 3 && nd.in[0] == m.input_tid);
        if (bt.host.size() != (size_t)oc) fail("bias size does not match output channels");

        Conv2dAttrs attrs;
        attrs.kernel = (uint32_t)a.kh;
        attrs.stride = (uint32_t)a.sh;
        attrs.pad_top = attrs.pad_bottom = (uint32_t)a.ph;
        attrs.pad_left = attrs.pad_right = (uint32_t)a.pw;
        attrs.silu = a.act == 1;
        attrs.depthwise = (a.groups == in.c && a.groups == oc);
        const bool direct_silu = direct_silu_conv_.count(node_idx) != 0;
        attrs.silu_direct_offset = direct_silu;
        if (offset_input_conv_.count(node_idx)) {
            // The input tensor carries y + offset (directly, or propagated
            // through Split/Add/Concat/MaxPool); pad the borders with the same
            // value so the constant bias correction below is exact everywhere.
            attrs.input_offset = rknpu::kSiluDirectOutputOffset;
        }

        const bool compact_c3 = in.c == 3 && nd.in[0] == m.input_tid;
        if (direct_silu && compact_c3) {
            attrs.silu_direct_q6 = direct_q6_conv_.count(node_idx) != 0;
            attrs.silu_direct_wide = !attrs.silu_direct_q6 &&
                                     direct_wide_conv_.count(node_idx) != 0;
            attrs.silu_direct_mid =
                !attrs.silu_direct_q6 && !attrs.silu_direct_wide;
        }
        const auto fused = fused_conv_node_.find(node_idx);
        // Only the Conv->Conv keep-scaled pairs use the custom LUT: their output
        // scale is folded into the consumer's weights and does not add an extra
        // FP16 rounding. Other SiLU convs stay on the original FP32 intermediate
        // path to keep accuracy close to the reference. The library reports
        // whether the active SoC implements this optional path.
        const bool use_scaled_silu =
            scaled_silu_enabled_ && attrs.silu &&
            fused == fused_conv_node_.end() && od.c % 16 == 0 && od.c <= 8192 &&
            od.h <= 8192 && od.w <= 8192 &&
            scaled_silu_keep_.count(node_idx) != 0;
        attrs.silu_scaled = use_scaled_silu;
        attrs.silu_scaled_keep = use_scaled_silu;
        const bool input_restore = conv_input_restore_.count(node_idx) != 0;

        // Optional per-output-channel pre-scale (used to fold the attention
        // score scale into the qkv convolution's Q channels), plus the scaled
        // SiLU LUT input scale and any folded restore factor from a producer.
        std::vector<float> scaled_w, scaled_b;
        const std::vector<float>* w_host = &wt.host;
        const std::vector<float>* b_host = &bt.host;
        const auto sit = conv_output_scale_.find(node_idx);
        if (sit != conv_output_scale_.end() || use_scaled_silu || input_restore) {
            const std::vector<float>* sc =
                sit != conv_output_scale_.end() ? &sit->second : nullptr;
            if (sc != nullptr && (int)sc->size() != oc)
                fail("rknpu: convolution scale vector does not match output channels");
            const float silu_factor =
                use_scaled_silu ? rknpu::kSiluScaledWeightScale : 1.0f;
            const float input_factor =
                input_restore ? rknpu::kSiluScaledRestore : 1.0f;
            const size_t per = wt.desc.h * (size_t)wt.desc.w;
            scaled_w.resize(wt.host.size());
            scaled_b.resize((size_t)oc);
            for (int o = 0; o < oc; o++) {
                const float bias_factor =
                    (sc ? (*sc)[(size_t)o] : 1.0f) * silu_factor;
                const float weight_factor = bias_factor * input_factor;
                const size_t base = (size_t)o * per;
                for (size_t z = 0; z < per; z++)
                    scaled_w[base + z] = wt.host[base + z] * weight_factor;
                scaled_b[(size_t)o] = bt.host[(size_t)o] * bias_factor;
            }
            w_host = &scaled_w;
            b_host = &scaled_b;
        }

        // An offset tensor carries y + kSiluDirectOutputOffset, from a direct
        // SiLU producer or propagated through Split/Add/Concat/MaxPool. Remove
        // that constant by subtracting offset * sum(input weights) from this
        // conv's per-output bias. The summation covers all input channels (or
        // each depthwise group), since every input channel carries the offset.
        std::vector<float> offset_b;
        if (offset_input_conv_.count(node_idx)) {
            if (oc <= 0 || w_host->size() % (size_t)oc != 0)
                fail("rknpu: direct SiLU offset consumer weight shape is invalid");
            const std::size_t per = w_host->size() / (size_t)oc;
            offset_b.resize((size_t)oc);
            for (int o = 0; o < oc; o++) {
                double sum = 0.0;
                const std::size_t base = (std::size_t)o * per;
                for (std::size_t z = 0; z < per; z++)
                    sum += (double)(*w_host)[base + z];
                offset_b[(size_t)o] = (*b_host)[(size_t)o] -
                    rknpu::kSiluDirectOutputOffset * (float)sum;
            }
            b_host = &offset_b;
        }

        if (compact_c3) {
            if (!input_is_compact_) fail("compact C=3 input was not allocated");
            const std::vector<uint16_t> packed = device_->pack_conv_weight_c3_fp16(*w_host, (uint32_t)wt.desc.c, attrs.kernel);
            Buffer wb = device_->allocate(packed.size() * sizeof(uint16_t));
            wb.write(packed.data(), packed.size() * sizeof(uint16_t));
            weight_keep_.push_back(wb);
            Buffer bias = device_->allocate((size_t)oc * sizeof(float));
            if (direct_silu) {
                std::vector<float> shifted(*b_host);
                const float shift = device_->conv_silu_bias_shift();
                for (float& v : shifted) v += shift;
                bias.write(shifted.data(), (size_t)oc * sizeof(float));
            } else {
                bias.write(b_host->data(), (size_t)oc * sizeof(float));
            }
            bias_keep_.push_back(bias);
            const Tensor out = alloc_feature_slot(nd.out[0]);
            program_->conv2d_compact_c3(input_compact_, (uint32_t)in.h, (uint32_t)in.w, wb, bias, out, attrs);
            return;
        }
        // The library packs host FP32 weights for the active SoC, applies its
        // input-channel tiling internally, and handles bias and fused SiLU.
        const Tensor in_feat = feature_of(nd.in[0]);
        if (oc % 4 != 0) {
            if (attrs.depthwise)
                fail("rknpu: depthwise convolution output channels must be a multiple of 4");
            if (fused != fused_conv_node_.end())
                fail("rknpu: padded-channel convolution cannot be fused with residual Add");
            const int n_pad = ((oc + 15) / 16) * 16;
            const std::size_t per = (std::size_t)wt.desc.h * (std::size_t)wt.desc.w;
            std::vector<float> pad_w((std::size_t)n_pad * per, 0.f);
            std::vector<float> pad_b((std::size_t)n_pad, 0.f);
            std::copy(w_host->begin(), w_host->begin() + (std::size_t)oc * per, pad_w.begin());
            std::copy(b_host->begin(), b_host->begin() + oc, pad_b.begin());
            const Tensor parent = alloc_padded_feature_slot(nd.out[0], n_pad);
            program_->conv2d(in_feat, pad_w, pad_b, parent, attrs);
            return;
        }
        const Tensor out = alloc_feature_slot(nd.out[0]);
        if (fused != fused_conv_node_.end()) {
            const Tensor residual = feature_of(fused->second.residual_tid);
            program_->conv2d_add(in_feat, *w_host, *b_host, residual, out, attrs);
        } else {
            program_->conv2d(in_feat, *w_host, *b_host, out, attrs);
        }
    }

    static void p32_check(const TensorDesc& wd, const TensorDesc& bd, int ic, int oc, const ConvAttrs& a,
                          bool compact_c3) {
        if (wd.n != 1 || wd.c != oc || bd.n != 1 || bd.c != oc || bd.h != 1 || bd.w != 1)
            fail("convolution weight/bias descriptor does not match the output channels");
        const int kk = a.kh * a.kw;
        if (wd.w != kk) fail("convolution weight kernel size does not match the attributes");
        if (compact_c3) {
            if (wd.h != 3) fail("compact C=3 convolution weight does not have 3 input channels");
        } else if (a.groups == ic && a.groups == oc) {
            if (wd.h != 1) fail("depthwise convolution weight must have one input channel per group");
        } else if (a.groups == 1) {
            if (wd.h != ic) fail("dense convolution weight input channels do not match the input tensor");
        } else {
            fail("grouped convolution with 1 < groups < C is not supported");
        }
    }

    void lower_binary(Model& m, const Node& nd, BinaryOp op) {
        const Tensor a = feature_of(nd.in[0]);
        const Tensor b = feature_of(nd.in[1]);
        const Tensor out = alloc_feature_slot(nd.out[0]);
        (void)m;
        program_->binary(op, a, b, out);
    }

    void lower_concat(Model& m, const Node& nd) {
        const TensorDesc od = m.D(nd.out[0]);
        bool channels_ok = true;
        for (int tid : nd.in) {
            const TensorDesc d = m.D(tid);
            if (d.n != 1) fail("batch size other than 1 is not supported");
            if (d.c % 16 != 0) channels_ok = false;
        }
        if (channels_ok) {
            std::vector<const Tensor*> inputs;
            inputs.reserve(nd.in.size());
            for (int tid : nd.in) inputs.push_back(&feature_of(tid));
            const Tensor out = alloc_feature_slot(nd.out[0]);
            program_->concat(inputs, out);
            return;
        }
        // A concat input whose channel count is not a multiple of 16 cannot go through the
        // RK356x DPU channel-copy path. That only happens for the YOLO26 Detect head output
        // (4 box channels + nc class channels), which has no device consumer: expose the
        // result as ordered pieces and assemble it during host readback.
        if (!consumers_[(size_t)nd.out[0]].empty())
            fail("concat with a channel count that is not a multiple of 16 has a device consumer");
        std::vector<FeaturePiece> pieces;
        for (int tid : nd.in) {
            const Slot& s = slots_[(size_t)tid];
            if (s.kind == Slot::Kind::Feature) {
                pieces.push_back({s.feature, false});
            } else if (s.kind == Slot::Kind::Pieces) {
                pieces.insert(pieces.end(), s.pieces.begin(), s.pieces.end());
            } else {
                fail("concat input has no Feature storage");
            }
        }
        (void)od;
        set_pieces(nd.out[0], std::move(pieces));
    }

    void lower_split(Model& m, const Node& nd) {
        if (nd.axis != 1) fail("Split on an axis other than channels is only supported inside attention");
        const int in_tid = nd.in[0];
        const TensorDesc in_d = m.D(in_tid);
        Slot& in_slot = slots_[(size_t)in_tid];
        // Channel splits with aligned offsets can be zero-copy views of the
        // producer buffer (C2PSA.chunk), removing a copy slice and its
        // bandwidth; the producer keeps the storage alive in its slot.
        bool views_ok = nd.in.size() == 1 &&
                        in_slot.kind == Slot::Kind::Feature &&
                        in_slot.read_scale == 1.f && !nd.out.empty();
        int offset = 0;
        if (views_ok) {
            for (int tid : nd.out) {
                const TensorDesc d = m.D(tid);
                if (d.n != 1 || d.h != in_d.h || d.w != in_d.w || d.c <= 0 ||
                    d.c % 16 != 0 || (offset % 16) != 0) {
                    views_ok = false;
                    break;
                }
                offset += d.c;
            }
            if (offset != in_d.c) views_ok = false;
        }
        if (views_ok) {
            offset = 0;
            for (int tid : nd.out) {
                const TensorDesc d = m.D(tid);
                Slot& s = slots_[(size_t)tid];
                s.kind = Slot::Kind::Feature;
                s.feature = device_->create_feature_channel_view(
                    in_slot.feature.buffer(), Shape({d.c, d.h, d.w}),
                    (uint32_t)offset);
                s.pieces.clear();
                s.read_scale = 1.f;
                offset += d.c;
            }
            return;
        }
        const Tensor in = feature_of(in_tid);
        for (int tid : nd.out) {
            if (m.D(tid).c % 16 != 0)
                fail(strfmt("Split output channels %d are not a multiple of 16", m.D(tid).c));
            alloc_feature_slot(tid);
        }
        std::vector<const Tensor*> outs;
        outs.reserve(nd.out.size());
        for (int tid : nd.out) outs.push_back(&slots_[(size_t)tid].feature);
        program_->split(in, outs);
    }

    void lower_maxpool(Model& m, int node_idx, const Node& nd) {
        auto chain = maxpool_chains_.find(node_idx);
        if (chain != maxpool_chains_.end()) {
            lower_maxpool_chain(m, nd, chain->second);
            return;
        }
        MaxPool2dAttrs attrs;
        attrs.kernel_h = attrs.kernel_w = (uint32_t)nd.k;
        attrs.stride_h = attrs.stride_w = (uint32_t)nd.s;
        attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = (uint32_t)nd.p;
        const Tensor in = feature_of(nd.in[0]);
        const Tensor out = alloc_feature_slot(nd.out[0]);
        program_->max_pool2d(in, out, attrs);
    }

    void lower_upsample(Model& m, const Node& nd) {
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc od = m.D(nd.out[0]);
        if (nd.scale != 2.0f || od.c != in.c || od.h != in.h * 2 || od.w != in.w * 2)
            fail("only nearest 2x upsample is supported");
        const Tensor x = feature_of(nd.in[0]);
        const Tensor out = alloc_feature_slot(nd.out[0]);
        program_->upsample2x(x, out);
    }

    std::unique_ptr<rknpu::Device> device_;
    std::vector<ExecutionStep> programs_;
    rknpu::Program* program_ = nullptr;  // program currently being lowered into
    Model* model_ = nullptr;
    std::string name_ = "rknpu (fp16)";

    std::vector<Slot> slots_;
    std::vector<int> producer_;
    std::vector<std::vector<int>> consumers_;
    std::vector<Buffer> weight_keep_;
    std::vector<Buffer> bias_keep_;
    std::map<int, std::vector<float>> conv_output_scale_;
    std::map<int, Tensor> prebuilt_slot_;
    std::map<int, LaneBatchPlan> lane_batches_;
    std::map<int, std::vector<int>> maxpool_chains_;
    std::vector<Tensor> maxpool_keep_;
    std::set<int> alias_claimed_;
    std::vector<Tensor> concat_buffers_;
    std::map<int, ResidualFusion> fused_conv_node_;
    std::set<int> fused_add_nodes_;
    std::map<int, int> fused_conv_out_to_add_out_;
    std::set<int> scaled_silu_keep_;
    std::set<int> conv_input_restore_;
    std::set<int> direct_silu_conv_;
    std::set<int> direct_wide_conv_;
    std::set<int> direct_q6_conv_;
    std::set<int> offset_input_conv_;
    // Tensors whose stored NPU value carries kSiluDirectOutputOffset; get()
    // subtracts it so callers always see the logical output value.
    std::vector<char> offset_tensors_;
    QuantMode quant_ = QuantMode::None;
    std::set<int> quant_nodes_;
    std::map<int, QuantConv> quant_conv_;
    Buffer input_compact_;
    bool input_is_compact_ = false;
    bool scaled_silu_enabled_ = false;
    std::vector<float> input_host_;
};

}  // namespace

std::unique_ptr<Backend> make_rknpu_backend(QuantMode quant) {
    return std::make_unique<RknpuBackend>(quant);
}


static std::unique_ptr<Backend> create_rknpu_backend(const BackendOptions& options) {
    return make_rknpu_backend(options.quant);
}

static std::vector<DeviceInfo> list_rknpu_devices() {
    DeviceInfo d;
    d.backend = "rknpu";
    d.index = 0;
    d.name = "RKNPU (AXRKNPU)";
    d.type = "npu";
    return {d};
}

void register_rknpu_backend(BackendRegistry& reg) {
    reg.add(BackendDescriptor{"rknpu", {"rknn"}, list_rknpu_devices, create_rknpu_backend});
}

}  // namespace yolo
