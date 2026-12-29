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

struct ProgramChunk {
    std::unique_ptr<rknpu::Program> program;
    std::string label;
};

class RknpuBackend final : public Backend {
public:
    RknpuBackend() {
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
        conv_input_restore_.clear();
        input_host_.clear();
        input_compact_ = Buffer();
        input_is_compact_ = false;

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
        plan_concat_aliasing(m, handled);
        plan_residual_fusion(m, handled);
        plan_silu_scale_propagation(m, handled);
        if (getenv("YOLO_RKNPU_NODES")) {
            for (const auto& kv : fused_conv_node_)
                fprintf(stderr, "fused add: conv %d -> add %d (residual %d)\n",
                        kv.first, kv.second.add_node, kv.second.residual_tid);
            fprintf(stderr, "scaled silu keep: %zu producers, %zu restored consumers\n",
                    scaled_silu_keep_.size(), conv_input_restore_.size());
        }

        // Graph input. The compact C=3 layout is used by the first conv; any other input
        // needs an ordinary Feature (C must be a multiple of the RK356x channel atom).
        const int in_tid = m.input_tid;
        const TensorDesc in_desc = m.D(in_tid);
        if (in_desc.n != 1) fail("rknpu: batch size other than 1 is not supported");
        if (in_desc.c == 3) {
            input_is_compact_ = true;
            input_compact_ = device_->allocate((size_t)in_desc.h * (((size_t)3 * in_desc.w + 3) / 4 * 4) * 2);
            slots_[(size_t)in_tid].kind = Slot::Kind::InputCompact;
            input_host_.assign((size_t)in_desc.elems(), 0.f);
        } else {
            rknpu::Tensor t = make_feature(in_desc.c, in_desc.h, in_desc.w, "graph input");
            slots_[(size_t)in_tid].kind = Slot::Kind::Feature;
            slots_[(size_t)in_tid].feature = t;
        }

        name_ = std::string("rknpu (") + rknpu::to_string(device_->info().soc) + ", fp16)";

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
        for (int i = 0; i < nn; i++) {
            if (is_chunk_start[(size_t)i])
                start_program(strfmt("%d:%s", i, m.g.nodes[(size_t)i].name.c_str()));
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
                                       [](const ProgramChunk& c) { return c.program->empty(); }),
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
        switch (s.kind) {
            case Slot::Kind::Feature: {
                const std::vector<float> v = device_->read_feature(s.feature);
                if ((int64_t)v.size() != expected) fail("rknpu: feature readback size mismatch");
                std::memcpy(dst, v.data(), v.size() * sizeof(float));
                if (s.read_scale != 1.f)
                    for (int64_t i = 0; i < expected; i++) dst[i] *= s.read_scale;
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
                return;
            }
            case Slot::Kind::InputCompact: {
                if ((int64_t)input_host_.size() != expected) fail("rknpu: input readback unavailable");
                std::memcpy(dst, input_host_.data(), input_host_.size() * sizeof(float));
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
                               a.softmax_node, a.attnT_node, a.vattn_node, a.flat_node, a.vflat_node};
            for (int idx : ids) {
                if (handled[(size_t)idx])
                    fail(tag + ": rknpu attention nodes overlap with another attention block");
                handled[(size_t)idx] = 1;
            }
            attns.push_back(a);
        }
    }

    // ---- lowering

    void start_program(const std::string& label) {
        ProgramChunk chunk;
        chunk.program = std::make_unique<rknpu::Program>(*device_);
        chunk.label = label;
        programs_.push_back(std::move(chunk));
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
                    d.c % 4 != 0 || offset < 0 || offset % 4 != 0)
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
                    if (pb < 0 || handled[(size_t)pb] ||
                        !concat_alias_producer(m.g.nodes[(size_t)pb].op)) {
                        ok = false;
                        break;
                    }
                    const TensorDesc bd = m.D(base_tid);
                    if (bd.n != 1 || bd.h != od.h || bd.w != od.w || bd.c <= 0 ||
                        bd.c % 4 != 0) {
                        ok = false;
                        break;
                    }
                    int sum = 0;
                    for (int out_tid : sp.out) {
                        const TensorDesc d = m.D(out_tid);
                        if (d.n != 1 || d.h != od.h || d.w != od.w || d.c <= 0 ||
                            d.c % 4 != 0) {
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
                    if (p < 0 || handled[(size_t)p] ||
                        !concat_alias_producer(m.g.nodes[(size_t)p].op) ||
                        !claim(tid, channels)) {
                        ok = false;
                        break;
                    }
                    channels += m.D(tid).c;
                }
            }
            if (!ok || channels != od.c) continue;

            Tensor cat = make_feature(od.c, od.h, od.w, "concat alias");
            const std::uint64_t plane_bytes =
                ((static_cast<std::uint64_t>(od.h) * od.w + 3u) & ~3u) * 8u;
            for (const Entry& e : entries) {
                const TensorDesc d = m.D(e.tid);
                const std::size_t offset = static_cast<std::size_t>(
                    (static_cast<std::uint64_t>(e.channel) / 4u) * plane_bytes);
                prebuilt_slot_.emplace(
                    e.tid, device_->create_feature_view(cat.buffer(), Shape({d.c, d.h, d.w}),
                                                         offset));
                alias_claimed_.insert(e.tid);
            }
            prebuilt_slot_.emplace(nd.out[0], cat);
            alias_claimed_.insert(nd.out[0]);
            concat_buffers_.push_back(cat);
        }
    }

    // Fuse a residual Add into the converter of its SiLU Conv producer when
    // the Add is the conv output's only consumer and the residual is already
    // available at the conv's position. The converter writes the Add output
    // directly (and can write a concat alias view). YOLO_RKNPU_FUSE_ADD=0
    // disables this for A/B.
    void plan_residual_fusion(Model& m, const std::vector<char>& handled) {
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
                if (ci < 0 || handled[(size_t)ci]) continue;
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
        if (!scaled_silu_requested()) return;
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
            if (ci < 0 || handled[(size_t)ci]) continue;
            const Node& cn = m.g.nodes[(size_t)ci];
            if (cn.op != Op::Conv || cn.in.empty() || cn.out.empty() ||
                cn.in[0] != tid)
                continue;
            if (is_channel_tiled(cn)) continue;
            scaled_silu_keep_.insert(i);
            conv_input_restore_.insert(ci);
        }
    }

    void lower_attention(Model& m, const AttentionInfo& a) {
        const Node& view = m.g.nodes[(size_t)a.view_node];
        const Node& split = m.g.nodes[(size_t)a.split_node];
        const TensorDesc qkv_desc = m.D(view.in[0]);
        const TensorDesc out_desc = m.D(m.g.nodes[(size_t)a.flat_node].out[0]);
        const int H = qkv_desc.h, W = qkv_desc.w, T = a.T;
        const int nh = a.nh, kd = a.kd, hd = a.hd;

        const Tensor& qkv = feature_of(view.in[0]);
        const std::uint64_t qkv_plane_bytes =
            ((static_cast<std::uint64_t>(H) * W + 3u) & ~3u) * 8u;

        // Per-head q/k/v views into the head-major qkv Feature. The channel
        // offsets are multiples of 4, so no Split copy is needed.
        std::vector<Tensor> qh, kh, vh;
        qh.reserve((size_t)nh);
        kh.reserve((size_t)nh);
        vh.reserve((size_t)nh);
        for (int h = 0; h < nh; h++) {
            const std::uint64_t q_ch = static_cast<std::uint64_t>(h) * (2 * kd + hd);
            const std::uint64_t k_ch = q_ch + kd;
            const std::uint64_t v_ch = q_ch + 2 * kd;
            qh.push_back(device_->create_feature_view(
                qkv.buffer(), Shape({kd, H, W}), (q_ch / 4u) * qkv_plane_bytes));
            kh.push_back(device_->create_feature_view(
                qkv.buffer(), Shape({kd, H, W}), (k_ch / 4u) * qkv_plane_bytes));
            vh.push_back(device_->create_feature_view(
                qkv.buffer(), Shape({hd, H, W}), (v_ch / 4u) * qkv_plane_bytes));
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
        Tensor v_flat = make_feature(out_desc.c, out_desc.h, out_desc.w, "attention vflat");
        {
            std::vector<const Tensor*> vh_ptrs;
            vh_ptrs.reserve((size_t)nh);
            for (int h = 0; h < nh; h++) vh_ptrs.push_back(&vh[(size_t)h]);
            program_->concat(vh_ptrs, v_flat);
            Slot& s = slots_[(size_t)m.g.nodes[(size_t)a.vflat_node].out[0]];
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

        // All heads and the final concat stay in the current program chunk.
        // A head used to be split into its own job because the old layout
        // transforms emitted thousands of tiny tasks; the current transforms
        // are an order of magnitude smaller, so one submit per attention block
        // avoids several fixed submit costs.
        for (int h = 0; h < nh; h++) {
            const Tensor q_resh = device_->reshape_feature(qh[(size_t)h], Shape({kd, T, 1}));
            const Tensor k_resh = device_->reshape_feature(kh[(size_t)h], Shape({kd, T, 1}));
            const Tensor v_resh = device_->reshape_feature(vh[(size_t)h], Shape({hd, T, 1}));

            // Q^T (normal [T,kd]) is both the QK B operand and the observable qT tensor.
            Tensor qT = device_->create_tensor(TensorInfo{Shape({T, kd}), DType::Float16});
            program_->feature_to_normal(q_resh, qT);
            Buffer qB = device_->allocate((size_t)T * kd * 2);
            program_->pack_matmul_b_transposed(qT, qB);

            Tensor scores;
            if (attn_conv) {
                Tensor scores_grid = make_feature(T, H, W, "attention scores");
                program_->conv2d(kh[(size_t)h], qB, scores_grid, mm_conv);
                scores = device_->reshape_feature(scores_grid, Shape({T, T, 1}));
            } else {
                scores = make_feature(T, T, 1, "attention scores");
                program_->matmul_native_a(k_resh, qB, scores);
            }
            // The attention score scale is folded into softmax's Exp
            // pre-scale. When the qkv conv's Q channels were pre-scaled by
            // scale/2, softmax(scale=2) is equivalent and the library skips
            // the full-tensor multiply.
            Tensor probs = make_feature(T, T, 1, "attention probs");
            program_->softmax(scores, probs, a.q_scaled ? 2.0f : a.scale);
            Tensor probs_t = make_feature(T, T, 1, "attention probs transpose");
            program_->transpose_feature(probs, probs_t);

            Tensor v_t = make_feature(T, hd, 1, "attention v transpose");
            program_->transpose_feature(v_resh, v_t);
            Tensor v_norm = device_->create_tensor(TensorInfo{Shape({hd, T}), DType::Float16});
            program_->feature_to_normal(v_t, v_norm);
            Buffer vB = device_->allocate((size_t)T * hd * 2);
            program_->pack_matmul_b_transposed(v_norm, vB);

            const Tensor out_grid = device_->create_feature_view(
                flat.buffer(), Shape({hd, H, W}),
                (static_cast<std::uint64_t>(h) * hd / 4u) * qkv_plane_bytes);
            Tensor out;
            if (attn_conv) {
                Tensor probs_t_grid = device_->reshape_feature(probs_t, Shape({T, H, W}));
                program_->conv2d(probs_t_grid, vB, out_grid, mm_conv);
                out = device_->reshape_feature(out_grid, Shape({hd, T, 1}));
            } else {
                out = device_->reshape_feature(out_grid, Shape({hd, T, 1}));
                program_->matmul_native_a(probs_t, vB, out);
            }

            qT_pieces.push_back({qT, true});
            qk_pieces.push_back({scores, false});
            probs_pieces.push_back({probs, false});
            attnT_pieces.push_back({probs_t, false});
            vattn_pieces.push_back({out, false});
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

        {
            Slot& s = slots_[(size_t)m.g.nodes[(size_t)a.flat_node].out[0]];
            s.kind = Slot::Kind::Feature;
            s.feature = flat;
        }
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
            case Op::MaxPool: lower_maxpool(m, nd); break;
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

        const bool compact_c3 = in.c == 3 && nd.in[0] == m.input_tid;
        // RK3566 CNA accepts a dense convolution only while W*(C/16-1) <= 2047; above
        // that its internal data-entry counter overflows and the result is silently
        // wrong. The vendor path splits input channels (ChannelTile); do the same here
        // with a device split, per-chunk convolutions and a final partial-sum add.
        const bool channel_tiled =
            !compact_c3 && !attrs.depthwise && in.c >= 32 && in.c % 16 == 0 &&
            (int64_t)in.w * ((in.c / 16) - 1) > 2047;
        const auto fused = fused_conv_node_.find(node_idx);
        // Only the Conv->Conv keep-scaled pairs use the custom LUT: their output
        // scale is folded into the consumer's weights and does not add an extra
        // FP16 rounding. Other SiLU convs stay on the original FP32 intermediate
        // path to keep accuracy close to the reference.
        const bool use_scaled_silu =
            scaled_silu_requested() && attrs.silu && !channel_tiled &&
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

        Buffer bias = device_->allocate((size_t)oc * sizeof(float));
        bias.write(b_host->data(), (size_t)oc * sizeof(float));
        bias_keep_.push_back(bias);

        if (channel_tiled) {
            lower_conv_channel_tiled(m, nd, in, od, wt, bt, bias, attrs);
            return;
        }
        if (compact_c3) {
            if (!input_is_compact_) fail("compact C=3 input was not allocated");
            const std::vector<uint16_t> packed = device_->pack_conv_weight_c3_fp16(*w_host, (uint32_t)wt.desc.c, attrs.kernel);
            Buffer wb = device_->allocate(packed.size() * sizeof(uint16_t));
            wb.write(packed.data(), packed.size() * sizeof(uint16_t));
            weight_keep_.push_back(wb);
            const Tensor out = alloc_feature_slot(nd.out[0]);
            program_->conv2d_compact_c3(input_compact_, (uint32_t)in.h, (uint32_t)in.w, wb, bias, out, attrs);
            return;
        }
        const Tensor in_feat = feature_of(nd.in[0]);
        const Tensor residual = fused != fused_conv_node_.end()
            ? feature_of(fused->second.residual_tid)
            : Tensor();
        const Tensor out = alloc_feature_slot(nd.out[0]);
        if (attrs.depthwise) {
            const std::vector<uint16_t> packed =
                device_->pack_depthwise_weight_fp16(*w_host, (uint32_t)wt.desc.c, attrs.kernel);
            Buffer wb = device_->allocate(packed.size() * sizeof(uint16_t));
            wb.write(packed.data(), packed.size() * sizeof(uint16_t));
            weight_keep_.push_back(wb);
            program_->conv2d(in_feat, wb, bias, out, attrs);
        } else {
            const std::vector<uint16_t> packed =
                device_->pack_conv_weight_fp16(*w_host, (uint32_t)wt.desc.c, (uint32_t)wt.desc.h, attrs.kernel);
            Buffer wb = device_->allocate(packed.size() * sizeof(uint16_t));
            wb.write(packed.data(), packed.size() * sizeof(uint16_t));
            weight_keep_.push_back(wb);
            if (fused != fused_conv_node_.end())
                program_->conv2d_add(in_feat, wb, bias, residual, out, attrs);
            else
                program_->conv2d(in_feat, wb, bias, out, attrs);
        }
    }

    void lower_conv_channel_tiled(Model& m, const Node& nd, const TensorDesc& in, const TensorDesc& od,
                                  const yolo::Tensor& wt, const yolo::Tensor& bt, const Buffer& bias,
                                  Conv2dAttrs attrs) {
        (void)m; (void)bt;
        if (od.c % 16 != 0)
            fail("rknpu: channel-tiled convolution requires output channels %16==0");
        if (in.w <= 0) fail("rknpu: invalid convolution input width");
        const int max_groups = 1 + 2047 / in.w;
        if (max_groups < 1) fail("rknpu: convolution width exceeds the CNA channel-tiling range");
        const int total_groups = in.c / 16;
        const int nchunks = (total_groups + max_groups - 1) / max_groups;
        if (nchunks < 2) fail("rknpu: channel tiling requested for a single chunk");
        const int base_groups = total_groups / nchunks;
        const int rem_groups = total_groups % nchunks;
        const int K = (int)nd.conv.kh * (int)nd.conv.kw;
        const int N = od.c;
        std::vector<int> chunk_c;
        std::vector<int> chunk_start;
        std::vector<Tensor> chunk_in;
        int c0 = 0;
        for (int i = 0; i < nchunks; i++) {
            const int groups = base_groups + (i < rem_groups ? 1 : 0);
            const int cc = groups * 16;
            if (cc <= 0 || groups > max_groups) fail("rknpu: invalid channel-tile partition");
            chunk_c.push_back(cc);
            chunk_start.push_back(c0);
            chunk_in.push_back(make_feature(cc, in.h, in.w, "conv channel input"));
            c0 += cc;
        }
        if (c0 != in.c) fail("rknpu: channel-tile partition does not sum to input channels");
        std::vector<const Tensor*> in_ptrs;
        in_ptrs.reserve(chunk_in.size());
        for (const Tensor& t : chunk_in) in_ptrs.push_back(&t);
        program_->split(feature_of(nd.in[0]), in_ptrs);

        attrs.silu = false;
        attrs.depthwise = false;
        std::vector<Tensor> partials;
        partials.reserve((size_t)nchunks);
        for (int i = 0; i < nchunks; i++) {
            const int cc = chunk_c[(size_t)i];
            const int start = chunk_start[(size_t)i];
            std::vector<float> slice((size_t)N * cc * K);
            for (int n = 0; n < N; n++)
                std::memcpy(&slice[(size_t)n * cc * K],
                            &wt.host[((size_t)n * in.c + start) * K], (size_t)cc * K * sizeof(float));
            const std::vector<uint16_t> packed =
                device_->pack_conv_weight_fp16(slice, (uint32_t)N, (uint32_t)cc, attrs.kernel);
            Buffer wb = device_->allocate(packed.size() * sizeof(uint16_t));
            wb.write(packed.data(), packed.size() * sizeof(uint16_t));
            weight_keep_.push_back(wb);
            Tensor part = make_feature(N, od.h, od.w, "conv channel partial");
            if (i == 0)
                program_->conv2d(chunk_in[(size_t)i], wb, bias, part, attrs);
            else
                program_->conv2d(chunk_in[(size_t)i], wb, part, attrs);
            partials.push_back(part);
        }
        Tensor acc = partials[0];
        for (int i = 1; i < nchunks; i++) {
            const bool last = (i == nchunks - 1) && !nd.conv.act;
            Tensor dst = last ? alloc_feature_slot(nd.out[0])
                              : make_feature(N, od.h, od.w, "conv channel sum");
            program_->binary(BinaryOp::Add, acc, partials[(size_t)i], dst);
            acc = dst;
        }
        if (nd.conv.act == 1) {
            Tensor out = alloc_feature_slot(nd.out[0]);
            program_->silu(acc, out);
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
        const Tensor in = feature_of(nd.in[0]);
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

    void lower_maxpool(Model& m, const Node& nd) {
        MaxPool2dAttrs attrs;
        attrs.kernel_h = attrs.kernel_w = (uint32_t)nd.k;
        attrs.stride_h = attrs.stride_w = (uint32_t)nd.s;
        attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = (uint32_t)nd.p;
        const Tensor in = feature_of(nd.in[0]);
        const Tensor out = alloc_feature_slot(nd.out[0]);
        (void)m;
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
    std::vector<ProgramChunk> programs_;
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
    std::set<int> alias_claimed_;
    std::vector<Tensor> concat_buffers_;
    std::map<int, ResidualFusion> fused_conv_node_;
    std::set<int> fused_add_nodes_;
    std::map<int, int> fused_conv_out_to_add_out_;
    std::set<int> scaled_silu_keep_;
    std::set<int> conv_input_restore_;
    Buffer input_compact_;
    bool input_is_compact_ = false;
    std::vector<float> input_host_;
};

}  // namespace

std::unique_ptr<Backend> make_rknpu_backend() { return std::make_unique<RknpuBackend>(); }


static std::unique_ptr<Backend> create_rknpu_backend(const BackendOptions&) { return make_rknpu_backend(); }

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
