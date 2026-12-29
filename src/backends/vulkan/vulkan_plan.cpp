// vulkan_plan.cpp - backend-local graph plan: aliases, views, epilogue and fusion tables.
#include "backends/vulkan/vulkan_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace yolo {

// Residual Add fusion is Vulkan-local: replace Conv -> Add with a Conv epilogue that reads
// the shortcut directly. The graph itself stays unchanged, so the CPU/HIP backends retain
// their normal two-node lowering.
void VkBackend::build_add_fusion() {
    Model& m = *model_;
    fused_add_.clear();
    skip_node_.assign(m.g.nodes.size(), 0);
    const char* env = getenv("YOLO_VK_FUSE_ADD");
    if ((env && std::string(env) == "0") || cm_conv_) return;
    // Keep the residual read in the conv epilogue on integrated GPUs too: it removes the Add
    // dispatch plus one full activation write/read, which matters more while the iGPU is also
    // driving the display. The longer A/B is within measurement noise in wall time.

    std::vector<int> uses(m.g.descs.size(), 0), producer(m.g.descs.size(), -1);
    for (size_t i = 0; i < m.g.nodes.size(); i++) {
        for (int t : m.g.nodes[i].in) uses[(size_t)t]++;
        for (int t : m.g.nodes[i].out) producer[(size_t)t] = (int)i;
    }
    for (int t : m.g.outputs) uses[(size_t)t]++;
    std::vector<char> keep(m.g.descs.size(), 0);
    for (int t : m.layer_out)
        if (t >= 0) keep[(size_t)t] = 1;

    int fused = 0;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& add = m.g.nodes[ni];
        if (add.op != Op::Add || add.in.size() != 2 || add.out.size() != 1) continue;
        const TensorDesc od = m.D(add.out[0]);
        for (int side = 0; side < 2; side++) {
            const int ct = add.in[(size_t)side];
            const int residual = add.in[(size_t)(1 - side)];
            const int pn = producer[(size_t)ct];
            if (pn < 0 || fused_add_.count(pn) || uses[(size_t)ct] != 1 || keep[(size_t)ct]) continue;
            const Node& conv = m.g.nodes[(size_t)pn];
            if (conv.op != Op::Conv || conv.out.size() != 1 || conv.out[0] != ct || hints_.sink_for(ct) != nullptr) continue;
            const TensorDesc cd = m.D(ct), rd = m.D(residual);
            if (cd.n != od.n || cd.c != od.c || cd.h != od.h || cd.w != od.w ||
                rd.n != od.n || rd.c != od.c || rd.h != od.h || rd.w != od.w)
                continue;
            // The residual shader reads a linear NCHW view; Concat aliases are not contiguous.
            if (cat_base_.count(residual)) continue;
            const TensorDesc pin = m.D(conv.in[0]), pout = m.D(conv.out[0]);
            if (conv.conv.groups == pin.c && conv.conv.groups == pout.c) continue;  // depthwise path
            fused_add_[pn] = {add.out[0], residual};
            skip_node_[ni] = 1;
            fused++;
            break;
        }
    }
    if (!fused_add_.empty())
        fprintf(stderr, "vk: %d residual Add nodes fused into Conv epilogues\n", fused);
}
// A Concat is only ever materialised so that its consumer can read one contiguous tensor.
// Every input of it already lives in the same device-local allocation, so if the only consumer
// is a convolution we can skip the copy and let the koff table point at the original planes.
// That removes ~42 commands and their dependency points per yolov8n frame; on this GPU each of
// those costs ~45 us of serialisation, i.e. ~1.9 ms of an 8.5 ms frame.
void VkBackend::build_concat_alias() {
    // W8A8 quantises each consumed tensor once into a compact NHWC buffer.  Channels read
    // through the Concat arena alias or the virtual 2x upsample are not contiguous, so keep
    // the materialised copies in that mode.
    if (quant_ == QuantMode::W8A8) return;
    static const bool off = getenv("YOLO_VK_NO_CAT_ALIAS") != nullptr;
    if (off) return;
    Model& m = *model_;
    const int64_t esz_ = esz();

    // element offset of a tensor's plane 0, following split views through to the real buffer
    auto plane0 = [&](int tid, int& real_buf) {
        auto it = view_.find(tid);
        if (it != view_.end()) {
            real_buf = it->second.base;
            return (int64_t)tensor_off_[(size_t)it->second.base] / esz_ + it->second.off;
        }
        real_buf = tid;
        return (int64_t)tensor_off_[(size_t)tid] / esz_;
    };

    auto alias_eligible = [&](const Node& nd) {
        if (nd.op != Op::Concat || nd.out.empty()) return false;
        const int tid = nd.out[0];
        if (tid < 0 || tid >= (int)tensor_buf_.size()) return false;
        if (std::find(m.g.outputs.begin(), m.g.outputs.end(), tid) != m.g.outputs.end()) return false;
        int ncons = 0;
        for (const Node& c : m.g.nodes)
            for (int in : c.in) {
                if (in != tid) continue;
                ncons++;
                if (c.op != Op::Conv || c.conv.groups != 1 || c.in[0] != tid) return false;
            }
        return ncons != 0;
    };

    // A 2x nearest upsample whose only consumers are aliasable Concat nodes can be folded into
    // the consuming convolution's A gather. The upsample output is then never materialised.
    if (fuse_upsample_) {
        for (const Node& up : m.g.nodes) {
            if (up.op != Op::Upsample || up.out.empty() || std::abs(up.scale - 2.0f) > 1e-6f) continue;
            const int tid = up.out[0];
            if (std::find(m.g.outputs.begin(), m.g.outputs.end(), tid) != m.g.outputs.end()) continue;
            bool all_aliasable = true;
            int ncons = 0;
            for (const Node& c : m.g.nodes)
                for (int in : c.in) {
                    if (in != tid) continue;
                    ncons++;
                    if (c.op != Op::Concat || !alias_eligible(c)) all_aliasable = false;
                }
            if (ncons && all_aliasable) virtual_upsample_[tid] = up.in[0];
        }
    }

    for (const Node& nd : m.g.nodes) {
        if (!alias_eligible(nd)) continue;
        const int tid = nd.out[0];
        const TensorDesc od = m.D(tid);
        const int64_t cat_hw = (int64_t)od.h * od.w;
        const int64_t cat0 = (int64_t)tensor_off_[(size_t)tid] / esz_;
        std::vector<int32_t> base((size_t)od.c, 0);
        std::vector<uint8_t> up2((size_t)od.c, 0);
        std::vector<int> srcs;
        int64_t c0 = 0;
        for (int k = 0; k < (int)nd.in.size(); k++) {
            const int s = nd.in[(size_t)k];
            const TensorDesc sd = m.D(s);
            int real = s;
            if (hints_.skips_input(nd.out[0], k)) {
                // the producer was sunk into the concat buffer itself
                for (int c = 0; c < sd.c; c++) base[(size_t)(c0 + c)] = (int32_t)(cat0 + (c0 + c) * cat_hw);
                srcs.push_back(tid);
            } else {
                const auto up_it = virtual_upsample_.find(s);
                const int source = up_it == virtual_upsample_.end() ? s : up_it->second;
                const TensorDesc source_desc = m.D(source);
                const int64_t source_hw = (int64_t)source_desc.h * source_desc.w;
                const int64_t p0 = plane0(source, real);
                for (int c = 0; c < sd.c; c++) {
                    base[(size_t)(c0 + c)] = (int32_t)(p0 + (int64_t)c * source_hw);
                    up2[(size_t)(c0 + c)] = up_it == virtual_upsample_.end() ? 0 : 1;
                }
                srcs.push_back(real);
            }
            c0 += sd.c;
        }
        cat_base_[tid] = std::move(base);
        cat_src_[tid] = std::move(srcs);
        cat_up2_[tid] = std::move(up2);
    }
    if (!cat_base_.empty())
        fprintf(stderr, "vk: %zu concat tensors read in place (no copy, no barrier), %zu virtual upsamples\n",
                cat_base_.size(), virtual_upsample_.size());
}
// Consecutive same-shape stride-1 max-pools have an associative receptive field. SPPF uses
// three 5x5 pools (pad=2), so one workgroup can read the source plane once and emit all three
// results. This removes two global-memory round trips and two dependency points per SPPF.
void VkBackend::build_maxpool_chain_fusion() {
    Model& m = *model_;
    fused_maxpool_chain_.clear();
    const char* env = getenv("YOLO_VK_FUSE_MAXPOOL");
    if (env && std::string(env) == "0") return;
    if (skip_node_.size() != m.g.nodes.size()) skip_node_.assign(m.g.nodes.size(), 0);

    std::vector<std::vector<int>> mp_consumers(m.g.descs.size());
    for (size_t i = 0; i < m.g.nodes.size(); i++) {
        const Node& nd = m.g.nodes[i];
        if (nd.op == Op::MaxPool && nd.in.size() == 1) mp_consumers[(size_t)nd.in[0]].push_back((int)i);
    }

    int fused_chains = 0, fused_nodes = 0;
    for (size_t i = 0; i < m.g.nodes.size(); i++) {
        const Node& first = m.g.nodes[i];
        if (skip_node_[i] || first.op != Op::MaxPool || first.in.size() != 1 || first.out.size() != 1) continue;
        const TensorDesc in = m.D(first.in[0]), out = m.D(first.out[0]);
        if (in.n != 1 || out.n != 1 || in.c != out.c || in.h != out.h || in.w != out.w) continue;
        if (cat_base_.count(first.in[0]) || virtual_upsample_.count(first.in[0])) continue;
        if (first.s != 1 || first.k < 3 || (first.k & 1) == 0 || first.p != first.k / 2) continue;
        if ((int64_t)in.h * in.w > 1024) continue;

        std::vector<int> outputs{first.out[0]};
        int cur = (int)i;
        while (outputs.size() < 4) {
            const Node& prev = m.g.nodes[(size_t)cur];
            const int prev_out = prev.out[0];
            int next = -1, candidates = 0;
            for (int j : mp_consumers[(size_t)prev_out]) {
                const Node& cand = m.g.nodes[(size_t)j];
                if (cand.in.size() == 1 && cand.in[0] == prev_out && !skip_node_[(size_t)j]) {
                    next = j;
                    candidates++;
                }
            }
            if (candidates != 1 || next < 0) break;
            const Node& nd = m.g.nodes[(size_t)next];
            if (nd.out.size() != 1 || nd.k != first.k || nd.s != first.s || nd.p != first.p) break;
            const TensorDesc nd_in = m.D(nd.in[0]), nd_out = m.D(nd.out[0]);
            if (nd_in.n != in.n || nd_in.c != in.c || nd_in.h != in.h || nd_in.w != in.w ||
                nd_out.n != out.n || nd_out.c != out.c || nd_out.h != out.h || nd_out.w != out.w)
                break;
            outputs.push_back(nd.out[0]);
            skip_node_[(size_t)next] = 1;
            cur = next;
        }
        if (outputs.size() < 2) continue;
        fused_maxpool_chain_[(int)i] = std::move(outputs);
        fused_chains++;
        fused_nodes += (int)fused_maxpool_chain_[(int)i].size();
    }
    if (fused_chains)
        fprintf(stderr, "vk: %d maxpool chains fused (%d dispatches -> %d)\n", fused_chains, fused_nodes,
                fused_chains);
}

// Reshape is a pure reinterpretation when the element count is unchanged. Attention reshapes
// q/k/v into MatMul, Split, Add and depthwise-Conv inputs; those consumers are view-aware, so a
// materialised copy would only add a dispatch, a barrier and a full buffer round trip.
void VkBackend::build_reshape_views() {
    const char* env = getenv("YOLO_VK_RESHAPE_ALIAS");
    if (env && std::string(env) == "0") return;
    Model& m = *model_;
    if (skip_node_.size() != m.g.nodes.size()) skip_node_.assign(m.g.nodes.size(), 0);
    std::map<int, std::vector<const Node*>> consumers;
    for (const Node& nd : m.g.nodes)
        for (int t : nd.in) consumers[(size_t)t].push_back(&nd);
    const auto is_sink = [&](int t) {
        if (std::find(m.g.outputs.begin(), m.g.outputs.end(), t) != m.g.outputs.end()) return true;
        return std::find(m.layer_out.begin(), m.layer_out.end(), t) != m.layer_out.end();
    };

    int aliased = 0;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& nd = m.g.nodes[ni];
        if (nd.op != Op::Reshape || nd.in.size() != 1 || nd.out.size() != 1 || skip_node_[ni]) continue;
        const int out = nd.out[0];
        if (is_sink(out) || m.D(nd.in[0]).elems() != m.D(out).elems()) continue;
        if (cat_base_.count(nd.in[0]) || virtual_upsample_.count(nd.in[0])) continue;
        bool safe = true;
        if (getenv("YOLO_VK_DEBUG_VIEWS")) {
            fprintf(stderr, "reshape %s out=%d consumers:", nd.name.c_str(), out);
            for (const Node* c : consumers[(size_t)out]) fprintf(stderr, " %s(%s)", op_name(c->op), c->name.c_str());
            fprintf(stderr, "\n");
        }
        for (const Node* c : consumers[(size_t)out]) {
            if (c->op == Op::Conv && c->in[0] != out) {
                safe = false;
                break;
            }
            if (c->op != Op::MatMul && c->op != Op::Transpose && c->op != Op::Conv &&
                c->op != Op::Add && c->op != Op::Split) {
                safe = false;
                break;
            }
        }
        if (!safe) continue;
        View v;
        v.base = nd.in[0];
        v.off = 0;
        auto parent = view_.find(nd.in[0]);
        if (parent != view_.end()) {
            v.base = parent->second.base;
            v.off = parent->second.off;
        }
        view_[out] = v;
        skip_node_[ni] = 1;
        aliased++;
    }
    if (aliased) fprintf(stderr, "vk: %d Reshape tensors aliased instead of copied\n", aliased);
}

// Attention uses Transpose(last two dims) purely as the right operand of MatMul. Fold that
// transpose into the MatMul B staging so the N*N temporary is never written or re-read.
void VkBackend::build_transpose_matmul_fusion() {
    transpose_matmul_b_.clear();
    const char* env = getenv("YOLO_VK_FUSE_MM_TRANSPOSE");
    if (!fp16_ || (env && std::string(env) == "0")) return;
    Model& m = *model_;
    if (skip_node_.size() != m.g.nodes.size()) skip_node_.assign(m.g.nodes.size(), 0);
    std::vector<int> uses(m.g.descs.size(), 0), producer(m.g.descs.size(), -1);
    for (size_t i = 0; i < m.g.nodes.size(); i++) {
        for (int t : m.g.nodes[i].in) uses[(size_t)t]++;
        for (int t : m.g.nodes[i].out) producer[(size_t)t] = (int)i;
    }
    for (int t : m.g.outputs) uses[(size_t)t]++;
    int fused = 0;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& mm = m.g.nodes[ni];
        if (mm.op != Op::MatMul || mm.in.size() != 2) continue;
        const int pn = producer[(size_t)mm.in[1]];
        if (pn < 0) continue;
        const Node& tr = m.g.nodes[(size_t)pn];
        if (tr.op != Op::Transpose || tr.in.size() != 1 || tr.out.size() != 1) continue;
        if (uses[(size_t)tr.out[0]] != 1) continue;
        if (std::find(m.g.outputs.begin(), m.g.outputs.end(), tr.out[0]) != m.g.outputs.end()) continue;
        if (tr.sizes != std::vector<int>{0, 1, 3, 2}) continue;
        const TensorDesc src = m.D(tr.in[0]), dst = m.D(tr.out[0]);
        if (dst.n != src.n || dst.c != src.c || dst.h != src.w || dst.w != src.h) continue;
        if (m.D(mm.in[0]).w != src.h) continue;
        if (view_.count(tr.in[0])) continue;
        transpose_matmul_b_[(int)ni] = tr.in[0];
        skip_node_[(size_t)pn] = 1;
        fused++;
    }
    if (fused) fprintf(stderr, "vk: %d Transpose nodes folded into MatMul B staging\n", fused);
}

// A Split on the channel axis only reinterprets the buffer: output o starts at channel_offset*H*W.
// Turn every output into a view of the source tensor when nothing downstream needs it materialised
// (consumers must be view-aware Convs, Concats, MatMul/Transpose, Reshape, or elementwise ops).
void VkBackend::build_views() {
    view_.clear();
    Model& m = *model_;

    std::map<int, std::vector<const Node*>> consumers;
    for (const Node& nd : m.g.nodes)
        for (int t : nd.in) consumers[(size_t)t].push_back(&nd);
    const auto is_output = [&](int t) {
        return std::find(m.g.outputs.begin(), m.g.outputs.end(), t) != m.g.outputs.end();
    };

    for (const Node& nd : m.g.nodes) {
        if (getenv("YOLO_VK_DEBUG_VIEWS") && nd.op == Op::Split)
            fprintf(stderr, "split-node %s axis=%d in=%s\n", nd.name.c_str(), nd.axis, m.D(nd.in[0]).str().c_str());
        if (nd.op != Op::Split || nd.axis != 1) continue;
        const TensorDesc in = m.D(nd.in[0]);
        if (in.n != 1) {
            if (getenv("YOLO_VK_DEBUG_VIEWS")) fprintf(stderr, "split %s skipped n=%d %s\n", nd.name.c_str(), in.n, in.str().c_str());
            continue;  // only a single contiguous channel block per output
        }

        bool ok = true;
        for (int o : nd.out) {
            if (is_output(o)) {
                ok = false;
                break;
            }
            if (getenv("YOLO_VK_DEBUG_VIEWS")) {
                fprintf(stderr, "split %s out=%d consumers:", nd.name.c_str(), o);
                for (const Node* c : consumers[(size_t)o]) fprintf(stderr, " %s(%s)", op_name(c->op), c->name.c_str());
                fprintf(stderr, "\n");
            }
            for (const Node* c : consumers[(size_t)o]) {
                if (c->op == Op::Concat) continue;  // handled through the copy-run offsets
                if (c->op == Op::Add || c->op == Op::Sub || c->op == Op::Div || c->op == Op::Transpose ||
                    c->op == Op::MatMul || c->op == Op::Reshape)
                    continue;
                if (c->op != Op::Conv || c->in[0] != o) {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
        }
        // Split aliases keep a raw element offset into the source tensor. The vectorised
        // elementwise and 1x1 direct-A kernels load four elements at a time, so only alias
        // offsets that are 4-element aligned; anything else stays a materialised copy.
        for (const CopyRun& r : split_runs(m, nd))
            if (r.src_base % 4 != 0) { ok = false; break; }
        if (!ok) continue;

        for (const CopyRun& r : split_runs(m, nd)) {
            View v;
            v.base = nd.in[0];
            v.off = r.src_base;
            auto parent = view_.find(nd.in[0]);
            if (parent != view_.end()) {  // chained split: fold into the root buffer
                v.base = parent->second.base;
                v.off += parent->second.off;
            }
            view_[(size_t)r.dst] = v;
        }
    }
    if (!view_.empty()) fprintf(stderr, "vk: %zu split tensors aliased instead of copied\n", view_.size());
}

bool VkBackend::resolve_view(int tid, VkBuffer& buf, int64_t& off) const {
    auto it = view_.find(tid);
    if (it == view_.end()) return false;
    buf = tensor_buf_[(size_t)it->second.base];
    off = it->second.off;
    return true;
}


}  // namespace yolo
