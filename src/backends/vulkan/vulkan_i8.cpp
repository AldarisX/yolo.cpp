// vulkan_i8.cpp - calibration-free dynamic W8A8 for the Vulkan backend.
//
// Weights are quantised once on the host.  Activations are quantised on the GPU once per
// consumed tensor, then reused by every int8 convolution that reads it.  The numeric rules
// follow src/backends/cpu/cpu_int8.cpp so both accelerated backends can be compared.
#include "backends/vulkan/vulkan_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace yolo {

static bool i8_name_is_detect(const std::string& name) {
    return name.find("Detect") != std::string::npos;
}

static int i8_round_up(int v, int a) { return ((v + a - 1) / a) * a; }

static void i8_float_word(uint32_t* dst, float v) {
    std::memcpy(dst, &v, sizeof(v));
}

void VkBackend::plan_int8(Model& m) {
    i8q_.clear();
    i8_qidx_.clear();
    i8c_.assign(m.g.nodes.size(), I8Conv{});
    if (quant_ != QuantMode::W8A8) return;
    if (const char* off = getenv("YOLO_VK_I8"); off && std::string(off) == "0") return;
    int max_nodes = -1;
    if (const char* m = getenv("YOLO_VK_I8_MAX")) max_nodes = std::atoi(m);

    int selected = 0;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& nd = m.g.nodes[ni];
        if (max_nodes >= 0 && selected >= max_nodes) break;
        if (nd.op != Op::Conv || nd.in.size() < 3 || nd.out.size() != 1) continue;
        const ConvAttrs a = nd.conv;
        const TensorDesc in = m.D(nd.in[0]), od = m.D(nd.out[0]);
        if (a.groups != 1 || in.n != 1 || od.n != 1) continue;
        if (a.kh != 3 || a.kw != 3 || a.ph != 1 || a.pw != 1 || a.dh != 1 || a.dw != 1) continue;
        if (!((a.sh == 1 && a.sw == 1) || (a.sh == 2 && a.sw == 2))) continue;
        if (i8_name_is_detect(nd.name)) continue;
        const int tid = nd.in[0];
        const TensorDesc td = m.D(tid);
        if (td.n != 1 || td.c <= 0 || td.h <= 0 || td.w <= 0) continue;

        int qidx = i8_qidx_.count(tid) ? i8_qidx_[tid] : -1;
        if (qidx < 0) {
            I8Quant q;
            q.tid = tid;
            q.h = td.h;
            q.w = td.w;
            q.c = td.c;
            q.c4 = (td.c + 3) / 4;
            q.elems = (int64_t)td.c * td.h * td.w;
            q.blocks = (int)((q.elems + 4095) / 4096);
            if (q.blocks < 1) q.blocks = 1;
            qidx = (int)i8q_.size();
            i8q_.push_back(q);
            i8_qidx_[tid] = qidx;
        }
        I8Conv c;
        c.on = true;
        c.qidx = qidx;
        c.oc_pad = i8_round_up(od.c, 64);
        i8c_[ni] = c;
        selected++;
    }
    if (selected) {
        fprintf(stderr, "vk i8: %d conv node(s) use dynamic UINT8xINT8, %d activation tensor(s); "
                        "dot_accel=%s\n", selected, (int)i8q_.size(),
                probe_.dot_accel_i8 ? "yes" : "no (integer fallback)");
    } else {
        fprintf(stderr, "vk i8: no eligible 3x3/stride1-2/group1 conv nodes; all convolutions keep "
                        "their floating-point path\n");
    }
}

void VkBackend::allocate_int8() {
    for (I8Quant& q : i8q_) {
        // One uint32 per pixel and group of four channels (packed NHWC bytes).
        q.qact = make_buffer((VkDeviceSize)q.h * q.w * q.c4 * 4);
        q.partial = make_buffer((VkDeviceSize)q.blocks * 2 * sizeof(float));
        q.params = make_buffer(16);
        q.emitted = false;
    }
    for (I8Conv& c : i8c_) {
        if (!c.on) continue;
        const I8Quant& q = i8q_[(size_t)c.qidx];
        // [tap][input channel group][padded output channel], four signed bytes per word.
        c.weights = make_buffer((VkDeviceSize)9 * q.c4 * c.oc_pad * 4);
        // Per output channel: fp32 scale, fp32 bias, int32 weight sum, 4-byte pad.
        c.meta = make_buffer((VkDeviceSize)c.oc_pad * 16);
    }
}

void VkBackend::pack_int8_weights() {
    if (i8q_.empty()) return;
    Model& m = *model_;
    std::vector<int8_t> qrow;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        if (ni >= i8c_.size() || !i8c_[ni].on) continue;
        const I8Conv& c = i8c_[ni];
        const Node& nd = m.g.nodes[ni];
        const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        const I8Quant& q = i8q_[(size_t)c.qidx];
        const int oc = od.c, ic = in.c, K = ic * 9;
        const std::vector<float>& w = m.tensors[(size_t)nd.in[1]].host;
        if ((int64_t)w.size() != (int64_t)oc * K)
            fail("vulkan i8: invalid Conv weight shape for node " + nd.name);
        const std::vector<float>* bias = nullptr;
        if (nd.in.size() > 2) {
            bias = &m.tensors[(size_t)nd.in[2]].host;
            if ((int)bias->size() < oc) fail("vulkan i8: invalid Conv bias shape for node " + nd.name);
        }
        std::vector<uint32_t> words((size_t)9 * q.c4 * c.oc_pad, 0u);
        std::vector<uint32_t> meta((size_t)c.oc_pad * 4, 0u);
        qrow.resize((size_t)K);
        for (int o = 0; o < oc; o++) {
            const float* src = w.data() + (size_t)o * K;
            float amax = 0.0f;
            for (int k = 0; k < K; k++) amax = std::max(amax, std::fabs(src[k]));
            const float wscale = amax > 0.0f ? amax / 127.0f : 1.0f;
            int32_t wsum = 0;
            for (int k = 0; k < K; k++) {
                long v = std::lround(src[k] / wscale);
                v = std::max<long>(-127, std::min<long>(127, v));
                qrow[(size_t)k] = (int8_t)v;
                wsum += (int32_t)v;
            }
            for (int tap = 0; tap < 9; tap++) {
                for (int g = 0; g < q.c4; g++) {
                    uint32_t word = 0u;
                    for (int lane = 0; lane < 4; lane++) {
                        const int ci = g * 4 + lane;
                        if (ci < ic) {
                            const int8_t v = qrow[(size_t)ci * 9 + tap];
                            word |= (uint32_t)(uint8_t)v << (lane * 8);
                        }
                    }
                    words[((size_t)tap * q.c4 + g) * c.oc_pad + o] = word;
                }
            }
            uint32_t* md = meta.data() + (size_t)o * 4;
            i8_float_word(md + 0, wscale);
            i8_float_word(md + 1, bias ? (*bias)[(size_t)o] : 0.0f);
            md[2] = (uint32_t)wsum;
            md[3] = 0u;
        }
        stage_push(words.data(), (VkDeviceSize)words.size() * 4, c.weights);
        stage_push(meta.data(), (VkDeviceSize)meta.size() * 4, c.meta);
    }
}

void VkBackend::ensure_quantized(int qidx) {
    if (qidx < 0 || (size_t)qidx >= i8q_.size()) fail("vulkan i8: invalid activation quant index");
    I8Quant& q = i8q_[(size_t)qidx];
    if (q.emitted) return;
    q.emitted = true;
    Model& m = *model_;
    VkBuffer src = tensor_buf_[(size_t)q.tid];
    int64_t soff = 0;
    resolve_view(q.tid, src, soff);
    const std::string label = "i8:" + m.g.descs[(size_t)q.tid].str();

    {
        Cmd& c = new_cmd(S_QUANT_RANGE, "i8.range " + label);
        c.gx = (uint32_t)q.blocks;
        c.push[0] = (int)q.elems;
        c.push[1] = (int)soff;
        write_ds(c.ds, {src, q.partial}, 1);
    }
    {
        Cmd& c = new_cmd(S_QUANT_FINALIZE, "i8.finalize " + label);
        c.gx = 1;
        c.push[0] = q.blocks;
        write_ds(c.ds, {q.partial, q.params}, 1);
    }
    {
        Cmd& c = new_cmd(S_QUANT_PACK, "i8.pack " + label);
        const int words = q.h * q.w * q.c4;
        c.gx = (uint32_t)((words + 255) / 256);
        c.push[0] = q.h;
        c.push[1] = q.w;
        c.push[2] = q.c;
        c.push[3] = q.c4;
        c.push[4] = (int)soff;
        c.push[5] = words;
        write_ds(c.ds, {src, q.params, q.qact}, 2);
    }
}

void VkBackend::lower_conv_i8(const Node& nd, int ni) {
    const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
    const ConvAttrs a = nd.conv;
    const I8Conv& iq = i8c_[(size_t)ni];
    const I8Quant& q = i8q_[(size_t)iq.qidx];
    const int M = od.h * od.w;
    const auto add_it = fused_add_.find(ni);
    const bool fuse_add = add_it != fused_add_.end();
    const WriteTarget wt = fuse_add ? WriteTarget{add_it->second.target, 0}
                                    : conv_write_target(*model_, nd, hints_);
    VkBuffer ybuf = tensor_buf_[(size_t)wt.tid];
    VkBuffer rbuf = dummy_;
    int64_t roff = 0;
    if (fuse_add) {
        rbuf = tensor_buf_[(size_t)add_it->second.residual];
        resolve_view(add_it->second.residual, rbuf, roff);
    }
    ensure_quantized(iq.qidx);

    const int tilesX = (M + 63) / 64;
    const int tilesY = (od.c + 63) / 64;
    const bool fast_dot = probe_.i8 && probe_.dot && probe_.dot_accel_i8 &&
                          getenv("YOLO_VK_I8_SLOW") == nullptr;
    Cmd& c = new_cmd(fast_dot ? S_CONV_I8 : S_CONV_I8_SLOW, nd.name);
    c.gx = (uint32_t)std::min<long long>((long long)tilesX * tilesY, 65535);
    c.push[0] = in.h;
    c.push[1] = in.w;
    c.push[2] = od.h;
    c.push[3] = od.w;
    c.push[4] = od.c;
    c.push[5] = in.c;
    c.push[6] = q.c4;
    c.push[7] = tilesX;
    c.push[8] = tilesY;
    c.push[9] = M;
    c.push[10] = a.act;
    c.push[11] = (int)wt.elem_off;
    c.push[12] = a.sh;
    c.push[13] = a.sw;
    c.push[14] = a.ph;
    c.push[15] = a.pw;
    c.push[16] = fuse_add ? (int)roff : -1;
    c.push[17] = iq.oc_pad;
    write_ds(c.ds, {q.qact, iq.weights, ybuf, iq.meta, q.params, rbuf}, 2);
}

}  // namespace yolo
