// vulkan_wino.cpp - Winograd F(4,3)/F(2,3) planning and host weight transform.
//
// Shapes: 3x3 stride-1 dilation-1 pad-1 groups-1 convolution with fp16 storage and fp32
// accumulation. The transformed planes are stored as fp32:
//   V[p][ic][tile]  (input transform),  U[p][ic][oc] (transformed weights),
//   M[p][oc][tile]  (GEMM output); P = 36 for F(4,3), P = 16 for F(2,3).
// The default policy uses the better-conditioned F(2,3) for small feature maps
// (F(4,3) tile count <= 100, i.e. 20x20 and 40x40 at 640) and F(4,3) for larger
// feature maps where its lower arithmetic cost matters. Override with
// YOLO_VK_WINO=off|43|23 or YOLO_VK_WINO_F23_MAX_T=<t43 threshold, -1 disables>.
// F(4,3) weight transform follows ncnn:
//   Copyright 2022 Tencent
//   SPDX-License-Identifier: BSD-3-Clause
#include "backends/vulkan/vulkan_backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace yolo {

namespace {
// G (6x3) from the standard F(4,3) transform pair (points 0, +-1, +-2, +-1/2, infinity).
// The host weight transform is evaluated in double and rounded once to fp32; the extra
// precision removes a class-logit near-tie that made AMD pick an adjacent NMS anchor.
}

void VkBackend::build_wino_plan(Model& m) {
    wino_info_.assign(m.g.nodes.size(), WinoInfo{});
    wino_w_.clear();
    wino_v_ = VK_NULL_HANDLE;
    wino_m_ = VK_NULL_HANDLE;

    const char* env = getenv("YOLO_VK_WINO");
    wino_mode_ = 1;
    if (env && *env) {
        const std::string v(env);
        if (v == "0" || v == "off") wino_mode_ = 0;
        else if (v == "1" || v == "43") wino_mode_ = 2;
        else if (v == "23") wino_mode_ = 3;
    }
    if (!wino_mode_ || !fp16_) return;

    std::vector<int> producer(m.tensors.size(), -1);
    for (size_t i = 0; i < m.g.nodes.size(); i++)
        for (int t : m.g.nodes[i].out)
            if (t >= 0 && t < (int)producer.size()) producer[(size_t)t] = (int)i;

    int f23_max_t = 100;
    if (const char* e = getenv("YOLO_VK_WINO_F23_MAX_T")) f23_max_t = std::atoi(e);

    size_t max_v = 0, max_m = 0;
    int selected = 0;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        if (ni < i8c_.size() && i8c_[ni].on) continue;
        const Node& nd = m.g.nodes[ni];
        if (nd.op != Op::Conv || nd.in.size() < 3 || nd.out.empty()) continue;
        const ConvAttrs a = nd.conv;
        if (a.groups != 1 || a.kh != 3 || a.kw != 3 || a.sh != 1 || a.sw != 1 || a.dh != 1 || a.dw != 1 ||
            a.ph != 1 || a.pw != 1)
            continue;
        const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
        if (in.n != 1 || od.n != 1) continue;
        if (ni < f16_acc_node_.size() && f16_acc_node_[ni]) continue;  // legacy packed-fp16 mode keeps its path
        // A Concat / virtual-2x-Upsample input is read through the arena's per-channel offset table;
        // Winograd needs one contiguous [C][H][W] view, so those nodes keep the existing path.
        const int pn = nd.in[0] >= 0 && nd.in[0] < (int)producer.size() ? producer[(size_t)nd.in[0]] : -1;
        if (pn >= 0 && (m.g.nodes[(size_t)pn].op == Op::Concat || m.g.nodes[(size_t)pn].op == Op::Upsample))
            continue;

        // Keep the eligibility decision in F(4,3) tile units so switching a node to
        // F(2,3) does not change which layers participate in Winograd.
        const int t43 = ((od.w + 3) / 4) * ((od.h + 3) / 4);
        if (wino_mode_ == 1) {
            if (in.c < wino_min_ic_ || od.c < wino_min_oc_ || t43 < wino_min_t_) continue;
        } else {
            if (in.c < 8 || od.c < 8 || t43 < 4) continue;
        }

        WinoInfo wi;
        wi.ic = in.c;
        wi.oc = od.c;
        wi.f23 = (wino_mode_ == 3) ||
                 (wino_mode_ == 1 && f23_max_t >= 0 && t43 <= f23_max_t);
        if (wi.f23) {
            wi.tx = (od.w + 1) / 2;
            wi.t = wi.tx * ((od.h + 1) / 2);
            wi.p = 16;
        } else {
            wi.tx = (od.w + 3) / 4;
            wi.t = wi.tx * ((od.h + 3) / 4);
            wi.p = 36;
        }
        // Cooperative-matrix GEMM needs fp16 operands and K/N multiples of the fragment sizes.
        // T is padded to 16 so every fragment is in-bounds; padded outputs are never read.
        wi.cm = !wi.f23 && cm_wino_ && (in.c % 16 == 0) && (od.c % 16 == 0);
        wi.tp = wi.cm ? ((wi.t + 15) / 16) * 16 : wi.t;
        wino_info_[ni] = wi;
        max_v = std::max(max_v, (size_t)wi.p * (size_t)in.c * (size_t)wi.tp * (wi.cm ? 2 : 4));
        max_m = std::max(max_m, (size_t)wi.p * (size_t)od.c * (size_t)wi.tp * 4);
        selected++;
    }
    if (!selected) return;
    wino_v_ = make_buffer(std::max<VkDeviceSize>(max_v, 16));
    wino_m_ = make_buffer(std::max<VkDeviceSize>(max_m, 16));
    if (getenv("YOLO_INFO"))
        fprintf(stderr, "vk: winograd on %d conv nodes, scratch V %.2f MB + M %.2f MB\n", selected,
                (double)max_v / 1048576.0, (double)max_m / 1048576.0);
}

void VkBackend::upload_wino_weight(const Node& nd, int ni) {
    Model& m = *model_;
    const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
    const int ic = in.c, oc = od.c;
    const WinoInfo& wi = wino_info_[ni];
    const std::vector<float>& w = m.tensors[(size_t)nd.in[1]].host;  // [OC][IC][3][3]
    std::vector<float> uf((size_t)wi.p * (size_t)ic * (size_t)oc, 0.0f);
    constexpr double sq2d = 1.4142135623730950488;
    for (int o = 0; o < oc; o++) {
        for (int i = 0; i < ic; i++) {
            const float* g = &w[((size_t)o * ic + i) * 9];
            if (wi.f23) {
                double t[4][3];
                for (int c = 0; c < 3; c++) {
                    const double g0 = g[c], g1 = g[3 + c], g2 = g[6 + c];
                    t[0][c] = g0;
                    t[1][c] = 0.5 * (g0 + g1 + g2);
                    t[2][c] = 0.5 * (g0 - g1 + g2);
                    t[3][c] = g2;
                }
                for (int r = 0; r < 4; r++) {
                    const double t0 = t[r][0], t1 = t[r][1], t2 = t[r][2];
                    const double u[4] = {t0, 0.5 * (t0 + t1 + t2), 0.5 * (t0 - t1 + t2), t2};
                    for (int c = 0; c < 4; c++)
                        uf[((size_t)(r * 4 + c) * ic + i) * oc + o] = (float)u[c];
                }
            } else {
                double t[6][3];
                for (int c = 0; c < 3; c++) {
                    const double g0 = g[c], g1 = g[3 + c], g2 = g[6 + c];
                    t[0][c] = g0;
                    t[1][c] = (-2.0 / 3.0) * g0 + (-sq2d / 3.0) * g1 + (-1.0 / 3.0) * g2;
                    t[2][c] = (-2.0 / 3.0) * g0 + (sq2d / 3.0) * g1 + (-1.0 / 3.0) * g2;
                    t[3][c] = (1.0 / 6.0) * g0 + (sq2d / 6.0) * g1 + (1.0 / 3.0) * g2;
                    t[4][c] = (1.0 / 6.0) * g0 + (-sq2d / 6.0) * g1 + (1.0 / 3.0) * g2;
                    t[5][c] = g2;
                }
                for (int r = 0; r < 6; r++) {
                    const double t0 = t[r][0], t1 = t[r][1], t2 = t[r][2];
                    double u[6];
                    u[0] = t0;
                    u[1] = (-2.0 / 3.0) * t0 + (-sq2d / 3.0) * t1 + (-1.0 / 3.0) * t2;
                    u[2] = (-2.0 / 3.0) * t0 + (sq2d / 3.0) * t1 + (-1.0 / 3.0) * t2;
                    u[3] = (1.0 / 6.0) * t0 + (sq2d / 6.0) * t1 + (1.0 / 3.0) * t2;
                    u[4] = (1.0 / 6.0) * t0 + (-sq2d / 6.0) * t1 + (1.0 / 3.0) * t2;
                    u[5] = t2;
                    for (int c = 0; c < 6; c++)
                        uf[((size_t)(r * 6 + c) * ic + i) * oc + o] = (float)u[c];
                }
            }
        }
    }
    if (wi.cm) {
        std::vector<uint16_t> h16(uf.size());
        for (size_t k = 0; k < uf.size(); k++) h16[k] = f2h(uf[k]);
        stage_push(h16.data(), (VkDeviceSize)h16.size() * 2, wino_w_[(int)ni]);
    } else {
        stage_push(uf.data(), (VkDeviceSize)uf.size() * 4, wino_w_[(int)ni]);
    }
}

}  // namespace yolo
