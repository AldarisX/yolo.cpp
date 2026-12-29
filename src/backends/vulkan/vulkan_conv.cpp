// vulkan_conv.cpp - convolution weight packing/upload and lowering (SIMT/CM/patch/depthwise).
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

void VkBackend::lower_conv(const Node& nd, int ni) {
    if (ni >= 0 && (size_t)ni < i8c_.size() && i8c_[(size_t)ni].on) {
        lower_conv_i8(nd, ni);
        return;
    }
    const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
    const ConvAttrs a = nd.conv;
    const int M = od.h * od.w;
    const int groups = a.groups;
    const int ocg = od.c / groups, icg = in.c / groups;
    const int oc_pad = (ocg + 3) & ~3;  // weight row stride, see prepare()
    const int K = icg * a.kh * a.kw;
    const bool f16_acc = f16_acc_supported_ && ni >= 0 && (size_t)ni < f16_acc_node_.size() &&
                         f16_acc_node_[(size_t)ni] != 0;
    const bool cm_node = cm_conv_ && f16_acc;  // CM (fp16 accumulate) only where policy allows it
    const auto add_it = fused_add_.find(ni);
    const bool fuse_add = add_it != fused_add_.end() && !cm_node;
    const WriteTarget wt = fuse_add ? WriteTarget{add_it->second.target, 0} : conv_write_target(*model_, nd, hints_);
    const int ybase = (int)wt.elem_off;
    VkBuffer ybuf = tensor_buf_[(size_t)wt.tid];
    VkBuffer rbuf = dummy_;
    int64_t rview = 0;
    if (fuse_add) {
        rbuf = tensor_buf_[(size_t)add_it->second.residual];
        resolve_view(add_it->second.residual, rbuf, rview);
    }

    if (groups == in.c && groups == od.c) {  // depthwise
        VkBuffer xbuf = tensor_buf_[(size_t)nd.in[0]];
        int64_t xoff = 0;
        resolve_view(nd.in[0], xbuf, xoff);
        const long long total = (long long)od.c * M;
        const bool vec4 = dw_vec4_ && (total % 4 == 0) && (od.w % 4 == 0);
        const bool k3s1 = vec4 && dw_k3s1_ && a.kh == 3 && a.kw == 3 && a.sh == 1 && a.sw == 1 &&
                          a.ph == 1 && a.pw == 1 && od.h == in.h && od.w == in.w;
        Cmd& c = new_cmd(k3s1 ? S_CONV_DW_K3S1 : (vec4 ? S_CONV_DW_VEC4 : S_CONV_DW), nd.name);
        c.gx = (uint32_t)std::min<long long>(((vec4 ? total / 4 : total) + 255) / 256, 65535);
        if (k3s1) {
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.h;
            c.push[3] = od.w;
            c.push[4] = od.c;
            c.push[5] = (int)xoff;
            c.push[6] = 0;
            c.push[7] = ybase;
            c.push[8] = 0;
            c.push[9] = a.act;
            c.push[10] = (int)std::min<long long>(total, INT32_MAX);
        } else {
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.h;
            c.push[3] = od.w;
            c.push[4] = od.c;
            c.push[5] = a.kh;
            c.push[6] = a.kw;
            c.push[7] = a.sh;
            c.push[8] = a.sw;
            c.push[9] = a.ph;
            c.push[10] = a.pw;
            c.push[11] = a.act;
            c.push[12] = (int)xoff;
            c.push[13] = 0;
            c.push[14] = ybase;
            c.push[15] = 0;
            c.push[16] = (int)std::min<long long>(total, INT32_MAX);
        }
        write_ds(c.ds, {xbuf, tensor_buf_[(size_t)nd.in[1]], tensor_buf_[(size_t)nd.in[2]], ybuf});
        return;
    }


    // KHR CM schedule table. Explicit YOLO_VK_CM_TILE overrides it for experiments.
    ShId node_cm_sh = cm_sh_;
    int node_cm_oc = cm_tile_oc_, node_cm_pq = cm_tile_pq_;
    if (cm_node && cm_auto_tile_) {
        const uint32_t shared_limit = probe_.props.limits.maxComputeSharedMemorySize;
        auto cm_bytes = [](int oc, int pq) {
            return (uint32_t)(oc * 24 * 2 + 16 * (pq + 8) * 2 + oc * (pq + 8) * 2 + 2 * pq * sizeof(int));
        };
        auto fits = [&](int oc, int pq) { return cm_bytes(oc, pq) <= shared_limit; };
        auto tile_count = [&](int oc, int pq) {
            return (int64_t)((ocg + oc - 1) / oc) * ((M + pq - 1) / pq);
        };
        const uint32_t units = probe_.compute_units
                                   ? probe_.compute_units
                                   : (probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 16u : 2u);
        const bool tiny_spatial = M <= 512;
        if (ocg <= 32 && fits(32, 256)) {
            node_cm_sh = S_CONV_CM_32X256; node_cm_oc = 32; node_cm_pq = 256;
        } else if (ocg <= 64 && fits(64, 128)) {
            node_cm_sh = S_CONV_CM; node_cm_oc = 64; node_cm_pq = 128;
        } else if (ocg >= 128 && tiny_spatial && fits(256, 128)) {
            node_cm_sh = S_CONV_CM_256X128; node_cm_oc = 256; node_cm_pq = 128;
        } else if (ocg > 64 && tile_count(128, 128) >= units && fits(128, 128)) {
            node_cm_sh = S_CONV_CM_128X128; node_cm_oc = 128; node_cm_pq = 128;
        } else if (fits(64, 128)) {
            node_cm_sh = S_CONV_CM; node_cm_oc = 64; node_cm_pq = 128;
        }
    }
    VkBuffer xbuf = tensor_buf_[(size_t)nd.in[0]];
    int64_t xview = 0;
    const bool cat_in = cat_base_.count(nd.in[0]) != 0;
    if (cat_in) {
        xbuf = arena_;  // every input plane is somewhere in the arena, see build_concat_alias
    } else {
        resolve_view(nd.in[0], xbuf, xview);  // channel-slice view: read the source buffer at an offset
    }
    const bool is1x1 = !cat_in && a.kh == 1 && a.kw == 1 && a.sh == 1 && a.sw == 1 &&
                     a.ph == 0 && a.pw == 0 && (M % 4 == 0);

    // Winograd F(4,3)/F(2,3): input transform, pointwise GEMM, inverse transform + epilogue.
    // Only for fp16 storage with fp32 accumulation; cat alias inputs and legacy packed-fp16
    // accumulation keep the existing paths.
    if (ni >= 0 && (size_t)ni < wino_info_.size() && wino_info_[ni].t > 0 && !cat_in && !f16_acc && !cm_node) {
        const WinoInfo& wi = wino_info_[ni];
        const int T = wi.t, TX = wi.tx;
        const int TP = wi.cm ? wi.tp : T;
        const int BN = wi.oc <= 32 ? 32 : 64;
        {
            Cmd& c = new_cmd(wi.cm ? S_CONV_WINO_IN16
                                   : (wi.f23 ? S_CONV_WINO_IN23 : S_CONV_WINO_IN),
                             nd.name + ".wino_in");
            c.gx = (uint32_t)(((int64_t)in.c * T + 63) / 64);
            c.gy = 1;
            c.push[0] = T;
            c.push[1] = in.h;
            c.push[2] = in.w;
            c.push[3] = TX;
            c.push[4] = in.c;
            c.push[5] = (int)xview;
            c.push[6] = in.h * in.w;
            c.push[7] = TP;
            write_ds(c.ds, {xbuf, wino_v_}, 1);
        }
        if (wi.cm) {
            const int cm = wino_cm16_ ? 16 : 8;
            Cmd& c = new_cmd(wino_cm16_ ? S_CONV_WINO_GEMM_CM16 : S_CONV_WINO_GEMM_CM8,
                             nd.name + ".wino_cm");
            c.gx = (uint32_t)(TP / cm);
            c.gy = (uint32_t)(wi.oc / cm);
            c.gz = (uint32_t)wi.p;
            c.push[0] = in.c;
            c.push[1] = wi.oc;
            c.push[2] = TP;
            write_ds(c.ds, {wino_v_, wino_w_[ni], wino_m_}, 2);
        } else {
            const bool small_m = T <= 32;
            const ShId gsh = small_m ? (wi.oc <= 32 ? S_CONV_WINO_GEMM_M32_N32 : S_CONV_WINO_GEMM_M32_N64)
                                     : (wi.oc <= 32 ? S_CONV_WINO_GEMM32 : S_CONV_WINO_GEMM64);
            Cmd& c = new_cmd(gsh, nd.name + ".wino_gemm");
            const int BM = small_m ? 32 : 64;
            c.gx = (uint32_t)((T + BM - 1) / BM);
            c.gy = (uint32_t)((wi.oc + BN - 1) / BN);
            c.gz = (uint32_t)wi.p;
            c.push[0] = T;
            c.push[1] = in.c;
            c.push[2] = wi.oc;
            write_ds(c.ds, {wino_v_, wino_w_[ni], wino_m_}, 2);
        }
        {
            Cmd& c = new_cmd(wi.f23 ? S_CONV_WINO_OUT23 : S_CONV_WINO_OUT, nd.name + ".wino_out");
            c.gx = (uint32_t)(((int64_t)wi.oc * T + 63) / 64);
            c.gy = 1;
            c.push[0] = od.h;
            c.push[1] = od.w;
            c.push[2] = wi.oc;
            c.push[3] = T;
            c.push[4] = TX;
            c.push[5] = a.act;
            c.push[6] = ybase;
            c.push[7] = 0;
            c.push[8] = fuse_add ? (int)rview : -1;
            c.push[9] = TP;
            write_ds(c.ds, {wino_m_, tensor_buf_[(size_t)nd.in[2]], rbuf, ybuf}, 3);
        }
        return;
    }

    // 3x3 FP16: reuse a shared input halo across all taps for stride1/stride2.
    const bool patch_s2 = a.sh == 2 && a.sw == 2;
    const bool patch_ok = conv_patch_ && !cm_node && !cat_in && fp16_ && groups == 1 &&
                          !is1x1 && a.kh == 3 && a.kw == 3 && (patch_s2 || (a.sh == 1 && a.sw == 1)) &&
                          (!patch_s2 || conv_patch_s2_) &&
                          a.ph == 1 && a.pw == 1 && a.dh == 1 && a.dw == 1 &&
                          in.c >= 64 && ocg >= 64 && (od.w % 4 == 0);
    if (patch_ok) {
        const bool t128 = conv_patch_threads_ == 128;
        const bool vec_store = conv_vec_store_ && (ybase % 4 == 0);
        const int chb = conv_patch_chb_ ? conv_patch_chb_
                            : (probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 4 : 16);
        ShId ps;
        if (patch_s2) {
            ps = chb == 4 ? (t128 ? (vec_store ? (f16_acc ? S_CONV_PATCH_S2_C4_T128_VEC : S_CONV_PATCH_S2_C4_T128_VEC_F16) : (f16_acc ? S_CONV_PATCH_S2_C4_T128 : S_CONV_PATCH_S2_C4_T128_F16)) : (vec_store ? (f16_acc ? S_CONV_PATCH_S2_C4_T256_VEC : S_CONV_PATCH_S2_C4_T256_VEC_F16) : (f16_acc ? S_CONV_PATCH_S2_C4_T256 : S_CONV_PATCH_S2_C4_T256_F16))) : (t128 ? (vec_store ? (f16_acc ? S_CONV_PATCH_S2_C16_T128_VEC : S_CONV_PATCH_S2_C16_T128_VEC_F16) : (f16_acc ? S_CONV_PATCH_S2_C16_T128 : S_CONV_PATCH_S2_C16_T128_F16)) : (vec_store ? (f16_acc ? S_CONV_PATCH_S2_C16_T256_VEC : S_CONV_PATCH_S2_C16_T256_VEC_F16) : (f16_acc ? S_CONV_PATCH_S2_C16_T256 : S_CONV_PATCH_S2_C16_T256_F16)));
        } else {
            ps = chb == 4 ? (t128 ? (vec_store ? (f16_acc ? S_CONV_PATCH_C4_T128_VEC : S_CONV_PATCH_C4_T128_VEC_F16) : (f16_acc ? S_CONV_PATCH_C4_T128 : S_CONV_PATCH_C4_T128_F16)) : (vec_store ? (f16_acc ? S_CONV_PATCH_C4_T256_VEC : S_CONV_PATCH_C4_T256_VEC_F16) : (f16_acc ? S_CONV_PATCH_C4_T256 : S_CONV_PATCH_C4_T256_F16))) : (t128 ? (vec_store ? (f16_acc ? S_CONV_PATCH_C16_T128_VEC : S_CONV_PATCH_C16_T128_VEC_F16) : (f16_acc ? S_CONV_PATCH_C16_T128 : S_CONV_PATCH_C16_T128_F16)) : (vec_store ? (f16_acc ? S_CONV_PATCH_C16_T256_VEC : S_CONV_PATCH_C16_T256_VEC_F16) : (f16_acc ? S_CONV_PATCH_C16_T256 : S_CONV_PATCH_C16_T256_F16)));
        }
        const int patch_tx = (od.w + 7) / 8;
        const int patch_ty = (od.h + 7) / 8;
        const int patch_nt = (ocg + 63) / 64;
        const long long patch_tiles = (long long)patch_tx * patch_ty * patch_nt;
        Cmd& c = new_cmd(ps, nd.name);
        c.gx = (uint32_t)std::min<long long>(patch_tiles, 65535);
        c.push[0] = in.h;
        c.push[1] = in.w;
        c.push[2] = od.w;
        c.push[3] = ocg;
        c.push[4] = K;
        c.push[5] = patch_tx;
        c.push[6] = patch_ty;
        c.push[7] = M;
        c.push[8] = a.act;
        c.push[9] = (int)xview;
        c.push[10] = 0;
        c.push[11] = ybase;
        c.push[12] = 0;
        c.push[13] = patch_nt;
        c.push[14] = a.sh;
        c.push[15] = a.sw;
        c.push[16] = a.ph;
        c.push[17] = a.pw;
        c.push[18] = fuse_add ? (int)rview : -1;
        c.push[19] = oc_pad;
        write_ds(c.ds, {xbuf, wt_[(int)ni], kof_[(int)ni], tensor_buf_[(size_t)nd.in[2]], ybuf, rbuf}, 4);
        return;
    }

    // SIMT OC x NPQ schedule table. It currently targets 3x3 convolutions; 1x1 keeps
    // the dedicated direct-A path, which has a different staging optimum.
    int simt_tile_m = 64, simt_tile_n = 64;
    ShId node_sched_sh = S_COUNT;
    {
        const char* sched = getenv("YOLO_VK_SIMT_TILE");
        std::string v = sched ? sched : "auto";
        const auto node_tile = simt_node_tiles_.find(nd.name);
        if (node_tile != simt_node_tiles_.end()) v = node_tile->second;
        const bool eligible = !cm_node && !is1x1 && a.kh == 3 && a.kw == 3 &&
                              (!fp16_ || f16_acc);
        auto select_table = [&]() {
            const bool use_128 = ocg > 64 && (int64_t)((ocg + 127) / 128) * ((M + 127) / 128) >= 4;
            simt_tile_m = 128;
            if (fp16_ && ocg >= 128 && M <= 512) {
                simt_tile_n = 256;
                node_sched_sh = S_CONV_SIMT_256X128_F16ACC;
            } else if (ocg <= 32) {
                simt_tile_m = 256; simt_tile_n = 32;
                node_sched_sh = fp16_ ? S_CONV_SIMT_32X256_F16ACC : S_CONV_SIMT_32X256_F32;
            } else if (ocg <= 64 || !use_128) {
                simt_tile_n = 64;
                node_sched_sh = fp16_ ? S_CONV_SIMT_64X128_F16ACC : S_CONV_SIMT_64X128_F32;
            } else {
                simt_tile_n = 128;
                node_sched_sh = fp16_ ? S_CONV_SIMT_128X128_F16ACC : S_CONV_SIMT_128X128_F32;
            }
        };
        (void)select_table;  // auto keeps 64x64; see the measurement note below
        if (eligible && v == "auto") {
            // Measured shape rule: the YOLOv8 detection-head 80x80 3x3 conv is slower with
            // 64x64 on the 2-CU AMD integrated path, but faster with a 128x128 output tile.
            const bool amd_igpu_head = fp16_ && probe_.props.vendorID == 0x1002 &&
                                       probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
                                       ocg == 80 && K == 720 && M == 6400;
            if (amd_igpu_head) {
                simt_tile_m = 128; simt_tile_n = 128;
                node_sched_sh = S_CONV_SIMT_128X128_F16ACC;
            }
            // Everything else keeps the plain 64x64 tile. The shape table above was tuned on
            // a discrete NVIDIA part, and on the hardware we can measure now it never wins:
            // RX 6800 XT fp16 auto vs 64x64 = yolo11n 3.16 -> 2.93, yolov8n 3.02 -> 2.90,
            // yolo26n 3.63 -> 3.01, yolo11s 4.94 -> 4.82, yolo11m 9.80 -> 9.79; Arc A380
            // 10.13 -> 9.82 / 19.72 -> 19.40 / 11.27 -> 10.33, with 128x128 at 22.2 ms.
            // YOLO_VK_SIMT_TILE still forces any table entry for experiments.
        } else if (eligible && v == "32x256") {
            simt_tile_m = 256; simt_tile_n = 32;
            node_sched_sh = fp16_ ? S_CONV_SIMT_32X256_F16ACC : S_CONV_SIMT_32X256_F32;
        } else if (eligible && v == "64x128") {
            simt_tile_m = 128; simt_tile_n = 64;
            node_sched_sh = fp16_ ? S_CONV_SIMT_64X128_F16ACC : S_CONV_SIMT_64X128_F32;
        } else if (eligible && v == "128x128") {
            simt_tile_m = 128; simt_tile_n = 128;
            node_sched_sh = fp16_ ? S_CONV_SIMT_128X128_F16ACC : S_CONV_SIMT_128X128_F32;
        } else if (eligible && v == "256x128" && fp16_) {
            simt_tile_m = 128; simt_tile_n = 256;
            node_sched_sh = S_CONV_SIMT_256X128_F16ACC;
        }
    }
    const bool use_sched = node_sched_sh != S_COUNT;
    const int tile = cm_node ? node_cm_pq : simt_tile_m;
    const int tilesX = (M + tile - 1) / tile;
    const bool use_n32 = !cm_node && !use_sched && narrow_conv_ && ocg <= narrow_max_oc_;
    if (!use_sched) simt_tile_n = use_n32 ? 32 : 64;
    const int tilesY = cm_node ? (ocg + node_cm_oc - 1) / node_cm_oc
                                 : (ocg + simt_tile_n - 1) / simt_tile_n;
    const long long tiles = (long long)tilesX * tilesY;

    for (int g = 0; g < groups; g++) {
        // Attribution experiments (YOLO_VK_EXP=1: A staging, =2: B staging replaced by a
        // constant). Results are wrong by construction; only the timing matters.
        static const int exp = [] {
            const char* v = getenv("YOLO_VK_EXP");
            return (v && *v) ? std::atoi(v) : 0;
        }();
        const bool direct_a = conv_direct_1x1_ && is1x1;
        ShId simt;
        if (use_n32) {
            simt = (conv_threads_ == 64 || conv_threads_ == -1)
                       ? (direct_a ? (fp16_ ? (f16_acc ? S_CONV_SIMT_T64_1X1_F16ACC : S_CONV_SIMT_T64_1X1_F16)
                                           : S_CONV_SIMT_T64_1X1_F32)
                                   : (fp16_ ? (f16_acc ? S_CONV_SIMT_N32_T64_F16ACC : S_CONV_SIMT_N32_T64_F16)
                                            : S_CONV_SIMT_N32_T64_F32))
                       : (conv_bk32_
                              ? (fp16_ ? (f16_acc ? S_CONV_SIMT_N32_BK32_F16ACC : S_CONV_SIMT_N32_BK32_F16)
                                       : S_CONV_SIMT_N32_BK32_F32)
                              : (fp16_ ? (f16_acc ? S_CONV_SIMT_N32_F16ACC : S_CONV_SIMT_N32_F16)
                                       : S_CONV_SIMT_N32_F32));
        } else if (conv_threads_ == 128 || conv_threads_ == -1) {
            simt = direct_a ? (fp16_ ? (f16_acc ? S_CONV_SIMT_T128_1X1_F16ACC : S_CONV_SIMT_T128_1X1_F16)
                                     : S_CONV_SIMT_T128_1X1_F32)
                            : (fp16_ ? (f16_acc ? (conv_bk32_ ? S_CONV_SIMT_T128_BK32_F16ACC : S_CONV_SIMT_T128_F16ACC)
                                               : S_CONV_SIMT_T128_F16)
                                      : S_CONV_SIMT_T128_F32);
        } else {
            simt = direct_a ? (fp16_ ? (f16_acc ? S_CONV_SIMT_T256_1X1_F16ACC : S_CONV_SIMT_T256_1X1_F16)
                                     : S_CONV_SIMT_T256_1X1_F32)
                            : (conv_bk32_
                                  ? (fp16_ ? (f16_acc ? S_CONV_SIMT_BK32_F16ACC : S_CONV_SIMT_BK32_F16)
                                           : S_CONV_SIMT_BK32_F32)
                                  : (f16_acc ? S_CONV_SIMT_F16ACC
                                             : (f32_shared_ ? S_CONV_SIMT_F32SHARED : S_CONV_SIMT)));
        }
        if (conv_vec_store_ && !use_sched && (M % 4 == 0) && (ybase % 4 == 0)) {
            if (direct_a) {
                if (use_n32 || conv_threads_ == 64)
                    simt = fp16_ ? (f16_acc ? S_CONV_SIMT_VEC_T64_1X1_F16ACC : S_CONV_SIMT_VEC_T64_1X1_F16)
                                 : S_CONV_SIMT_VEC_T64_1X1_F32;
                else if (conv_threads_ == 128 || conv_threads_ == -1)
                    simt = fp16_ ? (f16_acc ? S_CONV_SIMT_VEC_T128_1X1_F16ACC : S_CONV_SIMT_VEC_T128_1X1_F16)
                                 : S_CONV_SIMT_VEC_T128_1X1_F32;
                else
                    simt = fp16_ ? (f16_acc ? S_CONV_SIMT_VEC_T256_1X1_F16ACC : S_CONV_SIMT_VEC_T256_1X1_F16)
                                 : S_CONV_SIMT_VEC_T256_1X1_F32;
            } else if (!use_n32) {
                if (conv_threads_ == 128 || conv_threads_ == -1)
                    simt = fp16_ ? (f16_acc ? S_CONV_SIMT_VEC_T128_F16ACC : S_CONV_SIMT_VEC_T128_F16)
                                 : S_CONV_SIMT_VEC_T128_F32;
                else
                    simt = fp16_ ? (f16_acc ? S_CONV_SIMT_VEC_T256_F16ACC : S_CONV_SIMT_VEC_T256_F16)
                                 : S_CONV_SIMT_VEC_T256_F32;
            }
        }
        if (!fp16_ && exp == 1) simt = S_CONV_SIMT_NOGATHER;
        if (!fp16_ && exp == 2) simt = S_CONV_SIMT_NOBSTAGE;
        Cmd& c = new_cmd(cm_node ? node_cm_sh : (use_sched ? node_sched_sh : simt), nd.name);
        if (cm_node) {
            c.gx = (uint32_t)std::min<long long>((long long)tilesX, 65535);
            c.gy = (uint32_t)std::min<long long>((long long)tilesY, 65535);
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.w;
            c.push[3] = ocg;
            c.push[4] = K;
            c.push[5] = M;
            c.push[6] = a.act;
            c.push[7] = (int)(xview + g * icg * in.h * in.w);
            c.push[8] = g * K * oc_pad;
            c.push[9] = ybase + g * ocg * M;
            c.push[10] = g * ocg;
            c.push[11] = a.sh;
            c.push[12] = a.sw;
            c.push[13] = a.ph;
            c.push[14] = a.pw;
        } else {
            c.gx = (uint32_t)std::min<long long>(tiles, 65535);
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.w;
            c.push[3] = ocg;
            c.push[4] = K;
            c.push[5] = tilesX;
            c.push[6] = tilesY;
            c.push[7] = M;
            c.push[8] = a.act;
            c.push[9] = (int)(xview + g * icg * in.h * in.w);
            c.push[10] = g * K * oc_pad;
            c.push[11] = ybase + g * ocg * M;
            c.push[12] = g * ocg;
            c.push[13] = (int)nsub_;
            c.push[14] = a.sh;
            c.push[15] = a.sw;
            c.push[16] = a.ph;
            c.push[17] = a.pw;
        }
        c.push[18] = fuse_add ? (int)rview : -1;
        c.push[19] = oc_pad;
        write_ds(c.ds, {xbuf, wt_[(int)ni], kof_[(int)ni], tensor_buf_[(size_t)nd.in[2]], ybuf, rbuf}, 4);
        if (cat_in) {
            // the descriptor binds the arena, but the frame's dependency tracking has to know
            // which tensors are really read - otherwise the barrier before this dispatch is lost
            c.reads.clear();
            for (int t : cat_src_[nd.in[0]]) c.reads.push_back(tensor_buf_[(size_t)t]);
            c.reads.push_back(wt_[(int)ni]);
            c.reads.push_back(kof_[(int)ni]);
            c.reads.push_back(tensor_buf_[(size_t)nd.in[2]]);
            if (fuse_add) c.reads.push_back(rbuf);
            c.writes = {ybuf};
        }
    }

}

void VkBackend::upload_weights() {
    Model& m = *model_;
    stage_begin();
    std::vector<uint16_t> h16;
    for (size_t i = 0; i < m.tensors.size(); i++) {
        const Tensor& t = m.tensors[i];
        if (t.kind != TensorKind::Weight && t.kind != TensorKind::Bias) continue;
        const size_t n = (size_t)t.desc.elems();
        if (fp16_) {
            h16.resize(n);
            floats_to_half(t.host.data(), h16.data(), n);
            stage_push(h16.data(), (VkDeviceSize)n * 2, tensor_buf_[i]);
        } else {
            stage_push(t.host.data(), (VkDeviceSize)n * 4, tensor_buf_[i]);
        }
    }

    // transposed convolution weights ([K][OC] per group) and the per-k offset tables
    std::vector<int32_t> ktab;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& nd = m.g.nodes[ni];
        if (nd.op != Op::Conv) continue;
        const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        if (a.groups == in.c && a.groups == od.c) continue;
        const int icg = in.c / a.groups, ocg = od.c / a.groups;
        const int K = icg * a.kh * a.kw;
        const int oc_pad = (ocg + 3) & ~3;
        const int64_t ksize = (int64_t)icg * a.kh * a.kw;
        const std::vector<float>& w = m.tensors[(size_t)nd.in[1]].host;

        const size_t total = (size_t)a.groups * (size_t)K * (size_t)oc_pad;
        if (fp16_) {
            h16.assign(total, 0);
            for (int g = 0; g < a.groups; g++)
                for (int k = 0; k < K; k++)
                    for (int oc = 0; oc < ocg; oc++)
                        h16[((size_t)g * K + k) * oc_pad + oc] =
                            f2h(w[((size_t)g * ocg + oc) * ksize + k]);
            stage_push(h16.data(), (VkDeviceSize)total * 2, wt_[ni]);
        } else {
            std::vector<float> wf(total, 0.0f);
            for (int g = 0; g < a.groups; g++)
                for (int k = 0; k < K; k++)
                    for (int oc = 0; oc < ocg; oc++)
                        wf[((size_t)g * K + k) * oc_pad + oc] = w[((size_t)g * ocg + oc) * ksize + k];
            stage_push(wf.data(), (VkDeviceSize)total * 4, wt_[ni]);
        }

        // Pack each tap into (plane, ky | kx << 16) so A staging reads 8 bytes, not 16.
        ktab.resize((size_t)K * 2);
        // A Concat input is read in place: the per-k base becomes the absolute plane offset
        // the channel really lives at, so the copy that used to materialise the concat is gone.
        const auto cat_it = cat_base_.find(nd.in[0]);
        const auto up_it = cat_up2_.find(nd.in[0]);
        for (int k = 0; k < K; k++) {
            const int ci = k / (a.kh * a.kw);
            const int r = k % (a.kh * a.kw);
            const int plane = cat_it != cat_base_.end() ? cat_it->second[(size_t)ci]
                                                        : ci * in.h * in.w;
            uint32_t tap = (uint32_t)(r / a.kw) | ((uint32_t)(r % a.kw) << 16);
            if (up_it != cat_up2_.end() && up_it->second[(size_t)ci]) tap |= 0x80000000u;
            ktab[(size_t)k * 2 + 0] = plane;
            ktab[(size_t)k * 2 + 1] = (int32_t)tap;
        }
        stage_push(ktab.data(), (VkDeviceSize)K * 8, kof_[ni]);
        if (!wino_info_.empty() && wino_info_[ni].t > 0) upload_wino_weight(nd, (int)ni);

    }
    pack_int8_weights();
    stage_submit();
}


}  // namespace yolo
